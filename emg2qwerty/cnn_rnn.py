# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence
from typing import Any, ClassVar

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torchmetrics import MetricCollection

from emg2qwerty import utils
from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import MultiBandRotationInvariantMLP, SpectrogramNorm


class TemporalConvBlock(nn.Module):
    """A residual 1D convolution over time.

    Inputs are ``(T, N, channels)``. ``kernel_size`` must be odd so that
    ``padding = kernel_size // 2`` keeps the time length unchanged.
    """

    def __init__(
        self, channels: int, kernel_size: int = 5, dropout: float = 0.1
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(
                f"kernel_size must be odd to preserve time, got {kernel_size}"
            )
        self.conv = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs  # (T, N, C)
        x = inputs.movedim(0, -1)  # (N, C, T)
        x = self.conv(x)
        x = torch.relu(x.movedim(-1, 0))  # (T, N, C)
        x = self.dropout(x)
        return self.layer_norm(x + residual)


class BiRNNEncoder(nn.Module):
    """A bidirectional plain RNN over ``(T, N, input_size)`` sequences.

    Batches are zero-padded on the right, so sequences are packed with
    ``input_lengths`` before the RNN and padded back to a dense tensor after.
    Output shape is ``(T, N, hidden_size * 2)``.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity="tanh",
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=False,
        )
        self.out_features = hidden_size * 2

    def forward(
        self, inputs: torch.Tensor, input_lengths: torch.Tensor
    ) -> torch.Tensor:
        # pack_padded_sequence requires lengths on CPU.
        lengths = input_lengths.detach().cpu().long()
        packed = nn.utils.rnn.pack_padded_sequence(
            inputs, lengths, enforce_sorted=False
        )
        packed_out, _ = self.rnn(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_out)
        return outputs  # (T, N, hidden_size * 2)


class CNNRNNCTCModule(pl.LightningModule):
    """CNN + bidirectional plain RNN trained with CTC.

    The electrode frontend matches the TDS baseline. Temporal convolutions
    then a bidirectional ``nn.RNN`` replace the TDS convolutional encoder.
    """

    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        conv_layers: int,
        conv_kernel: int,
        conv_dropout: float,
        rnn_hidden: int,
        rnn_layers: int,
        rnn_dropout: float,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        if conv_layers < 1:
            raise ValueError(f"conv_layers must be positive, got {conv_layers}")

        num_features = self.NUM_BANDS * mlp_features[-1]

        # (T, N, bands=2, C=16, freq) -> (T, N, num_features)
        self.frontend = nn.Sequential(
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            nn.Flatten(start_dim=2),
        )
        self.temporal_cnn = nn.Sequential(
            *[
                TemporalConvBlock(
                    channels=num_features,
                    kernel_size=conv_kernel,
                    dropout=conv_dropout,
                )
                for _ in range(conv_layers)
            ]
        )
        self.rnn = BiRNNEncoder(
            input_size=num_features,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            dropout=rnn_dropout,
        )
        self.classifier = nn.Sequential(
            nn.Linear(self.rnn.out_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)
        self.decoder = instantiate(decoder)
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(
        self, inputs: torch.Tensor, input_lengths: torch.Tensor
    ) -> torch.Tensor:
        x = self.frontend(inputs)
        x = self.temporal_cnn(x)
        x = self.rnn(x, input_lengths)
        return self.classifier(x)

    def _step(
        self, phase: str, batch: dict[str, torch.Tensor], *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)  # batch_size

        emissions = self.forward(inputs, input_lengths)

        # Same-length convolutions and the RNN do not downsample time.
        T_diff = inputs.shape[0] - emissions.shape[0]
        emission_lengths = input_lengths - T_diff

        loss = self.ctc_loss(
            log_probs=emissions,  # (T, N, num_classes)
            targets=targets.transpose(0, 1),  # (T, N) -> (N, T)
            input_lengths=emission_lengths,  # (N,)
            target_lengths=target_lengths,  # (N,)
        )

        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        metrics = self.metrics[f"{phase}_metrics"]
        targets_np = targets.detach().cpu().numpy()
        target_lengths_np = target_lengths.detach().cpu().numpy()
        for i in range(N):
            target = LabelData.from_labels(targets_np[: target_lengths_np[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss

    def _epoch_end(self, phase: str) -> None:
        metrics = self.metrics[f"{phase}_metrics"]
        self.log_dict(metrics.compute(), sync_dist=True)
        metrics.reset()

    def training_step(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self._step("train", *args, **kwargs)

    def validation_step(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self._step("val", *args, **kwargs)

    def test_step(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self._step("test", *args, **kwargs)

    def on_train_epoch_end(self) -> None:
        self._epoch_end("train")

    def on_validation_epoch_end(self) -> None:
        self._epoch_end("val")

    def on_test_epoch_end(self) -> None:
        self._epoch_end("test")

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.hparams.optimizer,
            lr_scheduler_config=self.hparams.lr_scheduler,
        )
