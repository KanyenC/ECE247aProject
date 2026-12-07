"""Transformer encoder + CTC for emg2qwerty.

Pipeline (shapes are time-major, like the rest of the repo):

    (T, N, bands=2, C=16, freq)   log-spectrogram at 125 Hz
      -> SpectrogramNorm + MultiBandRotationInvariantMLP   (same as TDS baseline)
    (T, N, 768)
      -> ConvSubsampler: strided 1D convs, total stride ``subsample`` (default 2)
    (T', N, d_model)
      -> sinusoidal positions + Pre-LN Transformer encoder
    (T', N, d_model)
      -> Linear + LogSoftmax
    (T', N, num_classes)

Long-input handling: validation and training use ~5 s windows, but the test
loader feeds an entire session at once (batch size 1, tens of thousands of
frames). Full self-attention over that is O(T^2) and also never seen in
training. So when the subsampled sequence is longer than ``chunk_threshold``,
the encoder runs over overlapping chunks of training-like length and keeps
only the centre of each chunk (``chunk_context`` frames of context on each
side are discarded). Every output frame therefore sees roughly the same
amount of context it saw during training.
"""

from __future__ import annotations

import math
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


class ConvSubsampler(nn.Module):
    """Strided 1D convolutions over time: ``(T, N, in) -> (T', N, out)``.

    One stride-2 conv per factor of 2 in ``subsample``, followed by a
    stride-1 conv. Each conv uses ``padding = kernel // 2`` so the output
    length is ``floor((T - 1) / stride) + 1`` per layer.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        subsample: int = 2,
        kernel_size: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if subsample < 1 or subsample & (subsample - 1):
            raise ValueError(f"subsample must be a power of 2, got {subsample}")
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")

        n_stride2 = int(math.log2(subsample))
        strides = [2] * n_stride2 + [1]
        layers: list[nn.Module] = []
        channels = in_features
        for stride in strides:
            layers += [
                nn.Conv1d(
                    channels,
                    out_features,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=kernel_size // 2,
                ),
                nn.GELU(),
            ]
            channels = out_features
        self.convs = nn.Sequential(*layers)
        self.strides = strides
        self.kernel_size = kernel_size
        self.dropout = nn.Dropout(dropout)

    def output_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        pad = self.kernel_size // 2
        for stride in self.strides:
            lengths = (lengths + 2 * pad - self.kernel_size) // stride + 1
        return lengths

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs.movedim(0, -1)  # (N, C, T)
        x = self.convs(x)
        return self.dropout(x.movedim(-1, 0))  # (T', N, C)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, N, d_model)
        if x.shape[0] > self.pe.shape[0]:
            raise ValueError(
                f"sequence length {x.shape[0]} exceeds positional table "
                f"{self.pe.shape[0]}; this should be prevented by chunking"
            )
        return x + self.pe[: x.shape[0]]


class TransformerEncoder(nn.Module):
    """Pre-LN Transformer encoder with chunked inference for long inputs."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_layers: int,
        ff_dim: int,
        dropout: float,
        chunk_frames: int,
        chunk_context: int,
        chunk_threshold: int,
        chunk_batch_size: int = 64,
    ) -> None:
        super().__init__()
        if chunk_frames <= 2 * chunk_context:
            raise ValueError("chunk_frames must exceed 2 * chunk_context")

        self.pos_enc = SinusoidalPositionalEncoding(
            d_model, max_len=max(chunk_frames, chunk_threshold)
        )
        self.input_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=False,
            norm_first=True,  # Pre-LN: stable with the repo's Adam lr=1e-3
        )
        self.layers = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.chunk_frames = chunk_frames
        self.chunk_context = chunk_context
        self.chunk_threshold = chunk_threshold
        self.chunk_batch_size = chunk_batch_size

    def _encode(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # x: (T, N, d), lengths: (N,)
        T = x.shape[0]
        pad_mask = torch.arange(T, device=x.device)[None, :] >= lengths[:, None]
        x = self.input_dropout(self.pos_enc(x))
        return self.layers(x, src_key_padding_mask=pad_mask)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        T, N, _ = x.shape
        # Train/val windows are encoded directly; only long inputs (the
        # full-session test set) are chunked.
        if T <= self.chunk_threshold:
            return self._encode(x, lengths)
        return torch.cat(
            [
                self._encode_chunked(x[: lengths[i], i : i + 1], T)
                for i in range(N)
            ],
            dim=1,
        )

    def _encode_chunked(self, x: torch.Tensor, T_out: int) -> torch.Tensor:
        """Sliding-window encode one sequence ``x`` of shape (T, 1, d).

        Chunks of ``chunk_frames`` advance by ``chunk_frames - 2 * context``.
        Each chunk keeps its centre; the first chunk also keeps its left edge
        and the last chunk keeps its right edge, so every frame is emitted
        exactly once. Output is zero-padded to ``T_out``.
        """
        T, _, d = x.shape
        W, ctx = self.chunk_frames, self.chunk_context
        hop = W - 2 * ctx

        starts = list(range(0, max(T - W, 0) + 1, hop))
        if starts[-1] + W < T:
            starts.append(T - W)

        out = x.new_zeros(T_out, 1, d)
        for b in range(0, len(starts), self.chunk_batch_size):
            batch_starts = starts[b : b + self.chunk_batch_size]
            chunks = torch.cat([x[s : s + W] for s in batch_starts], dim=1)
            lengths = torch.full(
                (chunks.shape[1],), chunks.shape[0], device=x.device
            )
            enc = self._encode(chunks, lengths)  # (W, B, d)
            for j, s in enumerate(batch_starts):
                lo = 0 if s == 0 else ctx
                hi = W if s + W >= T else W - ctx
                # Do not overwrite frames already emitted by an earlier chunk
                # (only matters for the final, right-aligned chunk).
                prev_end = 0
                if b + j > 0:
                    ps = starts[b + j - 1]
                    prev_end = ps + (W if ps + W >= T else W - ctx)
                lo = max(lo, prev_end - s)
                out[s + lo : s + hi] = enc[lo:hi, j : j + 1]
        return out


class TransformerCTCModule(pl.LightningModule):
    """Spectrogram frontend + conv subsampling + Transformer encoder + CTC."""

    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        d_model: int,
        num_heads: int,
        num_layers: int,
        ff_dim: int,
        dropout: float,
        subsample: int,
        subsample_kernel: int,
        chunk_frames: int,
        chunk_context: int,
        chunk_threshold: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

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
        self.subsampler = ConvSubsampler(
            in_features=num_features,
            out_features=d_model,
            subsample=subsample,
            kernel_size=subsample_kernel,
            dropout=dropout,
        )
        self.encoder = TransformerEncoder(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            ff_dim=ff_dim,
            dropout=dropout,
            chunk_frames=chunk_frames,
            chunk_context=chunk_context,
            chunk_threshold=chunk_threshold,
        )
        self.classifier = nn.Sequential(
            nn.Linear(d_model, charset().num_classes),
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.frontend(inputs)
        x = self.subsampler(x)
        emission_lengths = self.subsampler.output_lengths(input_lengths)
        x = self.encoder(x, emission_lengths)
        return self.classifier(x), emission_lengths

    def _step(
        self, phase: str, batch: dict[str, torch.Tensor], *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)

        emissions, emission_lengths = self.forward(inputs, input_lengths)

        loss = self.ctc_loss(
            log_probs=emissions,  # (T', N, num_classes)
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
