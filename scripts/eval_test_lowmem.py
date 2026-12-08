"""Low-memory replacement for the `trainer.test(...)` step in train.py.

The repo's test loader turns a whole session into one log-spectrogram in a
DataLoader worker and then copies it to the main process and into pinned
memory. For the ~19 min test session that peaks at ~4-5 GB of host RAM, which
does not fit on small VMs.

This script computes exactly the same thing with far less memory:
  * same test session(s), same labels (WindowedEMGDataset, window_length=None)
  * same LogSpectrogram (center=False, so each frame depends only on its own
    n_fft samples). The spectrogram is computed in time chunks whose frame
    boundaries line up with the full-signal STFT, giving identical frames.
  * same module forward pass, CTC greedy decoder and CharacterErrorRates.

Usage:
  python scripts/eval_test_lowmem.py <checkpoint.ckpt> [--config-dir <run>/hydra_configs]
      [--chunk-sec S --context-sec C]   # Transformer only: test chunks set in seconds
"""

from __future__ import annotations

import argparse
import pprint
from pathlib import Path

import torch
from hydra.utils import get_class, instantiate
from omegaconf import OmegaConf
from torchmetrics import MetricCollection

from emg2qwerty.data import LabelData, WindowedEMGDataset
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.transforms import LogSpectrogram, ToTensor


class ChunkedPerFrame(torch.nn.Module):
    """Runs a per-frame module (no temporal mixing) over time chunks.

    SpectrogramNorm (BatchNorm in eval mode) and the rotation-invariant MLP
    act on each frame independently, so chunking over time gives identical
    outputs while bounding GPU memory on whole-session inputs.
    """

    def __init__(self, inner: torch.nn.Module, chunk: int = 8192) -> None:
        super().__init__()
        self.inner, self.chunk = inner, chunk

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [self.inner(x[i : i + self.chunk]) for i in range(0, x.shape[0], self.chunk)]
        )


def wrap_frontend(module: torch.nn.Module) -> None:
    if hasattr(module, "frontend"):  # transformer / cnn_rnn style modules
        module.frontend = ChunkedPerFrame(module.frontend)
    elif hasattr(module, "model"):  # TDSConvCTCModule: model[0:3] is per-frame
        m = module.model
        module.model = torch.nn.Sequential(
            ChunkedPerFrame(torch.nn.Sequential(m[0], m[1], m[2])), *m[3:]
        )


@torch.no_grad()
def chunked_logspec(
    emg: torch.Tensor, logspec: LogSpectrogram, device: torch.device,
    frames_per_chunk: int = 8192,
) -> torch.Tensor:
    """(T, 2, 16) raw EMG -> (frames, 2, 16, freq) on ``device``."""
    n_fft, hop = logspec.n_fft, logspec.hop_length
    n_frames = (emg.shape[0] - n_fft) // hop + 1
    out = []
    for f0 in range(0, n_frames, frames_per_chunk):
        f1 = min(f0 + frames_per_chunk, n_frames)
        seg = emg[f0 * hop : (f1 - 1) * hop + n_fft]
        spec = logspec(seg)
        assert spec.shape[0] == f1 - f0, (spec.shape, f0, f1)
        out.append(spec.to(device))
    return torch.cat(out, dim=0)


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--config-dir", default=None,
                   help="hydra_configs dir of the run (default: next to ckpt)")
    p.add_argument("--chunk-sec", type=float, default=None,
                   help="Transformer only: test chunk length in seconds, excluding context")
    p.add_argument("--context-sec", type=float, default=0.8,
                   help="Transformer only: context dropped on each side of a chunk, in seconds")
    args = p.parse_args()

    ckpt = Path(args.checkpoint).resolve()
    cfg_dir = Path(args.config_dir) if args.config_dir else ckpt.parent.parent / "hydra_configs"
    config = OmegaConf.load(cfg_dir / "config.yaml")
    root = Path(__file__).resolve().parents[1] / "data"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module_cls = get_class(config.module._target_)
    module = module_cls.load_from_checkpoint(str(ckpt), map_location=device)
    module.eval().to(device)
    wrap_frontend(module)

    logspec_cfg = config.logspec
    if args.chunk_sec is not None:
        # The Transformer encodes long test inputs in chunks whose size is set in
        # (subsampled) frames, so at coarser hops a chunk spans more seconds than a
        # training window. Re-set it in seconds instead. 3.376 s + 2 x 0.8 s gives
        # 311 frames with 50 context frames: exactly the default at hop 16.
        if not hasattr(getattr(module, "encoder", None), "chunk_frames"):
            raise SystemExit("--chunk-sec only applies to the Transformer")
        fps = 2000 / logspec_cfg.hop_length / module.hparams.subsample
        module.encoder.chunk_frames = round((args.chunk_sec + 2 * args.context_sec) * fps)
        module.encoder.chunk_context = round(args.context_sec * fps)
        print(f"transformer test chunks: {module.encoder.chunk_frames} frames, "
              f"{module.encoder.chunk_context} context frames each side")
    logspec = LogSpectrogram(n_fft=logspec_cfg.n_fft, hop_length=logspec_cfg.hop_length)
    decoder = instantiate(config.decoder)
    metrics = MetricCollection([CharacterErrorRates()]).clone(prefix="test/")
    losses: list[float] = []

    for entry in config.dataset.test:
        path = root / f"{entry.session}.hdf5"
        ds = WindowedEMGDataset(
            path,
            transform=ToTensor(fields=list(config.to_tensor.fields)),
            window_length=None, padding=(0, 0), jitter=False,
        )
        for emg, labels in ds:  # one item: the whole session
            inputs = chunked_logspec(emg, logspec, device).unsqueeze(1)  # (T,1,2,16,F)
            del emg
            lengths = torch.tensor([inputs.shape[0]], device=device)
            try:
                out = module(inputs, lengths) if hasattr(module, "frontend") else module(inputs)
            except torch.cuda.OutOfMemoryError:
                # Whole-session bidirectional RNN at fine hop lengths exceeds GPU
                # memory; run on CPU instead (identical result).
                torch.cuda.empty_cache()
                if hasattr(module, "encoder") and hasattr(module, "classifier"):
                    print("encoder OOM on GPU; running encoder on CPU")
                    x = module.frontend(inputs).cpu()
                    del inputs
                    torch.cuda.empty_cache()
                    module.encoder.cpu()
                    x = module.encoder(x, lengths.cpu())
                    module.encoder.to(device)
                    out = (module.classifier(x.to(device)), lengths)
                else:
                    print("forward OOM on GPU; running whole model on CPU")
                    module.cpu()
                    x = inputs.cpu()
                    del inputs
                    torch.cuda.empty_cache()
                    out = module(x, lengths.cpu()) if hasattr(module, "frontend") else module(x)
                    module.to(device)
                    out = tuple(o.to(device) for o in out) if isinstance(out, tuple) else out.to(device)
                inputs = x  # keep the name for the del below
            if isinstance(out, tuple):  # transformer returns (emissions, lengths)
                emissions, em_lengths = out
            else:
                emissions = out
                em_lengths = lengths - (inputs.shape[0] - emissions.shape[0])
            pred = decoder.decode_batch(
                emissions=emissions.cpu().numpy(),
                emission_lengths=em_lengths.cpu().numpy(),
            )[0]
            metrics.update(prediction=pred, target=LabelData.from_labels(labels.numpy()))
            n_frames = int(lengths[0])
            # Same CTC loss as _step (mean over the batch; batch size 1 here).
            # Its alpha table is frames x (2 * chars + 1), ~5 GB for a whole
            # session at hop 16, so free everything else first and skip the
            # loss (CER is unaffected) if it still does not fit.
            del inputs, out
            torch.cuda.empty_cache()
            try:
                losses.append(float(module.ctc_loss(
                    log_probs=emissions,
                    targets=labels.to(device).unsqueeze(0),
                    input_lengths=em_lengths,
                    target_lengths=torch.tensor([len(labels)], device=device),
                )))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print("test/loss skipped: CTC loss does not fit in GPU memory")
            print(f"{path.name}: {n_frames} frames, {len(labels)} chars")

    results = {"test/loss": sum(losses) / len(losses) if losses else float("nan")}
    results.update({k: float(v) for k, v in metrics.compute().items()})
    pprint.pprint({"checkpoint": str(ckpt), "test_metrics": results}, sort_dicts=False)


if __name__ == "__main__":
    main()
