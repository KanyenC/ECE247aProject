from pathlib import Path
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
logdir = str(ROOT / "results" / "cnn_gru")
ea = EventAccumulator(logdir, size_guidance={"scalars": 0})
ea.Reload()
tags = ea.Tags()["scalars"]
print(tags)

STEPS_PER_EPOCH = 120

def get(tag):
    ev = ea.Scalars(tag)
    return [e.step / STEPS_PER_EPOCH for e in ev], [e.value for e in ev]

baseline = [1358.09,100.0,100.0,100.0,100.0,100.0,100.0,100.0,100.0,99.89,95.75,89.1,81.9,81.72,73.77,68.32,68.39,65.0,50.64,36.62,36.4,34.03,31.17,28.95,28.89,27.36,26.38,24.99,25.41,24.17,24.63,24.08,23.31,23.24,23.5,22.55,22.73,22.84,22.71,22.42]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for t in tags:
    if "loss" in t and (t.startswith("train") or t.startswith("val")):
        x, y = get(t)
        ax[0].plot(x, y, label=t)
    if t == "val/CER":
        x, y = get(t)
        ax[1].plot(x, y, marker="o", label="CNN+GRU")
ax[1].plot(range(1, 41), baseline, marker="s", markersize=3, label="TDS baseline")

ax[0].set_yscale("log")
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss (log scale)"); ax[0].legend()
ax[1].set_ylim(0, 110)
ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val CER (%)"); ax[1].legend()
plt.tight_layout()
plt.savefig(ROOT / "results" / "gru_curves.png", dpi=200)
print("saved gru_curves.png")
