import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt

plt.rcdefaults()  #default matplotlib style

#results (best-validation checkpoint, 40 epochs, CNN+GRU)
#16 channels per band = full model 
channels = [2, 4, 8, 16]
val_cer = [53.63, 25.43, 21.75, 20.69]
test_cer = [55.02, 26.15, 23.43, 21.46]

fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(channels, val_cer, "o-", color="tab:blue", label="val CER")
ax.plot(channels, test_cer, "o-", color="tab:orange", label="test CER")

#channels halve each step so log-2 x-axis spaces the points evenly
ax.set_xscale("log", base=2)
ax.set_xticks(channels)
ax.set_xticklabels([str(c) for c in channels])
ax.set_ylim(0, 60)

ax.set_xlabel("channels per band")
ax.set_ylabel("CER (%)")
ax.legend(loc="upper right")

fig.tight_layout()
fig.savefig("channel_ablation.png", dpi=300)
print("saved channel_ablation.png")
