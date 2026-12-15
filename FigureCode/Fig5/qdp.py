import numpy as np
import matplotlib.pyplot as plt

data = np.load("../../datasets/weinreb/data_preprocessed_all_t_markers.npz", allow_pickle=True)
Ls, ct_names, cmap = data["Ls"], data["ct_names"], data["cmap"].item()
idx = np.load("/localhome/nacer/data_weinreb/worker_0_uneven.npz")["idx"]

labels, counts = np.unique(Ls[idx], return_counts=True)
order = np.argsort(counts)[::-1]
labels, counts = labels[order], counts[order]
names = [str(ct_names[l]).replace("_", " ") for l in labels]

fig, ax = plt.subplots(figsize=(6, 3.5))
bars = ax.bar(names, counts, color=[cmap(int(l)) for l in labels], width=0.7, alpha=0.7)
ax.bar_label(bars, padding=3, fontsize=14, color="0.3")
ax.tick_params(axis="x", length=0, labelsize=14)
ax.set_title("Cell type distribution", loc="left", pad=14, fontsize=18)

ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color("0.7")
ax.set_yticks([])
plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")

import os; os.makedirs("FigS", exist_ok=True)
plt.savefig("FigS/SF_uneven_dist.png", dpi=300, bbox_inches="tight")