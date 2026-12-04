import numpy as np
import scipy.spatial.distance as distance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection

SEED = 41
datafile = f"../../datasets/suo2022/data_preprocessed_{SEED}.npz"
runname_nca = "data_suo2022/worker_0.npz"

with np.load(datafile, allow_pickle=True) as data:
    XI = data["XI_pca"]
    XI_NCA = data["XI_NCA"]
    Ls = data["Ls"].astype(int)
    ct_names = data["ct_names"]
    cmap = data["cmap"].item()
    NCA_mtx = data["NCA_mtx"].T

with np.load(runname_nca) as data_nca:
    Ms_saves_cpu_nca = data_nca["Ms_saves_cpu_nca"]

Ms_end = Ms_saves_cpu_nca[-1]
N_labels = len(ct_names)
XI_onehot = np.eye(N_labels, dtype=np.float32)[Ls]
S_end = np.exp(-0.01 * distance.cdist(Ms_end, XI_NCA) ** 2) @ XI_onehot
Ls_end = np.argmax(S_end, axis=-1)

mono = list(ct_names).index("MONOCYTE")
mono_idx = np.flatnonzero(Ls_end == mono)
d_nn = distance.cdist(Ms_end[mono_idx], XI_NCA).min(axis=1)
x_stem_nca = XI[Ls == 0].mean(0) @ NCA_mtx
colors = np.array(cmap.colors)
print(f"{len(mono_idx)} monocyte-labelled cells, {Ms_saves_cpu_nca.shape[0]} frames")

trajs = np.transpose(Ms_saves_cpu_nca[:, mono_idx, :3], (1, 0, 2))
norm = plt.Normalize(d_nn.min(), d_nn.max())
line_cols = plt.cm.viridis(norm(d_nn))

fig = plt.figure(figsize=(18, 7))
ax = fig.add_subplot(1, 2, 1, projection="3d")
ax.scatter(*XI_NCA[:, :3].T, c=colors[Ls], s=3, alpha=0.3)
ax.add_collection3d(Line3DCollection(trajs, colors=line_cols, linewidths=0.4, alpha=0.4))
ax.scatter(*trajs[:, -1].T, c=line_cols, s=4, marker="x")
ax.scatter(*x_stem_nca, c="gold", marker="*", s=250, edgecolor="k")
ax.set_xlim(trajs[..., 0].min(), trajs[..., 0].max())
ax.set_ylim(trajs[..., 1].min(), trajs[..., 1].max())
ax.set_zlim(trajs[..., 2].min(), trajs[..., 2].max())
ax.set_title("All monocyte trajectories (colour = end distance to nearest ref; star = X_STEM)")

ax2 = fig.add_subplot(1, 2, 2)
dist = np.linalg.norm(trajs - x_stem_nca, axis=2)
frames = np.arange(dist.shape[1])
segs = np.stack([np.broadcast_to(frames, dist.shape), dist], axis=2)
ax2.add_collection(LineCollection(segs, colors=line_cols, linewidths=0.4, alpha=0.3))
ax2.set_xlim(0, frames[-1])
ax2.set_ylim(0, dist.max() * 1.05)
ax2.set_xlabel("saved frame")
ax2.set_ylabel("NCA distance from X_STEM")
fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax2, label="end distance to nearest reference")

plt.tight_layout()
plt.savefig("monocyte_trajectories_all.png", dpi=150)