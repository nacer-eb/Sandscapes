import numpy as np
import matplotlib.pyplot as plt
import tqdm

from matplotlib.colors import Normalize, LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.cm import ScalarMappable

import scipy.spatial.distance as distance


tmin = 0
data_h = np.load("/localhome/nacer/data_4_wmu/run_save_growth.npz")
Ss_saves_h = data_h['Ss_saves'][:8000]
tmax = len(Ss_saves_h)
w_mu = data_h["w_mu"]
Ss_saves_h = Ss_saves_h/w_mu[None, :]
z_h = Ss_saves_h/Ss_saves_h[:, -1][:, None]

K = data_h["K"]
XIs = data_h["XIs"]
beta = data_h["beta"]
gamma = data_h["gamma"]

Xs_saves_all = np.load("/localhome/nacer/data_4_wmu/Xs_saves.mmap", mmap_mode="r")[:8000, ::1] #70000

diff_threshold = 0.35
cells_that_diff_mask = distance.cdist(XIs[0][None, :], Xs_saves_all[-1, :])[0] > diff_threshold
cells_that_diff = Xs_saves_all[:, cells_that_diff_mask]
diff_marker = np.cumsum((distance.cdist(XIs[0][None, :], cells_that_diff.reshape(-1, 2))[0] <= diff_threshold).reshape(cells_that_diff.shape[:-1])[::-1], axis=0)[::-1]
diff_decision_time = np.argmin(diff_marker, axis=0)


XIs_colors = np.asarray([[176.0, 213.0, 173.0, 255.0], [141, 211.0, 242.0, 255.0], [250.0, 205.0, 211.0, 255.0]])/255.0
cmap = LinearSegmentedColormap.from_list(
    "bp", [XIs_colors[1], [0, 0, 0], XIs_colors[2]]
)
norm = Normalize(vmin=0.92, vmax=1.07, clip=True)

fig, ax = plt.subplots(figsize=(16, 9), dpi=150)
ax.scatter(*XIs.T, marker="*", color=XIs_colors, s=600, edgecolor="k", lw=1.5, zorder=20)

ax.scatter(*XIs.T)
for k in range(len(diff_decision_time)):
    times = np.arange(diff_decision_time[k]-100, diff_decision_time[k] + 20)
    ax.plot(cells_that_diff[times, k, 0], cells_that_diff[times, k, 1], 
            c=cmap(norm(z_h[diff_decision_time[k], 1])), lw=0.1)
    

ax.set_xlim(-1.5, 1.5)
ax.set_ylim(-1.5, 1.5)
ax.set_aspect(1.0)

ax.set_xlabel(r"$g_1$", fontsize=20)
ax.set_ylabel(r"$g_2$", fontsize=20)

ax.tick_params(axis="both", labelsize=16)

divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="3%", pad=0.15)

sm = ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])

cbar = fig.colorbar(sm, cax=cax, ticks=[0.93, 0.995, 1.06])
cbar.ax.set_yticklabels(
    [r"$z_2=0.93$ : Binary Choice ($\xi_2$)", r"$z_2=1.0$ : Heteroclinic Flip", r"$z_2=1.06$ : Binary Choice ($\xi_3$)"],
    fontsize=14,
)
cbar.ax.tick_params(labelsize=14, width=2, length=6, colors="black")
cbar.outline.set_linewidth(2)
cbar.outline.set_edgecolor("black")


#plt.tight_layout()
plt.savefig(f"Fig/C_dynamical_trajectories_topology_colors.png")
plt.close(fig)
