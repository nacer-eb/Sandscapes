import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="darkgrid", palette="pastel")

tmin = 0
data_h = np.load("/localhome/nacer/data_4_wmu/run_save_growth.npz")
Ss_saves_h = data_h["Ss_saves"][:]
tmax = len(Ss_saves_h)
w_mu = data_h["w_mu"]
Ss_saves_h = Ss_saves_h / w_mu[None, :]
z_h = Ss_saves_h / Ss_saves_h[:, -1][:, None]

fig, ax = plt.subplots(figsize=(10, 9), dpi=200)

ts = np.arange(tmax)
sc = ax.scatter(
    z_h[1:, 1], z_h[:-1, 1],
    c=ts[:-1], cmap="viridis", s=14, alpha=0.7,
    edgecolors="none", zorder=3,
)

lo = min(z_h[:, 1].min(), z_h[:, 1].min())
hi = max(z_h[:, 1].max(), z_h[:, 1].max())
pad = 0.05 * (hi - lo)
ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad],
        ls=":", lw=2, color="grey", zorder=2)


cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
cbar.set_label("Simulation time $(t)$", fontsize=18)
cbar.ax.tick_params(labelsize=14)

ax.set_xlim(lo - pad, hi + pad)
ax.set_ylim(lo - pad, hi + pad)
ax.set_aspect(1.0)
ax.set_xlabel(r"$\tilde{z}_2(t)$", fontsize=22)
ax.set_ylabel(r"$\tilde{z}_2(t+1)$", fontsize=22)
ax.tick_params(axis="both", labelsize=16)

plt.tight_layout()
plt.savefig("Fig/B_catastrophe_growth_return_map.png", bbox_inches="tight")