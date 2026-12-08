import numpy as np
import matplotlib.pyplot as plt

def plot_history(occ_hist, w_hist, ct_names, cmap, fname="occupancy_history.png"):
    O, W = np.array(occ_hist), np.array(w_hist)
    T, C = O.shape
    colors = cmap
    P = O / O.sum(1, keepdims=True)
    H = -(P * np.log(P)).sum(1) / np.log(C)
    x, bw = np.arange(C), 0.8 / T
    cols = plt.cm.Blues(np.linspace(0.3, 1.0, T))

    fig, ax = plt.subplots(1, 3, figsize=(8.5, 3.2), gridspec_kw={"width_ratios": [2.4, 1, 1]})
    for t in range(T):
        ax[0].scatter(x + (t - (T - 1) / 2) * bw, O[t], s=8, color=cols[t], label=t, zorder=3)
    for c in range(C):
        ax[0].plot(x[c] + (np.arange(T) - (T - 1) / 2) * bw, O[:, c], c="0.6", lw=0.6, zorder=2)
    ax[0].axhline(1, ls="--", c="k", lw=0.8)
    ax[0].set_yscale("log")
    ax[0].set_xticks(x, ct_names, rotation=60, ha="right")
    for lbl, col in zip(ax[0].get_xticklabels(), colors):
        lbl.set_color(col)
    ax[0].set(ylabel="occupancy / mean", title="Occupancy per cell type")
    ax[0].legend(title="iteration", loc="lower center", bbox_to_anchor=(0.55, 0), ncol=T,
                 frameon=False, handletextpad=0, columnspacing=0.5)
    ax[1].plot(H, "o-k")
    ax[1].set_xticks(range(T))
    ax[1].set(xlabel="iteration", ylabel="H / log C", title="Normalised entropy")
    ax[1].margins(0.1)
    for c in range(C):
        ax[2].plot(W[:, c], "o-", c=colors[c], ms=2.5, lw=0.8, label=ct_names[c])
    ax[2].set_yscale("log")
    ax[2].set_xticks(range(len(W)))
    ax[2].set(xlabel="iteration", ylabel="weight w", title="Weights per type")
    ax[2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=7,
                 handlelength=1.2, labelspacing=0.3)
    for a, l in zip(ax, "abc"):
        a.spines[["top", "right"]].set_visible(False)
        a.text(-0.18, 1.02, l, transform=a.transAxes, fontweight="bold", va="bottom")
    fig.tight_layout()
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    return fig