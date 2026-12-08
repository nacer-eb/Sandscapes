import numpy as np
import matplotlib.pyplot as plt

def plot_history(occ_hist, w_hist, ct_names, colors, fname="occupancy_history.png"):
    O, W = np.array(occ_hist), np.array(w_hist)
    T, C = O.shape
    P = O / O.sum(1, keepdims=True)
    H = -(P * np.log(P)).sum(1) / np.log(C)
    x, bw = np.arange(C), 0.8 / T
    cols = plt.cm.Blues(np.linspace(0.3, 1.0, T))

    with plt.rc_context({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "legend.fontsize": 6, "axes.titlelocation": "left",
                         "axes.spines.top": False, "axes.spines.right": False, "lines.markersize": 3}):
        fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [2.2, 1, 1]})
        for t in range(T):
            ax[0].scatter(x + (t - (T - 1) / 2) * bw, O[t], s=6, color=cols[t], label=t, zorder=3)
        for c in range(C):
            ax[0].plot(x[c] + (np.arange(T) - (T - 1) / 2) * bw, O[:, c], c="0.6", lw=0.5, zorder=2)
        ax[0].axhline(1, ls="--", c="k", lw=0.6)
        ax[0].set_yscale("log")
        ax[0].set_xticks(x, ct_names, rotation=90)
        for lbl, col in zip(ax[0].get_xticklabels(), colors):
            lbl.set_color(col)
        ax[0].set(ylabel="occupancy / mean", title="Occupancy per cell type")
        ax[0].legend(title="iteration", title_fontsize=6, loc="lower right", bbox_to_anchor=(1, 1), ncol=T,
                     frameon=False, handletextpad=0, columnspacing=0.4, borderaxespad=0)
        ax[1].plot(H, "o-k", lw=1)
        ax[1].set_xticks(range(T))
        ax[1].set(xlabel="iteration", ylabel="H / log C", title="Normalised entropy")
        ax[1].margins(0.1)
        for c in range(C):
            ax[2].plot(W[:, c], "o-", c=colors[c], ms=2, lw=0.7)
        ax[2].set_yscale("log")
        ax[2].set_xticks(range(len(W)))
        ax[2].set(xlabel="iteration", ylabel="weight w", title="Weights per type")
        for a, l in zip(ax, "abc"):
            a.text(-0.1 if a is ax[0] else -0.32, 1.06, l, transform=a.transAxes, fontweight="bold", fontsize=8, va="bottom")
        fig.tight_layout(w_pad=1.5)
        fig.savefig(fname, dpi=300, bbox_inches="tight")
    return fig