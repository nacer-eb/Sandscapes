import numpy as np

import matplotlib
import matplotlib.pyplot as plt

import seaborn as sns
#sns.set_theme(palette="pastel")




tmin = 0
#data_h = np.load("/localhome/nacer/SignalDiff_data/SLURM/run_save_growth_h_q4.0_seed4.npz")
data_h = np.load("run_save_growth.npz")
Ss_saves_h = data_h['Ss_saves'][tmin:70000]#100000
tmax = len(Ss_saves_h)

gamma_points_h = np.asarray([1500, 8200, tmax-1])
print(gamma_points_h)

z_h = Ss_saves_h/Ss_saves_h[:, -1][:, None]
print(z_h[gamma_points_h])

fig, ax = plt.subplots(figsize=(16, 9), dpi=200)

ts = np.arange(tmax)
ax.plot(ts, z_h[:, 1], color="white", lw=10, zorder=9)
ax.scatter(ts[gamma_points_h], z_h[gamma_points_h, 1], c=[(183/255.0, 183/255.0, 183/255.0)], s=400, zorder=10)



gamma_vlines = np.unique(np.r_[np.arange(0, tmax-1, 10000, dtype=int)[[0, 1, 2, 4, 6]], tmax-1])
print(gamma_vlines)
for vline in gamma_vlines[:-1]:
    ax.axvline(vline, color="grey", lw=1)

ax.set_ylabel(r"$\tilde{z}_2$", fontsize=34)

ax.axhspan(92.55, 100, color="0.5", alpha=0.1, linewidth=0)                           # light fill
ax.axhspan(92.55, 100, facecolor="none", edgecolor="0.5", hatch="///", linewidth=0)    # hatch on top

y_0 = 98.250 #np.mean(z_h[-10000:, 1])

#dy = 
ymin = y_0 - 50
ymax = y_0 + 60


ax.locator_params(axis='x', nbins=20)
ax.spines["bottom"].set_position(("data", y_0))
ax.spines["bottom"].set_linestyle((0, (6, 4)))  # 6 pt dashes, 4 pt gaps
ax.tick_params(axis="x", bottom=False, labelbottom=False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
#ax.grid(False)

for side in ["left", "bottom"]:
    ax.spines[side].set_color("black")
    ax.spines[side].set_linewidth(2.5)

ax.tick_params(axis="y", colors="black", width=2.5, length=8, labelsize=28)
ax.tick_params(axis="x", colors="black", width=2.5, length=8)


ax.yaxis.label.set_color("black")
ax.xaxis.label.set_color("black")

ax.set_xlim(0, tmax*1.05)
ax.set_ylim(ymin, ymax)

plt.tight_layout()
#plt.show()
plt.savefig("Fig/B_catastrophe_growth_plot.png", transparent=True)




# LEGEND 

import matplotlib.patheffects as pe
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

plt.rcParams["mathtext.fontset"] = "stix"   # serif maths to match Times
plt.rcParams["hatch.linewidth"] = 0.8

snap_colors = [(230/255, 179/255, 191/255), (74/255, 143/255, 218/255), (136/255, 136/255, 136/255)]
pink, blue = (240/255, 210/255, 219/255), (204/255, 224/255, 245/255)

class Snapshots: pass   # three overlapping circles in the snapshot colours
class HandlerSnapshots(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        cx, cy = width / 2 - xdescent, height / 2 - ydescent
        return [Line2D([cx + dx * width], [cy], marker="o", ms=fontsize * 0.8, mfc=c, mec="0.25", mew=1.2,
                       ls="", transform=trans) for dx, c in zip([-0.28, 0.0, 0.28], snap_colors)]

class Square:            # small square swatch
    def __init__(self, **kw): self.kw = kw
class HandlerSquare(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        s = 1.1 * height
        x0, y0 = width / 2 - xdescent - s / 2, height / 2 - ydescent - s / 2
        fill = Rectangle((x0, y0), s, s, transform=trans, lw=0, **orig_handle.kw)                  # fill (+ hatch)
        border = Rectangle((x0, y0), s, s, transform=trans, fill=False, edgecolor="0.6", lw=0.8)  # outline
        return [fill, border]

trajectory = Line2D([], [], color="white", lw=5, solid_capstyle="round",
                    path_effects=[pe.Stroke(linewidth=7.5, foreground="0.55"), pe.Normal()])
right_handles = [Square(facecolor=pink),
                 Square(facecolor=(0.5, 0.5, 0.5, 0.3), hatch="////", edgecolor=(0.03, 0.03, 0.03, 0.9)),  # edgecolor = hatch colour
                 Square(facecolor=blue)]
right_labels = [r"Choice-like ($\xi_3$)", "Flip-like", r"Choice-like ($\xi_2$)"]

common = dict(frameon=False, handlelength=2.0, handleheight=1.2, handletextpad=0.5, borderpad=0.0,
              prop={"family": "serif", "size": 15})
fig = plt.figure(figsize=(8, 3))
R = fig.legend(right_handles, right_labels, handler_map={Square: HandlerSquare()},
               loc="center left", bbox_to_anchor=(0.5, 0.5), labelspacing=0.5, **{**common, "handlelength": 1.2})
fig.canvas.draw()
cy = lambda t: (lambda b: (b.y0 + b.y1) / 2)(t.get_window_extent())
pitch = cy(R.texts[0]) - cy(R.texts[1])          # distance between right-hand rows

# left column: 2 rows one right-row apart, centred -> they sit between the right-hand rows
def make_left(sp):
    return fig.legend([trajectory, Snapshots()], ["Trajectory", "Snapshot"], handler_map={Snapshots: HandlerSnapshots()},
                      loc="center right", bbox_to_anchor=(0.49, 0.5), labelspacing=sp, **common)
lo, hi = 0.0, 5.0
for _ in range(30):                               # binary search on labelspacing
    mid = (lo + hi) / 2
    L = make_left(mid); fig.canvas.draw()
    d = cy(L.texts[0]) - cy(L.texts[1]); L.remove()
    lo, hi = (mid, hi) if d < pitch else (lo, mid)
L = make_left((lo + hi) / 2)
fig.canvas.draw()

# half-transparent box with dotted frame around both columns
bb = type(R.get_window_extent()).union([L.get_window_extent(), R.get_window_extent()]).padded(10)
fb = bb.transformed(fig.transFigure.inverted())
fig.patches.append(Rectangle((fb.x0, fb.y0), fb.width, fb.height, transform=fig.transFigure, zorder=-1,
                             facecolor=(1, 1, 1, 0.5), edgecolor="k", lw=1.0, linestyle=(0, (1, 2))))
fig.savefig("Fig/B_legend.svg", bbox_inches="tight", transparent=True)
plt.close(fig)