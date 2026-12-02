import seaborn as sns
sns.set_theme(palette="pastel")

import numpy as np
import matplotlib.pyplot as plt
import scipy.spatial.distance as distance

data = np.load("run_save_perturbation.npz")
Xs_saves = data['Xs_saves']
K = data['K']
XIs = data['XIs']
beta = data['beta']
gamma = data['gamma']
t_perturb = data['t_perturb']
mute_cells_ts = data['mute_cells_ts']
tmax = len(Xs_saves)


## More pop colors
XIs_colors = np.array([
    [120, 190, 120],   # greener, slightly darker
    [ 90, 170, 230],   # more saturated blue
    [240, 150, 170],   # stronger pink
]) / 255.0


# Plot #
import mpl_toolkits
def draw_rect(ax, w, h, center=[0, 0, 0], color = [0.95, 0.95, 0.95, 1.0], zorder=1):
    vert_rect = [np.asarray([[0, -w, -h], [0, +w, -h], [0, +w, +h], [0, -w, +h]]) + np.asarray(center)[None, :]]

    ecolor = np.asarray(color)
    ecolor[-1] = 1.0

    poly = mpl_toolkits.mplot3d.art3d.Poly3DCollection(vert_rect, facecolors=color, edgecolor=ecolor, zorder=zorder)
    poly.set_zsort("average")
    ax.add_collection3d(poly)




fig = plt.figure(figsize=(16, 9), dpi=300)
ax = fig.add_subplot(1, 1, 1, projection='3d', computed_zorder=False)

xmin, xmax = -1.75, 1.75
ymin, ymax = -1.75, 1.75


k_s = 0.5
panel_color = np.asarray(ax.xaxis.pane.get_facecolor())
ax.yaxis.pane.set_facecolor((0.85, 0.85, 0.85, 0.5))
shadow_color = np.asarray([0.75, 0.75, 0.75, 1.0])*k_s + (1-k_s)*panel_color


particle_colors_coefs = np.exp(-beta*distance.cdist(Xs_saves.reshape(-1, 2), XIs)**2).reshape(tmax, -1, len(XIs))
particle_colors_coefs = particle_colors_coefs/np.sum(particle_colors_coefs, axis=-1)[:, :, None]
particle_colors = np.ones((tmax, Xs_saves.shape[1], 4))
particle_colors[:, :, :-1] = np.asarray(particle_colors_coefs@XIs_colors, copy=True)
print(particle_colors.shape)


ts = np.linspace(0, 1, len(Xs_saves))
ts_i = np.asarray([0, 260, 580, 700, 750, 900, 1400, len(Xs_saves)-1])# + 380+50
death_color = [0.5, 0.5, 0.5, 1.]
for k in range(K):
    Xs_saves[mute_cells_ts[:, k]==0, k] = np.nan
    particle_colors[mute_cells_ts[:, k]==0, k] = death_color # show which cells are about to die

# Draw one surface per timepoint and zorder it properly
for j in range(len(ts_i)-1):
    if j not in [3]:
        draw_rect(ax, (xmax-xmin)/2.0, (xmax-xmin)/2.0, [ts[ts_i[j]], 0.0, 0.0], color=(0.35, 0.35, 0.35, 0.5), zorder=5.5-j)


for k in range(K):
    mem_traces = ax.plot(ts[:ts_i[0]], Xs_saves[:ts_i[0], k, 0], Xs_saves[:ts_i[0], k, 1],  lw=1.75, alpha=0.5,
                         color=particle_colors[ts_i[j+1], k], zorder=6, rasterized=True)
    for j in range(len(ts_i)-1):
        mem_traces = ax.plot(ts[ts_i[j]:ts_i[j+1]], Xs_saves[ts_i[j]:ts_i[j+1], k, 0], Xs_saves[ts_i[j]:ts_i[j+1], k, 1],  lw=1.75, alpha=0.5,
                             color=particle_colors[ts_i[j+1], k], zorder=5-j, rasterized=True)


    # Shadows
    mem_traces = ax.plot(ts, xmax, Xs_saves[:, k, 1],  lw=0.5, color=shadow_color, zorder=-1, rasterized=True)
    mem_traces = ax.plot(ts, Xs_saves[:, k, 0], ymin,  lw=0.5, color=shadow_color, zorder=-1, rasterized=True)


ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


ax.set_ylim(xmin, xmax)
ax.set_zlim(ymin, ymax)
ax.set_xlim(0, 1)

ax.view_init(elev= 23.11622534215244 , azim= -100.70988246540698 , roll= -2.590825529221398 )


ax.set_facecolor("None")
ax.set_box_aspect([4.0, 1.0, 1.2])
plt.tight_layout()

import os
os.makedirs("Fig", exist_ok=True)

plt.savefig("Fig/C_plot_3d_dynamics.svg")
plt.close()

# For debugging or adjusting the view
#print("ax.view_init(elev=", ax.elev, ", azim=", ax.azim, ", roll=", ax.roll,")")
#print("ax.set_xlim(",ax.get_xlim(),")")
#print("ax.set_ylim(",ax.get_ylim(),")")
#print("ax.set_zlim(",ax.get_zlim(),")")

## MAKING THE LEGEND
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.collections import LineCollection

class Trajectories: pass  # placeholder entry: grey stem fanning out into the phenotype colours

class HandlerFan(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        x0, y0 = -xdescent, -ydescent
        t = np.linspace(0, 1, 60)
        x = x0 + t * width
        grey = np.array([0.6, 0.6, 0.6])
        artists = []
        for yend, c in zip([0.0, 0.5, 1.0], XIs_colors):
            s = 1 / (1 + np.exp(-12 * (t - 0.5)))                           # smooth split in the middle
            y = y0 + height * (0.5 + (yend - 0.5) * 1.1 * s)
            pts = np.c_[x, y]
            segs = np.stack([pts[:-1], pts[1:]], 1)
            cols = grey[None] * (1 - s[:-1, None]) + c[None] * s[:-1, None]  # grey -> phenotype colour
            artists.append(LineCollection(segs, colors=cols, lw=2.0, capstyle="round", transform=trans))
        return artists

class Slices: pass  # placeholder entry: a few slanted panels, like the slices in the plot

class HandlerSlices(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        x0, y0 = -xdescent, -ydescent
        pw, skew, h = 0.22 * width, 0.25 * height, 1.1 * height   # panel width, slant, panel height
        ybot = y0 - 0.15 * height
        artists = []
        for i in range(3):                                         # back to front
            xl = x0 + i * 0.39 * width
            verts = [(xl, ybot), (xl + pw, ybot + skew), (xl + pw, ybot + skew + h), (xl, ybot + h)]
            artists.append(Polygon(verts, closed=True, facecolor=(0.35, 0.35, 0.35, 0.35),
                                   edgecolor=(0.35, 0.35, 0.35, 0.9), lw=0.8, transform=trans))
        return artists

handles = [Trajectories(),
           Line2D([], [], color=death_color, lw=3.5, solid_capstyle="round"),
           Slices()]
labels = ["Cells (coloured by phenotype proximity)", "Perturbed cells", "Time slices"]

fig_leg = plt.figure(figsize=(1, 1))
leg = fig_leg.legend(handles, labels, handler_map={Trajectories: HandlerFan(), Slices: HandlerSlices()},
                     loc="center", ncol=3, columnspacing=1.8, handlelength=2.6, handleheight=1.4,
                     labelspacing=0.6, borderpad=0.6, frameon=True, fancybox=False,
                     facecolor="white", edgecolor="k", framealpha=1.0,
                     prop={"family": "serif", "size": 15})
leg.get_frame().set_linestyle((0, (1, 2)))   # dotted, like panel B
leg.get_frame().set_linewidth(1.0)

fig_leg.savefig("Fig/C_legend.svg", bbox_inches="tight", transparent=True)
plt.close(fig_leg)




