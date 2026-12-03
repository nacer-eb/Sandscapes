import subprocess
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mc
import seaborn as sns
from mpl_toolkits.axes_grid1 import make_axes_locatable

sns.set_theme(palette="pastel")

SUBSAMPLE   = 10
FRAME_STEP  = 10
TRAIL       = 100
FPS         = 30
N_WORKERS   = 30
DPI         = 150
OUT         = "z_movie.mp4"

w_mu = np.asarray([1., 1., 1.])
S = np.load("../Fig4/run_save_growth.npz")["Ss_saves"][::SUBSAMPLE]
S = S / w_mu[None, :]
z = S / S[:, -1][:, None]

d = np.load("data_catastrophe_2/catastrophe_data_growth.npz")
gammas, n = d["gammas"], int(d["size_gamma"])
N_fps = np.ceil((d["N_fps_space"] - 1) / 2.0)

cmap = mc.ListedColormap(["#D55E00", "#E69F00", "#56B4E9", "#009E73"])


def init_worker():
    global fig, trail
    fig, ax = plt.subplots(figsize=(15, 6), dpi=DPI)

    im = ax.pcolormesh(gammas[:, 0].reshape(n, n), gammas[:, 1].reshape(n, n), N_fps,
                       cmap=cmap, norm=mc.Normalize(0, 4))
    ax.set_axisbelow(False)
    ax.grid(True, which="both", linewidth=0.8, alpha=0.25)
    ax.tick_params(labelsize=16)

    cax = make_axes_locatable(ax).append_axes("right", size="3%", pad=0.05)
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks(np.arange(4) + 0.5)
    cb.set_ticklabels([1, 3, 5, 7], fontsize=16)
    cb.set_label("Number of FPs", labelpad=20, fontsize=24)

    ax.set_xlabel(r"$\tilde{z}_1$", fontsize=24)
    ax.set_ylabel(r"$\tilde{z}_2$", fontsize=24)
    ax.set_xlim(z[:, 0].min(), z[:, 0].max())
    ax.set_ylim(z[:, 1].min(), z[:, 1].max())
    ax.set_aspect("auto")
    fig.tight_layout()

    trail, = ax.plot([], [], ".", color="k")
    return fig


def render_frame(t):
    start = max(0, t - TRAIL)
    trail.set_data(z[start:t, 0], z[start:t, 1])
    fig.canvas.draw()
    return fig.canvas.buffer_rgba().tobytes()


if __name__ == "__main__":
    print("Multiprocessed")
    W, H = init_worker().canvas.get_width_height()

    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y",
         "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
         "-vcodec", "libx264", "-pix_fmt", "yuv420p", OUT],
        stdin=subprocess.PIPE)

    frames = range(0, len(z), FRAME_STEP)
    with Pool(N_WORKERS, init_worker) as pool:
        for i, frame in enumerate(pool.imap(render_frame, frames, chunksize=2)):
            ffmpeg.stdin.write(frame)
            if i % 100 == 0:
                print(f"frame {i}/{len(frames)}")

    ffmpeg.stdin.close()
    ffmpeg.wait()