import tqdm
import numpy as np
import scipy.spatial.distance as distance
import vedo

SEED = 41
# Load XI data
datafile = f"../../datasets/suo2022/data_preprocessed_{SEED}.npz"
runname_nca = "data_suo2022/worker_0.npz"

with np.load(datafile, allow_pickle=True) as data:
    XI_NCA = data["XI_NCA"]
    Ls = data["Ls"]
    ct_names = data["ct_names"]
    cmap = data["cmap"].item()

with np.load(runname_nca) as data_nca:
    Ms_saves_cpu_nca = data_nca["Ms_saves_cpu_nca"]



Ms_filtered_end = Ms_saves_cpu_nca[-1]
N_labels = len(ct_names)
XI_onehot = np.eye(N_labels, dtype=np.float32)[Ls.astype(int)]
S_end = np.exp(-0.01 * distance.cdist(Ms_filtered_end, XI_NCA) ** 2) @ XI_onehot
S_end_norm = S_end / np.sum(S_end, axis=-1)[:, None]
Ls_end = np.argmax(S_end_norm, axis=-1)




pastel_colors = np.array(cmap.colors)[:, :3]

vid = vedo.Video("A_full_tree_movie.mp4", fps=30)
fig = vedo.Plotter(axes=0,  size=(1920, 1080), interactive=False, offscreen=True)

t = 0
selected_ct = np.unique(Ls_end)
cells_ct = [0 for i in selected_ct]
for i, j in enumerate(selected_ct):
    print(pastel_colors[j])
    cells_ct[i] = vedo.Points(Ms_saves_cpu_nca[t, Ls_end==j, :3], r=7, alpha=1.0, c=list(pastel_colors[j]))
    cells_ct[i].name = ct_names[j]
legend = vedo.LegendBox(cells_ct, nmax=len(cells_ct), markers=["o"] * len(cells_ct),
                        pos='top-right', width=0.15, height=0.4)
txt = vedo.Text2D("t="+str(t))


def fit_camera(pts, center, size=(1920, 1080), view_angle=30.0, margin=0.65, flip=False):
    _, _, Vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
    right, up = Vt[0], Vt[1]
    back = np.cross(right, up) * (-1 if flip else 1)
    right = right * (-1 if flip else 1)

    tan_v = np.tan(np.deg2rad(view_angle) / 2)
    tan_h = tan_v * size[0] / size[1]
    rel = pts - center
    x, y, z = rel @ right, rel @ up, rel @ back
    D = np.max(np.maximum(z + margin * np.abs(x) / tan_h, z + margin * np.abs(y) / tan_v))
    depth = D - z

    return dict(pos=center + D * back, focal_point=center, viewup=up, distance=D,
                clipping_range=(max(0.9 * depth.min(), 1e-3), 1.1 * depth.max()))
cam = fit_camera(XI_NCA[:, :3], XI_NCA[Ls == 0, :3].mean(0))



fig.show(*cells_ct, legend, txt, axes=0, camera=cam) # cam ?

for t in tqdm.tqdm(range(len(Ms_saves_cpu_nca))):
    for i, j in enumerate(selected_ct):
        cells_ct[i].points = Ms_saves_cpu_nca[t, Ls_end==j, :3]
    txt.text("t=" + str(t))
    fig.render()
    vid.add_frame()

vid.close()
fig.close()
#

