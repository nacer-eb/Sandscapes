import numpy as np
import vedo

SEED = 41
# Load XI data
datafile = f"./data_preprocessed_{SEED}.npz"
data = np.load(datafile, allow_pickle=True)
XI = data['XI_pca'][::1]
XI_NCA = data['XI_NCA'][::1]
NCA_mtx = data['NCA_mtx'].T
Ls = data['Ls'][::1]
cmap = data['cmap'].item()
ct_names = data['ct_names']

print(dict(zip(ct_names, np.bincount(Ls.astype(int), minlength=len(ct_names)))))



# Press shift C to save the camera angle
fig = vedo.Plotter(axes=0,  size=(1920, 1080), interactive=False, offscreen=True)
selected_ct = np.arange(len(ct_names))
cells_ct = [0 for i in selected_ct]
pastel_colors = np.array(cmap.colors)[:, :-1]

axes_len = np.asarray([2.0, 1.0, 1.0])
for i, j in enumerate(selected_ct):
    print(pastel_colors[j], ct_names[j])
    cells_ct[i] = vedo.Points(XI_NCA[Ls==j, :3], r=7, alpha=1.0, c=pastel_colors[j])
    cells_ct[i].name = ct_names[j]

legend = vedo.LegendBox(cells_ct, nmax=len(cells_ct), markers=["o"] * len(cells_ct),
                        pos='top-right', width=0.15, height=0.4)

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

fig.show(*cells_ct, legend, camera=cam, axes=0) # cam ? # legend,
import os
os.makedirs("Fig", exist_ok=True)
fig.screenshot("Fig/data_snapshot.png")
fig.close()
