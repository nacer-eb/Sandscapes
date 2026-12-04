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


# Press shift C to save the camera angle
fig = vedo.Plotter(axes=0,  size=(1920, 1080), interactive=True, offscreen=False)
selected_ct = np.arange(len(ct_names))
cells_ct = [0 for i in selected_ct]
pastel_colors = np.array(cmap.colors)[:, :-1]

axes_len = np.asarray([2.0, 1.0, 1.0])
for i, j in enumerate(selected_ct):
    print(pastel_colors[j], ct_names[j])
    cells_ct[i] = vedo.Points(XI_NCA[Ls==j, :3], r=7, alpha=1.0, c=pastel_colors[j])
    cells_ct[i].name = ct_names[j]
legend = vedo.LegendBox(cells_ct, pos='top-left', width=0.15, height=0.7, nmax=len(ct_names))

cam = dict(
    pos=(-394.588, 64.5286, 21.7649),
    focal_point=(-18.6776, 5.98454, 8.61405),
    viewup=(0.157110, 0.942644, 0.294514),
    roll=17.4472,
    distance=380.669,
    clipping_range=(119.041, 700.382),
)
fig.show(*cells_ct, legend, camera=cam, axes=0) # cam ? # legend,
import os
os.makedirs("Fig", exist_ok=True)
fig.screenshot("Fig/data_snapshot.png")
fig.close()
