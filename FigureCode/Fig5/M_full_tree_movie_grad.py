import tqdm
import numpy as np
import scipy.spatial.distance as distance
import vedo



datafile = "../../datasets/weinreb/data_preprocessed_all_t_markers.npz"
runname_nca = "/localhome/nacer/data_weinreb/worker_0_grad.npz"

data = np.load(datafile, allow_pickle=True)
Ls = data['Ls']
ct_names = data['ct_names']
NCA_mtx = data['NCA_mtx'].T

XI = data['XI_pca']
XI_NCA = data['XI_NCA']

Ms_saves_cpu_nca = np.load(runname_nca)['Ms_saves_cpu_nca']
grads_saves_cpu = np.load(runname_nca)['grads_saves_cpu']


import vedo
vid = vedo.Video("A_full_tree_movie_grad.mp4", fps=30)
fig = vedo.Plotter(axes=0,  size=(1920, 1080), interactive=False, offscreen=True)

t = 0
vmin, vmax = np.nanpercentile(grads_saves_cpu[t], [1, 99])#[5, 95]   # pick your band

cmap_grad = "coolwarm"
cells_active = vedo.Points(Ms_saves_cpu_nca[t], r=7, alpha=1.0)
cells_active.cmap(cmap_grad, grads_saves_cpu[t], vmin=vmin, vmax=vmax)

txt = vedo.Text2D("t="+str(t))

cam = dict(
    pos=(89.9062, 21.2696, -50.2680),
    focal_point=(8.34769, -3.25451, -16.7184),
    viewup=(-0.367635, -0.0479114, -0.928735),
    roll=92.8505,
    distance=91.5358,
    clipping_range=(0.304213, 304.213),
)

fig.show(cells_active, txt, axes=0, camera=cam) # cam ?

for t in tqdm.tqdm(range(0, len(Ms_saves_cpu_nca), 1)):
    cells_active.points = Ms_saves_cpu_nca[t]

    vmin, vmax = np.nanpercentile(grads_saves_cpu[t], [1, 99])#[5, 95]   # pick your band 

    cells_active.cmap(cmap_grad, grads_saves_cpu[t], vmin=vmin, vmax=vmax)
    txt.text("t=" + str(t))
    fig.render()
    vid.add_frame()

vid.close()
fig.close()
#

