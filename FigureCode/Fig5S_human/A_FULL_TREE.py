import tqdm
import scipy.spatial.distance as distance
import numpy as np
import vedo


SEED = 41
# Load XI data
datafile = f"../../datasets/suo2022/data_preprocessed_{SEED}.npz"
data = np.load(datafile, allow_pickle=True)
XI = data['XI_pca'][::1]
XI_NCA = data['XI_NCA'][::1]
NCA_mtx = data['NCA_mtx'].T
Ls = data['Ls'][::1]
ct_names = data['ct_names']
cmap = data['cmap'].item()

# Load simulation snapshots
runname = "data_suo2022/worker_0_detail"
data_run = np.load(runname+".npz", allow_pickle=True)
Ms_saves_cpu_detail = data_run["Ms_saves_cpu_detail"]
t_saves = data_run["t_saves"]

t_id = -4
kmin, kmax = 50*2000, -1#50*(t_saves[t_id+1])
Ms_saves_f = Ms_saves_cpu_detail[-2][kmin:kmax]
Ms_saves_m1k = Ms_saves_cpu_detail[t_id][kmin:kmax]
Ms_saves_m1k_nca = Ms_saves_m1k@NCA_mtx
Ms_saves_f_nca = Ms_saves_f@NCA_mtx


# Coloring based on final state
N_labels = int(len(ct_names))
XI_onehot = np.eye(N_labels, dtype=np.float32)[Ls.astype(int)]
S_end = np.exp(-0.025*distance.cdist(Ms_saves_f_nca, XI_NCA)**2)@XI_onehot # _nca
S_end_norm = (S_end)/np.sum(S_end, axis=-1)[:, None]
Ls_end = np.argmax(S_end_norm, axis=-1)


fig = vedo.Plotter(axes=0,  size=(3840, 2160), interactive=False, offscreen=True)
selected_ct = np.arange(len(ct_names))
cells_ct = [0 for i in selected_ct]
pastel_colors = np.array(cmap.colors)[:, :3]

axes_len = np.asarray([2.0, 1.0, 1.0])
for i, j in enumerate(selected_ct):
    cells_ct[i] = vedo.Points(Ms_saves_m1k_nca[Ls_end==j, :3], r=7, alpha=1.0, c=pastel_colors[j])
    cells_ct[i].name = ct_names[j]
legend = vedo.LegendBox(cells_ct, pos='bottom-left', width=0.15, height=0.4, nmax=len(ct_names))


cam = dict(
    pos=(-394.588, 64.5286, 21.7649),
    focal_point=(-18.6776, 5.98454, 8.61405),
    viewup=(0.157110, 0.942644, 0.294514),
    roll=17.4472,
    distance=380.669,
    clipping_range=(119.041, 700.382),
)


fig.show(*cells_ct, axes=0, camera=cam) # cam ? # legend,
import os
os.makedirs("Fig", exist_ok=True)
fig.screenshot("Fig/A_FULL_TREE.png")
fig.close()
