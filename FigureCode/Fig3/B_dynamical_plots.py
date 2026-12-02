import jax
jax.config.update("jax_enable_x64", True)

import sys
sys.path.append('../../common') # include the common folder

import tqdm

from sandscapes_main import *
import jax
import jax.numpy as jnp

import seaborn as sns
sns.set_theme(palette="pastel")
import matplotlib
import matplotlib.pyplot as plt

import scipy.spatial.distance as distance
import sklearn.cluster as cluster

import numpy as np

xi_x = 1.0
xi_y = 1.3
XIs = jnp.asarray([ [-xi_x, -xi_y], [xi_x, -xi_y], [0, xi_y] ])
beta = 1.5
w_mu = jnp.asarray([1., 1., 1.])

def get_grad(Ms_probe, gamma, XIs, beta):
    
    # This is the case where it is a pure probe, i.e. no signal emitted by it -
    # it only serves to measure the gamma-environment i.e. other cells - hence the g_metric
    grad = calculate_gradient(Ms_probe, XIs, beta, gamma, jnp.asarray([1E-5]), w_mu)
    return grad

def get_grads_field(Ms_probes, gamma, XIs, beta):
    return jax.vmap(get_grad, in_axes=(0, None, None, None))(Ms_probes, gamma, XIs, beta)



@jax.jit
def calculate_nullclines(grads_q):
    DT_q = jnp.sign(grads_q)

    DT_q_diff_x = jnp.sign(jnp.abs(DT_q[2:, 1:-1] - DT_q[:-2, 1:-1])) # if there is a sign flip this will be 1
    DT_q_diff_y = jnp.sign(jnp.abs(DT_q[1:-1, 2:] - DT_q[1:-1, :-2])) # if there is a sign flip this will be 1
    DT_q_diff = 1-(1-DT_q_diff_x)*(1-DT_q_diff_y) # if there is a sign flip along either direction then it will be 1

    return DT_q_diff


@jax.jit
def calculate_nullclines_overlaps(grads):
    DT_x_diff = calculate_nullclines(grads[:, :, 0])
    DT_y_diff = calculate_nullclines(grads[:, :, 1])

    DT_diff = DT_x_diff*DT_y_diff
    return DT_diff


from functools import partial
@partial(jax.jit, static_argnums=4)
def calculate_N_fps(Ms_probes, gamma, XIs, beta, size):
    grads = get_grads_field(Ms_probes, gamma, XIs, beta)[:, 0].reshape(size, size, -1)
    DT_diff = calculate_nullclines_overlaps(grads)
    max_fps = 50
    fps = jnp.argwhere(DT_diff, size=max_fps, fill_value=-1)

    min_dist = 7
    N_fps=0
    # refine fps
    for i in range(max_fps-1):
        nearest_dist = jnp.min(jnp.sqrt(jnp.sum((fps[i][None, :] - fps[i+1:])**2, axis=-1)))
        N_fps += nearest_dist>min_dist
    return grads, fps, N_fps



def get_fps_clustered(gamma_point_2d, Ms_probes, size):
    gamma = jnp.asarray([*gamma_point_2d, 1.0])
    grads, fps, N_fps = calculate_N_fps(Ms_probes, gamma, XIs, beta, size)
    fps = fps[fps[:, 0]!=-1]


    # TRANSLATE TO x-y
    fps = Ms_probes.reshape(size, size, -1)[fps[:, 0], fps[:, 1]]

    fps_cluster_labels = cluster.DBSCAN(eps=0.1, min_samples=1).fit_predict(fps)
    fps_clustered = np.zeros((np.max(fps_cluster_labels)+1, 2))
    print(fps_cluster_labels)
    for i in range(len(fps_clustered)):
        fps_clustered[i] = np.mean(fps[fps_cluster_labels==i], axis=0)



    Ms_probes_cpu = np.asarray(Ms_probes, copy=True)
    grads_cpu = np.asarray(grads, copy=True)

    return fps_clustered, grads_cpu, Ms_probes_cpu


def sim_sys(Ms_init, gamma_point_2d, tmax, lr):
    gamma = jnp.asarray([*gamma_point_2d, 1.0])
    
    # Our probe emits no/negligible signal compared to the env. 
    mute_cells_ts = jnp.ones((tmax, 1))*1E-5
    keys = jax.random.split(jax.random.key(42), (tmax,))
    Ms_saves = training_loop(jnp.asarray([Ms_init]), jnp.asarray([XIs[0]]), XIs, jnp.asarray([beta]), 
                             gamma, tmax, lr, noise_level=20, keys=keys, mute_cells_ts=mute_cells_ts)

    return Ms_saves



size_ss = 200
xs = jnp.linspace(-1.3, 1.3, size_ss)
ys = jnp.linspace(-1.3, 1.3, size_ss)
Ms_probes_x, Ms_probes_y = jnp.meshgrid(xs, ys)
Ms_probes_ss = jnp.asarray([Ms_probes_x.ravel(), Ms_probes_y.ravel()]).T


size = 1000
xs = jnp.linspace(-1.5, 1.5, size)
ys = jnp.linspace(-1.5, 1.5, size)
Ms_probes_x, Ms_probes_y = jnp.meshgrid(xs, ys)
Ms_probes = jnp.asarray([Ms_probes_x.ravel(), Ms_probes_y.ravel()]).T
print(Ms_probes.nbytes)




gamma_points = jnp.asarray([[  0.01 ,   0.01 ],
                           [240.  ,  30. ],
                           [950.  ,  98],
                           [320.  , 240.  ],
                           [ 30.0 , 240.  ],
                           [ 98 , 950.  ],
                           [100.  , 100.  ],
                           [500, 15],
                           [15, 500]])


#range(len(gamma_points))
for gamma_point_i in tqdm.tqdm(range(len(gamma_points))):
    fps_clustered, grads_cpu, Ms_probes_cpu = get_fps_clustered(gamma_points[gamma_point_i], Ms_probes[:, None, :], size)
    Ms_probes_cpu = Ms_probes_cpu[:, 0]

    _, grads_cpu_ss, Ms_probes_cpu_ss = get_fps_clustered(gamma_points[gamma_point_i], Ms_probes_ss[:, None, :], size_ss)
    Ms_probes_cpu_ss = Ms_probes_cpu_ss[:, 0]

    fig, ax = plt.subplots(1, 1, figsize=(16, 9), dpi=200)

    ax.set_xticks([])
    ax.set_yticks([])

    fig.patch.set_alpha(0.0)        # or fig.patch.set_facecolor("none")
    ax.set_facecolor("none")        # keep axes bg transparent too

    for spine in ax.spines.values():
        spine.set_visible(False)

    # For debugging
    #ax.streamplot(Ms_probes_cpu[:, 0].reshape(size, size),
    #              Ms_probes_cpu[:, 1].reshape(size, size),
    #              grads_cpu[:, :, 0], grads_cpu[:, :, 1], density=2.0)


    #ax.streamplot(Ms_probes_cpu_ss[:, 0].reshape(size_ss, size_ss),
    #              Ms_probes_cpu_ss[:, 1].reshape(size_ss, size_ss),
    #              grads_cpu_ss[:, :, 0], grads_cpu_ss[:, :, 1], density=2.0)

    ax.scatter(*fps_clustered.T, color="k", s=10, zorder=10)

    # For debugging
    for i in range(len(fps_clustered)):
        ax.text(*fps_clustered[i], str(i), color="k", fontsize=12)


    red = np.asarray([240, 163, 169, 255])/255.0
    
    blue = np.asarray([163, 163, 245, 255])/255.0
    lw = 15*2

    dred = np.asarray([215, 140, 147, 255])/255.0
    slw = 7
    if gamma_point_i == 7:
        manifold_line = sim_sys(fps_clustered[1]+jnp.asarray([0, 0.01]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)
        manifold_line = sim_sys(fps_clustered[1]+jnp.asarray([0, -0.01]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[1]+jnp.asarray([0.01, 0.0]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)

        manifold_line = sim_sys(fps_clustered[1]+jnp.asarray([-0.01, 0.0]), gamma_points[gamma_point_i], 1500, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)

    if gamma_point_i == 8:
        manifold_line = sim_sys(fps_clustered[1]+jnp.asarray([0, 0.01]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)
        manifold_line = sim_sys(fps_clustered[1]+jnp.asarray([0, -0.01]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[1]+jnp.asarray([-0.01, 0.0]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)
        manifold_line = sim_sys(fps_clustered[1]+jnp.asarray([0.01, 0.0]), gamma_points[gamma_point_i], 1600, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)

    
    if gamma_point_i == 0:
        manifold_line = sim_sys(fps_clustered[1]+jnp.asarray([-0.003, 0.0]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[1]+jnp.asarray([+0.008, 0.0]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)


        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([+0.00, -0.005]), gamma_points[gamma_point_i], 5000,
                                np.asarray([-0.003, 0.003]))
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([+0.00, 0.14]), gamma_points[gamma_point_i], 5000, np.asarray([0.003, 0.003]))
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)


        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([-0.01, 0.00]), gamma_points[gamma_point_i], 5000, np.asarray([-0.01, -0.01]))
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)

        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([0.01, 0.00]), gamma_points[gamma_point_i], 5000, np.asarray([-0.01, -0.01]))
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)


    if gamma_point_i == 1:
        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([-0.005, 0.0]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([0.01, 0.0]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([0, -0.005]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=dred, lw=slw, zorder=10)

        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([0, 0.01]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=dred, lw=slw, zorder=10)



        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([0, -0.005]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([0, 0.01]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([ -0.005, 0]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=dred, lw=slw, zorder=10)

        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([ 0.01, 0]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=dred, lw=slw, zorder=10)


    if gamma_point_i == 2:
        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([0, -0.003]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([0, +0.005]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([-0.005, 0.0]), gamma_points[gamma_point_i], 5000, np.asarray([-0.003, -0.003]))
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)


        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([-0.001, 0.0]), gamma_points[gamma_point_i], 5000, np.asarray([0.003, 0.003]))
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)



        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([0, -0.01]), gamma_points[gamma_point_i], 10000, np.asarray([-0.01, -0.01]))
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)

        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([0, 0.01]), gamma_points[gamma_point_i], 10000, np.asarray([-0.01, -0.01]))
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)



    if gamma_point_i == 3:
        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([0.0, -0.005]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([0.0, 0.01]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([-0.005, 0.0]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=dred, lw=slw, zorder=10)

        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([0.01, 0]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=dred, lw=slw, zorder=10)



        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([0, -0.005]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([0, 0.01]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([-0.005, 0]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=dred, lw=slw, zorder=10)

        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([ 0.02, 0]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=dred, lw=slw, zorder=10)


    if gamma_point_i == 4:
        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([-0.005, 0.0]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([0.01, 0]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([0 -0.005]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=dred, lw=slw, zorder=10)

        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([0, 0.01]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=dred, lw=slw, zorder=10)



        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([0, -0.005]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([0, 0.01]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([ -0.005, 0]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=dred, lw=slw, zorder=10)

        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([ 0.01, 0]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=dred, lw=slw, zorder=10)



    if gamma_point_i == 5:
        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([0, -0.003]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([0, +0.01]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)

        manifold_line = sim_sys(fps_clustered[3]+jnp.asarray([0.01, 0.0]), gamma_points[gamma_point_i], 5000, np.asarray([-0.003, -0.003]))
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)


        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([0.005, 0.0]), gamma_points[gamma_point_i], 5000, np.asarray([0.003, 0.003]))
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)



        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([0, -0.01]), gamma_points[gamma_point_i], 10000, np.asarray([-0.01, -0.01]))
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)

        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([0, 0.01]), gamma_points[gamma_point_i], 10000, np.asarray([-0.01, -0.01]))
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)


    if gamma_point_i == 6:
        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([0, 0.01]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)
        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([0, -0.01]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)

        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([0.01, 0.0]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)
        manifold_line = sim_sys(fps_clustered[2]+jnp.asarray([-0.01, 0.0]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)


        manifold_line = sim_sys(fps_clustered[4]+jnp.asarray([0.003, 0.0]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)
        manifold_line = sim_sys(fps_clustered[4]+jnp.asarray([-0.003, 0.0]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)

        manifold_line = sim_sys(fps_clustered[4]+jnp.asarray([0.0, 0.015]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)
        manifold_line = sim_sys(fps_clustered[4]+jnp.asarray([0.0, -0.01]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)


        manifold_line = sim_sys(fps_clustered[5]+jnp.asarray([0.01, 0.003]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)
        manifold_line = sim_sys(fps_clustered[5]+jnp.asarray([-0.003, 0.0]), gamma_points[gamma_point_i], 5000, -0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=red, lw=lw)

        manifold_line = sim_sys(fps_clustered[5]+jnp.asarray([0.0, 0.01]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)
        manifold_line = sim_sys(fps_clustered[5]+jnp.asarray([0.0, -0.01]), gamma_points[gamma_point_i], 5000, 0.003)
        ax.plot(manifold_line[:, 0, 0], manifold_line[:, 0, 1], color=blue, lw=lw)



    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect(1.0)


    
    from scipy.spatial import cKDTree
    X, Y = Ms_probes_cpu_ss.T.reshape(2, size_ss, size_ss)
    U, V = np.array(grads_cpu_ss[..., 0]), np.array(grads_cpu_ss[..., 1])

    from matplotlib.collections import LineCollection

    # instead of a block of streamplots lines, we just plot around the manifold lines
    gap, R = 0.05, 0.55  # clearance from line edge / how far the flow halo extends (data units)
    L = np.concatenate([ln.get_xydata() for ln in ax.lines]); L = L[(np.abs(L) < 10).all(1)]
    tree = cKDTree(L)
    hw = lw / 72 * fig.dpi / (ax.transData.transform((1, 0)) - ax.transData.transform((0, 0)))[0] / 2
    D = tree.query(np.c_[X.ravel(), Y.ravel()])[0].reshape(U.shape) - hw  # distance from line edge
    U[(D < gap) | (D > R)] = np.nan  # flow only in a band around the manifolds

    sp = ax.streamplot(X, Y, U, V, density=0.6, color="0.4", linewidth=1.8, arrowsize=5, arrowstyle="-|>", minlength=0.1, zorder=1)

    # fade lines and arrows out with distance from the manifolds
    # this below takes in a point (x,y) and calculates the nearest manifold line distance 
    # and returns opacity based on that
    fade = lambda P: 0.94 * np.clip((R - (tree.query(P)[0] - hw)) / (R - gap), 0, 1) ** 1.5

    # the rest is just like matplotlib manipulations to get points and such
    segs = np.concatenate([np.stack([xy[:-1], xy[1:]], 1) for xy in sp.lines.get_segments()])
    a = fade(segs.mean(1))
    sp.lines.remove()
    ax.add_collection(LineCollection(segs, colors=np.c_[np.full((len(a), 3), 0.4), a], linewidths=3.8, zorder=1))
    for p in ax.patches:  # streamplot arrowheads
        p.set_alpha(fade(np.mean(p._posA_posB, 0)[None])[0])


    import os
    os.makedirs('dynamical_plots', exist_ok=True)
    plt.savefig("dynamical_plots/dynamical_plot_"+str(gamma_point_i)+".png", transparent=True) # +".png") #
    plt.close()
