import jax
#jax.config.update("jax_enable_x64", True) 

import os

import sys
sys.path.append("../../common")

import tqdm

import jax 
import jax.numpy as jnp
from sandscapes_main import *
from utils import *

import numpy as np
import scipy.spatial.distance as distance
import vedo

import numpy as np

import matplotlib.pyplot as plt

import argparse
import vedo

import jax
import jax.numpy as jnp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run cell simulation parameter sweep.")

    parser.add_argument("--run_id", type=int, required=False, default="410", help="Run id (0, 1, ..) ")
    parser.add_argument("--beta_factor", type=float, required=False, default="23.0", help="Beta parameter for the run (0.005) ")
    parser.add_argument("--K", type=int, required=False, default="200000", help="Number of cells (1000)")
    parser.add_argument("--a", type=int, required=False, default="50", help="Growth timescale - Simulation time = K//a")
    parser.add_argument("--noise_level", type=float, required=False, default="1.9", help="Noise level for the run (2.0)")
    parser.add_argument("--datafile", type=str, required=False,
                        default="../../datasets/suo2022/data_preprocessed_410.npz", help="Path to datafile")
    parser.add_argument("--output_dir", type=str, required=False, default="data_suo2022/", help="Where to save the files (test_dir)")   
    args = parser.parse_args()

    run_id = args.run_id
    beta_factor = args.beta_factor
    
    noise_level = args.noise_level
    output_dir = args.output_dir; os.makedirs(output_dir, exist_ok=True)
    gamma = 1E-5


    
    K = args.K #1000 #5000;  #for testing reduced by 10
    a = args.a
    tmax = K//a #10000;

    
    ## ---- LOADING XI --------- #
    datafile = args.datafile
    data = np.load(datafile, allow_pickle=True)

    ss=1
    XI = data['XI_pca'][::ss]
    XI_NCA = data['XI_NCA'][::ss]
    Ls = data['Ls'][::ss]
    
    ct_names = data['ct_names']
    cmap = data['cmap'].item()
    NCA_mtx = data['NCA_mtx'].T
    
    stem_mask = ~np.isin(Ls, [0])

    seed = 42
    key_0 = jax.random.PRNGKey(seed)
    keys = jax.random.split(key_0, (tmax,))

    mask = (Ls==0)
    X_STEM = np.repeat(np.mean(XI[mask], axis=0)[None, :], K, axis=0) #jnp.zeros((K, XI.shape[-1])) 



    D = distance.cdist(XI, XI).ravel()
    D = D[D>0];
    BETA_0 = 2.0/np.mean(D)**2
    betas = jnp.asarray([BETA_0*beta_factor])

    print(f"Starting with betas {betas}, noise_level {noise_level}, and output_dir {output_dir}")
    
    
    # simulate and compute one chunk of time at a time (we are memory limited)
    n_blocks=400 #
    print(tmax/n_blocks, "debug blocks")
    tmax_blocks = tmax//n_blocks
   
    X_0 = jnp.zeros((K, XI.shape[-1])) + X_STEM

    save_dtype = np.float64 if jax.config.jax_enable_x64 else np.float32

    print("Generating save")
    Ms_saves_cpu_nca = np.zeros((tmax, K, 3), dtype=save_dtype); 
    print("Ms_saves_cpu_nca size", sizeof_fmt(Ms_saves_cpu_nca.nbytes), Ms_saves_cpu_nca.shape)

    t_saves = np.concatenate((np.arange(-2000, 0, 250), np.asarray([-1])), axis=0)
    t_saves_abs = t_saves % tmax # Translate negative indices into absolute step indices for the full simulation
    print(f"The absolute saves are {t_saves_abs}")
    
    Ms_saves_cpu_detail = np.zeros((len(t_saves), K, XI.shape[-1]), dtype=save_dtype);

    
    w_t = jnp.asarray([1.4778417e-01, 3.7197334e-01, 1.9708148e-03, 1.6117095e+00, 1.3443281e-01,
                   2.3941053e-01, 9.7605780e-02, 5.9291583e-01, 4.3922038e+00, 6.0184497e-01,
                   7.4397688e+00, 5.6958050e-02, 2.7580759e-02, 7.1692407e-02]) # balanced.npz

    w_t = jnp.asarray([0.21024762, 0.41473445, 0.00712736, 2.0295005, 0.24161957,
                   0.29777142, 0.19614692, 0.6945479, 2.4572842, 0.6594581,
                   3.3033547, 0.09039549, 0.04974072, 0.10735183])
    w_t = w_t*0 + 1.0
    w_mu = jnp.repeat(w_t, jnp.sum(Ls==0))

    print("Ms_saves_cpu_detail size", sizeof_fmt(Ms_saves_cpu_detail.nbytes), Ms_saves_cpu_detail.shape)
    for i in tqdm.tqdm(range(n_blocks)):
        keys_block = keys[i*tmax_blocks: (i+1)*tmax_blocks]

        t_offset = i*tmax_blocks
        Ms_saves_ = training_loop_linear_growth(X_0, X_STEM, XI[stem_mask], betas, gamma, tmax_blocks,
                                                lr=0.03*2, noise_level=noise_level, keys=keys_block, growth_rate=a,
                                                t_offset=t_offset, w_mu=w_mu)

        # I have to do this because I'm subsampling
        start_idx = i * tmax_blocks
        end_idx = (i + 1) * tmax_blocks
        for save_i, abs_t in enumerate(t_saves_abs):
            if start_idx <= abs_t < end_idx: # this checks if this is the right window to look
                local_idx = abs_t - start_idx
                Ms_saves_cpu_detail[save_i] = np.asarray(Ms_saves_[local_idx], copy=True)

        X_0 = jnp.asarray(Ms_saves_[-1], copy=True)
        
        Ms_saves_ = Ms_saves_
        Ms_saves_cpu_nca[i*(tmax_blocks): (i+1)*(tmax_blocks)] = np.asarray(Ms_saves_@NCA_mtx)
    
    runname = f"{output_dir}/worker_{run_id}" 

    print("SAVING...")
    dt = 4
    np.savez(runname+".npz", Ms_saves_cpu_nca=Ms_saves_cpu_nca[::dt],
             gamma=gamma, betas=betas, seed=seed,
             noise_level=noise_level, X_STEM=X_STEM, t_saves=t_saves, args_dict=vars(args), dt=dt)
    
    np.savez(runname+"_detail.npz", Ms_saves_cpu_detail=Ms_saves_cpu_detail,
             gamma=gamma, betas=betas, seed=seed,
             noise_level=noise_level, X_STEM=X_STEM, t_saves=t_saves, args_dict=vars(args))
    print("SAVED...")


