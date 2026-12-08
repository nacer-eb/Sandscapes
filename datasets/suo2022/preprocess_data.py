import sys
sys.path.append('../../common') 

from utils import *
import numpy as np
import matplotlib.pyplot as plt
import anndata as ad

from sklearn.decomposition import PCA
from matplotlib.colors import ListedColormap

import argparse
parser = argparse.ArgumentParser(description="Generate dataset and NCA from SEED")
parser.add_argument("--SEED", type=int, required=False, default=410, help="Run id (0, 1, ..) ")
args = parser.parse_args()
SEED = args.SEED #2 is dflt

def compute_pearson_residuals(data, gene_names, min_cells=3):
    """
    Filters out genes expressed in fewer than min_cells.
    Computes Negative Binomial Pearson residuals.
    """

    # Assumes data is of shape CELL x GENE
    
    # Filter out low-count genes
    cells_per_gene = np.sum(data > 0, axis=0)
    keep_mask = cells_per_gene >= min_cells
    data_filt = data[:, keep_mask]
    genes_filt = gene_names[keep_mask]
    
    # Calculate expected value matrix
    L = np.sum(data_filt, axis=1)
    G = np.sum(data_filt, axis=0)
    T = np.sum(data_filt) 
    E_value = (L[:, None] * G[None, :]) / T
    # G/T can be understood as the mean relative expression of each gene, L is the total genetic expression in a cell,
    # multiplied together we have for each cell a the expected expression of each gene
    # for more intuition, you can imagine there is a 1/N_cell and in G and in T that just cancels out, assuming each cell has equal probablity weight

    # Estimate raw Theta via Method of Moments
    mean_g = G / data_filt.shape[0] # genetic expression of each gene, averaged over cells
    var_g = np.var(data_filt, axis=0)
    valid = var_g > (mean_g + 1e-6) # if the mean is greater or equal to the variance, then this gene is roughly poisson and we don't fit theta
    raw_theta = np.full(G.shape, 100.0)
    raw_theta[valid] = (mean_g[valid]**2) / (var_g[valid] - mean_g[valid]) # we fit theta assuming that our data is s.t. var(gene) = mean((gene)) + mean(gene)**2/theta

    # We regularize, or smoothen, Theta via polynomial fit of the log # 
    fit_mask = valid & (mean_g > 1e-3)
    poly_coeffs = np.polyfit(np.log10(mean_g[fit_mask]), np.log10(raw_theta[fit_mask]), deg=2)
    
    log_mean_safe = np.log10(np.clip(mean_g, 1e-6, None))
    theta_reg = 10**(np.polyval(poly_coeffs, log_mean_safe))
    theta_reg = np.clip(theta_reg, 0.01, 1000.0)

    # Compute Variance and Residuals according the NB with our calculated theta
    E_variance = E_value + (E_value**2) / theta_reg[None, :] 
    E_variance = np.maximum(E_variance, 1e-4) # Prevent div by zero
    residuals = (data_filt - E_value) / np.sqrt(E_variance)

    # Outlier clipping
    vmax = np.sqrt(data_filt.shape[0])
    residuals = np.clip(residuals, -vmax, vmax)
    
    return residuals, data_filt, genes_filt

# =============================================================================
# DATASET SPECIFIC PORTION --- -
# =============================================================================

# 1 load the data and annotation
# 2 preprocess
# 3 subsample per cell type
# generate NCA

import anndata as ad
import numpy as np

print("Loading data..")
adata = ad.read_h5ad("/localhome/nacer/suo2022/Suo2022_PanFetalImmune/PAN.A01.v01.raw_count.20210429.PFI.embedding.h5ad")
data = adata.X #.toarray()

# annotation
gene_names = np.asarray(adata.var["GeneName"].to_numpy(), dtype=str)
time_labels = np.asarray(adata.obs["age"], dtype=float) # careful with nans
ct_labels = np.asarray(adata.obs["anno_lvl_2_final_clean"].to_numpy(), dtype=str) # some nans here too


print("Starting to filter genes")
# Filter Confounding Genes
mask_out_mt = ~np.strings.startswith(np.strings.upper(gene_names), 'MT-')
mask_out_rps = ~np.strings.startswith(np.strings.upper(gene_names), 'RPS')
mask_out_rpl = ~np.strings.startswith(np.strings.upper(gene_names), 'RPL')

exclude_genes = [
    "MALAT1", "NEAT1", "XIST", "KCNQ1OT1", "FOS", "FOSB", "JUN", "JUNB",
    "EGR1", "EGR2", "EGR3", "ATF3", "DUSP1", "DUSP2", "IER2", "IER3",
    "HSPA1A", "HSPA1B", "HSPB1", "DNAJB1", "HLA-A", "HLA-B", "HLA-C", 
    "B2M", "HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1", "HLA-DQB1"
]
mask_out_specifics = ~np.isin(np.strings.upper(gene_names), exclude_genes)
mask_out_confounding = mask_out_mt & mask_out_rps & mask_out_rpl & mask_out_specifics

#data = data[:, mask_out_confounding]
gene_names = gene_names[mask_out_confounding]
print("Filtered out", np.sum(~mask_out_confounding), "Confounding genes, MT, RPS, RPL and MATLAT1, ...")


print("Filtering lowq cells and non-blood/immune celltypes..")
# Filter low quality cells and non-blood/immune cell types

# ---- Mask 1: QC ----
bad_qc = ["nan", "HIGH_MITO", "LOW_QUALITY", "LOW_QUALITY_MACROPHAGE",
          "LOW_QUALITY_MID_ERY_(HIGH_RIBO)", "LOW_Q_INCONSISTENT",
          "PLACENTAL_CONTAMINANTS"]
mask_out_bad_qc = ~np.isin(ct_labels, bad_qc)
mask_out_doublets = ~np.strings.startswith(ct_labels, "DOUBLET")
mask_qc = mask_out_bad_qc & mask_out_doublets

# ---- Mask 2: immune + blood ----
# ---- Mask 2: immune + blood ----
immune_blood = [
    "HSC_MPP", "CYCLING_MPP", "LMPP_MLP", "CMP", "GMP", "MEP", "MEMP", "CYCLING_MEMP",
    "EARLY_ERY", "MID_ERY", "LATE_ERY", "EARLY_MK", "LATE_MK",
    "PRE_PRO_B", "PRO_B", "LATE_PRO_B", "LARGE_PRE_B", "SMALL_PRE_B", "IMMATURE_B",
    "MATURE_B", "B1", "PLASMA_B", "CYCLING_B",
    "DN(early)_T", "DN(P)_T", "DN(Q)_T", "DP(P)_T", "DP(Q)_T", "ABT(ENTRY)",
    "CD4+T", "CD8+T", "CD8AA", "TREG", "TYPE_1_INNATE_T", "TYPE_3_INNATE_T", "CYCLING_T",
    "NK", "CYCLING_NK", "ILC2", "ILC3", "CYCLING_ILC",
    "DC_PROGENITOR", "DC1", "DC2", "PRE_DC2", "AS_DC", "PDC", "CYCLING_PDC",
    "CYCLING_DC", "MIGRATORY_DC",
    "MOP", "PROMONOCYTE", "MONOCYTE_I_CXCR4", "MONOCYTE_II_CCR2", "MONOCYTE_III_IL1B",
    "MACROPHAGE_ERY", "MACROPHAGE_IRON_RECYCLING", "MACROPHAGE_KUPFFER_LIKE",
    "MACROPHAGE_LYVE1_HIGH", "MACROPHAGE_MHCII_HIGH", "MACROPHAGE_PERI",
    "MACROPHAGE_PROLIFERATING", "MACROPHAGE_TREM2",
    "PROMYELOCYTE", "MYELOCYTE", "NEUTROPHIL", "EOSINOPHIL_BASOPHIL", "MAST_CELL",
]
mask_immune = np.isin(ct_labels, immune_blood)

missing = np.setdiff1d(bad_qc + immune_blood, ct_labels)
assert missing.size == 0, f"Labels not found in data: {missing}"

# ---- Mask 3: combined ----
mask_keep = mask_qc & mask_immune & ~np.isnan(time_labels)

#data = data[mask_keep]
rows_kept = np.flatnonzero(mask_keep) # working with sparse data format
time_labels = time_labels[mask_keep]
ct_labels = ct_labels[mask_keep]


print("Filtered out", np.sum(~mask_keep), "cells: nan, low quality, doublets and non-immune/blood types")
print("Kept", np.sum(mask_keep), "cells across", np.unique(ct_labels).size, "cell types")


# ---- Macrolabels ----
# ---- Macrolabels ----
macro_groups = {
    "HSC": ["HSC_MPP", "CYCLING_MPP"],
    "PROG": ["LMPP_MLP", "CMP", "GMP", "MEP", "MEMP", "CYCLING_MEMP",
             "DC_PROGENITOR", "PRE_DC2", "MOP", "PROMONOCYTE",
             "PROMYELOCYTE", "MYELOCYTE",
             "PRE_PRO_B", "PRO_B", "LATE_PRO_B", "LARGE_PRE_B", "SMALL_PRE_B", "IMMATURE_B",
             "DN(early)_T", "DN(P)_T", "DN(Q)_T", "DP(P)_T", "DP(Q)_T", "ABT(ENTRY)",
             "EARLY_ERY", "MID_ERY", "EARLY_MK"],
    "EOSINOPHIL_BASOPHIL": ["EOSINOPHIL_BASOPHIL"],
    "MAST": ["MAST_CELL"],
    "NEUTROPHIL": ["NEUTROPHIL"],
    "ERYTHROID": ["LATE_ERY"],
    "MEGAKARYOCYTE": ["LATE_MK"],
    "MONOCYTE": ["MONOCYTE_I_CXCR4", "MONOCYTE_II_CCR2", "MONOCYTE_III_IL1B"],
    "MACROPHAGE": ["MACROPHAGE_ERY", "MACROPHAGE_IRON_RECYCLING",
                   "MACROPHAGE_KUPFFER_LIKE", "MACROPHAGE_LYVE1_HIGH",
                   "MACROPHAGE_MHCII_HIGH", "MACROPHAGE_PERI",
                   "MACROPHAGE_PROLIFERATING", "MACROPHAGE_TREM2"],
    "PDC": ["PDC", "CYCLING_PDC"],
    "DC": ["DC1", "DC2", "AS_DC", "MIGRATORY_DC", "CYCLING_DC"],
    "B": ["MATURE_B", "B1", "CYCLING_B"],
    "PLASMA": ["PLASMA_B"],
    "T": ["CD4+T", "CD8+T", "CD8AA", "TREG", "TYPE_1_INNATE_T", "TYPE_3_INNATE_T",
          "CYCLING_T"],
    "NK": ["NK", "CYCLING_NK"],
    "ILC": ["ILC2", "ILC3", "CYCLING_ILC"],
}
macro_map = {fine: macro for macro, fines in macro_groups.items() for fine in fines}

unmapped = np.setdiff1d(ct_labels, list(macro_map))
assert unmapped.size == 0, f"Unmapped labels: {unmapped}"

macrolabels = np.array([macro_map[ct] for ct in ct_labels])

# ---- Integer labels in biological order ----
biological_order = list(macro_groups)
order_idx = {name: i for i, name in enumerate(biological_order)}
Ls = np.array([order_idx[m] for m in macrolabels])
time_order, Ls_time = np.unique(time_labels, return_inverse=True)

counts = np.bincount(Ls, minlength=len(biological_order))
print("Reduced", np.unique(ct_labels).size, "labels to", len(biological_order))
for i, (n, c) in enumerate(zip(biological_order, counts)):
    print(f"  {i:2d} {n}: {c}")


print("Subsampling...")

ct_names = np.asarray(biological_order)
# Data partitioning, to construct a balanced CT partition
N_per_class = 3*200 # 20*3*len(ct_names) # 200 
selected_labels = np.setdiff1d(np.arange(len(ct_names)), [1])
indx = np.arange(len(rows_kept), dtype=int)

indx_partitionned, Ls_partitionned_full = get_data_partition(indx, Ls, selected_labels,
                                                             N_per_class, replace=True, 
                                                             verbose=False, seed=SEED)

data_partitionned = data[rows_kept[indx_partitionned]][:, mask_out_confounding].toarray()  
Ls_time_partitionned = Ls_time[indx_partitionned]
Ls_partitionned = Ls[indx_partitionned]


# --- Normalize using Pearson Residuals ---
data_residuals, data_partitionned, gene_names_filtered = compute_pearson_residuals(data_partitionned, gene_names)

# Find Highly Variable Genes (HVGs) 
D = np.sum(data_residuals**2, axis=0)
genes_high = np.argsort(D)[::-1]

# Plot a few for debugging
N_genes_plot = 60
expr_per_type = np.zeros((len(selected_labels), N_genes_plot))
for i in range(len(selected_labels)):
    expr_per_type[i] = np.mean(data_residuals[Ls_partitionned==selected_labels[i]], axis=0)[genes_high[:N_genes_plot]]


fig, ax = plt.subplots(1, 1, figsize=(16, 9))
im = ax.imshow(expr_per_type, cmap="bwr")
ax.set_yticks(np.arange(len(selected_labels)))
ax.set_yticklabels(ct_names[selected_labels], fontsize=16)
ax.set_xticks(np.arange(N_genes_plot)-0.5)
ax.set_xticklabels(gene_names_filtered[genes_high[:N_genes_plot]], rotation=60, fontsize=16)
plt.tight_layout()
import os; os.makedirs("tmp", exist_ok=True);
plt.savefig(f"tmp/PlotHDGCellTypes_{SEED}.png")



# Subsetting to top genes for PCA
N_genes_kept = 2*2000
mask_keep_genes = np.zeros((len(gene_names_filtered)), dtype=bool)
mask_keep_genes[genes_high[:N_genes_kept]] = True # keep top genes
print(f"In total {mask_keep_genes.sum()} genes kept")


genes_names_high = gene_names_filtered[mask_keep_genes]
data_preprocessed = data_residuals[:, mask_keep_genes]

# PCA & NCA (the latter for visualization only)
pca = PCA(n_components=3*100, random_state=SEED).fit(data_preprocessed)
pca_components = pca.components_
print(np.cumsum(pca.explained_variance_ratio_))

embed_pca = pca.transform(data_preprocessed)
from sklearn.neighbors import NeighborhoodComponentsAnalysis as NCA
nca = NCA(n_components=3, verbose=True, max_iter=80, random_state=SEED).fit(embed_pca, Ls_partitionned)
NCA_mtx = nca.components_
embed_nca = nca.transform(embed_pca) # for speed i subsampled

biological_order_colors = {
    'HSC':                 (0.05, 0.05, 0.05, 1.0),  # Near Black
    'PROG':                (0.55, 0.55, 0.55, 1.0),  # Mid Grey
    'EOSINOPHIL_BASOPHIL': (0.00, 0.80, 0.80, 1.0),  # Cyan / Bright Teal
    'MAST':                (0.20, 0.80, 0.20, 1.0),  # True Green
    'NEUTROPHIL':          (1.00, 0.55, 0.00, 1.0),  # Bright Orange
    'ERYTHROID':           (0.85, 0.05, 0.05, 1.0),  # Bright Solid Red
    'MEGAKARYOCYTE':       (0.60, 0.30, 0.10, 1.0),  # Deep Brown
    'MONOCYTE':            (0.60, 0.40, 0.80, 1.0),  # Soft Purple / Lavender
    'MACROPHAGE':          (0.30, 0.10, 0.55, 1.0),  # Deep Indigo / Violet
    'PDC':                 (1.00, 0.10, 0.60, 1.0),  # Vibrant Hot Pink
    'DC':                  (0.75, 0.00, 0.75, 1.0),  # Magenta Purple
    'B':                   (0.00, 0.30, 0.90, 1.0),  # Strong Solid Blue
    'PLASMA':              (0.95, 0.85, 0.10, 1.0),  # Strong Gold
    'T':                   (0.05, 0.10, 0.45, 1.0),  # Navy
    'NK':                  (0.45, 0.70, 1.00, 1.0),  # Light Sky Blue
    'ILC':                 (0.25, 0.50, 0.65, 1.0),  # Steel Blue
}

ordered_colors = [biological_order_colors[name] for name in ct_names]
cmap = ListedColormap(ordered_colors, name='hematopoiesis_cmap')

# Plot NCA
fig = plt.figure(figsize=(16, 9))
ax = fig.add_subplot(projection='3d')
im = ax.scatter(embed_nca[:, 0], embed_nca[:, 1], embed_nca[:, 2], s=4, c=Ls_partitionned, cmap=cmap, vmin=0, vmax=len(ct_names))
cb = plt.colorbar(im)
cb.set_ticks(np.arange(len(ct_names))+0.5)
cb.set_ticklabels(ct_names)
ax.set_title("NCA")
#plt.show()
plt.savefig(f"tmp/nca_{SEED}.png")

# Plot PCA
fig = plt.figure(figsize=(16, 9))
ax = fig.add_subplot(projection='3d')
mask = ~np.isin(Ls_partitionned, [-1])
im = ax.scatter(embed_pca[mask, 0], embed_pca[mask, 1], embed_pca[mask, 2], s=4, c=Ls_partitionned[mask], cmap=cmap, vmin=0, vmax=len(ct_names))
cb = plt.colorbar(im)
cb.set_ticks(np.arange(len(ct_names))+0.5)
cb.set_ticklabels(ct_names)
ax.set_title("PCA")
plt.savefig(f"tmp/pca_{SEED}.png")


# Save
np.savez(f"data_preprocessed_{SEED}.npz",
         XI=data_preprocessed, XI_pca=embed_pca, XI_NCA=embed_nca,
         NCA_mtx=NCA_mtx, pca_components=pca_components, 
         Ls=Ls_partitionned, Ls_time=Ls_time_partitionned,
         cmap=cmap, ct_names=ct_names, gene_names_high=genes_names_high,
         indx_partitionned=indx_partitionned, time_order=time_order)