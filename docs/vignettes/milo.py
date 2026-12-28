# %% [markdown]
# # Milo: neighbourhood DA, grouping and differential expression
#
# Four questions, four tools, one set of neighbourhoods:
#
# | step | question | unit of replication |
# |---|---|---|
# | `milo_da` | Which neighbourhoods change in abundance between conditions? | samples |
# | `milo_de` | Which genes change in each neighbourhood? | samples |
# | `milo_group_markers` | Which genes distinguish a group of neighbourhoods from the rest? | cells paired within samples |
# | `milo_group_de` | Which genes respond to the condition within a group? | samples |
#
# Groups are derived from DA on the same data, so group-level p-values are
# exploratory. Only `milo_de` and `milo_group_de` treat biological samples as
# replicates of a condition. Everything runs in bixverse-rs (edgeR QL on raw
# counts); scbix only moves AnnData in and out.
#
# Data: the Tal1 chimera mouse embryo (2,889 cells, 300 genes, 4 samples) from
# [MiloDE](https://github.com/MarioniLab/miloDE). Download
# [`sce_mouseEmbryo.rda`](https://github.com/MarioniLab/miloDE/blob/main/data/sce_mouseEmbryo.rda)
# and export it once with
# `Rscript export_milo_embryo.R sce_mouseEmbryo.rda data/embryo/`. Install `scbix`,
# `scanpy` and `matplotlib`.

# %%
import warnings

warnings.filterwarnings("ignore", message="IProgress not found")
warnings.filterwarnings("ignore", message="The argument use_rep is deprecated")

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

import scbix as sb

# %% [markdown]
# ## 1. AnnData preparation
#
# Raw counts go in a layer. `tomato` is the contrast: each sample is entirely
# one condition, so the design has one row per sample and two replicates per
# arm.

# %%
d = "data/embryo/"
obs = pd.read_csv(d + "obs.csv", index_col=0).astype({"sample": str})
var = pd.read_csv(d + "var.csv", index_col=0)
counts = sparse.csr_matrix(sb.io.read_mtx(d + "counts.mtx").X.T)
adata = ad.AnnData(counts.copy(), obs=obs, var=var)
adata.layers["counts"] = counts
adata.obsm["X_pca"] = pd.read_csv(d + "pca.csv", index_col=0).to_numpy(np.float32)

samples = adata.obs.groupby("sample")["tomato"].first().sort_index()
design = pd.DataFrame(
    {"intercept": 1.0, "tomato": samples.astype(float)}, index=samples.index.astype(str)
)
design

# %% [markdown]
# ## 2. kNN graph and neighbourhoods
#
# Neighbourhoods are built on the kNN graph (here 30 neighbours on the
# batch-corrected PCA). Second-order neighbourhoods add neighbours of
# neighbours. `filter_redundant=True` stores a cover in
# `uns["milo"]["selected"]` that `milo_de` follows; neighbourhood IDs are never
# renumbered.

# %%
sc.pp.neighbors(adata, n_neighbors=30, use_rep="X_pca")
sc.tl.umap(adata)
sb.tl.milo_nhoods(
    adata, sample_key="sample", prop=0.1, order=2, filter_redundant=True, seed=1
)
adata.obsm["milo"].shape, len(adata.uns["milo"]["selected"])

# %% [markdown]
# ## 3. Differential abundance
#
# edgeR QL on the sample by neighbourhood cell counts, with the spatial FDR
# weighted by neighbourhood overlap.

# %%
sb.tl.milo_da(adata, design=design, coef="tomato")
da = adata.uns["milo"]["da"]
(da["spatial_fdr"] < 0.1).sum(), da.shape[0]

# %% [markdown]
# ## 4. Neighbourhood grouping
#
# Significant neighbourhoods are connected when they share cells and then
# split by Louvain, so each group has a coherent DA direction.

# %%
sb.tl.milo_group_nhoods(adata, group_params=sb.tl.MiloGroupParams(da_fdr=0.1))
adata.uns["milo"]["nhood_groups"]["group"].value_counts().sort_index()

# %% [markdown]
# ## 5. Per-neighbourhood differential expression
#
# Counts are summed per sample within each selected neighbourhood. FDR is BH
# across genes within a neighbourhood and overlap-weighted across
# neighbourhoods for each gene (`spatial_fdr`).

# %%
sb.tl.milo_de(adata, design=design, coef="tomato")
de = adata.uns["milo"]["de"]
adata.uns["milo"]["de_nhoods"]["status"].value_counts()

# %% [markdown]
# ## 6. Group markers and design-driven group DE
#
# Markers compare a group with another (or the rest) within each sample, so
# the sample is blocked. Group DE instead tests `tomato` inside the group, with
# samples as replicates. These answer different questions: do not read a
# marker as a condition effect.

# %%
sb.tl.milo_group_markers(adata, group=0)
sb.tl.milo_group_de(adata, group=0, design=design, coef="tomato")
markers = adata.uns["milo"]["group_markers"]["0_vs_rest"]
group_de = adata.uns["milo"]["group_de"]["0"]
markers.sort_values("p_val").head()

# %% [markdown]
# ## 7. Results
#
# Anchors coloured by DA log fold change, the spatial FDR of every
# neighbourhood and gene pair, and the group DE volcano.

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
xy = adata.obsm["X_umap"]
a = adata.uns["milo"]["index_cells"]
ax[0].scatter(*xy.T, s=2, c="lightgrey")
sc0 = ax[0].scatter(*xy[a].T, s=14, c=da["log_fc"], cmap="RdBu_r", vmin=-3, vmax=3)
fig.colorbar(sc0, ax=ax[0], label="DA logFC")
ax[0].set_title("Neighbourhood DA")
hits = de.loc[de["spatial_fdr"] < 0.1, "nhood"].nunique()
ax[1].hist(-np.log10(de["spatial_fdr"].clip(lower=1e-300)), bins=40)
ax[1].set_xlabel("-log10 spatial FDR (nhood x gene)")
ax[1].set_title(f"MiloDE ({hits} nhoods with hits)")
ax[2].scatter(group_de["log_fc"], -np.log10(group_de["p_val"]), s=6)
ax[2].set_xlabel("logFC")
ax[2].set_ylabel("-log10 p")
ax[2].set_title("Group 0: tomato effect")
fig.tight_layout()
