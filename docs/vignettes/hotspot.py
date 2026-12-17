# %% [markdown]
# # Hotspot gene modules
#
# Hotspot (DeTomaso and Yosef, 2021) finds genes whose expression varies
# smoothly over the cell neighbour graph, then groups them into modules by
# their local correlations. scbix runs the bixverse Rust implementation in
# three steps that read raw counts and the `sc.pp.neighbors` graph and write
# to `var` and `uns`.
#
# Data: the raw PBMC 3k counts from scanpy's datasets, 2,700 cells.

# %%
import warnings

warnings.filterwarnings("ignore", message="IProgress not found")

import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
from anndata.acc import A

import scbix as sb

adata = sc.datasets.pbmc3k()
adata.var_names_make_unique()
sc.pp.filter_genes(adata, min_cells=10)
adata.layers["counts"] = adata.X.copy()
adata

# %% [markdown]
# ## Neighbour graph
#
# The graph comes from log-normalised expression, the usual scanpy way.
# Hotspot models the untouched counts in `layers["counts"]`.

# %%
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.pca(adata, n_comps=30)
sc.pp.neighbors(adata, n_neighbors=30)
sc.tl.umap(adata)
sc.tl.leiden(adata, flavor="igraph", n_iterations=2)

# %% [markdown]
# ## Autocorrelation
#
# Each gene gets Geary's C, a Z-score under the depth-adjusted negative
# binomial null (`danb`), a p-value and a BH FDR.

# %%
sb.tl.hotspot_autocor(adata, verbose=False)
adata.var.sort_values("hotspot_z", ascending=False).filter(like="hotspot").head()

# %% [markdown]
# ## Pairwise correlations
#
# Memory grows with the square of the gene count, so only autocorrelated genes
# go in: the 500 highest Z-scores at FDR below 5%.

# %%
top = adata.var.query("hotspot_fdr < 0.05").nlargest(500, "hotspot_z").index
sb.tl.hotspot_gene_cor(adata, genes=top, verbose=False)

# %% [markdown]
# ## Modules
#
# Average-linkage clustering of the pair Z-scores, keeping modules of at least
# `min_size` genes. It reads only the stored Z-scores, so it reruns instantly
# at another threshold.

# %%
sb.tl.hotspot_modules(adata, min_size=15)
adata.var["hotspot_module"].value_counts()

# %%
res = adata.uns["hotspot"]["gene_cor"]
module = adata.var.loc[res["genes"], "hotspot_module"].cat.codes.to_numpy()
order = np.argsort(np.where(module < 0, module.max() + 1, module), kind="stable")
fig, ax = plt.subplots(figsize=(5, 4.5))
im = ax.imshow(res["z"][np.ix_(order, order)], cmap="RdBu_r", vmin=-8, vmax=8)
ax.set(xticks=[], yticks=[], title="Pair Z-scores, ordered by module")
fig.colorbar(im, ax=ax, shrink=0.8)
plt.show()

# %% [markdown]
# Scoring each module per cell on the log-normalised data shows where it is
# active.

# %%
modules = adata.var["hotspot_module"].cat.categories
for m in modules:
    genes = adata.var_names[adata.var["hotspot_module"] == m]
    sc.tl.score_genes(adata, genes, out=A.obs[f"module_{m}"])
sc.pl.umap(
    adata, color=["leiden", *(f"module_{m}" for m in modules)], ncols=3, cmap="viridis"
)
