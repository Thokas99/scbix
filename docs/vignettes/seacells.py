# %% [markdown]
# # Metacell construction with SEACells
#
# Metacells pool profiles of cells in similar molecular states, reducing
# sparsity while retaining resolution along a continuum. SEACells uses a
# nearest-neighbour kernel in an embedding and fits archetypes that represent
# this variation. The fitted assignments let you aggregate the original
# measurements.
#
# Install `scbix`, `scanpy>=1.13`, `matplotlib`, and `pooch` in a Python 3.13
# environment. The SEACells engine ships with the base scbix package. This
# example uses the 6,881 filtered human CD34+ haematopoietic RNA profiles from the
# [Bixverse metacell vignette](https://bixverse.github.io/bixverse-rs/vignettes/meta_cells/).

# %%
import warnings

warnings.filterwarnings("ignore", message="IProgress not found")

import matplotlib.pyplot as plt
import pooch
import scanpy as sc

import scbix as sb

path = pooch.retrieve(
    "https://github.com/GregorLueg/bixverse-data/releases/download/v1.0.0/cd34_multiome_rna.h5ad.gz",
    known_hash="sha256:ef302c024f22f030f4b185a9b01114e34951d066d643636cd1be04d97676f248",
    fname="cd34_multiome_rna.h5ad.gz",
    processor=pooch.Decompress(method="gzip", name="cd34_multiome_rna.h5ad"),
)
adata = sc.io.read_h5ad(path)
adata

# %% [markdown]
# SEACells accepts a dense embedding in `obsm`. The default `use_rep="X_pca"`
# uses PCA, and you can point it to another embedding, such as a
# batch-corrected representation. Keep the original counts separately if you
# want to sum them by metacell.

# %%
adata.var_names_make_unique()
adata.layers["counts"] = adata.X.copy()
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.pca(adata, 30, rng=42)

# %% [markdown]
# Choose the number of metacells with `SeacellsParams(n_sea_cells=...)`.
# About one metacell per 75 cells is a starting point for this dataset.
# `KnnParams(k=25)` controls the neighbourhood used for fitting, and
# `SeacellsParams(max_iter=...)` controls the iteration cap.

# %%
sb.tl.seacells(
    adata,
    seacells_params=sb.tl.SeacellsParams(n_sea_cells=adata.n_obs // 75),
    seed=42,
)
fit = adata.uns["seacells"]
fit["n_metacells_realized"], fit["n_iter"], fit["converged"]

# %% [markdown]
# Assignments are categorical labels in `obs["seacells"]`. Inspect the number
# of cells per label, the positions of the archetypes and the fit diagnostics
# before aggregating. `uns["seacells"]` stores the archetype cell names, the
# residual sum of squares history and the convergence flag.

# %%
sc.pp.neighbors(adata, use="obsm.X_pca", rng=42)
sc.tl.umap(adata, rng=42)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sc.pl.umap(adata, color="seacells", legend_loc=None, ax=axes[0], show=False)
archetypes = adata[fit["archetype_obs_names"]].obsm["X_umap"]
axes[0].scatter(*archetypes.T, c="black", s=10, label="Archetypes")
axes[0].legend()
axes[1].hist(adata.obs["seacells"].value_counts(), bins=20)
axes[1].set(xlabel="Cells per metacell", ylabel="Metacells")
fig.tight_layout()

# %% [markdown]
# Sum raw counts within each assignment using Scanpy. The result has one row
# per metacell and contains the sums in `layers["sum"]`.

# %%
metacells = sc.get.aggregate(adata, by="seacells", func="sum", use="layers.counts")
metacells

# %% [markdown]
# Reference: [Persad et al., SEACells infers transcriptional and epigenomic
# cellular states from single-cell genomics data](https://doi.org/10.1038/s41587-023-01716-9).
