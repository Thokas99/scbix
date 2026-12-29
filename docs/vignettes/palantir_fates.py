# %% [markdown]
# # Palantir pseudotime and cell fates
#
# Palantir (Setty et al., 2019) models differentiation as a random walk over a
# diffusion map. From one early cell it gives every cell a pseudotime, the
# probability of reaching each terminal state, and the entropy of those
# probabilities, which is high while a cell is still uncommitted.
#
# scbix runs the bixverse Rust implementation and writes the keys of the
# [palantir](https://github.com/dpeerlab/Palantir) package, so palantir's own
# plots work on the result. Install `scbix`, `scanpy>=1.13`, `matplotlib`,
# `pooch` and, for the last section, `palantir>=1.4.5` in a Python 3.13
# environment.
#
# Data: palantir's sample of CD34+ human bone marrow, 4,142 cells.

# %%
import warnings

warnings.filterwarnings("ignore", message="IProgress not found")

import matplotlib.pyplot as plt
import palantir
import pooch
import scanpy as sc
from anndata.acc import A

import scbix as sb

path = pooch.retrieve(
    "https://dp-lab-data-public.s3.amazonaws.com/palantir/marrow_sample_scseq_counts.h5ad",
    known_hash="sha256:be4f8603826dfe4d0a8289a6a868d75bd1ceaa190b32b42fa9c72b85e9fffe34",
    fname="marrow_sample_scseq_counts.h5ad",
)
adata = sc.io.read_h5ad(path)
adata

# %% [markdown]
# ## Embedding
#
# Palantir only needs a dense embedding in `obsm`, `X_pca` by default. The UMAP
# is for the plots.

# %%
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=1500)
sc.pp.pca(adata, 50, rng=42)
sc.pp.neighbors(adata, use="obsm.X_pca", rng=42)
sc.tl.umap(adata, rng=42)
sc.pl.umap(adata, color=["CD34", "MPO", "GATA1", "IRF8"], ncols=4, frameon=False)

# %% [markdown]
# ## Fit
#
# The early cell and the terminal cells are those of palantir's tutorial: a
# stem cell, and the ends of the dendritic, monocyte and erythroid branches.
# With `terminal_states=None` Palantir looks for them itself, and raises when it
# finds none.

# %%
terminal = {
    "Run5_131097901611291": "DC",
    "Run5_134936662236454": "Mono",
    "Run4_200562869397916": "Ery",
}
sb.tl.palantir(
    adata,
    early_cell="Run5_164698952452459",
    terminal_states=list(terminal),
    palantir_params=sb.tl.PalantirParams(num_waypoints=500, knn=sb.tl.KnnParams(k=30)),
    seed=42,
)
fit = adata.uns["palantir"]
{k: v for k, v in fit.items() if k != "params"}

# %% [markdown]
# Check the diagnostics first. `eigen_converged=False` makes every distance
# suspect, `repair_edges` above zero means the graph was disconnected, and
# stranded waypoints reach no terminal state.
#
# The fate probabilities are a DataFrame with one column per terminal cell, so
# the columns can be renamed. Values below `branch_prob_threshold` are set to
# zero without renormalising, so a row can sum to slightly less than one.

# %%
fates = adata.obsm["palantir_fate_probabilities"].rename(columns=terminal)
adata.obsm["palantir_fate_probabilities"] = fates
fates.describe()

# %% [markdown]
# ## Results
#
# Pseudotime rises away from the early cell, and entropy falls as cells commit
# to a branch.

# %%
adata.obs[[f"fate_{name}" for name in fates]] = fates.to_numpy()
sc.pl.umap(
    adata,
    color=["palantir_pseudotime", "palantir_entropy", *(f"fate_{n}" for n in fates)],
    ncols=3,
    frameon=False,
    cmap="viridis",
)

# %% [markdown]
# Branch markers against pseudotime, coloured by the matching fate probability.

# %%
markers = {"Ery": "GATA1", "DC": "IRF8", "Mono": "MPO"}
fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), sharex=True)
for ax, (fate, gene) in zip(axes, markers.items(), strict=True):
    expression = adata[A.X[:, gene]]
    points = ax.scatter(
        adata.obs["palantir_pseudotime"], expression, c=fates[fate], s=4
    )
    ax.set(xlabel="Pseudotime", ylabel=f"{gene} (log1p)", title=fate)
    fig.colorbar(points, ax=ax, label="Fate probability")
fig.tight_layout()

# %% [markdown]
# ## palantir's own functions
#
# `select_branch_cells` picks the cells of each branch for downstream work such
# as gene trends, and reads the scbix output directly.

# %%
palantir.presults.select_branch_cells(adata, q=0.01, eps=0.01)
palantir.plot.plot_branch_selection(adata)
plt.show()

# %% [markdown]
# Reference: [Setty et al., Characterization of cell fate probabilities in
# single-cell data with Palantir](https://doi.org/10.1038/s41587-019-0068-4).
