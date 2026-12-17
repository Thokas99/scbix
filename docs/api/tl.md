# Tools

## Embeddings

From [manifolds-rs](https://gregorlueg.github.io/manifolds-rs/), extra
`manifolds`. `scbix.tl.umap` and `scbix.tl.tsne` are these functions. Its docs
cover the estimators and every keyword argument passed through.

::: manifolds_rs.umap
    options:
      show_root_full_path: false

::: manifolds_rs.tsne
    options:
      show_root_full_path: false

## NEBULA

From [edge-rs](https://gregorlueg.github.io/edge-rs/), extra `nebula`.
`scbix.tl.nebula` is this function. edge-rs needs Python 3.11 or later, so on
3.10 the extra installs nothing.

::: edge_rs.nebula
    options:
      show_root_full_path: false

## Sanity and Bonsai

From [bonsai-rs](https://gregorlueg.github.io/bonsai-rs/), extra `bonsai`.
`scbix.tl.sanity` and `scbix.tl.bonsai` are `bonsai_rs.anndata.sanity` and
`bonsai_rs.anndata.bonsai`. Both leave `adata` untouched and return a result
carrying cell and gene names.

::: bonsai_rs._anndata.sanity
    options:
      show_root_full_path: false

::: bonsai_rs._anndata.bonsai
    options:
      show_root_full_path: false

## scDblFinder

`scbix.tl.scdblfinder` is available in the base install and reads raw counts from
`adata.layers["counts"]` by default. Use `layer=None` for `adata.X`, a layer name
for another layer. With AnnData 0.13 or later, pass `A.X` or
`A.layers["counts"]` from `anndata.acc` through the same argument. Counts can
be dense, CSR or CSC, in any integer or float dtype, as long as every value is
a finite, non-negative integer that fits in uint32. Bixverse reads the matrix
in its own layout, borrowing the buffers: canonical uint32 CSR or CSC is not
copied, anything else is cast once. Don't mutate the input during the call.
Grouped runs slice the matrix once per group.

```python
import scbix
from scbix.tl import ScdblfinderParams

scbix.tl.scdblfinder(
    adata,
    layer="counts",
    group_by="capture_id",
    scdblfinder_params=ScdblfinderParams(
        expected_doublet_rate=0.08,
        gbm_n_trees=150,
    ),
    seed=42,
)
```

Calls go to `adata.obs["scDblFinder"]`; the classifier score, CXDS score,
weighted score, and cluster label go to `scDblFinder_score`,
`scDblFinder_cxds`, `scDblFinder_weighted`, and `scDblFinder_cluster`.
Parameters and run metadata go to `adata.uns["scDblFinder"]`. With
`return_features=True`, classifier features go to
`adata.obsm["scDblFinder_features"]`. `copy=True` returns a modified copy;
otherwise the function mutates `adata` and returns `None`.

Set algorithm options through `ScdblfinderParams`. It uses Bixverse defaults
and takes a `KnnParams` object through `knn`. `KnnParams(k=None)`, the
default, keeps scDblFinder's automatic neighbour count, also when you only
change the search method. When `fast_cluster=True` and
`n_centroids=None`, scbix resolves the centroid count to
`int(sqrt(n_cells) * 4)`.

Set `group_by` to a column in `adata.obs` to score each sample or capture
independently. Groups under 50 cells are rejected and groups under 500 cells
warn. Results retain the original observation order, cluster labels are
prefixed with the group name, and `uns` stores per-group thresholds, rates,
selected genes, and resolved parameters.

## Palantir

`scbix.tl.palantir` runs bixverse's Palantir on a dense embedding in
`adata.obsm` (`X_pca` by default) and writes the results under the keys of the
[palantir](https://github.com/dpeerlab/Palantir) package, so palantir's own
functions work on them: `select_branch_cells`, `plot_branch_selection`,
`plot_terminal_state_probs` and `plot_palantir_results`. Install palantir
yourself if you want them; scbix does not depend on it.

Pseudotime and entropy go to `obs["palantir_pseudotime"]` and
`obs["palantir_entropy"]`. Fate probabilities go to
`obsm["palantir_fate_probabilities"]` as a DataFrame with one column per
terminal state, named after the terminal cell. Waypoints and the start cell go
to `uns["palantir_waypoints"]` and `uns["palantir_start_cell"]`.

Plots need `obsm["X_umap"]`, or `embedding_basis=` pointing at another
embedding. Gene trends and MAGIC imputation are not covered. Memory is about
14.4 KB per cell at 1200 waypoints, around 14 GB at 1M cells, so set
`PalantirParams(num_waypoints=...)` accordingly.

Fate probabilities below `branch_prob_threshold` (0.01) are zeroed without
renormalising, so a row can sum to slightly less than one. The start cell is
`early_cell` as given, where palantir moves it to a diffusion-map boundary
cell by default. When `terminal_states=None` finds none, the call raises. The
diffusion map has a fixed `n_dcs` (10) where palantir's tutorial computes 5
eigenvectors, so auto-detection of terminal states can be less reliable; see
`PalantirParams`.

## SEACells

SEACells uses the selected dense embedding in `adata.obsm`. Expression data
is unnecessary, including when `adata.X` is `None`. A C-contiguous float32
embedding is borrowed, anything else is cast once. Don't mutate it during the
call.

By default, the call returns `None` and writes categorical assignments to
`adata.obs["seacells"]` and fit metadata to `adata.uns["seacells"]`.
Each entry in `labels` corresponds to the observation name at the same
position in `archetype_obs_names`. The RSS history includes the initial
objective, and iteration-limited fits retain their assignments with
`converged=False` if they did not meet the tolerance.

Pass `SeacellsParams(n_sea_cells=500)` to set the target. The other fields
mirror `bixverse.params.SeacellsParams`, and all of them land in
`uns[key_added]["params"]`. `KnnParams(k=None)`, the default, means 25
neighbours. `use_rep` accepts a string or, on
AnnData 0.13 or later, an `A.obsm[...]` accessor. Use `key_added` to store
another fit or rerun to replace the existing output. Use `copy=True` to
annotate a copy, including when the input is a view.

Bixverse's greedy initialisation can fail for some embeddings and metacell
targets. A failed fit raises PyO3's `PanicException` and writes no outputs. A smaller
target may succeed.

::: scbix.tl
