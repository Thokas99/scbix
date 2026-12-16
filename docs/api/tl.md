# Tools

## Embeddings

From [manifolds-rs](https://bixverse.github.io/manifolds-rs/), extra
`manifolds`. `scbix.tl.umap` and `scbix.tl.tsne` are these functions. Its docs
cover the estimators and every keyword argument passed through.

::: manifolds_rs.umap
    options:
      show_root_full_path: false

::: manifolds_rs.tsne
    options:
      show_root_full_path: false

## NEBULA

From [edge-rs](https://bixverse.github.io/edge-rs/), extra `nebula`.
`scbix.tl.nebula` is this function. edge-rs needs Python 3.11 or later, so on
3.10 the extra installs nothing.

::: edge_rs.nebula
    options:
      show_root_full_path: false

## Sanity and Bonsai

From [bonsai-rs](https://bixverse.github.io/bonsai-rs/), extra `bonsai`.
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

## Hotspot

Hotspot (DeTomaso and Yosef, 2021) scores genes for autocorrelation over the
cell neighbour graph, correlates the informative ones pairwise and clusters
them into modules. Three steps, as in `bixverse.pathways`:

1. `hotspot_autocor` reads raw counts from `adata.layers["counts"]` (same rules
   as scDblFinder) and the graph `sc.pp.neighbors` wrote under
   `neighbors_key`. Every cell needs the same number of neighbours: rerun
   `sc.pp.neighbors` after subsetting cells. Geary's C, Z-score, p-value and
   FDR go to `var["hotspot_c"]`, `_z`, `_pval` and `_fdr`.
2. `hotspot_gene_cor` correlates the genes you pass, on the counts and graph
   of step 1. Memory grows with the square of the gene count, so pick the
   autocorrelated genes. Z-scores and correlations go to
   `uns["hotspot"]["gene_cor"]`.
3. `hotspot_modules` clusters the pair Z-scores into
   `var["hotspot_module"]` (missing for unassigned genes). It reruns at a new
   `fdr_threshold` or `min_size` without recomputing step 2.

Each step records its settings in `uns["hotspot"]`. Rerunning step 1 clears
the later results. Steps 2 and 3 refuse to run when the cells changed since
step 1 (reordering is fine) or when genes of step 2 are no longer in
`var_names`. Gene names must be unique. `HotspotParams` sets the null model
and edge weights with bixverse defaults; the neighbour search fields of
`bixverse.params.HotspotParams` are absent because the graph comes from
scanpy.

::: scbix.tl

## Milo

Neighbourhood differential abundance and expression on a kNN graph, run by
bixverse-rs. State lives in AnnData: membership in `obsm["milo"]` (cells by
neighbourhoods, IDs are the columns and never renumbered), everything else in
`uns["milo"]` (`da`, `nhood_groups`, `de`, `de_nhoods`, `group_markers`,
`group_de`). Pass `key_added` to keep several runs. Raw counts come from
`layer=` (string or accessor) and stay sparse.

| step | tests | replicates |
|---|---|---|
| `milo_da` | neighbourhood abundance | samples |
| `milo_de` | genes within each neighbourhood | samples |
| `milo_group_markers` | one group against another or the rest, paired within sample | cells |
| `milo_group_de` | a design coefficient within one group | samples |

Groups come from DA on the same data, so group-level results are exploratory.
`milo_de` follows `uns["milo"]["selected"]` when
`milo_nhoods(filter_redundant=True)` was used. Designs are numeric sample-level
model matrices indexed by sample label; pass one of `coef` or `contrast`.
