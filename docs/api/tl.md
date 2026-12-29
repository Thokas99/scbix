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

## NEBULA, edgeR and quasi-binomial abundance

From [edge-rs](https://bixverse.github.io/edge-rs/), extra `edge` (`nebula` is
kept as an alias). `scbix.tl.nebula`, `scbix.tl.edger` and
`scbix.tl.edger_binomial` are these functions. edge-rs needs Python 3.11 or
later, so on 3.10 the extra installs nothing.

`edger` takes pseudobulk: aggregate the cells per sample first with
`scanpy.get.aggregate`. `edger_binomial` takes cells (`sample_key`, `groupby`)
or a sample by population count table. In both, the samples are the replicates.

::: edge_rs.nebula
    options:
      show_root_full_path: false

::: edge_rs.edger
    options:
      show_root_full_path: false

::: edge_rs.edger_binomial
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
default, keeps the automatic neighbour count of the Bixverse scDblFinder
implementation, also when you only change the search method. When `fast_cluster=True` and
`n_centroids=None`, scbix resolves the centroid count to
`int(sqrt(n_cells) * 4)`.

Set `group_by` to a column in `adata.obs` to score each sample or capture
independently. Groups under 50 cells are rejected and groups under 500 cells
warn. Results retain the original observation order, cluster labels are
prefixed with the group name, and `uns` stores per-group thresholds, rates,
selected genes, and resolved parameters.

The engine is the Rust scDblFinder implementation in `bixverse-sc`, which
follows the approach of the R package scDblFinder. scbix is tested against the
`bixverse` wheel, which runs the same engine, so those tests cover parameter
handling and AnnData plumbing only. No comparison with the R package is part of
this repository, and its scores and calls are not guaranteed to be identical.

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

The fit is the Rust SEACells implementation in `bixverse-sc`. scbix is tested
against the `bixverse` wheel, which runs the same engine, so those tests cover
parameter handling and AnnData plumbing only. No comparison with the original
Python SEACells package is part of this repository.

Bixverse's greedy initialisation can fail for some embeddings and metacell
targets. A failed fit raises PyO3's `PanicException` and writes no outputs. A smaller
target may succeed.

## Palantir

`scbix.tl.palantir` runs Palantir
([Setty et al., 2019](https://doi.org/10.1038/s41587-019-0068-4)) on a dense
embedding in `adata.obsm` (`X_pca` by default), with the Rust implementation in
`bixverse-sc`. Results go under the keys of the
[palantir](https://github.com/dpeerlab/Palantir) package, so its
`select_branch_cells`, `plot_branch_selection`, `plot_terminal_state_probs` and
`plot_palantir_results` run on them. scbix does not depend on palantir: install
it yourself if you want those. Gene trends and MAGIC imputation are not covered.

| key | content |
|---|---|
| `obs["palantir_pseudotime"]` | pseudotime, scaled to 0 to 1 |
| `obs["palantir_entropy"]` | entropy of the fate probabilities |
| `obsm["palantir_fate_probabilities"]` | DataFrame, one column per terminal cell |
| `uns["palantir_waypoints"]` | waypoint cell names |
| `uns["palantir_start_cell"]` | start cell the run used |
| `uns["palantir"]` | parameters and fit diagnostics |

The function warns when the diffusion eigensolver did not converge. In
`uns["palantir"]`, a non-zero `repair_edges` means the geodesic graph was
disconnected (raise `geodesic_knn`), and `stranded_waypoints` counts waypoints
that reach no terminal state.

The defaults differ from palantir in four places:

- `early_cell` is the start cell as given. palantir moves it to the nearest
  diffusion-map boundary cell; `use_early_cell_as_start=False` does the same.
- `n_dcs` does not count the trivial component, palantir's `n_components` does:
  its 5 is `n_dcs=4`.
- With `terminal_states=None`, finding none raises instead of returning an empty
  result. Pass the states, raise `num_waypoints` or lower `n_dcs`.
- Fate probabilities below `branch_prob_threshold` are zeroed without
  renormalising, so rows can sum to less than one. Entropy is computed before.

Memory is about 14.4 KB per cell at the default 1200 waypoints, so around 14 GB
for a million cells. Lower `PalantirParams(num_waypoints=...)` to reduce it.
See the [vignette](../vignettes/palantir_fates.ipynb) for a worked example.

## Hotspot

Hotspot ([DeTomaso and Yosef, 2021](https://doi.org/10.1016/j.cels.2021.04.005)) scores genes for autocorrelation over the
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

**Relation to YosefLab/hotspot.** The method is that of the paper above, but
scbix does not call or depend on the original
[YosefLab/hotspot](https://github.com/YosefLab/Hotspot) Python package
(`hotspotsc` on PyPI). The computation is the Rust implementation in
`bixverse-sc`, and the neighbour graph comes from `sc.pp.neighbors`.

**Agreement with hotspotsc 1.1.3.** `tests/test_hotspot_reference.py` compares
scbix with stored hotspotsc output on a 500 cell by 1,000 gene subset of PBMC3k
(random cells, seed 0), with the same exact 15-neighbour graph, unweighted, for
the `danb` and `normal` models. `tests/reference/make_hotspot_reference.py`
regenerates it. The test requires autocorrelation and gene-gene Z-scores within
1e-3, no FDR call changing at 0.05, and identical module partitions. The
largest differences seen were:

| model | autocorrelation Z | gene-gene Z (100 genes) | FDR calls at 0.05 |
|---|---|---|---|
| `danb` | 2.8e-5 | 1.9e-5 | no change (599 significant) |
| `normal` | 4.6e-5 | 1.7e-5 | no change (574 significant) |

A one-off run on all of PBMC3k (2,700 cells, 11,139 genes, exact 30-neighbour
graph, unweighted, script not part of this repository) gave Z-scores within
2.5e-4 for both models, identical FDR calls at 0.05 and the same modules as
hotspotsc with `core_only=True`, which scbix follows.

The stored output does not include the `bernoulli` model. A one-off run of
hotspotsc on the same 500 cell fixture gave autocorrelation Z-scores within
2.5e-5, gene-gene Z-scores within 1.2e-5 (100 genes) and no change in FDR calls
at 0.05 (613 significant).

A graph written by `sc.pp.neighbors(n_neighbors=30)` stores 29 neighbours per
cell. scbix uses all 29. In the one-off run hotspotsc, given the same scanpy
graph, used 28 neighbours per cell, so the two tools can differ slightly on a
scanpy graph even with identical settings. The size of that effect was not
measured.

## Milo

Neighbourhood differential abundance and expression on a kNN graph, run by
`bixverse-sc`. State lives in AnnData: membership in `obsm["milo"]` (cells by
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
See the [vignette](../vignettes/milo.ipynb) for a worked example.

::: scbix.tl

## rank_genes_groups

Wilcoxon (Mann-Whitney U) marker genes, in the layout of
`scanpy.tl.rank_genes_groups(method="wilcoxon")`. It takes raw integer counts
and ranks the log1p CP10k values it derives itself, and raises on non-integer input. Ties
are corrected by default; `tie_correct=False` gives Scanpy's default. `logfoldchanges` is Scanpy's `log2` fold change, taken
over the same log1p CP10k values. CSR and CSC counts give
identical results. See the
[vignette](../vignettes/wilcoxon_dge.ipynb) for the comparison with Scanpy.

::: scbix.tl.rank_genes_groups

## find_specific_markers

`rank_genes_groups` pools all other cells into one "rest", which the largest
groups dominate. `find_specific_markers` tests each group against every other
group separately, with the same Wilcoxon test on the same raw counts, and
summarises the results per gene in `adata.uns["specific_markers"]["summary"]`.
Sort by `min_auroc` for genes that separate the group from every other one, or
by `median_auroc` to tolerate one closely related group. `per_comparison=True`
also stores the statistics of every pair of groups, which grows with the square
of the number of groups.

::: scbix.tl.find_specific_markers
