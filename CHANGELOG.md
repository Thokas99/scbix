# Changelog

## Unreleased

**Features**

- `tl.rank_genes_groups` runs bixverse's Wilcoxon (Mann-Whitney U) test on raw
  counts and writes `adata.uns[key_added]` in the layout of
  `sc.tl.rank_genes_groups`, so `sc.get.rank_genes_groups_df` and
  `sc.pl.rank_genes_groups*` read it. One versus rest or against a reference
  group, Benjamini-Hochberg adjusted p-values, Scanpy's `log2` fold change.
  Ties are always corrected; `tie_correct=False` raises. Non-integer input
  raises. CSR counts are converted to CSC by default (`low_memory=True` skips the
  copy and gives identical results).

## 0.2.1

**Features**

- `tl.hotspot_autocor`, `tl.hotspot_gene_cor` and `tl.hotspot_modules` run
  bixverse's Hotspot on raw counts and the `sc.pp.neighbors` graph: per-gene
  autocorrelation, pairwise gene Z-scores and gene modules. `HotspotParams`
  mirrors `bixverse.params.HotspotParams` without the neighbour search fields.

**Fixes**

- Count validation errors no longer name scDblFinder for every tool.

## 0.2.0

**Breaking**

- `KnnParams.ef_budget` is replaced by `epsilon`, the NN-Descent search bound
  relaxation for queries against an index. bixverse-sc 0.14 dropped
  `ef_budget`.

**Features**

- `KnnParams(knn_method="pipnn")` builds the kNN graph with PiPNN for
  `tl.scdblfinder` and `tl.seacells`, tuned by `pipnn_r` and
  `pipnn_ef_search`.

**Dependencies**

- bixverse-sc and bixverse-sc-data 0.14.0.

## 0.1.3

**Features**

- `scbix.knn` lazily exposes the upstream exact CPU `KmknnIndex` via
  `scbix.knn` (ann-search 0.8.0+).
- `scbix.knn` exposes ann-search's WGPU estimators and `gpu_available()`
  (ann-search 0.8.0+).

## 0.1.2
**Features**

- `scbix.knn` lazily exposes the upstream HNSW, IVF, PiPNN, NNDescent and
  exhaustive estimators for dense NumPy embeddings and Scanpy 1.13.
  Install them with `scbix[knn]` (ann-search 0.8.0 or later).

## 0.1.1

**Fixes**

- `tl.seacells` uses bixverse-sc 0.13.0. Asking for `n_sea_cells` close to
  `n_obs` no longer panics. Errors for bad kNN graphs and `n_sea_cells` now
  come from bixverse. Results are the same at the same seed.

## 0.1.0

First release.

**Features**

- `tl.scdblfinder(adata)`: scDblFinder doublet detection on raw counts from a
  layer, CSR or CSC, with `group_by` to score captures independently.
- `tl.seacells(adata)`: SEACells metacells on an `obsm` embedding.
  `SeacellsParams` mirrors bixverse, all fit settings included; 25 neighbours
  by default.
- `KnnParams` is shared by both. `k=None` means the method default: automatic
  for scDblFinder, 25 for SEACells.
- Counts and embeddings are borrowed, not copied. Don't mutate `adata` during a
  call.
- `tl.umap` and `tl.tsne` from manifolds-rs, behind the `manifolds` extra.
- `tl.nebula` from edge-rs, behind the `nebula` extra. Needs Python 3.11 or
  later.
- `tl.sanity` and `tl.bonsai` from bonsai-rs, behind the `bonsai` extra.
- A function called without its extra raises an `ImportError` naming it.
- Doublets and metacells vignette, plus links to the edge-rs, bonsai-rs and
  manifolds-rs vignettes.
