# Changelog

## 0.3.3

**Features**

- `tl.palantir` runs Palantir pseudotime and fate probabilities on an AnnData embedding and writes the keys of the palantir package, so its own functions read them. `PalantirParams` sets the parameters.

## 0.3.2

**Features**

- `tl.milo_nhoods`, `tl.milo_da`, `tl.milo_group_nhoods`, `tl.milo_de`, `tl.milo_group_markers` and `tl.milo_group_de` run Milo neighbourhoods, differential abundance, grouping and MiloDE on AnnData. `EdgerParams`, `MiloDeParams` and `MiloGroupParams` set the parameters.

**Dependencies**

- New: bixverse-methods 0.16.0 and edge-rs 0.6.1.

## 0.3.1

**Features**

- `io.read_h5ad`, `io.read_zarr`, `io.read_mtx` and `io.read_10x_mtx` read the same AnnData as `anndata.read_h5ad`, `anndata.read_zarr`, `sc.read_mtx` and `sc.read_10x_mtx`, with the sparse matrices decoded in Rust. `io.read_zarr` needs zarr installed.
- `io.read_mtx` and `io.read_10x_mtx` raise `ValueError` on malformed entry lines and when the number of entries does not match the header.

**Dependencies**

- bixverse-sc and bixverse-sc-data 0.16.0.

## 0.3.0

**Breaking**

- The `manifolds` extra needs manifolds-rs 0.10.0. `tl.umap` and `tl.tsne` give different results at the same seed, and for `tl.umap` `n_epochs=None` now means 200 epochs above 10,000 cells instead of 500.
- The `knn` extra needs ann-search 0.8.1. `IvfIndex` with up to 200 centroids gives different results at the same seed.
- `tl.scdblfinder` can give different cxds scores and doublet calls at the same seed. `tl.hotspot_autocor` and `tl.hotspot_gene_cor` give different results with `model="bernoulli"`, and for the other models only the far tail of the p-values changes.

**Features**

- `tl.rank_genes_groups` runs a Wilcoxon (Mann-Whitney U) test and writes the layout of `sc.tl.rank_genes_groups`, so Scanpy's getters and plots read it. As in Scanpy it ranks log-normalised `X` by default, with `layer` or `use_raw` to pick another matrix; `normalise=True` ranks raw counts as log1p CP10k without a normalised copy. Ties are corrected by default; `tie_correct=False` gives Scanpy's default.
- `tl.find_specific_markers` tests each group against every other group separately and summarises the AUROCs and p-values per gene, to find markers that hold up against all of them. It reads its input as `tl.rank_genes_groups` does.
- `tl.edger` runs edgeR's quasi-likelihood test on pseudobulk, with optional fold-change thresholds, and `tl.edger_binomial` tests differential abundance of populations between samples. Both come from edge-rs.
- The `edge` extra installs `tl.nebula`, `tl.edger` and `tl.edger_binomial`. `nebula` still works as an alias.
- `tl.hotspot_autocor` and `tl.hotspot_gene_cor` accept counts where every cell has the same library size.

**Performance**

- Raw counts are checked and cast to `uint32` in one parallel pass in Rust. Affects `tl.scdblfinder`, `tl.hotspot_autocor` and `tl.hotspot_gene_cor`; results are unchanged at the same seed.

**Dependencies**

- bixverse-sc and bixverse-sc-data 0.15.0.
- edge-rs 0.4.0 for the `edge` extra; `tl.nebula` results are unchanged.
- bonsai-rs 0.4.1 for the `bonsai` extra. Above 4,096 cells the starting tree of `tl.bonsai` can differ at the same seed.

## 0.2.2

**Fixes**

- `tl.scdblfinder`, `tl.hotspot_autocor` and `tl.hotspot_gene_cor` raise `ValueError` on an all-zero count matrix, and `tl.scdblfinder` also on an all-zero `group_by` group. Before, scDblFinder never returned and Hotspot panicked.
- `tl.hotspot_autocor` and `tl.hotspot_gene_cor` raise `ValueError` when every cell has the same library size. Before, Hotspot panicked.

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
