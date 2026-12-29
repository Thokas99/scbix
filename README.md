[![Tests](https://github.com/bixverse/scbix/actions/workflows/python-test.yml/badge.svg)](https://github.com/bixverse/scbix/actions/workflows/python-test.yml)
[![PyPI](https://img.shields.io/pypi/v/scbix.svg)](https://pypi.org/project/scbix/)
[![Docs](https://github.com/bixverse/scbix/actions/workflows/python-docs.yml/badge.svg)](https://bixverse.github.io/scbix/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

# scbix

scbix brings Rust implementations of single cell methods to AnnData, in memory
and scanpy style: doublet detection via scDblFinder, SEACells metacells,
Palantir pseudotime and fate probabilities, Hotspot gene modules, Milo
differential abundance and expression, Wilcoxon marker genes, UMAP and t-SNE from
[manifolds-rs](https://github.com/bixverse/manifolds-rs), NEBULA from
[edge-rs](https://github.com/bixverse/edge-rs) and Sanity/Bonsai from
[bonsai-rs](https://github.com/bixverse/bonsai-rs), with optional GPU
acceleration via wgpu. Fast h5ad, Zarr and mtx readers return the same AnnData
as anndata and scanpy, with the sparse matrices decoded in Rust.

scbix works on data that fits in memory. For atlas-scale data,
[bixverse](https://github.com/GregorLueg/bixverse-rs) runs the same Rust core
out of core from an on-disk store, reads h5ad and Zarr directly and writes
results back to h5ad.

## Install

scbix is on [PyPI](https://pypi.org/project/scbix/) with prebuilt wheels for
Python 3.10 and later:

```bash
uv add scbix
uv add 'scbix[all]'  # include UMAP, t-SNE, NEBULA, Sanity/Bonsai and kNN
```

or with pip:

```bash
pip install scbix
pip install 'scbix[all]'  # include UMAP, t-SNE, NEBULA, Sanity/Bonsai and kNN
```

Prebuilt wheels exist for macOS and Linux only, on x86_64 and arm64/aarch64
(abi3, Python 3.10 and later). There are no Windows wheels and no source
distribution on PyPI, so Windows users have to build from source (below).

The base install includes NumPy, SciPy, AnnData, `tl.scdblfinder`,
`tl.seacells`, `tl.palantir`, `tl.rank_genes_groups`,
`tl.find_specific_markers`, the Hotspot tools
(`tl.hotspot_autocor`, `tl.hotspot_gene_cor`, `tl.hotspot_modules`), the Milo
tools (`tl.milo_nhoods`, `tl.milo_da`, `tl.milo_group_nhoods`,
`tl.milo_de`, `tl.milo_group_markers`, `tl.milo_group_de`) and the readers
(`io.read_h5ad`, `io.read_zarr`, `io.read_mtx`, `io.read_10x_mtx`).
`io.read_zarr` needs zarr, which anndata installs from version 0.12 (Python
3.11 and later).
The extras pull in the sibling wheels:

| extra | adds | from |
|---|---|---|
| `manifolds` | `tl.umap`, `tl.tsne` | manifolds-rs |
| `edge` (alias `nebula`) | `tl.nebula`, `tl.edger`, `tl.edger_binomial` | edge-rs, Python 3.11 or later |
| `bonsai` | `tl.sanity`, `tl.bonsai` | bonsai-rs |
| `knn` | `knn.HnswIndex`, `knn.IvfIndex`, `knn.PipnnIndex`, `knn.NNDescentIndex`, `knn.ExhaustiveIndex` | ann-search |

Accessing a function without its extra raises an `ImportError` naming the extra.
On Python 3.10 the `edge` extra installs nothing, since edge-rs needs 3.11.

From source, with a Rust toolchain:

```bash
git clone https://github.com/bixverse/scbix && cd scbix
uv sync
uv run maturin develop --release
```

## Usage

Read files with `scbix.io` instead of `anndata` or `scanpy`; the result is the
same AnnData:

```python
import scbix as sb

adata = sb.io.read_h5ad("pbmc.h5ad")  # or read_zarr("pbmc.zarr")
adata = sb.io.read_10x_mtx("filtered_feature_bc_matrix/")
```

Sparse matrices (`X`, layers, `raw.X`, `obsp`) are decoded in Rust, gzip h5ad
chunks in parallel, lzf and blosc serially; `obs`, `var` and the rest go
through anndata. mtx files
(plain or gzipped) are parsed in parallel and must hold integral counts. See the
[readers documentation](docs/api/io.md).

Same slots as scanpy, so `sc.pl.umap` and friends work unchanged:

```python
import scanpy as sc
import scbix as sb

adata = sc.datasets.pbmc3k_processed()
sb.tl.umap(adata)  # on the sc.pp.neighbors graph
sb.tl.tsne(adata, approx="fft")
sc.pl.umap(adata, color="louvain")
```

`device="gpu"` switches to the GPU estimators where the wheel was built with
them. Everything else the manifolds-rs estimators take goes through as keyword
arguments.

`scbix.tl.scdblfinder` accepts CSR and CSC raw counts and can score captures
independently via `group_by`. Pass a `ScdblfinderParams` object through
`scdblfinder_params` to configure the algorithm. See the [API documentation](docs/api/tl.md).

Fit CPU SEACells on an AnnData embedding:

```python
import scbix as sb

sb.tl.seacells(adata, seacells_params=sb.tl.SeacellsParams(n_sea_cells=500))
```

Assignments are stored in `adata.obs["seacells"]` and fit diagnostics in
`adata.uns["seacells"]`. See the [tools documentation](docs/api/tl.md).

Run Palantir from an early cell to get pseudotime and fate probabilities.
Terminal states are detected unless you pass `terminal_states`:

```python
sb.tl.palantir(adata, early_cell="cell_barcode")  # on adata.obsm["X_pca"]
```

Results go under the palantir package's own keys, so its plotting functions work
on them: `adata.obs["palantir_pseudotime"]`, `adata.obs["palantir_entropy"]` and
`adata.obsm["palantir_fate_probabilities"]`. See the
[vignette](https://bixverse.github.io/scbix/vignettes/palantir_fates/).

Find gene modules that vary smoothly over the `sc.pp.neighbors` graph with
Hotspot, on raw counts in `adata.layers["counts"]`:

```python
sb.tl.hotspot_autocor(adata)
top = adata.var.query("hotspot_fdr < 0.05").nlargest(500, "hotspot_z").index
sb.tl.hotspot_gene_cor(adata, genes=top)
sb.tl.hotspot_modules(adata, min_size=10)
```

Per-gene statistics go to `adata.var["hotspot_*"]`, the pair Z-scores to
`adata.uns["hotspot"]["gene_cor"]` and modules to
`adata.var["hotspot_module"]`. See the [tools documentation](docs/api/tl.md).

Test neighbourhoods of the same graph for differential abundance and expression
with Milo. `design` is a numeric model matrix with one row per sample:

```python
sb.tl.milo_nhoods(adata, sample_key="sample")
sb.tl.milo_da(adata, design=design, coef="condition")
sb.tl.milo_de(adata, design=design, coef="condition")
```

Membership goes to `adata.obsm["milo"]` and the result tables to
`adata.uns["milo"]`. See the
[vignette](https://bixverse.github.io/scbix/vignettes/milo/).

`scbix.knn` re-exports the estimators maintained by
[ann-search](https://github.com/bixverse/ann-search-rs). Pass a dense NumPy
array to the estimator, or use it as a Scanpy neighbour transformer with a
dense representation such as PCA.

```python
import numpy as np
import scanpy as sc
import scbix as sb

x = np.random.default_rng(42).normal(size=(100, 8))
index = sb.knn.PipnnIndex(n_neighbors=10).fit(x)
distances, indices = index.kneighbors(x[:5])

adata = sc.AnnData(x)
sc.pp.neighbors(adata, transformer=sb.knn.HnswIndex(n_neighbors=10))
```

NEBULA, Sanity and Bonsai are the sibling wheels' own AnnData functions. They
read raw counts from `adata.layers["counts"]`, leave `adata` alone and return a
result object:

```python
fit = sb.tl.nebula(adata, "donor", "~ condition", genes=hvgs)
res = fit.test(coef="condition[T.treated]")  # pandas frame, one row per gene

tree = sb.tl.bonsai(adata, layer="counts")
tree.to_newick()  # leaves labelled by obs_names
```

## Docs

[bixverse.github.io/scbix](https://bixverse.github.io/scbix/), with the API
reference and vignettes.

## Licence

[MIT](LICENSE).

---

<p align="center">
  <a href="https://github.com/bixverse">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bixverse/.github/main/profile/assets/bixverse-dark.png">
      <img alt="Part of bixverse" src="https://raw.githubusercontent.com/bixverse/.github/main/profile/assets/bixverse-light.png" width="240">
    </picture>
  </a>
</p>
