# scbix

scbix brings Rust implementations of single cell methods to AnnData, in memory
and scanpy style: `sb.tl.umap(adata)` writes where `sc.tl.umap(adata)` would,
so the rest of your scanpy workflow doesn't notice.

scbix works on data that fits in memory. For atlas-scale data,
[bixverse](https://github.com/GregorLueg/bixverse-rs) runs the same Rust core
out of core from an on-disk store, reads h5ad and Zarr directly and writes
results back to h5ad.

## What's in

| function | from | extra | status |
|---|---|---|---|
| `tl.umap`, `tl.tsne` | [manifolds-rs](https://bixverse.github.io/manifolds-rs/) | `manifolds` | shipped |
| [`tl.nebula`, `tl.edger`, `tl.edger_binomial`](api/tl.md#nebula-edger-and-quasi-binomial-abundance) | [edge-rs](https://bixverse.github.io/edge-rs/) | `edge` | shipped |
| [`tl.sanity`, `tl.bonsai`](api/tl.md#sanity-and-bonsai) | [bonsai-rs](https://bixverse.github.io/bonsai-rs/) | `bonsai` | shipped |
| [`tl.scdblfinder`](api/tl.md#scdblfinder) | bixverse | none | shipped |
| [`tl.seacells`](api/tl.md#seacells) | bixverse | none | shipped |
| [`tl.palantir`](api/tl.md#palantir) | bixverse | none | shipped |
| [`tl.hotspot_autocor`, `tl.hotspot_gene_cor`, `tl.hotspot_modules`](api/tl.md#hotspot) | bixverse | none | shipped |
| [`tl.milo_nhoods`, `tl.milo_da`, `tl.milo_group_nhoods`, `tl.milo_de`, `tl.milo_group_markers`, `tl.milo_group_de`](api/tl.md#milo) | bixverse | none | shipped |
| [`tl.rank_genes_groups`](api/tl.md#rank_genes_groups) | scbix | none | shipped |
| [`tl.find_specific_markers`](api/tl.md#find_specific_markers) | bixverse | none | shipped |
| [`io.read_h5ad`, `io.read_zarr`, `io.read_mtx`, `io.read_10x_mtx`](api/io.md) | bixverse | none | shipped |
| [`knn.HnswIndex`, `knn.IvfIndex`, `knn.PipnnIndex`, `knn.NNDescentIndex`, `knn.ExhaustiveIndex`](api/knn.md) | [ann-search](https://github.com/bixverse/ann-search-rs) | `knn` | shipped |

The re-exported functions are the sibling package's own: same signature, same
docstring, maintained there.

## Install

```bash
uv add scbix                 # scDblFinder, SEACells, Palantir, Hotspot, Milo, Wilcoxon markers and the readers
uv add 'scbix[manifolds]'    # UMAP and t-SNE
uv add 'scbix[edge]'         # NEBULA, edgeR, quasi-binomial; Python 3.11 or later
uv add 'scbix[bonsai]'       # Sanity and Bonsai
uv add 'scbix[knn]'          # nearest-neighbour indices
uv add 'scbix[all]'          # everything
```

Call a function without its extra and you get an `ImportError` naming it.
edge-rs needs Python 3.11, so on 3.10 the `edge` extra installs nothing and
`sb.tl.nebula` says why.

## Quick start

```python
import scanpy as sc
import scbix as sb

adata = sc.datasets.pbmc3k_processed()
sb.tl.umap(adata)
sc.pl.umap(adata, color="louvain")
```

See the vignettes on [embeddings](vignettes/embeddings.ipynb),
[doublet detection](vignettes/scdblfinder.ipynb),
[metacell construction](vignettes/seacells.ipynb),
[Palantir pseudotime](vignettes/palantir_fates.ipynb),
[NEBULA differential expression](vignettes/nebula.ipynb),
[Hotspot gene modules](vignettes/hotspot.ipynb),
[Milo neighbourhood DA and DE](vignettes/milo.ipynb),
[Wilcoxon marker genes](vignettes/wilcoxon_dge.ipynb) and
[nearest-neighbour benchmarks](vignettes/knn.md), and the
[benchmarks](benchmarks.md) of a Scanpy workflow with and without scbix. The other
re-exported tools have theirs upstream:
[NEBULA](https://bixverse.github.io/edge-rs/vignettes/nebula_anndata/),
[Sanity and Bonsai](https://bixverse.github.io/bonsai-rs/guide/) and
[manifolds-rs](https://bixverse.github.io/manifolds-rs/vignettes/umap_pacmap/).