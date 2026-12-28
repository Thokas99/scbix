# Benchmarks

These benchmarks run one Scanpy workflow twice, with and without scbix. With
scbix, neighbours, UMAP, marker genes and t-SNE come from scbix. Loading, QC,
gene selection, PCA, Harmony and Leiden are Scanpy's in both runs.

On 500,000 cells the run drops from 21.5 to 6.9 minutes with Barnes-Hut t-SNE,
from 5.3 to 3.2 minutes with FFT t-SNE, and is 1.4 times faster without t-SNE.
The results score about the same against the simulated truth.

## What changes in the workflow

From log-normalised counts with a PCA:

```python
import scanpy as sc
import scbix as sb

sc.pp.neighbors(
    adata, use="obsm.X_pca", transformer=sb.knn.NNDescentIndex(n_neighbors=15)
)
sc.tl.leiden(adata, flavor="igraph", n_iterations=2)
sb.tl.umap(adata)
sb.tl.rank_genes_groups(adata, "leiden")
sb.tl.tsne(adata, use_rep="X_pca", approx="barnes_hut", ann="kmknn")
```

Results land in Scanpy's usual slots, so plotting and downstream code stay the
same. This needs `scbix[manifolds,knn]`.

## The whole workflow

Seconds, Scanpy → Scanpy with scbix.

| step | 50k cells | 100k cells | 500k cells |
|---|--:|--:|--:|
| neighbours | 2.81 → 2.72 | 3.08 → 3.14 | 6.40 → 8.59 |
| UMAP | 2.77 → 0.34 | 5.81 → 0.68 | 46.2 → 3.83 |
| marker genes | 8.42 → 0.24 | 9.76 → 0.46 | 21.3 → 2.35 |
| t-SNE, Barnes-Hut | 59.9 → 18.1 | 136 → 41.3 | 1,100 → 282 |
| t-SNE, FFT | 21.1 → 4.34 | 34.9 → 8.59 | 129 → 62.6 |
| **run with Barnes-Hut t-SNE** | **88.8 → 36.2** | **179 → 70.6** | **1,292 → 413** |
| **run with FFT t-SNE** | **50.0 → 22.4** | **78.4 → 38.1** | **317 → 193** |
| run without t-SNE | 28.9 → 18.1 | 43.6 → 29.5 | 188 → 131 |

- The workflow computes t-SNE both ways. Each total is the whole run, including
  steps not listed, minus the t-SNE it leaves out.
- The workflow keeps each tool's own t-SNE learning rate. The
  [method test](#t-sne) gives both the same one.
- The neighbour step is slower with scbix at 500k. In the
  [separate neighbour test](#neighbours), it also finds more of the true
  neighbours there.
- For FFT t-SNE, scbix ran 1,000 epochs and openTSNE 750, each its own default.
- Peak memory is the same at 100k (2.8 GiB) and 500k (12.9 GiB), and slightly
  lower with scbix at 50k (1.8 → 1.6 GiB).

### Do the results change?

The simulation knows each cell's true group, so both runs can be scored.

| score | 50k cells | 100k cells | 500k cells |
|---|--:|--:|--:|
| neighbour purity, Harmony | 0.947 → 0.947 | 0.953 → 0.953 | 0.955 → 0.955 |
| neighbour purity, UMAP | 0.954 → 0.954 | 0.961 → 0.961 | 0.961 → 0.963 |
| neighbour purity, t-SNE | 0.955 → 0.956 | 0.963 → 0.963 | 0.967 → 0.967 |
| Leiden against truth, ARI | 0.947 → 0.947 | 0.957 → 0.958 | 0.966 → 0.963 |
| marker genes, AUROC | 0.939 → 0.939 | 0.951 → 0.951 | 0.970 → 0.970 |

Purity is the share of a cell's neighbours in its own group. The t-SNE row is
the Barnes-Hut one. The FFT embedding is not scored in the workflow.

## Method by method

Here each method runs alone, on the same input for every tool. Times are warm:
the first call, which includes compilation, is left out. The scripts are in
[`benchmarks/`](https://github.com/bixverse/scbix/tree/main/benchmarks):
`embeddings.py`, `wilcoxon_dge.py`, `knn.py` and `seacells_pbmc.py`.

### UMAP

Scanpy has two UMAP layouts. Its default preset uses the older one, whose
optimiser runs on one core when seeded. `Preset.ScanpyV2Preview`, used for the
workflow timings above, picks the newer one, which uses every core. "Kept" is the share
of each cell's 15 PCA neighbours that are still neighbours in 2D.

| | 50k, s | kept | 100k, s | kept | 500k, s | kept |
|---|--:|--:|--:|--:|--:|--:|
| Scanpy, newer layout | 2.63 | 0.278 | 5.58 | 0.176 | 44.2 | 0.052 |
| Scanpy, older layout, seeded | 19.6 | 0.307 | 56.1 | 0.203 | 996 | 0.065 |
| Scanpy, older layout, unseeded | 11.2 | 0.312 | 38.3 | 0.201 | 899 | 0.064 |
| scbix | 0.34 | 0.282 | 0.69 | 0.182 | 3.99 | 0.057 |

scbix is 7.6 to 11 times faster than the newer layout and keeps slightly more
neighbours. The older layout keeps the most and takes the longest.

### t-SNE

| | 50k, s | kept | 100k, s | kept | 500k, s | kept |
|---|--:|--:|--:|--:|--:|--:|
| scikit-learn, Barnes-Hut | 50.1 | 0.428 | 113 | 0.315 | 828 | 0.123 |
| scbix, Barnes-Hut | 12.8 | 0.430 | 29.4 | 0.315 | 209 | 0.124 |
| openTSNE, FFT | 24.8 | 0.407 | 36.8 | 0.289 | 116 | 0.109 |
| scbix, FFT | 2.20 | 0.395 | 4.14 | 0.275 | 23.4 | 0.101 |

Every pair gets the same learning rate, cells / 12. In scikit-learn's units that
is cells / 48, because its gradient is 4 times larger.

- **Barnes-Hut:** scbix is about 4 times faster and keeps the same share of
  neighbours.
- **FFT:** scbix is 5 to 11 times faster and keeps 3 to 7% fewer neighbours. Both
  run 750 epochs, but momentum and the step size cap still differ. At its own
  default learning rate openTSNE is slower and keeps more (0.421, 0.302 and
  0.114).

### Marker genes

Wilcoxon test for 12 groups, each against the rest.

| | 50k, s | 100k, s | 500k, s |
|---|--:|--:|--:|
| Scanpy, default preset | 15.1 | 38.2 | 447 |
| illico (Scanpy's V2 preset) | 0.60 | 1.33 | 7.15 |
| scbix | 0.26 | 0.51 | 2.51 |

scbix starts from raw counts and its time includes normalising them. The other
two get normalised data.

### Neighbours

15 neighbours on 30 principal components. Times are for the whole
`sc.pp.neighbors` call.

| | 50k, s | recall | 100k, s | recall | 500k, s | recall |
|---|--:|--:|--:|--:|--:|--:|
| PyNNDescent (Scanpy) | 0.41 | 0.999 | 0.68 | 0.997 | 3.20 | 0.983 |
| `NNDescentIndex` | 0.27 | 0.999 | 0.61 | 0.999 | 4.73 | 0.999 |
| `HnswIndex` | 0.55 | 1.000 | 1.25 | 1.000 | 11.5 | 0.989 |

PyNNDescent also needs about 15 s of warm-up in a new session, against 2.4 s for
scbix. The
[nearest-neighbour benchmarks](vignettes/knn.md) cover more indexes and the GPU.

### SEACells

One metacell per 50 cells, against the original SEACells 0.3.3. Lower
compactness is better.

| | cells | seconds | peak memory | compactness | purity |
|---|--:|--:|--:|--:|--:|
| SEACells | 10k | 58.3 | 2.9 GiB | 67.9 | 0.653 |
| scbix | 10k | 3.27 | 0.2 GiB | 66.7 | 0.666 |
| SEACells | 20k | 205 | 9.9 GiB | 51.6 | 0.762 |
| scbix | 20k | 5.61 | 0.2 GiB | 55.4 | 0.770 |
| SEACells | 50k | out of memory | over 24 GiB | | |
| scbix | 50k | 11.9 | 0.4 GiB | 33.1 | 0.882 |
| scbix | 100k | 38.6 | 0.7 GiB | 26.6 | 0.920 |
| scbix | 500k | 1,050 | 3.9 GiB | 25.4 | 0.929 |

The metacells score about the same. At 20k the original's are more compact and
scbix's slightly purer.

## Setup

- **Machine:** AMD Ryzen AI 7 450 laptop, 28 GiB RAM, Ubuntu 26.04, run on
  24 December 2026. Every job was pinned to the same 8 physical cores, with 8
  threads and a 24 GiB memory cap.
- **Software:** scbix 0.3.0, Scanpy 1.13.
- **Data:** simulated with [splatter-sc](https://github.com/bixverse/splatter-sc)
  from parameters fitted to PBMCs, with 24 batches and 12 groups. Real data has
  less clear-cut groups.
- **Repeats:** medians of 3 at 50k and 100k. At 500k, 2 workflow runs
  (averaged), 3 for neighbours and 1 for the rest. SEACells has 3 at 10k and
  20k, and 1 above.
- **Workflow:** the Scanpy pipeline from
  [single-cell-benchmark](https://github.com/bixverse/single-cell-benchmark),
  which also compares scbix with other frameworks up to 1M cells on a Mac.
