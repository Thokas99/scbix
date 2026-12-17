# Benchmarking nearest neighbours

Scanpy builds a distance graph and then computes connectivities for methods
such as UMAP. This benchmark uses one fixed dense PCA embedding for every
backend and measures the Scanpy graph workflow plus standalone index fit and
query time. Accuracy uses identical seeded query cells and exact neighbors
against the full selected reference; no dense all-pairs matrix is allocated.

## Run the benchmark

From the repository root, install the locked environment with CPython 3.13.

```sh
uv sync --locked --python 3.13 --extra knn --group dev --group vignettes
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4
uv run --no-sync python benchmarks/knn.py HnswIndex --metric euclidean
uv run --no-sync ty check benchmarks/knn.py
uv run --no-sync pytest tests/test_benchmark_knn.py benchmarks/test_knn_vram.py
```

## Data and scale

With no input, the script uses Scanpy's raw PBMC 3k dataset. The existing
10k and 50k real-data results use PBMC 10k v3 and PBMC 68k, respectively; those
independently processed datasets remain useful biological examples but are
not a nested scaling comparison.

To reproduce the PBMC embeddings, download [10x PBMC 10k v3][pbmc10k] or
[PBMC 68k][pbmc68k] and prepare one 30-component PCA embedding per dataset:

```python
import anndata as ad
import scanpy as sc

adata = sc.io.read_10x_h5("pbmc_10k_v3_filtered_feature_bc_matrix.h5")
# For PBMC 68k use sc.io.read_10x_mtx() on the extracted matrix directory.
adata.var_names_make_unique()
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.pca(adata, 30, rng=42)
ad.AnnData(shape=(adata.n_obs, 0), obsm={"X_pca": adata.obsm["X_pca"]}).write_h5ad(
    "pbmc10k-pca.h5ad"
)
```

For the synthetic scaling series used in this report, no external data is
required. The `--synthetic` flag generates a seeded Gaussian matrix of the
requested size (30 dimensions, seed 42). The sizes benchmarked are 10,000,
50,000, and 100,000 cells with 512 exact queries per method at every size.
Each size is an independent draw from the same generator. The reproduction
script `run_benchmarks.py` enforces the full constrained protocol:
one process, 4 threads, 4 GiB `RLIMIT_AS`, 300 s timeout per estimator,
and immediate JSONL append.

```sh
python3 run_benchmarks.py
```

`--input` expects an H5AD with a dense embedding in `obsm`; `--use-rep`
selects its key. `--synthetic` instead creates a seeded Gaussian matrix and
does not represent biological data. The CLI accepts `--cells`/`--n-cells`
and `--k`/`--n-neighbors`.

## Metrics and measurement

Each invocation emits one JSON record. Run each backend in a fresh process,
repeat three times on an idle machine, and report median runtime with its
range or interquartile range. The embedding hash verifies methods used the
same coordinates. `query_count` and `query_seed` record the exact-evaluation
sample; every estimator at a given size uses those same query cells.

- Graph time includes a fresh fit, queries for all cells and Scanpy
  connectivity construction. Standalone fit and sampled-query times are
  reported separately. Preprocessing and H5AD loading are excluded from
  phase timers but included in `total_wall_s`.
  `exact_ground_truth_s` times the sampled brute-force evaluation.
  GPU host/device transfers are not separated; WGPU fit time includes one
  blocking query to drain pending device work.
- For each query, `R_i = sum(d_est) / sum(d_exact)` over the `k` returned
  non-self neighbours and the exact `k` nearest non-self neighbours.
  Distances are recomputed from the original embedding for both sets, so
  squared or backend-transformed distances cannot alter the metric. Report
  the mean and median of `R_i`; do not clip values to one. If both sums are
  zero, `R_i = 1`; a positive estimated sum over a zero exact sum is
  infinite. Non-finite summaries are JSON `null` and the record counts
  infinite queries. Rank-wise ratios are omitted.
- Recall@k counts returned neighbours whose recomputed distance is at most
  the exact kth distance plus `max(1e-7, 1e-6 * abs(cutoff))`. Thus equally
  distant ties and duplicate observations are valid, independent of index
  ordering; self-neighbours are excluded. Missing neighbours count as misses.
- Exact query search uses sklearn brute force in query batches sized to keep
  the query-reference distance workspace near 128 MiB. It compares sampled
  queries against the full selected reference; it does not allocate an
  `N x N` matrix and does not validate an exhaustive all-cell graph.
- Peak process RSS is a high-water mark including imports, data and warm-up.
  The baseline is captured after embedding preparation; the incremental
  value is the difference of high-water marks, not per-call attribution.
  Sampled GPU VRAM is device-wide, includes other users, and may miss short
  allocations. NVIDIA model, driver and total VRAM are queried when
  `--gpu-memory` receives a device index; use `--device` and `--gpu-driver`
  for other hardware.
  `threadpools` records the active BLAS/OpenMP libraries and thread counts.
- The warm-up graph call runs before measured work. Default search settings
  are not accuracy-tuned; use documented `--params` for a small, meaningful
  set of configurations and compare at matched accuracy.

No 250k–1M run was executed for this change. Do not compare future AMD,
NVIDIA or Apple Silicon timings as equivalent hardware results.

## Linux measurements (real data)

The table below preserves earlier single-run measurements on Linux 7.0.0-44
(x86-64), AMD Ryzen AI 7 450 and Radeon 860M. Python 3.13.17, Scanpy 1.13.0,
ann-search 0.8.0, scikit-learn 1.9.1 and PyNNDescent 0.7.0; 30 PCs, four
threads, seed 42, 512 sampled queries and default search settings. The 10k
and 50k values came from different PBMC datasets, not nested subsets.

Entries show graph time in seconds / recall@15 in percent.
These records predate tie-aware recall and distance-ratio calculation.

| Backend | 10k Euclidean | 10k cosine | 50k Euclidean | 50k cosine |
| --- | ---: | ---: | ---: | ---: |
| scikit-learn exact | 0.095 / 100.00 | 0.527 / 100.00 | 1.673 / 100.00 | 10.144 / 100.00 |
| Scanpy / PyNNDescent | 0.590 / 99.52 | 0.300 / 99.43 | 0.592 / 96.46 | 0.559 / 96.82 |
| HNSW | 0.273 / 99.91 | 0.179 / 99.92 | 1.378 / 99.45 | 1.399 / 99.61 |
| IVF | 0.107 / 99.65 | 0.056 / 99.52 | 0.262 / 95.18 | 0.251 / 95.46 |
| PiPNN | 0.134 / 99.92 | 0.109 / 99.93 | 0.612 / 99.75 | 0.583 / 99.66 |
| NNDescent | 0.146 / 99.88 | 0.098 / 99.80 | 0.492 / 99.17 | 0.561 / 99.23 |
| ann-search exhaustive | 0.169 / 100.00 | 0.201 / 100.00 | 1.944 / 100.00 | 4.528 / 100.00 |
| WGPU CAGRA | 0.133 / 100.00 | 0.131 / 99.99 | 0.745 / 99.95 | 0.755 / 99.92 |
| WGPU exhaustive | 0.042 / 100.00 | 0.044 / 100.00 | 0.944 / 100.00 | 0.613 / 100.00 |
| WGPU IVF | 0.040 / 99.51 | 0.077 / 99.23 | 0.375 / 95.31 | 0.221 / 96.33 |
| WGPU PiPNN | 0.116 / 99.19 | 0.202 / 99.17 | 0.605 / 98.16 | 0.672 / 98.46 |

The exhaustive methods recovered all sampled exact neighbours in those
historical runs. CPU PiPNN and WGPU CAGRA exceeded 99.5% recall at 50,000
cells. Default IVF was faster on that host and recovered fewer neighbours.
Different datasets, single runs and the old recall definition limit
cross-size comparisons; the table has no distance-ratio measurements.

The original raw record is retained at
`benchmarks/results/knn-linux.json`. It contains fit, sampled-query and
warm-up times, process RSS, sampled device VRAM, dependency versions,
embedding hashes, stored graph degree and self edges. The scikit-learn
and PyNNDescent transformers stored 17 edges per row. ann-search
transformers stored 16, with some approximate searches omitting self.
Recall used the same 15 non-self neighbour target throughout.

## Synthetic benchmarks (2026-12-07)

These results use the constrained protocol: one benchmark process at a time,
4-thread limit, 4 GiB `RLIMIT_AS`, 300 s timeout, 512 exact queries per
method, synthetic Gaussian embeddings (30 dimensions, seed 42). Exhaustive CPU and
GPU methods (`sklearn`, `ExhaustiveIndex`, `ExhaustiveGpuIndex`) run only at
10k; they are intentionally omitted at 50k and 100k to avoid OOM and long
full-graph searches. `KmknnIndex` is included at all sizes. GPU methods
require an AMD Radeon 860M; CPU runs were recorded even when GPU was
available. All 60 policy-compliant runs succeeded.

Hardware: Linux 7.0.0-44 (x86-64), AMD Ryzen AI 7 450 and Radeon 860M.
Python 3.13.17, Scanpy 1.13.0, ann-search 0.8.0, scikit-learn 1.9.1,
PyNNDescent 0.7.0. Threads: 4, seed 42, 512 sampled queries, 30 dimensions,
default search settings.

Graph time in seconds / recall@15 in percent. Distance-ratio mean/median are
computed with tie-aware recall (see *Metrics and measurement*).

| Backend | 10k Euclidean | 10k cosine | 50k Euclidean | 50k cosine | 100k Euclidean | 100k cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scanpy / PyNNDescent | 0.539 / 88.72 | 0.276 / 86.86 | 0.658 / 78.36 | 0.859 / 74.36 | 1.116 / 73.16 | 1.320 / 66.68 |
| HNSW | 0.289 / 98.09 | 0.310 / 99.84 | 2.075 / 95.43 | 3.022 / 99.39 | 5.598 / 93.54 | 9.217 / 99.30 |
| KmknnIndex | 0.105 / 100.00 | 0.100 / 100.00 | 1.052 / 100.00 | 1.082 / 100.00 | 3.717 / 100.00 | 3.961 / 100.00 |
| IVF | 0.054 / 56.24 | 0.057 / 62.14 | 0.242 / 58.46 | 0.288 / 63.05 | 0.692 / 58.22 | 0.699 / 63.71 |
| PiPNN | 0.125 / 99.52 | 0.112 / 99.64 | 0.791 / 97.15 | 0.670 / 97.29 | 1.657 / 94.66 | 1.616 / 95.44 |
| NNDescent | 0.103 / 97.29 | 0.089 / 91.98 | 0.582 / 94.00 | 0.558 / 84.47 | 1.380 / 91.47 | 1.340 / 80.86 |
| WGPU CAGRA | 0.144 / 99.62 | 0.145 / 99.93 | 0.816 / 98.70 | 0.781 / 99.35 | 1.724 / 97.84 | 1.668 / 98.78 |
| WGPU IVF | 0.042 / 57.43 | 0.043 / 62.54 | 0.222 / 58.93 | 0.256 / 63.06 | 0.490 / 58.85 | 0.528 / 63.71 |
| WGPU PiPNN | 0.122 / 97.08 | 0.113 / 97.77 | 0.703 / 91.35 | 0.656 / 91.35 | 1.501 / 86.51 | 1.355 / 87.47 |

Exhaustive baselines (10k only):

| Backend | 10k Euclidean | 10k cosine |
| --- | ---: | ---: |
| scikit-learn exact | 0.089 / 100.00 | 0.330 / 100.00 |
| ann-search ExhaustiveIndex | 0.113 / 100.00 | 0.203 / 100.00 |
| WGPU ExhaustiveGpuIndex | 0.058 / 100.00 | 0.057 / 100.00 |

Notes:

- `KmknnIndex` achieves exact recall at all synthetic sizes by design.
- `PyNNDescent` recall drops with size on synthetic data; this is expected
  for its default parameters and differs from the real PBMC runs where it
  exceeded 96% at 50k.
- IVF recall stays around 56–63% at default `nprobe`; increase `nprobe` via
  `--params` for higher accuracy.
- GPU VRAM peaked at ~2.0 GiB for IVF at 100k; CAGRA and PiPNN stayed
  near 1.7 GiB.
- Peak RSS stayed under 1.2 GiB for CPU methods; GPU methods add
  ~400–600 MiB host overhead.

The full machine-readable records (fit, query, graph, RSS, VRAM, distance
ratios, embedding hashes) are in `benchmarks/results/knn-new.jsonl`.

### Hardware limitations and missing real-data cases

- The 10k/50k real-data results use different PBMC donors (not nested
  subsets). No common 10k/50k/100k nested reference exists in this repo.
- Four real-data `KmknnIndex` cases (10k euclidean, 10k cosine, 50k euclidean,
  50k cosine on the original PBMC embeddings) could not be run because the
  `pbmc10k-pca.h5ad` and `pbmc68k-pca.h5ad` files are not present. Downloading
  the raw 10x datasets is out of scope for this benchmark update.
- No 250k/500k/1M runs were attempted; the 4 GiB cap and 300 s timeout
  exclude exhaustive methods and would require a larger synthetic or
  real embedding. The PC could likely handle larger non-exhaustive runs,
  but they were not attempted under this protocol.

## Scanpy V2 preview

In [Scanpy PR #4578][preview], `search` builds distances and `refine` builds
connectivities. The preview at `319ce1ea6` accepted the five CPU estimators
available then directly as `search=` with `refine="binary"` on 128 dense
rows. `KmknnIndex` was added later and was not tested against this preview.
The prototype used an isolated Scanpy 1.13 environment and installed the
preview checkout without dependency resolution because its development
version conflicts with the plotting package's Scanpy constraint. Retest
neighbour counts, diagonal handling and refiners as the preview evolves.
The examples on this site use the Scanpy 1.13 transformer interface.

[pbmc10k]: https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_10k_v3/pbmc_10k_v3_filtered_feature_bc_matrix.h5
[pbmc68k]: https://cf.10xgenomics.com/samples/cell-exp/1.1.0/fresh_68k_pbmc_donor_a/fresh_68k_pbmc_donor_a_filtered_gene_bc_matrices.tar.gz
[preview]: https://github.com/scverse/scanpy/pull/4578