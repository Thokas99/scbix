# Nearest neighbours

Install `scbix[knn]` to use the [ann-search estimators](https://bixverse.github.io/ann-search-rs/)
directly from `scbix.knn`. The estimators accept dense NumPy embeddings.

- CPU: `HnswIndex`, `IvfIndex`, `PipnnIndex`, `NNDescentIndex`,
  `ExhaustiveIndex`, and `KmknnIndex` (exact kNN via k-means and triangle-
  inequality pruning; CPU-only, Euclidean/cosine/squared Euclidean).
- WGPU: `CagraGpuIndex`, `ExhaustiveGpuIndex`, `IvfGpuIndex`, `PipnnGpuIndex`.

The WGPU classes can be imported without a GPU. Check for an available adapter
before fitting an index. With Scanpy 1.13, pass the estimator as the transformer
and choose a dense representation:

```python
import scanpy as sc

import scbix as sb

sc.pp.neighbors(
    adata,
    use="obsm.X_pca",
    transformer=sb.knn.KmknnIndex(n_neighbors=15),
)


if sb.knn.gpu_available():
    sc.pp.neighbors(
        adata, use="obsm.X_pca", transformer=sb.knn.ExhaustiveGpuIndex(n_neighbors=15)
    )
```

::: scbix.knn
    options:
      members: false
