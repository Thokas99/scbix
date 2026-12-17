# Test fixtures

## `marrow_pca_subsample.npz`

601 cells and 20 principal components, taken from palantir's marrow sample
data (Setty et al. 2019, Nat. Biotechnol. 37:451-460), downloaded from
<https://dp-lab-data-public.s3.amazonaws.com/palantir/marrow_sample_scseq_counts.h5ad>.
It holds no counts. The arrays are `pca` (float32, cells by 20) and
`obs_names` (the original cell names).

It was made by running palantir's tutorial preprocessing on the full sample
(4142 cells), then taking 600 random cells plus the tutorial's early cell,
`Run5_164698952452459`:

```python
import numpy as np
import palantir
import scanpy as sc

adata = sc.read("marrow_sample_scseq_counts.h5ad")
sc.pp.normalize_per_cell(adata)
palantir.preprocess.log_transform(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=1500, flavor="cell_ranger")
sc.pp.pca(adata)  # 50 components

rng = np.random.default_rng(1)
rows = np.union1d(
    rng.choice(adata.n_obs, 600, replace=False),
    [adata.obs_names.get_loc("Run5_164698952452459")],
)
np.savez_compressed(
    "marrow_pca_subsample.npz",
    pca=adata.obsm["X_pca"][rows, :20].astype(np.float32),
    obs_names=np.asarray(adata.obs_names[rows], dtype=str),
)
```

The subsample is used by `tests/test_palantir.py` to check terminal-state
auto-detection, which does not work on small synthetic data. Detection is
sensitive to the number of cells, the number of components and `n_dcs`, so
changing any of them can break the test.
