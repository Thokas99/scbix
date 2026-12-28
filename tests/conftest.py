"""Shared fixtures."""

import anndata as ad
import manifolds_rs as mf
import numpy as np
import pytest
from scipy import sparse


@pytest.fixture
def adata_neighbors() -> ad.AnnData:
    """300 cells shaped like ``sc.pp.pca`` + ``sc.pp.neighbors`` output.

    Scanpy is not a dependency, so the neighbour graph is faked: ``k - 1``
    distances per row in ``obsp["distances"]`` plus the ``uns["neighbors"]``
    dict, which is all the manifolds-rs wrappers read.
    """
    rng = np.random.default_rng(42)
    n = 300
    a = ad.AnnData(np.zeros((n, 3), dtype=np.float32))
    a.obsm["X_pca"] = rng.standard_normal((n, 20)).astype(np.float32)
    ind, dist = mf.knn_graph(a.obsm["X_pca"], k=14, seed=7)
    a.obsp["distances"] = sparse.csr_matrix(
        (dist.ravel(), ind.ravel(), np.arange(0, ind.size + 1, ind.shape[1])),
        shape=(n, n),
    )
    a.uns["neighbors"] = {
        "connectivities_key": "connectivities",
        "distances_key": "distances",
        "params": {"n_neighbors": 15, "method": "umap", "metric": "euclidean"},
    }
    return a


@pytest.fixture
def scdblfinder_counts():
    rng = np.random.default_rng(42)
    return rng.poisson(2.0, size=(128, 64)).astype(np.int32)


@pytest.fixture
def scdblfinder_adata(scdblfinder_counts):
    matrix = sparse.csr_matrix(scdblfinder_counts)
    adata = ad.AnnData(
        X=matrix.copy(),
        layers={"counts": matrix},
        obs={"batch": ["a"] * 64 + ["b"] * 64},
        var={"gene_symbol": [f"gene_{i}" for i in range(matrix.shape[1])]},
    )
    adata.obs_names = [f"cell_{i}" for i in range(matrix.shape[0])]
    adata.var_names = [f"gene_{i}" for i in range(matrix.shape[1])]
    return adata


@pytest.fixture
def hotspot_adata(adata_neighbors) -> ad.AnnData:
    """300 cells x 50 genes of Poisson counts on the ``adata_neighbors`` graph.

    Genes ``g0``..``g4`` follow the first principal component, so they vary
    smoothly over the graph; the rest are noise.
    """
    rng = np.random.default_rng(11)
    pc = adata_neighbors.obsm["X_pca"][:, 0]
    rates = np.full((pc.size, 50), 2.0)
    rates[:, :5] = np.exp(pc)[:, None]
    a = ad.AnnData(
        np.zeros((pc.size, 50), dtype=np.float32),
        obsm={"X_pca": adata_neighbors.obsm["X_pca"]},
        obsp={"distances": adata_neighbors.obsp["distances"]},
        uns={"neighbors": adata_neighbors.uns["neighbors"]},
    )
    a.var_names = [f"g{i}" for i in range(50)]
    a.layers["counts"] = sparse.csr_matrix(rng.poisson(rates), dtype=np.int32)
    return a


# bixverse 0.6.0 is the first release whose _bixverse.mc_hotspot_* take raw and
# normalised counts separately. It needs Python 3.11, so on 3.10 the wheel
# resolves to 0.2.1 and the tests skip.
MIN_BIXVERSE = "0.6.0"


@pytest.fixture
def bixverse():
    return pytest.importorskip("bixverse", minversion=MIN_BIXVERSE)
