"""Hotspot gene autocorrelation, pair correlation and modules on AnnData."""

from dataclasses import asdict

import anndata as ad
import manifolds_rs as mf
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import scbix as sb
from scbix import _scbix
from scbix.tl import HotspotParams

pytestmark = pytest.mark.native


def _binding_inputs(n_cells=60, n_genes=8, k=5):
    rng = np.random.default_rng(3)
    counts = sparse.csr_matrix(
        rng.poisson(2.0, size=(n_cells, n_genes)), dtype=np.uint32
    )
    idx = np.stack([(np.arange(1, k + 1) + i) % n_cells for i in range(n_cells)])
    dist = np.tile(np.arange(1, k + 1, dtype=np.float32), (n_cells, 1))
    return (
        counts.data,
        counts.indices.astype(np.int32),
        counts.indptr.astype(np.int64),
        counts.shape,
        True,
        idx.astype(np.uint32),
        dist,
    )


def test_bindings_return_documented_outputs():
    args = _binding_inputs()
    params: dict[str, object] = {"model": "danb", "normalise": True}
    genes = np.arange(8, dtype=np.uint32)

    autocor = _scbix.hotspot_autocor(*args, params, genes, 0)
    assert set(autocor) == {"gene_idx", "gearys_c", "z_score", "pval", "fdr"}
    assert autocor["z_score"].shape == (8,)

    pairs = _scbix.hotspot_gene_cor(*args, params, genes[:4], 0)
    assert pairs["z"].shape == pairs["cor"].shape == (4, 4)

    labels = _scbix.hotspot_modules(pairs["z"], 0.05, 2)
    assert labels.shape == (4,)
    assert labels.dtype == np.float64


def test_gene_cor_follows_requested_gene_order():
    args = _binding_inputs()
    params: dict[str, object] = {"model": "danb", "normalise": True}
    order = np.array([3, 0, 2, 1], dtype=np.uint32)

    ref = _scbix.hotspot_gene_cor(*args, params, np.sort(order), 0)["z"]
    got = _scbix.hotspot_gene_cor(*args, params, order, 0)["z"]

    np.testing.assert_allclose(got, ref[np.ix_(order, order)], rtol=1e-6)


def _graph(a):
    dist = a.obsp["distances"].tocsr()
    k = np.diff(dist.indptr)[0]
    order = np.argsort(dist.data.reshape(-1, k), axis=1)
    idx = np.take_along_axis(dist.indices.reshape(-1, k), order, axis=1)
    return idx.astype(np.uint32), np.take_along_axis(
        dist.data.reshape(-1, k), order, axis=1
    ).astype(np.float32)


def test_parameter_defaults_match_bixverse(bixverse):
    bixverse_params = bixverse.params
    wheel = asdict(bixverse_params.HotspotParams())

    assert HotspotParams().to_rust() == {k: wheel[k] for k in asdict(HotspotParams())}


def test_autocor_writes_var(hotspot_adata):
    sb.tl.hotspot_autocor(hotspot_adata, verbose=False)

    var = hotspot_adata.var
    for col in ("hotspot_c", "hotspot_z", "hotspot_pval", "hotspot_fdr"):
        assert col in var
    assert var["hotspot_fdr"].between(0, 1).all()
    assert set(var["hotspot_z"].nlargest(5).index) == {f"g{i}" for i in range(5)}
    assert "params" in hotspot_adata.uns["hotspot"]


def test_autocor_copy(hotspot_adata):
    out = sb.tl.hotspot_autocor(hotspot_adata, copy=True, verbose=False)

    assert out is not None
    assert "hotspot_z" in out.var
    assert "hotspot_z" not in hotspot_adata.var
    assert "hotspot" not in hotspot_adata.uns


def test_autocor_rejects_non_integer_counts(hotspot_adata):
    hotspot_adata.layers["counts"] = hotspot_adata.layers["counts"] * 0.5

    with pytest.raises(ValueError, match="integer") as err:
        sb.tl.hotspot_autocor(hotspot_adata, verbose=False)
    assert "scDblFinder" not in str(err.value)


def _constant_depth(a):
    """Valid non-zero counts with 100 UMIs in every cell."""
    rng = np.random.default_rng(3)
    x = rng.multinomial(100, np.ones(a.n_vars) / a.n_vars, size=a.n_obs)
    return sparse.csr_matrix(x, dtype=np.int32)


@pytest.mark.parametrize("model", ["danb", "normal", "bernoulli"])
def test_constant_library_size_gives_finite_statistics(hotspot_adata, model):
    hotspot_adata.layers["counts"] = _constant_depth(hotspot_adata)
    params = HotspotParams(model=model)
    sb.tl.hotspot_autocor(hotspot_adata, hotspot_params=params, verbose=False)
    sb.tl.hotspot_gene_cor(hotspot_adata, genes=_STRUCTURED, verbose=False)
    assert np.isfinite(hotspot_adata.var[["hotspot_c", "hotspot_z"]]).all(axis=None)
    assert np.isfinite(hotspot_adata.uns["hotspot"]["gene_cor"]["z"]).all()


def test_autocor_rejects_ragged_graph(hotspot_adata):
    dist = hotspot_adata.obsp["distances"].tolil()
    dist[0, dist.rows[0][0]] = 0
    hotspot_adata.obsp["distances"] = dist.tocsr()

    with pytest.raises(
        ValueError, match=r"same number of neighbours.*sc\.pp\.neighbors"
    ):
        sb.tl.hotspot_autocor(hotspot_adata, verbose=False)


def test_autocor_requires_neighbors(hotspot_adata):
    del hotspot_adata.uns["neighbors"]

    with pytest.raises(ValueError, match=r"sc\.pp\.neighbors"):
        sb.tl.hotspot_autocor(hotspot_adata, verbose=False)


def _cp10k(counts: sparse.csr_matrix) -> np.ndarray:
    """The wheel's `norm` values. Hotspot reads only library sizes from them."""
    lib = np.repeat(np.asarray(counts.sum(axis=1)).ravel(), np.diff(counts.indptr))
    return (counts.data / lib * 1e4).astype(np.float32)


def test_autocor_matches_bixverse_wheel(bixverse, hotspot_adata):
    bv = bixverse
    sb.tl.hotspot_autocor(hotspot_adata, verbose=False)
    counts = hotspot_adata.layers["counts"]
    idx, dist = _graph(hotspot_adata)
    n_obs, n_vars = counts.shape

    expected = bv._bixverse.mc_hotspot_autocor(
        counts.data.astype(np.float32),
        _cp10k(counts),
        counts.indices.astype(np.uint32),
        counts.indptr.astype(np.int64),
        counts.shape,
        hotspot_adata.obsm["X_pca"],
        idx,
        dist,
        HotspotParams().to_rust(),
        np.arange(n_obs, dtype=np.uint32),
        np.arange(n_vars, dtype=np.uint32),
        verbose=0,
    )

    order = np.asarray(expected["gene_idx"])
    var = hotspot_adata.var.iloc[order]
    np.testing.assert_allclose(var["hotspot_z"], expected["z_score"], rtol=1e-5)
    np.testing.assert_allclose(var["hotspot_c"], expected["gearys_c"], rtol=1e-5)


_STRUCTURED = [f"g{i}" for i in range(5)]
_NOISE = [f"g{i}" for i in range(20, 25)]


def test_gene_cor_writes_uns(hotspot_adata):
    sb.tl.hotspot_autocor(hotspot_adata, verbose=False)
    sb.tl.hotspot_gene_cor(hotspot_adata, genes=_STRUCTURED + _NOISE, verbose=False)

    res = hotspot_adata.uns["hotspot"]["gene_cor"]
    z = res["z"]
    assert list(res["genes"]) == _STRUCTURED + _NOISE
    assert z.shape == res["cor"].shape == (10, 10)
    np.testing.assert_allclose(z, z.T, atol=1e-6)
    assert z[:5, :5][~np.eye(5, dtype=bool)].mean() > z[5:, 5:].mean()
    assert "gene_cor_params" in hotspot_adata.uns["hotspot"]


def test_gene_cor_requires_autocor(hotspot_adata):
    with pytest.raises(ValueError, match="hotspot_autocor"):
        sb.tl.hotspot_gene_cor(hotspot_adata, genes=_STRUCTURED, verbose=False)


@pytest.mark.parametrize("genes", [["g0", "missing"], ["g0", "g0"]])
def test_gene_cor_rejects_unknown_or_duplicate_genes(hotspot_adata, genes):
    sb.tl.hotspot_autocor(hotspot_adata, verbose=False)

    with pytest.raises(ValueError, match="genes"):
        sb.tl.hotspot_gene_cor(hotspot_adata, genes=genes, verbose=False)


def test_gene_cor_matches_bixverse_wheel(bixverse, hotspot_adata):
    bv = bixverse
    genes = _NOISE[:2] + _STRUCTURED
    sb.tl.hotspot_autocor(hotspot_adata, verbose=False)
    sb.tl.hotspot_gene_cor(hotspot_adata, genes=genes, verbose=False)
    counts = hotspot_adata.layers["counts"]
    idx, dist = _graph(hotspot_adata)

    expected = bv._bixverse.mc_hotspot_gene_cor(
        counts.data.astype(np.float32),
        _cp10k(counts),
        counts.indices.astype(np.uint32),
        counts.indptr.astype(np.int64),
        counts.shape,
        hotspot_adata.obsm["X_pca"],
        idx,
        dist,
        HotspotParams().to_rust(),
        np.arange(counts.shape[0], dtype=np.uint32),
        hotspot_adata.var_names.get_indexer(genes).astype(np.uint32),
        verbose=0,
    )

    got = hotspot_adata.uns["hotspot"]["gene_cor"]["z"]
    np.testing.assert_allclose(got, expected["z"], rtol=1e-5)


def _with_gene_cor(a):
    sb.tl.hotspot_autocor(a, verbose=False)
    sb.tl.hotspot_gene_cor(a, genes=_STRUCTURED + _NOISE, verbose=False)
    return a


def test_modules_groups_structured_genes(hotspot_adata):
    a = _with_gene_cor(hotspot_adata)
    sb.tl.hotspot_modules(a, min_size=3)

    modules = a.var["hotspot_module"]
    assert modules[_STRUCTURED].nunique() == 1
    assert modules[_STRUCTURED].notna().all()
    assert modules[_NOISE].isna().all()
    assert modules.drop(_STRUCTURED + _NOISE).isna().all()
    assert "modules_params" in a.uns["hotspot"]


@pytest.mark.parametrize("key", ["hotspot", "custom"])
@pytest.mark.parametrize("copy", [False, True])
def test_autocor_rerun_drops_stale_modules(hotspot_adata, key, copy):
    a = hotspot_adata
    sb.tl.hotspot_autocor(a, key_added=key, verbose=False)
    sb.tl.hotspot_gene_cor(a, genes=_STRUCTURED + _NOISE, key_added=key, verbose=False)
    sb.tl.hotspot_modules(a, min_size=3, key_added=key)
    a.var["unrelated"] = 1

    out = sb.tl.hotspot_autocor(a, key_added=key, copy=copy, verbose=False)
    done, untouched = (out, a) if copy else (a, None)

    assert f"{key}_module" not in done.var
    assert "gene_cor" not in done.uns[key]
    assert "unrelated" in done.var
    assert f"{key}_c" in done.var
    if copy:  # the input keeps its results
        assert f"{key}_module" in untouched.var
        assert "gene_cor" in untouched.uns[key]


def test_autocor_failure_keeps_previous_results(hotspot_adata):
    a = _with_gene_cor(hotspot_adata)
    sb.tl.hotspot_modules(a, min_size=3)
    a.layers["counts"] = a.layers["counts"] * 0.5
    with pytest.raises(ValueError):
        sb.tl.hotspot_autocor(a, verbose=False)

    assert "hotspot_module" in a.var
    assert "gene_cor" in a.uns["hotspot"]


def test_modules_requires_gene_cor(hotspot_adata):
    sb.tl.hotspot_autocor(hotspot_adata, verbose=False)

    with pytest.raises(ValueError, match="hotspot_gene_cor"):
        sb.tl.hotspot_modules(hotspot_adata)


@pytest.mark.parametrize(
    "kwargs", [{"fdr_threshold": 0.0}, {"fdr_threshold": 1.5}, {"min_size": 0}]
)
def test_modules_rejects_out_of_range(hotspot_adata, kwargs):
    a = _with_gene_cor(hotspot_adata)

    with pytest.raises(ValueError):
        sb.tl.hotspot_modules(a, **kwargs)


def test_modules_matches_bixverse_wheel(bixverse, hotspot_adata):
    bv = bixverse
    a = _with_gene_cor(hotspot_adata)
    sb.tl.hotspot_modules(a, min_size=3)

    z = a.uns["hotspot"]["gene_cor"]["z"]
    expected = bv._bixverse.hotspot_cluster_genes(z, 0.05, 3)

    got = a.var["hotspot_module"][_STRUCTURED + _NOISE].astype(float).to_numpy()
    np.testing.assert_array_equal(got, expected)


def test_modules_rejects_genes_dropped_after_gene_cor(hotspot_adata):
    a = _with_gene_cor(hotspot_adata)[:, 3:].copy()

    with pytest.raises(ValueError, match="hotspot_gene_cor"):
        sb.tl.hotspot_modules(a, min_size=3)


def test_gene_cor_rejects_duplicated_var_names(hotspot_adata):
    sb.tl.hotspot_autocor(hotspot_adata, verbose=False)
    hotspot_adata.var_names = ["g0", *hotspot_adata.var_names[1:-1], "g0"]

    with pytest.raises(ValueError, match="var_names_make_unique"):
        sb.tl.hotspot_gene_cor(hotspot_adata, genes=["g1"], verbose=False)


def test_modules_rejects_duplicated_var_names(hotspot_adata):
    a = _with_gene_cor(hotspot_adata)
    a.var_names = ["g49", *a.var_names[1:]]

    with pytest.raises(ValueError, match="var_names_make_unique"):
        sb.tl.hotspot_modules(a, min_size=3)


def _drop_cell_and_rebuild_graph(a):
    a = a[1:].copy()
    ind, dist = mf.knn_graph(a.obsm["X_pca"], k=14, seed=7)
    a.obsp["distances"] = sparse.csr_matrix(
        (dist.ravel(), ind.ravel(), np.arange(0, ind.size + 1, ind.shape[1])),
        shape=(a.n_obs, a.n_obs),
    )
    return a


def test_gene_cor_rejects_changed_cells(hotspot_adata):
    sb.tl.hotspot_autocor(hotspot_adata, verbose=False)
    a = _drop_cell_and_rebuild_graph(hotspot_adata)

    with pytest.raises(ValueError, match="cells changed"):
        sb.tl.hotspot_gene_cor(a, genes=_STRUCTURED, verbose=False)


def test_modules_rejects_changed_cells(hotspot_adata):
    a = _drop_cell_and_rebuild_graph(_with_gene_cor(hotspot_adata))

    with pytest.raises(ValueError, match="cells changed"):
        sb.tl.hotspot_modules(a, min_size=3)


def test_reordered_cells_give_the_same_results(hotspot_adata):
    ref = _with_gene_cor(hotspot_adata.copy())
    perm = np.random.default_rng(5).permutation(hotspot_adata.n_obs)
    a = _with_gene_cor(hotspot_adata[perm].copy())

    np.testing.assert_allclose(a.var["hotspot_z"], ref.var["hotspot_z"], rtol=1e-4)
    np.testing.assert_allclose(
        a.uns["hotspot"]["gene_cor"]["z"],
        ref.uns["hotspot"]["gene_cor"]["z"],
        rtol=1e-4,
    )
    sb.tl.hotspot_modules(a, min_size=3)


# Correctness without the bixverse wheel: null calibration and signal tied to
# the graph.


def test_autocor_is_calibrated_on_noise(hotspot_adata):
    rng = np.random.default_rng(8)
    noise = rng.poisson(2.0, size=hotspot_adata.shape)
    hotspot_adata.layers["counts"] = sparse.csr_matrix(noise, dtype=np.int32)
    sb.tl.hotspot_autocor(hotspot_adata, verbose=False)

    z = hotspot_adata.var["hotspot_z"]
    assert abs(z.mean()) < 0.5
    assert 0.5 < z.std() < 1.5
    assert (hotspot_adata.var["hotspot_fdr"] < 0.05).sum() <= 1


def test_autocor_signal_needs_the_graph(hotspot_adata):
    perm = np.random.default_rng(9).permutation(hotspot_adata.n_obs)
    counts = hotspot_adata.layers["counts"]
    hotspot_adata.layers["counts"] = counts[perm]
    sb.tl.hotspot_autocor(hotspot_adata, verbose=False)

    assert (hotspot_adata.var["hotspot_z"][_STRUCTURED] < 3).all()


def test_workflow_on_scanpy_neighbors(hotspot_adata):
    sc = pytest.importorskip("scanpy")
    a = ad.AnnData(
        hotspot_adata.layers["counts"].astype(np.float32),
        layers={"counts": hotspot_adata.layers["counts"]},
    )
    a.var_names = hotspot_adata.var_names
    sc.pp.normalize_total(a)
    sc.pp.log1p(a)
    sc.pp.pca(a, n_comps=10)
    sc.pp.neighbors(a, n_neighbors=15)

    sb.tl.hotspot_autocor(a, verbose=False)
    top = a.var["hotspot_z"].nlargest(5).index.tolist()
    sb.tl.hotspot_gene_cor(a, genes=top + _NOISE, verbose=False)
    sb.tl.hotspot_modules(a, min_size=3)

    assert set(top) == set(_STRUCTURED)
    assert a.var["hotspot_module"][_STRUCTURED].nunique() == 1
    assert a.var["hotspot_module"][_STRUCTURED].notna().all()


@pytest.mark.parametrize("wrap", [pd.Index, np.asarray, list])
def test_gene_cor_accepts_index_array_or_list(hotspot_adata, wrap):
    sb.tl.hotspot_autocor(hotspot_adata, verbose=False)
    sb.tl.hotspot_gene_cor(hotspot_adata, genes=wrap(_STRUCTURED), verbose=False)

    assert list(hotspot_adata.uns["hotspot"]["gene_cor"]["genes"]) == _STRUCTURED


def test_workflow_on_sparse_arrays(hotspot_adata):
    ref = _with_gene_cor(hotspot_adata.copy())
    hotspot_adata.layers["counts"] = sparse.csc_array(hotspot_adata.layers["counts"])
    hotspot_adata.obsp["distances"] = sparse.csr_array(hotspot_adata.obsp["distances"])
    a = _with_gene_cor(hotspot_adata)

    np.testing.assert_allclose(a.var["hotspot_z"], ref.var["hotspot_z"], rtol=1e-6)
    np.testing.assert_allclose(
        a.uns["hotspot"]["gene_cor"]["z"],
        ref.uns["hotspot"]["gene_cor"]["z"],
        rtol=1e-6,
    )
