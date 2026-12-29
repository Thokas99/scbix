"""Milo neighbourhoods, DA, grouping and MiloDE: behaviour and edge-rs parity."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import scbix as sb

pytestmark = pytest.mark.native

N_SAMPLES = 6
GENES = 60


@pytest.fixture(scope="module")
def adata() -> ad.AnnData:
    """Six samples, three per condition, with 10 genes up in condition 1."""
    rng = np.random.default_rng(0)
    n = 1200
    samples = np.repeat([f"s{i}" for i in range(N_SAMPLES)], n // N_SAMPLES)
    cond = np.array([int(s[1:]) % 2 for s in samples])
    emb = rng.normal(size=(n, 5))
    emb[:, 0] += 2 * cond * (emb[:, 1] > 0)
    mu = rng.gamma(2, 2, size=GENES)
    boost = 1 + 0.8 * cond[:, None] * (np.arange(GENES) < 10)[None, :]
    counts = sparse.csr_matrix(rng.poisson(mu[None, :] * boost).astype(np.float32))
    a = ad.AnnData(
        sparse.csr_matrix(np.zeros_like(counts.toarray())),
        obs=pd.DataFrame({"sample": samples}, index=[f"c{i}" for i in range(n)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(GENES)]),
    )
    a.layers["counts"] = counts
    # Cell-cell kNN graph from the embedding, built without scanpy.
    d = ((emb[:, None, :] - emb[None, :, :]) ** 2).sum(-1)
    nn = np.argsort(d, axis=1)[:, 1:16]
    a.obsp["distances"] = sparse.csr_matrix(
        (np.ones(nn.size), (np.repeat(np.arange(n), 15), nn.ravel())), shape=(n, n)
    )
    return a


@pytest.fixture
def design() -> pd.DataFrame:
    return pd.DataFrame(
        {"intercept": 1.0, "cond": [float(i % 2) for i in range(N_SAMPLES)]},
        index=[f"s{i}" for i in range(N_SAMPLES)],
    )


@pytest.fixture
def milo(adata, design) -> ad.AnnData:
    a = adata.copy()
    sb.tl.milo_nhoods(a, sample_key="sample", filter_redundant=True)
    sb.tl.milo_da(a, design=design, coef="cond")
    sb.tl.milo_group_nhoods(a)
    return a


def test_nhood_orders_and_redundancy_keep_ids(adata):
    first = sb.tl.milo_nhoods(adata, sample_key="sample", order=1, copy=True)
    second = sb.tl.milo_nhoods(
        adata, sample_key="sample", order=2, filter_redundant=True, copy=True
    )
    m1, m2 = first.obsm["milo"], second.obsm["milo"]
    assert m1.shape == m2.shape
    assert (m2.sum(axis=0) >= m1.sum(axis=0)).all() and m2.nnz > m1.nnz
    assert (
        np.asarray(second.uns["milo"]["sample_counts"]).sum(axis=1) == m2.sum(axis=0).A1
    ).all()
    sel = np.asarray(second.uns["milo"]["selected"])
    assert 0 < len(sel) < m2.shape[1] and (np.diff(sel) > 0).all()
    assert first.uns["milo"]["selected"] is None


def test_da_matches_edge_rs(milo, design):
    edge_rs = pytest.importorskip("edge_rs")
    st = milo.uns["milo"]
    ref = edge_rs.run_edger_ql(
        np.asarray(st["sample_counts"]), design.to_numpy(), coef=1, filter=False
    )
    da = st["da"]
    np.testing.assert_allclose(da["log_fc"], ref["log_fc"], rtol=1e-9)
    np.testing.assert_allclose(da["p_val"], ref["p_value"], rtol=1e-8)
    assert ((da["spatial_fdr"] >= 0) & (da["spatial_fdr"] <= 1)).all()


def test_group_de_matches_edge_rs(milo, design):
    edge_rs = pytest.importorskip("edge_rs")
    sb.tl.milo_group_de(milo, group=0, design=design, coef="cond")
    tab = milo.uns["milo"]["group_de"]["0"]
    members = np.flatnonzero(milo.uns["milo"]["nhood_groups"]["group"] == 0)
    cells = pd.Series(
        milo.obsm["milo"][:, members].sum(axis=1).A1 > 0, index=milo.obs_names
    )
    counts = milo.layers["counts"]
    pb = np.stack(
        [
            np.asarray(
                counts[((milo.obs["sample"] == s) & cells).to_numpy()].sum(axis=0)
            ).ravel()
            for s in design.index
        ]
    )
    ref = edge_rs.run_edger_ql(
        pb.T, design.to_numpy(), coef=1, feature_ids=list(milo.var_names)
    )
    # Upstream filters after dispersion estimation, so it may keep extra genes.
    assert set(ref["feature_id"]) <= set(tab["gene"])
    got = tab.set_index("gene").loc[ref["feature_id"]]
    np.testing.assert_allclose(got["log_fc"], ref["log_fc"], rtol=1e-9)
    np.testing.assert_allclose(got["p_val"], ref["p_value"], rtol=1e-6)
    assert tab["fdr"].between(0, 1).all()


def test_de_layer_sparse_and_statuses(milo, design):
    sb.tl.milo_de(milo, design=design, coef="cond", layer="counts")
    st = milo.uns["milo"]
    assert set(st["de"]["nhood"]) <= set(st["de_nhoods"].index)
    assert set(st["de_nhoods"].index) == set(st["selected"])
    assert st["de"]["gene"].isin(milo.var_names).all()
    assert sparse.issparse(milo.layers["counts"])
    top = st["de"].query("spatial_fdr < 0.01")["gene"].str[1:].astype(int)
    assert (top < 10).mean() > 0.8


def test_group_markers_paired(milo):
    sb.tl.milo_group_markers(milo, group=0, baseline=1)
    tab = milo.uns["milo"]["group_markers"]["0_vs_1"]
    assert len(tab) > 0 and tab["fdr"].between(0, 1).all()
    assert tab.attrs["sample_ids"]


def test_errors(milo, adata, design):
    with pytest.raises(ValueError, match="run milo_nhoods"):
        sb.tl.milo_da(adata.copy(), design=design, coef="cond")
    with pytest.raises(ValueError, match="exactly one"):
        sb.tl.milo_da(milo, design=design)
    with pytest.raises(ValueError, match="design row"):
        sb.tl.milo_de(milo, design=design.iloc[:4], coef="cond")
    with pytest.raises(ValueError, match="sample_key"):
        sb.tl.milo_nhoods(adata.copy(), sample_key="nope")
    with pytest.raises(ValueError):
        sb.tl.milo_group_markers(milo, group=99)
    bad = milo.copy()
    bad.layers["counts"] = sparse.csr_matrix(bad.layers["counts"].toarray() + 0.5)
    with pytest.raises(ValueError):
        sb.tl.milo_de(bad, design=design, coef="cond")
    confounded = design.assign(cond2=design["cond"])
    with pytest.raises(ValueError):
        sb.tl.milo_group_de(milo, group=0, design=confounded, coef="cond")


def test_insufficient_replication(milo, design):
    one_sample = design.iloc[:2]
    with pytest.raises(ValueError):
        sb.tl.milo_group_de(milo, group=0, design=one_sample, coef="cond")
