"""Lazy re-exports: the sibling's own function, or an ImportError naming the extra."""

import sys

import anndata as ad
import bonsai_rs as bs
import manifolds_rs as mf
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import scbix as sb
from scbix.tl._external import EXTERNAL

try:
    import edge_rs as er
except ImportError:  # edge-rs ships for Python >= 3.11 only
    er = None

SIBLINGS = [
    ("umap", mf.umap),
    ("tsne", mf.tsne),
    ("bonsai", bs.anndata.bonsai),
    ("sanity", bs.anndata.sanity),
]
if er is not None:
    SIBLINGS += [(n, getattr(er, n)) for n in ("nebula", "edger", "edger_binomial")]


@pytest.mark.parametrize(("name", "fn"), SIBLINGS)
def test_reexport_is_the_sibling_function(name: str, fn: object) -> None:
    assert getattr(sb.tl, name) is fn


@pytest.mark.parametrize(
    ("name", "extra"),
    [
        ("umap", "manifolds"),
        ("tsne", "manifolds"),
        ("nebula", "edge"),
        ("edger", "edge"),
        ("edger_binomial", "edge"),
        ("bonsai", "bonsai"),
        ("sanity", "bonsai"),
    ],
)
def test_missing_extra_names_it(
    name: str, extra: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, EXTERNAL[name][0], None)
    with pytest.raises(ImportError, match=rf"scbix\[{extra}\]"):
        getattr(sb.tl, name)


def test_unknown_attribute() -> None:
    with pytest.raises(AttributeError, match="no_such_tool"):
        sb.tl.no_such_tool  # noqa: B018


def test_umap_writes_scanpy_slots(adata_neighbors: ad.AnnData) -> None:
    assert sb.tl.umap(adata_neighbors, n_epochs=50) is None
    assert adata_neighbors.obsm["X_umap"].shape == (adata_neighbors.n_obs, 2)
    assert "params" in adata_neighbors.uns["umap"]


def test_tsne_writes_scanpy_slots(adata_neighbors: ad.AnnData) -> None:
    out = sb.tl.tsne(adata_neighbors, perplexity=10, copy=True)
    assert out is not None
    assert out.obsm["X_tsne"].shape == (out.n_obs, 2)
    assert "params" in out.uns["tsne"]
    assert "X_tsne" not in adata_neighbors.obsm


@pytest.mark.skipif(er is None, reason="edge-rs needs Python >= 3.11")
def test_nebula_fits_genes(scdblfinder_adata: ad.AnnData) -> None:
    a = scdblfinder_adata
    a.obs["donor"] = [f"d{i % 8}" for i in range(a.n_obs)]
    a.obs["condition"] = ["ctrl" if i % 8 < 4 else "treated" for i in range(a.n_obs)]
    res = sb.tl.nebula(a, "donor", "~ condition").test(coef="condition[T.treated]")
    assert isinstance(res, pd.DataFrame)
    assert res.index.isin(a.var_names).all()


def test_sanity_and_bonsai_name_cells() -> None:
    # Pure Poisson noise leaves no gene above the signal-to-noise threshold, so
    # the first half of the genes differ between two groups of cells.
    rng = np.random.default_rng(42)
    rate = np.full((96, 40), 2.0)
    rate[:48, :20] = 12.0
    counts = sparse.csr_matrix(rng.poisson(rate).astype(np.float32))
    a = ad.AnnData(counts, layers={"counts": counts})
    a.obs_names = [f"cell_{i}" for i in range(a.n_obs)]
    a.var_names = [f"gene_{i}" for i in range(a.n_vars)]
    san = sb.tl.sanity(a)
    assert san.cell_names.equals(a.obs_names)
    tree = sb.tl.bonsai(a)
    assert tree.cell_names.equals(a.obs_names)
    assert np.asarray(tree.nodes["is_leaf"]).sum() == a.n_obs


@pytest.mark.skipif(er is None, reason="edge-rs needs Python >= 3.11")
def test_edger_binomial_counts_cells_per_sample() -> None:
    rng = np.random.default_rng(0)
    n = 600
    obs = pd.DataFrame(
        {
            "donor": rng.choice([f"d{i}" for i in range(8)], n),
            "type": rng.choice(["a", "b", "c"], n),
        }
    )
    obs["cond"] = np.where(obs["donor"].isin(["d0", "d1", "d2", "d3"]), "x", "y")
    a = ad.AnnData(X=sparse.csr_matrix((n, 2), dtype=np.float32), obs=obs)
    res = sb.tl.edger_binomial(
        a, "~ cond", sample_key="donor", groupby="type", coef="cond[T.y]"
    )
    assert list(res["feature_id"]) == ["a", "b", "c"]
    assert res["prop"].sum() == pytest.approx(1.0)


@pytest.mark.skipif(er is None, reason="edge-rs needs Python >= 3.11")
def test_edger_takes_lfc() -> None:
    rng = np.random.default_rng(1)
    counts = rng.poisson(rng.gamma(2.0, 50.0, 200), (8, 200)).astype(np.float32)
    obs = pd.DataFrame({"cond": ["x", "y"] * 4}, index=[f"s{i}" for i in range(8)])
    a = ad.AnnData(X=counts, obs=obs, layers={"sum": counts})
    res = sb.tl.edger(a, "~ cond", coef="cond[T.y]", lfc=1.0)
    assert {"log_fc", "p_value", "fdr"} <= set(res.columns)
