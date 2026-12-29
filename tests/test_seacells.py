"""CPU SEACells on embedding-only AnnData."""

from dataclasses import asdict

import anndata as ad
import numpy as np
import pytest
from beartype.roar import BeartypeCallHintParamViolation

import scbix as sb
from scbix.tl import KnnParams, SeacellsParams

pytestmark = pytest.mark.native


@pytest.fixture
def cells():
    rng = np.random.default_rng(19)
    embedding = rng.normal(size=(96, 4)).astype(np.float32)
    cells = ad.AnnData(shape=(len(embedding), 5))
    cells.obsm["X_pca"] = embedding
    return cells


def test_parameter_defaults_match_bixverse(bixverse):
    bixverse_params = bixverse.params

    assert SeacellsParams(n_sea_cells=8).to_rust() == asdict(
        bixverse_params.SeacellsParams(n_sea_cells=8)
    )


@pytest.mark.parametrize(
    "method", ["kmknn", "exhaustive", "hnsw", "annoy", "nndescent", "pipnn", "ivf"]
)
def test_knn_methods(cells, method):
    assert (
        sb.tl.seacells(
            cells,
            seacells_params=SeacellsParams(
                n_sea_cells=8, knn=KnnParams(knn_method=method)
            ),
        )
        is None
    )
    assert cells.X is None
    labels = cells.obs["seacells"]
    info = cells.uns["seacells"]
    assert labels.dtype.name == "category"
    assert labels.notna().all()
    assert info["params"]["knn_method"] == method
    assert info["n_metacells_requested"] == 8
    assert info["n_metacells_realized"] == labels.nunique()
    assert info["n_metacells_realized"] <= 8
    np.testing.assert_array_equal(info["labels"], labels.cat.categories)
    assert len(info["archetype_obs_names"]) == labels.nunique()
    assert set(info["archetype_obs_names"]) <= set(cells.obs_names)
    assert len(set(info["archetype_obs_names"])) == labels.nunique()


def test_reproducibility_and_coercion(cells):
    pca = cells.obsm["X_pca"]
    wider = np.zeros((len(pca), 8), dtype=np.float64)
    wider[:, ::2] = pca
    cells.obsm["X_pca_harmony"] = wider[:, ::2]
    assert not cells.obsm["X_pca_harmony"].flags.c_contiguous
    sb.tl.seacells(cells, seacells_params=SeacellsParams(n_sea_cells=8), seed=9)
    sb.tl.seacells(
        cells,
        seacells_params=SeacellsParams(n_sea_cells=8),
        seed=9,
        use_rep="X_pca_harmony",
        key_added="harmony",
    )
    np.testing.assert_array_equal(cells.obs["seacells"], cells.obs["harmony"])
    for key in ["rss", "archetype_obs_names"]:
        np.testing.assert_array_equal(
            cells.uns["seacells"][key], cells.uns["harmony"][key]
        )
    assert cells.uns["seacells"]["params"]["k"] == 25


def test_convergence_and_h5ad(cells, tmp_path):
    sb.tl.seacells(cells, seacells_params=SeacellsParams(n_sea_cells=8, max_iter=10))
    info = cells.uns["seacells"]
    assert info["n_iter"] == len(info["rss"]) - 1 == 10
    rss = info["rss"]
    assert not info["converged"]
    target = tmp_path / "seacells.h5ad"
    cells.write_h5ad(target)
    reloaded = ad.read_h5ad(target)
    assert reloaded.X is None
    assert reloaded.obs["seacells"].equals(cells.obs["seacells"])
    np.testing.assert_array_equal(reloaded.uns["seacells"]["rss"], rss)
    np.testing.assert_array_equal(
        reloaded.uns["seacells"]["archetype_obs_names"], info["archetype_obs_names"]
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_sea_cells": 0}, "n_sea_cells"),
        ({"n_sea_cells": 97}, "n_sea_cells"),
        ({"k": 96}, "k"),
        ({"k": 0}, "k"),
        ({"max_iter": 9}, "max_iter"),
        ({"seed": -1}, "seed"),
        ({"knn_method": "cagra"}, "knn_method"),
        ({"use_rep": "missing"}, "missing"),
        ({"key_added": "a/b"}, "key_added"),
        ({"key_added": "_index"}, "key_added"),
    ],
)
def test_invalid_parameters(cells, kwargs, message):
    with pytest.raises(
        (TypeError, ValueError, BeartypeCallHintParamViolation), match=message
    ):
        kwargs = kwargs.copy()
        knn = KnnParams(
            **{k: kwargs.pop(k) for k in ("k", "knn_method") if k in kwargs}
        )
        params = SeacellsParams(
            n_sea_cells=kwargs.pop("n_sea_cells", 8),
            max_iter=kwargs.pop("max_iter", 100),
            knn=knn,
        )
        sb.tl.seacells(cells, seacells_params=params, **kwargs)
    assert "seacells" not in cells.obs and "seacells" not in cells.uns


@pytest.mark.parametrize("value", [np.nan, np.inf, 0.0])
def test_invalid_embeddings(cells, value):
    cells.obsm["X_pca"][:] = value
    with pytest.raises(ValueError, match=r"finite|bandwidth"):
        sb.tl.seacells(cells, seacells_params=SeacellsParams(n_sea_cells=8))


def test_view_and_existing_output(cells):
    view = cells[:80]
    with pytest.raises(ValueError, match="view"):
        sb.tl.seacells(view, seacells_params=SeacellsParams(n_sea_cells=8))
    assert view.is_view
    cells.uns["seacells"] = "existing data"
    params = SeacellsParams(n_sea_cells=8)
    copied = sb.tl.seacells(cells, seacells_params=params, copy=True)
    assert copied is not None
    assert "seacells" in copied.obs and "seacells" not in cells.obs
    assert cells.uns["seacells"] == "existing data"
    sb.tl.seacells(cells, seacells_params=params)
    assert cells.uns["seacells"]["params"]["k"] == 25


def test_wrapper_matches_bixverse_wheel(bixverse, cells, tmp_path):
    """Wrapper consistency, not validation.

    Both sides run the same bixverse-sc engine, so this checks scbix's parameter
    handling and AnnData plumbing only. It says nothing about agreement with the
    original SEACells.
    """
    bv = bixverse
    pl = pytest.importorskip("polars")
    sparse = pytest.importorskip("scipy.sparse")
    n = cells.n_obs
    store = bv.io.load_csr(
        tmp_path / "reference",
        sparse.csr_matrix(np.ones((n, 2), dtype=np.uint32)),
        pl.DataFrame({"cell_id": cells.obs_names.tolist()}),
        pl.DataFrame({"gene_id": ["g0", "g1"]}),
        qc=bv.params.MinQualityParams(min_unique_genes=0, min_lib_size=0, min_cells=0),
        verbose=False,
    )
    params = bv.params.SeacellsParams(n_sea_cells=8, k=25, knn_method="exhaustive")
    expected = bv._bixverse.seacells(
        str(store.cells_path),
        cells.obsm["X_pca"],
        None,
        None,
        store.cells_to_keep,
        None,
        bv.params.to_rust(params),
        1e5,
        42,
        0,
    )

    sb.tl.seacells(
        cells,
        seacells_params=SeacellsParams(
            n_sea_cells=8, knn=KnnParams(k=25, knn_method="exhaustive")
        ),
    )
    info = cells.uns["seacells"]
    assert np.isfinite(info["rss"]).all()
    np.testing.assert_allclose(info["rss"], expected["rss"], rtol=1e-5)
    np.testing.assert_array_equal(
        info["archetype_obs_names"], cells.obs_names.take(expected["archetypes"])
    )
    for label, members in zip(info["labels"], expected["metacells"], strict=True):
        np.testing.assert_array_equal(
            np.flatnonzero(cells.obs["seacells"] == label), np.sort(members)
        )


def test_many_metacells_on_few_cells():
    adata = ad.AnnData(shape=(20, 0))
    adata.obsm["X_pca"] = (
        np.random.default_rng(19).normal(size=(20, 2)).astype(np.float32)
    )
    sb.tl.seacells(
        adata, seacells_params=SeacellsParams(n_sea_cells=15, knn=KnnParams(k=15))
    )
    assert len(adata.obs["seacells"]) == 20
    assert adata.uns["seacells"]["n_metacells_requested"] == 15


def test_obsm_accessor_matches_string(cells):
    acc = pytest.importorskip("anndata.acc")
    params = SeacellsParams(n_sea_cells=8)
    sb.tl.seacells(cells, seacells_params=params)
    sb.tl.seacells(
        cells, seacells_params=params, use_rep=acc.A.obsm["X_pca"], key_added="accessor"
    )
    np.testing.assert_array_equal(cells.obs["accessor"], cells.obs["seacells"])
    assert cells.uns["accessor"]["params"]["use_rep"] == "X_pca"
    with pytest.raises(ValueError, match="obsm accessor"):
        sb.tl.seacells(cells, seacells_params=params, use_rep=acc.A.varm["X_pca"])
