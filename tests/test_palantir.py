"""Palantir on embedding-only AnnData, and palantir's own functions on its output."""

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from beartype.roar import BeartypeCallHintParamViolation

import scbix as sb
from scbix.tl import KnnParams, PalantirParams

pytestmark = pytest.mark.native


@pytest.fixture
def cells():
    """A stem segment that splits into two branches, 150 cells in a 3-D embedding."""
    rng = np.random.default_rng(7)
    t = np.linspace(0, 1, 50)
    stem = np.c_[t, np.zeros(50), np.zeros(50)]
    up = np.c_[1 + t, t, np.zeros(50)]
    down = np.c_[1 + t, -t, np.zeros(50)]
    embedding = np.vstack([stem, up, down]) + rng.normal(scale=0.02, size=(150, 3))
    cells = ad.AnnData(shape=(150, 5))
    cells.obs_names = [f"c{i}" for i in range(150)]
    cells.obsm["X_pca"] = embedding.astype(np.float32)
    cells.obsm["X_umap"] = embedding[:, :2].astype(np.float32)
    return cells


TIPS = ["c99", "c149"]
# 601-cell, 20-PC subsample of palantir's marrow sample; see fixtures/README.md.
MARROW = Path(__file__).parent / "fixtures" / "marrow_pca_subsample.npz"
MARROW_START = "Run5_164698952452459"


@pytest.fixture
def params():
    return PalantirParams(
        num_waypoints=60, geodesic_knn=15, knn=KnnParams(k=10, knn_method="exhaustive")
    )


def test_parameter_defaults_match_bixverse():
    bixverse_params = pytest.importorskip("bixverse.params")
    expected = bixverse_params.PalantirParams()

    got = PalantirParams().to_rust()
    for name in ("n_dcs", "num_waypoints", "branch_prob_threshold", "knn", "k"):
        assert got[name] == getattr(expected, name)
    assert got["use_early_cell_as_start"] is expected.use_early_cell_as_start


def test_writes_palantir_keys(cells, params):
    sb.tl.palantir(cells, "c0", terminal_states=TIPS, palantir_params=params)

    pt = cells.obs["palantir_pseudotime"]
    assert pt.min() >= 0
    assert pt.max() == pytest.approx(1)
    fates = cells.obsm["palantir_fate_probabilities"]
    assert list(fates.index) == list(cells.obs_names)
    assert list(fates.columns) == TIPS
    assert (fates.sum(axis=1) <= 1 + 1e-5).all()
    assert set(cells.uns["palantir_waypoints"]) <= set(cells.obs_names)
    assert cells.uns["palantir_start_cell"] == "c0"
    assert np.isfinite(cells.obs["palantir_entropy"]).all()


def test_h5ad_round_trip(cells, params, tmp_path):
    sb.tl.palantir(cells, "c0", terminal_states=TIPS, palantir_params=params)
    cells.write_h5ad(tmp_path / "p.h5ad")
    back = ad.read_h5ad(tmp_path / "p.h5ad")

    got = back.obsm["palantir_fate_probabilities"]
    want = cells.obsm["palantir_fate_probabilities"]
    assert isinstance(got, pd.DataFrame) and isinstance(want, pd.DataFrame)
    assert list(got.columns) == list(want.columns)
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy())
    assert list(back.uns["palantir_waypoints"]) == list(cells.uns["palantir_waypoints"])
    assert back.uns["palantir_start_cell"] == cells.uns["palantir_start_cell"] == "c0"


def test_detects_terminal_states_when_none_given():
    data = np.load(MARROW)
    cells = ad.AnnData(shape=(len(data["pca"]), 1))
    cells.obs_names = data["obs_names"]
    cells.obsm["X_pca"] = data["pca"]
    # Detection is sensitive to n_dcs: the default 10 finds none on this subsample.
    params = PalantirParams(num_waypoints=300, n_dcs=4, knn=KnnParams(k=30))

    sb.tl.palantir(cells, MARROW_START, palantir_params=params, seed=3)

    fates = cells.obsm["palantir_fate_probabilities"]
    assert isinstance(fates, pd.DataFrame)
    assert fates.shape[1] >= 2
    assert set(fates.columns) <= set(cells.obs_names)


def test_copy_leaves_input_untouched(cells, params):
    out = sb.tl.palantir(
        cells, "c0", terminal_states=TIPS, palantir_params=params, copy=True
    )

    assert out is not None
    assert "palantir_pseudotime" in out.obs
    assert "palantir_pseudotime" not in cells.obs


def test_rejects_unknown_cell(cells, params):
    with pytest.raises(ValueError, match=r"missing from adata\.obs_names"):
        sb.tl.palantir(cells, "nope", palantir_params=params)


def test_rejects_bad_params():
    with pytest.raises(ValueError):
        PalantirParams(branch_prob_threshold=2.0)
    with pytest.raises(BeartypeCallHintParamViolation):
        PalantirParams(num_waypoints="many")  # ty: ignore[invalid-argument-type]


def test_palantir_functions_run_on_output(cells, params):
    pytest.importorskip("palantir")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import palantir

    sb.tl.palantir(cells, "c0", terminal_states=TIPS, palantir_params=params)
    terminal = list(cells.obsm["palantir_fate_probabilities"].columns)

    palantir.presults.select_branch_cells(cells)
    assert list(cells.obsm["branch_masks"].columns) == terminal
    palantir.plot.plot_branch_selection(cells)
    palantir.plot.plot_terminal_state_probs(cells, terminal)
    palantir.plot.plot_palantir_results(cells)
    plt.close("all")
