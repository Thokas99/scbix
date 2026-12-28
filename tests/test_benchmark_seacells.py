"""The SEACells benchmark gives every engine the same inputs and settings."""

from pathlib import Path
from runpy import run_path

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

import scbix as sb
from scbix import _scbix

_benchmark = run_path(
    Path(__file__).resolve().parents[1] / "benchmarks" / "seacells_pbmc.py"
)


@pytest.mark.native
def test_scbix_gets_the_same_neighbours_as_bixverse(tmp_path, monkeypatch) -> None:
    np.savez(
        tmp_path / "embedding.npz",
        pca=np.random.default_rng(0).normal(size=(300, 5)).astype(np.float32),
        cells=np.array([f"c{i}" for i in range(300)]),
    )
    monkeypatch.setattr(_scbix, "seacells", _scbix.seacells)  # fit_worker wraps it
    seen, real = [], sb.tl.seacells

    def spy(adata, **kwargs):
        seen.append(kwargs["seacells_params"].to_rust()["k"])
        return real(adata, **kwargs)

    monkeypatch.setattr(sb.tl, "seacells", spy)
    _benchmark["fit_worker"](tmp_path, "scbix", tmp_path / "scbix-1.json")

    assert seen == [_benchmark["NEIGHBORS"]]


def test_add_prepares_an_h5ad_like_the_pbmc_inputs(tmp_path) -> None:
    counts = sparse.csr_matrix(
        np.random.default_rng(0).poisson(1.0, (80, 50)).astype(np.float32)
    )
    adata = ad.AnnData(counts, obs={"Group": ["a", "b"] * 40})
    adata.write_h5ad(tmp_path / "sim.h5ad")

    _benchmark["add"](tmp_path, "sim", tmp_path / "sim.h5ad", "Group")

    with np.load(tmp_path / "sim" / "embedding.npz") as data:
        assert data["pca"].shape == (80, 30)
        assert data["truth"].tolist() == ["a", "b"] * 40
    assert sparse.load_npz(tmp_path / "sim" / "counts.npz").shape == (80, 50)


def test_quality_scores_metacells() -> None:
    x = np.array([[0.0], [2.0], [10.0], [10.0]])
    scores = _benchmark["quality"](
        x, np.array([0, 0, 1, 1]), np.array(["a", "b", "c", "c"])
    )

    assert scores == {"compactness": 0.5, "purity": 0.75}
