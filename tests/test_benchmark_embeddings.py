"""The quality score of the UMAP/tSNE benchmark."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("psutil")

_benchmark = run_path(
    Path(__file__).resolve().parents[1] / "benchmarks" / "embeddings.py"
)


def test_knn_preservation_is_one_for_the_same_points_and_low_for_noise() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 2))
    preservation = _benchmark["knn_preservation"]

    assert preservation(x, x.copy(), sample=100) == 1.0
    assert preservation(x, rng.normal(size=(500, 2)), sample=100) < 0.2
