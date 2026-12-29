"""Focused CLI and metric tests for the kNN benchmark runner."""

import json
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
from click.testing import CliRunner
from packaging.version import Version

_benchmark = run_path(Path(__file__).resolve().parents[1] / "benchmarks" / "knn.py")
main = _benchmark["main"]
neighbor_distances = _benchmark["neighbor_distances"]
exact_neighbors = _benchmark["exact_neighbors"]
distance_ratio_summary = _benchmark["distance_ratio_summary"]
tie_aware_recall = _benchmark["tie_aware_recall"]


def test_click_help_and_validation() -> None:
    runner = CliRunner()
    help_result = runner.invoke(main, ["--help"])
    assert help_result.exit_code == 0
    assert "--n-cells" in help_result.output
    assert "--n-neighbors" in help_result.output
    assert "--gpu-driver" in help_result.output

    invalid_k = runner.invoke(main, ["sklearn", "--cells", "4", "--k", "3"])
    assert invalid_k.exit_code == 2
    assert "Require k <= cells - 2" in invalid_k.output

    conflicting_input = runner.invoke(
        main, ["sklearn", "--input", "embedding.h5ad", "--synthetic"]
    )
    assert conflicting_input.exit_code == 2
    assert "Choose either --input or --synthetic" in conflicting_input.output


def test_cli_limits_late_loaded_threadpools() -> None:
    pytest.importorskip("ann_search")
    scanpy = pytest.importorskip("scanpy")
    if Version(scanpy.__version__) < Version("1.13"):
        pytest.skip(
            "benchmarks/knn.py needs scanpy >= 1.13 for sc.pp.neighbors(use=...)"
        )
    result = CliRunner().invoke(
        main,
        [
            "sklearn",
            "--synthetic",
            "--cells",
            "64",
            "--k",
            "5",
            "--queries",
            "64",
            "--threads",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    record = json.loads(result.output)
    assert record["query_count"] == 64
    threadpools = record["threadpools"]
    assert threadpools
    assert all(pool["num_threads"] == 1 for pool in threadpools)


def test_exact_neighbors_search_sampled_queries() -> None:
    pytest.importorskip("sklearn")
    x = np.array([[0, 0], [1, 0], [0, 2]], dtype=np.float32)
    result = exact_neighbors(x, x[:1], k=1, metric="euclidean", threads=1)
    assert result.shape == (1, 2)
    assert set(result[0]) == {0, 1}


def test_neighbor_distances_use_original_euclidean_and_cosine_metrics() -> None:
    x = np.array([[0, 0], [1, 0], [0, 2]], dtype=np.float32)
    euclidean = neighbor_distances(
        x, x[:1], np.array([[1, 2]], dtype=np.intp), "euclidean"
    )
    np.testing.assert_allclose(euclidean, [[1, 2]])

    x = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    cosine = neighbor_distances(x, x[:1], np.array([[1, 2]], dtype=np.intp), "cosine")
    np.testing.assert_allclose(cosine, [[1, 2]])

    zero = np.zeros((2, 2), dtype=np.float32)
    zero[1, 0] = 1
    zero_query = neighbor_distances(
        zero, zero[:1], np.array([[1]], dtype=np.intp), "cosine"
    )
    np.testing.assert_allclose(zero_query, [[1]])


def test_distance_ratio_mean_median_and_zero_denominator() -> None:
    estimated = np.array([[2, 2], [1, 1]], dtype=np.float32)
    exact = np.array([[1, 1], [1, 1]], dtype=np.float32)
    assert distance_ratio_summary(estimated, exact) == (1.5, 1.5, 0)

    estimated = np.array([[0, 0], [1, 1]], dtype=np.float32)
    exact = np.zeros((2, 2), dtype=np.float32)
    assert distance_ratio_summary(estimated, exact) == (None, None, 1)


def test_recall_accepts_tied_boundary_distances() -> None:
    candidates = [np.array([2.0000005, 1.0, 2.1], dtype=np.float32)]
    exact = np.array([[1.0, 2.0]], dtype=np.float32)
    assert tie_aware_recall(candidates, exact, k=2) == 1.0
