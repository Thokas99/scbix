"""Regression tests for the benchmark runner."""

import json
import subprocess
from threading import Event
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner
from numpy.typing import NDArray

from benchmarks import knn


def test_vram_peak_is_unavailable_after_sampling_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failed = Event()
    reads = iter(["10", "20"])

    def read_memory(cmd: list[str], *, text: bool) -> str:
        value = next(reads, None)
        if value is None:
            failed.set()
            raise subprocess.CalledProcessError(1, cmd)
        return value

    def run(_args: SimpleNamespace, _embedding: NDArray[np.float32]) -> dict[str, Any]:
        assert failed.wait(5), "VRAM sampler did not reach the failing read"
        return {
            "recall_at_k": 1.0,
            "peak_rss_mib": knn.peak_process_rss_mib() + 1,
        }

    monkeypatch.setattr(subprocess, "check_output", read_memory)
    monkeypatch.setattr(knn, "run", run)
    result = CliRunner().invoke(
        knn.main, ["sklearn", "--synthetic", "--gpu-memory", "0"]
    )
    assert result.exit_code == 0, result.output

    record = json.loads(result.output)
    assert record["recall_at_k"] == 1.0
    assert record["gpu_vram_baseline_mib"] == 10
    assert record["gpu_vram_peak_mib"] is None
