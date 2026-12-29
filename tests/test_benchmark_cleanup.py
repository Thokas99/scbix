"""A benchmark run reports its failures and leaves no scratch data behind."""

import os
import subprocess
import sys
from pathlib import Path
from runpy import run_path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(sys.platform != "linux", reason="pins CPUs with taskset")
def test_seacells_run_exits_non_zero_when_a_fit_fails(tmp_path) -> None:
    run = run_path(ROOT / "benchmarks" / "seacells_pbmc.py")["run"]
    (tmp_path / "d").mkdir()

    # the second run meets the saved failure and must still report it
    for _ in range(2):
        with pytest.raises(SystemExit, match="failed"):
            run(tmp_path, 1, ["d"], ["SEACells"], "false", 30, 1)


@pytest.mark.native
def test_wilcoxon_benchmark_removes_its_scratch_folder(tmp_path) -> None:
    for module in ("click", "illico", "psutil", "scanpy"):
        pytest.importorskip(module)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.wilcoxon_dge",
            "--cells",
            "200",
            "--genes",
            "50",
            "--repeat",
            "1",
            "--variant",
            "scbix",
            "--path",
            "rest",
            "--max-background",
            "1000",
        ],
        cwd=ROOT,
        env={**os.environ, "TMPDIR": str(tmp_path)},
        check=True,
        capture_output=True,
    )

    assert not list(tmp_path.glob("wilcoxon_bench_*"))
