#!/usr/bin/env python3
"""
Run kNN benchmarks for multiple sizes and methods, one at a time with memory limits.
"""

import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

# Benchmark configuration
SIZES = [10000, 50000, 100000]
# Non-exhaustive CPU methods (run at all sizes)
METHODS_CPU = [
    "pynndescent",
    "HnswIndex",
    "KmknnIndex",
    "IvfIndex",
    "PipnnIndex",
    "NNDescentIndex",
]
# Exhaustive CPU methods (only at 10k)
METHODS_CPU_EXHAUSTIVE = [
    "sklearn",
    "ExhaustiveIndex",
]
# GPU methods (run at all sizes, GPU available)
METHODS_GPU = [
    "CagraGpuIndex",
    "IvfGpuIndex",
    "PipnnGpuIndex",
]
# Exhaustive GPU methods (only at 10k)
METHODS_GPU_EXHAUSTIVE = [
    "ExhaustiveGpuIndex",
]
METRICS = ["euclidean", "cosine"]
THREADS = 4
QUERIES = 512
K = 15
SEED = 42
TIMEOUT = 300  # seconds per benchmark
MEMORY_LIMIT_GB = 4
OUTPUT_FILE = Path("benchmarks/results/knn-new.jsonl")

# GPU memory path for AMD
GPU_MEMORY_PATH = "/sys/class/drm/card1/device/mem_info_vram_used"
GPU_DEVICE = "AMD Radeon 860M"

# Check GPU availability
try:
    import ann_search

    GPU_AVAILABLE = ann_search.gpu_available()
except Exception:
    GPU_AVAILABLE = False


def set_memory_limit(gb: int):
    """Set process memory limit in GB."""
    _soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    new_soft = gb * 1024**3
    if hard != -1 and new_soft > hard:
        new_soft = hard
    resource.setrlimit(resource.RLIMIT_AS, (new_soft, hard))


def run_benchmark(method: str, metric: str, cells: int, synthetic: bool) -> dict | None:
    """Run a single benchmark and return result dict, or None on failure."""
    cmd = [
        sys.executable,
        "benchmarks/knn.py",
        method,
        "--metric",
        metric,
        "--cells",
        str(cells),
        "--threads",
        str(THREADS),
        "--queries",
        str(QUERIES),
        "--k",
        str(K),
        "--seed",
        str(SEED),
        "--synthetic",
    ]

    if method in METHODS_GPU + METHODS_GPU_EXHAUSTIVE:
        if GPU_AVAILABLE and os.path.exists(GPU_MEMORY_PATH):
            cmd.extend(["--gpu-memory", GPU_MEMORY_PATH])
            cmd.extend(["--device", GPU_DEVICE])
        else:
            print(f"  Skipping {method}: GPU not available")
            return {
                "skipped": True,
                "reason": "GPU not available",
                "method": method,
                "metric": metric,
                "cells": cells,
            }

    env = os.environ.copy()
    env.update(
        {
            "OPENBLAS_NUM_THREADS": str(THREADS),
            "OMP_NUM_THREADS": str(THREADS),
            "NUMBA_NUM_THREADS": str(THREADS),
        }
    )

    print(f"  Running: {' '.join(cmd)}")
    start = time.time()

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
            env=env,
        )
        elapsed = time.time() - start

        if result.returncode != 0:
            error_msg = result.stderr.strip() or result.stdout.strip()
            print(f"  FAILED ({elapsed:.1f}s): {error_msg[:200]}")
            return {
                "error": True,
                "method": method,
                "metric": metric,
                "cells": cells,
                "error_msg": error_msg,
                "elapsed_s": elapsed,
            }

        # Parse JSON output
        output = result.stdout.strip()
        if output:
            data = json.loads(output)
            data["elapsed_s"] = elapsed
            graph_s = data.get("graph_s", "N/A")
            recall_k = data.get("recall_at_k", "N/A")
            print(f"  OK ({elapsed:.1f}s): graph={graph_s:.3f}s, recall={recall_k:.4f}")
            return data
        else:
            print("  NO OUTPUT")
            return {
                "error": True,
                "method": method,
                "metric": metric,
                "cells": cells,
                "error_msg": "No output",
                "elapsed_s": elapsed,
            }

    except subprocess.TimeoutExpired:
        print(f"  TIMEOUT ({TIMEOUT}s)")
        return {
            "error": True,
            "method": method,
            "metric": metric,
            "cells": cells,
            "error_msg": f"Timeout after {TIMEOUT}s",
            "elapsed_s": TIMEOUT,
        }
    except MemoryError:
        print("  OOM")
        return {
            "error": True,
            "method": method,
            "metric": metric,
            "cells": cells,
            "error_msg": "MemoryError",
            "elapsed_s": time.time() - start,
        }
    except Exception as e:
        print(f"  ERROR: {type(e).__name__}: {e}")
        return {
            "error": True,
            "method": method,
            "metric": metric,
            "cells": cells,
            "error_msg": f"{type(e).__name__}: {e}",
            "elapsed_s": time.time() - start,
        }


def main():
    # Ensure output directory exists
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Load existing results to avoid re-running
    existing = set()
    if OUTPUT_FILE.exists():
        with open(OUTPUT_FILE) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    method = r.get("method")
                    metric = r.get("metric")
                    cells = r.get("cells")
                    synthetic = r.get("synthetic", False)
                    key = (method, metric, cells, synthetic)
                    existing.add(key)
                except Exception:
                    pass

    print(f"Loaded {len(existing)} existing results")
    print(f"GPU available: {GPU_AVAILABLE}")
    print(f"Memory limit: {MEMORY_LIMIT_GB} GB")
    print(f"Timeout per run: {TIMEOUT}s")
    print()

    # Set memory limit for this process
    set_memory_limit(MEMORY_LIMIT_GB)

    total_runs = 0
    successful = 0
    failed = 0
    skipped = 0

    for cells in SIZES:
        print(f"\n{'=' * 60}")
        print(f"SIZE: {cells} cells (synthetic)")
        print(f"{'=' * 60}")

        # Test memory with a quick allocation
        try:
            import numpy as np

            test_arr = np.empty((cells, 30), dtype=np.float32)
            del test_arr
            print("  Memory allocation test: OK")
        except MemoryError:
            print(f"  Memory allocation test: FAILED - skipping size {cells}")
            continue

        for metric in METRICS:
            print(f"\n  Metric: {metric}")

            # CPU non-exhaustive methods (all sizes)
            for method in METHODS_CPU:
                key = (method, metric, cells, True)
                if key in existing:
                    print(f"  {method}: already done, skipping")
                    skipped += 1
                    continue

                total_runs += 1
                result = run_benchmark(method, metric, cells, True)
                if result is None:
                    continue

                if result.get("skipped"):
                    skipped += 1
                elif result.get("error"):
                    failed += 1
                else:
                    successful += 1

                # Write immediately
                with open(OUTPUT_FILE, "a") as f:
                    f.write(json.dumps(result) + "\n")

            # CPU exhaustive methods (only at 10k)
            if cells <= 10000:
                for method in METHODS_CPU_EXHAUSTIVE:
                    key = (method, metric, cells, True)
                    if key in existing:
                        print(f"  {method}: already done, skipping")
                        skipped += 1
                        continue

                    total_runs += 1
                    result = run_benchmark(method, metric, cells, True)
                    if result is None:
                        continue

                    if result.get("skipped"):
                        skipped += 1
                    elif result.get("error"):
                        failed += 1
                    else:
                        successful += 1

                    with open(OUTPUT_FILE, "a") as f:
                        f.write(json.dumps(result) + "\n")
            else:
                for method in METHODS_CPU_EXHAUSTIVE:
                    print(f"  {method}: skipped (exhaustive, only at 10k)")

            # GPU methods
            if GPU_AVAILABLE:
                for method in METHODS_GPU:
                    key = (method, metric, cells, True)
                    if key in existing:
                        print(f"  {method}: already done, skipping")
                        skipped += 1
                        continue

                    total_runs += 1
                    result = run_benchmark(method, metric, cells, True)
                    if result is None:
                        continue

                    if result.get("skipped"):
                        skipped += 1
                    elif result.get("error"):
                        failed += 1
                    else:
                        successful += 1

                    with open(OUTPUT_FILE, "a") as f:
                        f.write(json.dumps(result) + "\n")

                # GPU exhaustive methods (only at 10k)
                if cells <= 10000:
                    for method in METHODS_GPU_EXHAUSTIVE:
                        key = (method, metric, cells, True)
                        if key in existing:
                            print(f"  {method}: already done, skipping")
                            skipped += 1
                            continue

                        total_runs += 1
                        result = run_benchmark(method, metric, cells, True)
                        if result is None:
                            continue

                        if result.get("skipped"):
                            skipped += 1
                        elif result.get("error"):
                            failed += 1
                        else:
                            successful += 1

                        with open(OUTPUT_FILE, "a") as f:
                            f.write(json.dumps(result) + "\n")
                else:
                    for method in METHODS_GPU_EXHAUSTIVE:
                        print(f"  {method}: skipped (exhaustive, only at 10k)")

    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(f"Total attempted: {total_runs}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Skipped (already done): {skipped}")
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
