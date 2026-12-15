"""Measure one kNN backend per process. See the nearest-neighbour vignette."""

import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import click
import numpy as np
from numpy.typing import NDArray

METHODS = (
    "pynndescent",
    "sklearn",
    "HnswIndex",
    "KmknnIndex",
    "IvfIndex",
    "PipnnIndex",
    "NNDescentIndex",
    "ExhaustiveIndex",
    "CagraGpuIndex",
    "ExhaustiveGpuIndex",
    "IvfGpuIndex",
    "PipnnGpuIndex",
)


def embedding(args: SimpleNamespace) -> NDArray[np.float32]:
    """Prepare a shared dense, row-major representation before timing."""
    if args.synthetic:
        values = np.random.default_rng(args.seed).normal(size=(args.cells, 30))
    elif args.input:
        from anndata import read_h5ad

        values = read_h5ad(args.input).obsm[args.use_rep]
    else:
        import scanpy as sc

        adata = sc.datasets.pbmc3k()
        adata.var_names_make_unique()
        sc.pp.normalize_total(adata)
        sc.pp.log1p(adata)
        sc.pp.highly_variable_genes(adata, n_top_genes=2000)
        sc.pp.pca(adata, 30, rng=args.seed)  # ty: ignore[too-many-positional-arguments]
        values = adata.obsm["X_pca"]
    if len(values) < args.cells:
        raise ValueError(f"Requested {args.cells} cells from {len(values)} available")
    if len(values) > args.cells:
        rows = np.random.default_rng(args.seed).permutation(len(values))[: args.cells]
        values = values[rows]
    return np.ascontiguousarray(values, dtype=np.float32)


def estimator(args: SimpleNamespace, k: int) -> Any:
    """Return a fresh transformer with the shared metric and neighbour budget."""
    if args.method == "pynndescent":
        from pynndescent import PyNNDescentTransformer

        return PyNNDescentTransformer(
            n_neighbors=k,
            metric=args.metric,
            random_state=args.seed,
            n_jobs=args.threads,
        )
    if args.method == "sklearn":
        from sklearn.neighbors import KNeighborsTransformer

        return KNeighborsTransformer(
            n_neighbors=k, metric=args.metric, algorithm="brute", n_jobs=args.threads
        )
    import scbix as sb

    cls = getattr(sb.knn, args.method)
    kwargs = json.loads(args.params)
    if args.method not in {"ExhaustiveIndex", "ExhaustiveGpuIndex"}:
        kwargs.setdefault("seed", args.seed)
    return cls(n_neighbors=k, metric=args.metric, **kwargs)


def run(args: SimpleNamespace, x: NDArray[np.float32]) -> dict[str, Any]:
    """Warm up, time the requested backend and check it against sampled exact kNN."""
    import scanpy as sc
    from anndata import AnnData

    import scbix as sb

    k = args.k
    wgpu = args.method.endswith("GpuIndex")
    started = perf_counter()
    if wgpu and not sb.knn.gpu_available():
        raise click.ClickException("No WGPU adapter")

    def graph(values: NDArray[np.float32]) -> Any:
        adata = AnnData(values)
        sc.pp.neighbors(
            adata,  # ty: ignore[invalid-argument-type]
            n_neighbors=k + 1,  # ty: ignore[unknown-argument]
            use="X",
            transformer=estimator(args, k + 1),
            rng=args.seed,
        )
        return adata

    graph(x[: min(len(x), max(512, 2 * k + 2))])
    warmup_seconds = perf_counter() - started
    rows = np.sort(
        np.random.default_rng(args.seed).choice(
            len(x), min(args.queries, len(x)), replace=False
        )
    )
    queries = x[rows]
    index = estimator(args, k + 1)
    started = perf_counter()
    index.fit(x)
    if wgpu:
        # There is no public WGPU sync call. Read back one query to drain the queue.
        index.kneighbors(queries[:1])
    fit_seconds = perf_counter() - started
    started = perf_counter()
    if args.method == "pynndescent":
        index.transform(queries)
    else:
        index.kneighbors(queries)
    query_seconds = perf_counter() - started
    del index

    started = perf_counter()
    adata = graph(x)
    graph_seconds = perf_counter() - started
    distances: Any = adata.obsp["distances"]
    distances = distances.tocsr()
    exact_started = perf_counter()
    truth = exact_neighbors(x, queries, k, args.metric, args.threads)
    exact_ground_truth_seconds = perf_counter() - exact_started
    candidate_distance_rows = []
    estimated_distances = np.full((len(rows), k), np.inf, dtype=np.float32)
    exact_distances = np.empty((len(rows), k), dtype=np.float32)
    for i, (row, expected) in enumerate(zip(rows, truth, strict=True)):
        start, stop = distances.indptr[row : row + 2]
        candidates = distances.indices[start:stop]
        candidates = candidates[candidates != row]
        candidate_distances = neighbor_distances(
            x, queries[i : i + 1], candidates[None, :], args.metric
        )[0]
        order = np.argsort(candidate_distances, kind="stable")
        candidate_distances = candidate_distances[order]
        candidate_distance_rows.append(candidate_distances)
        n_observed = min(k, len(candidate_distances))
        estimated_distances[i, :n_observed] = candidate_distances[:n_observed]

        expected = expected[expected != row][:k]
        exact_distances[i] = neighbor_distances(
            x, queries[i : i + 1], expected[None, :], args.metric
        )[0]

    degrees = np.diff(distances.indptr)
    edges = distances.tocoo()
    self_edges = int(np.count_nonzero(edges.row == edges.col))
    peak_rss = peak_process_rss_mib()
    ratio_mean, ratio_median, infinite_queries = distance_ratio_summary(
        estimated_distances, exact_distances
    )
    return {
        "warmup_s": warmup_seconds,
        "fit_s": fit_seconds,
        "query_s": query_seconds,
        "fit_includes_gpu_readback": wgpu,
        "graph_s": graph_seconds,
        "exact_ground_truth_s": exact_ground_truth_seconds,
        "peak_rss_mib": peak_rss,
        "query_count": len(rows),
        "query_seed": args.seed,
        "recall_at_k": tie_aware_recall(candidate_distance_rows, exact_distances, k),
        "distance_ratio_mean": ratio_mean,
        "distance_ratio_median": ratio_median,
        "distance_ratio_infinite_queries": infinite_queries,
        "graph_degree_min_median_max": [
            int(degrees.min()),
            float(np.median(degrees)),
            int(degrees.max()),
        ],
        "stored_self_edges": self_edges,
    }


def exact_neighbors(
    x: NDArray[np.float32],
    queries: NDArray[np.float32],
    k: int,
    metric: str,
    threads: int,
) -> NDArray[np.intp]:
    """Find exact neighbors in query batches bounded to about 128 MiB."""
    from sklearn.neighbors import KNeighborsTransformer

    exact = KNeighborsTransformer(
        n_neighbors=k + 1, metric=metric, algorithm="brute", n_jobs=threads
    ).fit(x)
    truth = np.empty((len(queries), k + 1), dtype=np.intp)
    batch_size = max(1, (128 * 1024**2) // (len(x) * np.dtype(np.float64).itemsize))
    for start in range(0, len(queries), batch_size):
        stop = min(start + batch_size, len(queries))
        truth[start:stop] = exact.kneighbors(queries[start:stop], return_distance=False)
    return truth


def neighbor_distances(
    x: NDArray[np.float32],
    queries: NDArray[np.float32],
    indices: NDArray[np.intp],
    metric: str,
) -> NDArray[np.float32]:
    """Recompute backend-independent distances for a small query-neighbour batch."""
    valid = indices >= 0
    candidates = x[np.where(valid, indices, 0)]
    if metric == "euclidean":
        delta = candidates - queries[:, None, :]
        result = np.sqrt(np.einsum("qkd,qkd->qk", delta, delta))
    elif metric == "cosine":
        dot = np.einsum("qkd,qd->qk", candidates, queries)
        norms = (
            np.linalg.norm(candidates, axis=2)
            * np.linalg.norm(queries, axis=1)[:, None]
        )
        similarity = np.divide(dot, norms, out=np.zeros_like(dot), where=norms > 0)
        result = 1.0 - similarity
        np.maximum(result, 0.0, out=result)
    else:
        raise ValueError(f"Unsupported distance metric: {metric}")
    result[~valid] = np.inf
    return result


def distance_ratio_summary(
    estimated_distances: NDArray[np.float32],
    exact_distances: NDArray[np.float32],
) -> tuple[float | None, float | None, int]:
    """Summarize per-query summed distances without clipping ratios to one."""
    estimated_sums = np.sum(estimated_distances, axis=1, dtype=np.float64)
    exact_sums = np.sum(exact_distances, axis=1, dtype=np.float64)
    ratios = np.full(estimated_sums.shape, np.inf, dtype=np.float64)
    np.divide(estimated_sums, exact_sums, out=ratios, where=exact_sums > 0)
    ratios[(exact_sums == 0) & (estimated_sums == 0)] = 1.0
    mean = float(np.mean(ratios)) if np.isfinite(ratios).all() else None
    median = float(np.median(ratios))
    if not np.isfinite(median):
        median = None
    return mean, median, int(np.isinf(ratios).sum())


def tie_aware_recall(
    candidate_distance_rows: list[NDArray[np.float32]],
    exact_distances: NDArray[np.float32],
    k: int,
) -> float:
    """Count all returned candidates tied at the exact kth-distance boundary."""
    hits = 0
    for candidates, exact in zip(candidate_distance_rows, exact_distances, strict=True):
        cutoff = float(np.max(exact))
        tolerance = max(1e-7, abs(cutoff) * 1e-6)
        hits += min(k, int(np.count_nonzero(candidates <= cutoff + tolerance)))
    return hits / (len(exact_distances) * k)


def gpu_memory(source: str) -> int | None:
    """Read device-wide VRAM, or return None if the counter is unavailable."""
    try:
        if source.isdecimal():
            return (
                int(
                    subprocess.check_output(
                        [
                            "nvidia-smi",
                            "-i",
                            source,
                            "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                    ).strip()
                )
                * 1024**2
            )
        return int(Path(source).read_text())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def peak_process_rss_mib() -> float:
    """Return process high-water RSS in MiB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == "darwin" else 1024)


def cpu_model() -> str:
    """Return a readable CPU model when the platform exposes one."""
    if sys.platform == "linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", maxsplit=1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def total_ram_mib() -> int | None:
    """Return installed host RAM when sysconf exposes it."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 1024**2
    except (AttributeError, OSError, ValueError):
        return None


def nvidia_device_info(source: str | None) -> dict[str, Any]:
    """Read NVIDIA model, driver and total VRAM when a numeric GPU index is given."""
    if source is None or not source.isdecimal():
        return {}
    try:
        values = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    source,
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            .strip()
            .split(",")
        )
        name, driver, total = (value.strip() for value in values)
        return {
            "name": name,
            "driver": driver,
            "total_vram_mib": int(float(total)),
        }
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


@click.command()
@click.argument("method", type=click.Choice(METHODS))
@click.option(
    "--metric",
    type=click.Choice(("euclidean", "cosine")),
    default="euclidean",
    show_default=True,
)
@click.option("--input", "input_path", type=click.Path(path_type=Path))
@click.option("--use-rep", default="X_pca", show_default=True)
@click.option("--synthetic", is_flag=True)
@click.option(
    "--cells",
    "--n-cells",
    "cells",
    type=click.IntRange(min=4),
    default=2700,
    show_default=True,
)
@click.option(
    "--k",
    "--n-neighbors",
    "k",
    type=click.IntRange(min=2),
    default=15,
    show_default=True,
)
@click.option("--queries", type=click.IntRange(min=1), default=512, show_default=True)
@click.option("--threads", type=click.IntRange(min=1), default=4, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--params", default="{}", help="JSON ann-search estimator options")
@click.option(
    "--gpu-memory",
    "gpu_memory_source",
    help="AMD sysfs counter path or NVIDIA GPU index",
)
@click.option("--device", help="GPU description for the result record")
@click.option("--gpu-driver", help="GPU driver version when not reported by nvidia-smi")
def main(
    method: str,
    metric: str,
    input_path: Path | None,
    use_rep: str,
    synthetic: bool,
    cells: int,
    k: int,
    queries: int,
    threads: int,
    seed: int,
    params: str,
    gpu_memory_source: str | None,
    device: str | None,
    gpu_driver: str | None,
) -> None:
    """Run one benchmark and emit a machine-readable record."""
    total_started = perf_counter()

    if k + 2 > cells:
        raise click.UsageError("Require k <= cells - 2")
    if input_path is not None and synthetic:
        raise click.UsageError("Choose either --input or --synthetic")

    args = SimpleNamespace(
        method=method,
        metric=metric,
        input=input_path,
        use_rep=use_rep,
        synthetic=synthetic,
        cells=cells,
        k=k,
        queries=queries,
        threads=threads,
        seed=seed,
        params=params,
        gpu_memory=gpu_memory_source,
        device=device,
    )
    import ann_search
    from numba import set_num_threads
    from threadpoolctl import threadpool_info, threadpool_limits

    ann_search.set_num_threads(threads)
    set_num_threads(threads)
    with threadpool_limits(limits=threads):
        x = embedding(args)
    rss_baseline = peak_process_rss_mib()
    baseline = gpu_memory(gpu_memory_source) if gpu_memory_source else None
    peak = baseline

    stop = Event()

    def sample(source: str) -> None:
        nonlocal peak
        while peak is not None and not stop.wait(0.05):
            used = gpu_memory(source)
            peak = max(peak, used) if used is not None else None

    worker = None
    if baseline is not None and gpu_memory_source is not None:
        worker = Thread(target=sample, args=(gpu_memory_source,))
        worker.start()
    try:
        import_module("scanpy")
        import_module("sklearn.neighbors")
        with threadpool_limits(limits=threads):
            results = run(args, x)
            threadpools = threadpool_info()
    finally:
        stop.set()
        if worker:
            worker.join()

    results["peak_rss_baseline_mib"] = rss_baseline
    results["peak_rss_incremental_mib"] = results["peak_rss_mib"] - rss_baseline
    gpu_baseline_mib = baseline / 1024**2 if baseline is not None else None
    gpu_peak_mib = peak / 1024**2 if peak is not None else None
    gpu_info = nvidia_device_info(gpu_memory_source)
    packages = [
        "ann-search",
        "click",
        "numpy",
        "scipy",
        "scanpy",
        "scikit-learn",
        "pynndescent",
        "numba",
        "threadpoolctl",
        "scbix",
    ]
    click.echo(
        json.dumps(
            {
                **vars(args),
                **results,
                "dimensions": x.shape[1],
                "embedding_sha256": hashlib.sha256(memoryview(x)).hexdigest(),
                "gpu_vram_baseline_mib": gpu_baseline_mib,
                "gpu_vram_peak_mib": gpu_peak_mib,
                "gpu_vram_incremental_mib": (
                    gpu_peak_mib - gpu_baseline_mib
                    if gpu_peak_mib is not None and gpu_baseline_mib is not None
                    else None
                ),
                "gpu_vram_total_mib": gpu_info.get("total_vram_mib"),
                "gpu_driver": gpu_info.get("driver") or gpu_driver,
                "gpu_backend": "WGPU" if method.endswith("GpuIndex") else None,
                "device": device or gpu_info.get("name"),
                "ram_total_mib": total_ram_mib(),
                "threadpools": threadpools,
                "python": platform.python_version(),
                "os": platform.platform(),
                "cpu": cpu_model(),
                "versions": {package: version(package) for package in packages},
                "total_wall_s": perf_counter() - total_started,
            },
            default=str,
        )
    )


if __name__ == "__main__":
    main()
