"""Wilcoxon DGE benchmark: scbix vs Scanpy vs illico on simulated or real counts.

Every variant runs in a fresh process, so peak RSS and the cold call (the first
call in the process, not a cold page cache) are not shared. Thread counts are
set through each engine's own knob. scbix times include its own normalisation of
the raw counts; illico and Scanpy get log-normalised input, prepared outside
their time and reported as `normalise_s`.

The orchestrator waits for a quiet machine before each worker (background CPU,
that is every process except the benchmark, below `--max-background` cores) and
each worker has a sampler process that records the background CPU and the peak
memory (RSS, every 5 ms) while its timed calls run. The machine-wide load average
is recorded before and after but includes the benchmark's own threads. Run it
on a machine with no other heavy jobs.

    python -m benchmarks.wilcoxon_dge --cells 50000 --genes 10000 \\
        --threads 8 --repeat 5 --output results.json

`--data counts.h5ad --group-key sample` times a real matrix of raw counts in `X`
instead.

`--interleave` keeps one worker per variant alive and calls them round-robin
within each repeat, so background load on a shared machine hits every variant
alike. The background gate is then checked once per round, not per worker.
"""

import itertools
import json
import multiprocessing
import os
import platform
import subprocess
import sys
import time

import click
import psutil

# variant -> (engine, sparse layout of the input the user passes)
VARIANTS = {
    "scbix": ("scbix", "csr"),
    "scbix-csc": ("scbix", "csc"),
    "illico": ("illico", "csr"),
    "illico-csc": ("illico", "csc"),
    "scanpy": ("scanpy", "csr"),
}
PATHS = ("rest", "ref")


def simulate(n_cells: int, n_genes: int, n_groups: int, seed: int):
    """Sparse negative-binomial-like counts, unbalanced groups, marker genes."""
    import anndata as ad
    import numpy as np
    from scipy import sparse

    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.full(n_groups, 2.0))
    labels = rng.choice(n_groups, n_cells, p=weights)
    base = rng.gamma(0.3, 1.0, n_genes) * (rng.random(n_genes) < 0.6)
    depth = rng.lognormal(0.0, 0.4, n_cells)
    rate = np.outer(depth, base).astype(np.float32)
    markers = np.arange(n_genes // 20)
    rate[:, markers] *= np.where(
        labels[:, None] == markers[None, :] % n_groups, 3.0, 1.0
    )
    counts = sparse.csr_matrix(rng.poisson(rate).astype(np.float32))
    adata = ad.AnnData(counts)
    adata.obs["group"] = [f"g{g}" for g in labels]
    adata.obs["group"] = adata.obs["group"].astype("category")
    adata.layers["counts"] = counts.copy()
    return adata


def load_counts(path: str, group_key: str):
    """Raw counts from an h5ad in the layout `simulate` returns, groups as g0, g1..."""
    import anndata as ad
    from scipy import sparse

    source = ad.read_h5ad(path)
    adata = ad.AnnData(sparse.csr_matrix(source.X))
    labels = source.obs[group_key].astype("category").cat.remove_unused_categories()
    adata.obs["group"] = [f"g{c}" for c in labels.cat.codes]
    adata.obs["group"] = adata.obs["group"].astype("category")
    adata.layers["counts"] = adata.X.copy()
    return adata


def background_cores(process: psutil.Process | None = None) -> float:
    """CPU in use since the last call, in cores, without that of `process`."""
    busy = psutil.cpu_percent() / 100 * (psutil.cpu_count() or 1)
    return max(0.0, busy - process.cpu_percent() / 100) if process else busy


def busy_cores(seconds: float) -> float:
    """Machine-wide CPU in use over `seconds`, in cores."""
    background_cores()
    time.sleep(seconds)
    return background_cores()


def sample(pid: int, conn) -> None:
    """Watch `pid` until told to stop, then send its peak memory and background CPU.

    Runs in its own process: an engine that holds the GIL would starve a thread.
    """
    process = psutil.Process(pid)
    baseline = peak = process.memory_info().rss
    background_cores(process)
    cores, last = [], time.perf_counter()
    conn.send("ready")
    while not conn.poll(0.005):
        peak = max(peak, process.memory_info().rss)
        if time.perf_counter() - last >= 0.5:
            cores.append(background_cores(process))
            last = time.perf_counter()
    if not cores:  # a call shorter than one sampling window
        cores.append(background_cores(process))
    conn.send(
        {
            "peak_mib": (peak - baseline) / 2**20,
            "background_mean_cores": sum(cores) / len(cores),
            "background_max_cores": max(cores),
        }
    )


def call(variant: str, adata, path: str, threads: int, groups: list[str]) -> float:
    """One timed DGE call over every gene; returns seconds."""
    engine = VARIANTS[variant][0]
    reference = "rest" if path == "rest" else "g0"
    selected = groups if path == "rest" else [g for g in groups if g != "g0"]
    start = time.perf_counter()
    if engine == "scbix":
        import scbix

        scbix.tl.rank_genes_groups(
            adata,
            "group",
            groups=selected,
            reference=reference,
            layer="counts",
            normalise=True,
        )
    elif engine == "scanpy":
        import scanpy as sc

        sc.tl.rank_genes_groups(
            adata,
            "group",
            groups=selected,
            reference=reference,
            method="wilcoxon",
            tie_correct=True,
        )
    else:
        import illico

        illico.asymptotic_wilcoxon(
            adata,
            is_log1p=True,
            group_keys="group",
            reference=None if path == "rest" else "g0",
            n_threads=threads,
            use_continuity=False,
        )
    return time.perf_counter() - start


def prepare(variant: str, data: str):
    """Load the simulated matrix in the layout the variant is given."""
    import anndata as ad
    from scipy import sparse

    to_layout = (
        sparse.csr_matrix if VARIANTS[variant][1] == "csr" else sparse.csc_matrix
    )
    adata = ad.read_h5ad(data)
    adata.X = to_layout(adata.X)
    adata.layers["counts"] = to_layout(adata.layers["counts"])
    return adata, list(adata.obs["group"].cat.categories)


def timed_call(variant: str, adata, path: str, threads: int, groups: list[str]) -> dict:
    """One DGE call on a fresh copy: seconds, peak RSS, background CPU and load."""
    import scanpy as sc

    work = adata.copy()
    start = time.perf_counter()
    if VARIANTS[variant][0] != "scbix":  # Scanpy and illico rank log-normalised X
        sc.pp.normalize_total(work, target_sum=1e4)
        sc.pp.log1p(work)
    normalise_s = time.perf_counter() - start  # not in `time_s`
    spawn = multiprocessing.get_context("spawn")
    conn, child = spawn.Pipe()
    sampler = spawn.Process(target=sample, args=(os.getpid(), child), daemon=True)
    sampler.start()
    conn.recv()
    load_before = psutil.getloadavg()[0]
    seconds = call(variant, work, path, threads, groups)
    load_after = psutil.getloadavg()[0]
    conn.send("stop")
    sampled = conn.recv()
    sampler.join()
    return {
        "time_s": seconds,
        "normalise_s": normalise_s,
        **sampled,
        "loadavg1_before": load_before,
        "loadavg1_after": load_after,
    }


def summarise(calls: list[dict]) -> dict:
    """Cold call plus warm median and quartiles of one variant's calls, in order."""
    import numpy as np

    warm = np.array([c["time_s"] for c in calls[1:]])
    q1, med, q3 = np.percentile(warm, [25, 50, 75])
    return {
        "cold_s": calls[0]["time_s"],
        "warm_s": warm.tolist(),
        "median_s": float(med),
        "q1_s": float(q1),
        "q3_s": float(q3),
        "normalise_s": float(np.median([c["normalise_s"] for c in calls])),
        "peak_mib": max(c["peak_mib"] for c in calls),
        "background_mean_cores": float(
            np.mean([c["background_mean_cores"] for c in calls])
        ),
        "background_max_cores": max(c["background_max_cores"] for c in calls),
        "loadavg1_before": calls[0]["loadavg1_before"],
        "loadavg1_after": calls[-1]["loadavg1_after"],
        "loadavg1_max": max(c["loadavg1_after"] for c in calls),
        "calls": calls,
    }


def serve(variant: str, data: str, path: str, threads: int) -> None:
    """Hold the data in memory and make one timed call per `run` line on stdin."""
    adata, groups = prepare(variant, data)
    click.echo(json.dumps({"ready": True}))
    sys.stdout.flush()
    for _ in sys.stdin:
        click.echo(json.dumps(timed_call(variant, adata, path, threads, groups)))
        sys.stdout.flush()


def read_json(proc: subprocess.Popen, stderr_path: str) -> dict:
    """Next JSON line from a served worker; stray library output is skipped."""
    for line in proc.stdout:
        if line.startswith("{"):
            return json.loads(line)
    with open(stderr_path) as handle:
        raise click.ClickException(f"worker exited:\n{handle.read()[-2000:]}")


def wait_quiet(max_background: float, wait_minutes: float, label: str) -> float:
    """Block until the background CPU (cores, 10 s window) is within the limit."""
    deadline = time.monotonic() + wait_minutes * 60
    while (background := busy_cores(10.0)) > max_background:
        if time.monotonic() > deadline:
            raise click.ClickException(
                f"background above {max_background} cores ({background:.2f}) "
                f"for {wait_minutes:.0f} min before {label}"
            )
    return background


def versions() -> dict[str, str]:
    """Versions of everything that decides the numbers."""
    from importlib.metadata import version

    names = ["scbix", "scanpy", "illico", "anndata", "numpy", "scipy", "numba"]
    found = {name: version(name) for name in names}
    found["python"] = platform.python_version()
    found["cpu"] = platform.processor() or platform.machine()
    found["cpu_count"] = str(os.cpu_count())
    found["git_commit"] = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    with open("Cargo.lock") as handle:
        lock = handle.read()
    for crate in ("bixverse-sc", "rayon"):
        found[crate] = lock.split(f'name = "{crate}"\nversion = "')[1].split('"')[0]
    return found


@click.command()
@click.option("--cells", default=20_000, show_default=True)
@click.option("--genes", default=5_000, show_default=True)
@click.option("--groups", "n_groups", default=8, show_default=True)
@click.option("--seed", default=0, show_default=True)
@click.option(
    "--data",
    "counts_path",
    type=click.Path(exists=True, dir_okay=False),
    help="h5ad with raw counts in X, instead of simulating.",
)
@click.option("--group-key", help="obs column with the groups of --data.")
@click.option("--threads", multiple=True, type=int, default=(8,), show_default=True)
@click.option("--variant", "variants", multiple=True, type=click.Choice(list(VARIANTS)))
@click.option("--path", "paths", multiple=True, type=click.Choice(PATHS))
@click.option("--repeat", default=5, show_default=True, help="Warm calls per variant.")
@click.option(
    "--max-background",
    default=0.5,
    show_default=True,
    help="Cores of other CPU load allowed before a worker may start.",
)
@click.option("--wait-minutes", default=10.0, show_default=True)
@click.option(
    "--interleave",
    is_flag=True,
    help="Round-robin the variants within each repeat, in persistent workers.",
)
@click.option("--worker", "worker_args", nargs=3, hidden=True, default=None)
@click.option("--serve", "serve_worker", is_flag=True, hidden=True)
@click.option("--output", type=click.Path(dir_okay=False), help="JSON results.")
def main(
    cells,
    genes,
    n_groups,
    seed,
    counts_path,
    group_key,
    threads,
    variants,
    paths,
    repeat,
    max_background,
    wait_minutes,
    interleave,
    worker_args,
    serve_worker,
    output,
):
    """Time each variant cold and warm in its own process."""
    if worker_args:
        data, variant, path = worker_args
        (n_threads,) = threads
        if serve_worker:
            serve(variant, data, path, n_threads)
        else:
            adata, groups = prepare(variant, data)
            calls = [
                timed_call(variant, adata, path, n_threads, groups)
                for _ in range(repeat + 1)
            ]
            click.echo(json.dumps(summarise(calls)))
        return

    if (counts_path is None) != (group_key is None):
        raise click.UsageError("--data and --group-key go together")

    import atexit
    import shutil
    import tempfile

    variants = variants or tuple(VARIANTS)
    paths = paths or PATHS
    scratch = tempfile.mkdtemp(prefix="wilcoxon_bench_")
    atexit.register(shutil.rmtree, scratch, ignore_errors=True)
    data = os.path.join(scratch, "sim.h5ad")
    if counts_path:
        adata = load_counts(counts_path, group_key)
    else:
        adata = simulate(cells, genes, n_groups, seed)
    adata.write_h5ad(data)
    meta = {
        "data": counts_path or "simulated",
        "cells": adata.n_obs,
        "genes": adata.n_vars,
        "groups": adata.obs["group"].nunique(),
        "seed": seed,
        "repeat": repeat,
        "interleave": interleave,
        "max_background": max_background,
        "command": " ".join(
            [sys.executable, "-m", "benchmarks.wilcoxon_dge", *sys.argv[1:]]
        ),
        "versions": versions(),
    }
    del adata
    rows = []

    def env_for(n_threads: int) -> dict:
        return {
            **os.environ,
            # macOS keeps large freed blocks, which would hide later peaks.
            "MallocLargeCache": "0",
            "RAYON_NUM_THREADS": str(n_threads),
            "NUMBA_NUM_THREADS": str(n_threads),
            "OMP_NUM_THREADS": str(n_threads),
            "OPENBLAS_NUM_THREADS": str(n_threads),
            "MKL_NUM_THREADS": str(n_threads),
        }

    def add_row(variant, path, n_threads, background, result):
        row = {
            "variant": variant,
            "path": path,
            "threads": n_threads,
            "background_cores_before": background,
            **result,
        }
        rows.append(row)
        click.echo(json.dumps({k: v for k, v in row.items() if k != "calls"}))

    def worker_cmd(variant, path, n_threads):
        return [
            sys.executable, "-m", "benchmarks.wilcoxon_dge",
            "--worker", data, variant, path,
            "--threads", str(n_threads), "--repeat", str(repeat),
        ]  # fmt: skip

    if interleave:
        for n_threads, path in itertools.product(threads, paths):
            procs, errs = {}, {}
            for variant in variants:  # start sequentially so loading is not timed
                errs[variant] = os.path.join(
                    scratch, f"{variant}_{path}_{n_threads}.err"
                )
                with open(errs[variant], "w") as err:
                    procs[variant] = subprocess.Popen(
                        [*worker_cmd(variant, path, n_threads), "--serve"],
                        env=env_for(n_threads),
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=err,
                        text=True,
                    )
                read_json(procs[variant], errs[variant])
            calls = {variant: [] for variant in variants}
            background = []
            for _ in range(repeat + 1):  # round 0 is the cold call of every variant
                background.append(
                    wait_quiet(max_background, wait_minutes, f"{path} t={n_threads}")
                )
                for variant, proc in procs.items():
                    proc.stdin.write("run\n")
                    proc.stdin.flush()
                    calls[variant].append(read_json(proc, errs[variant]))
            for variant, proc in procs.items():
                proc.stdin.close()
                proc.wait()
                add_row(
                    variant, path, n_threads, max(background),
                    summarise(calls[variant]),
                )  # fmt: skip
    else:
        for n_threads, path, variant in itertools.product(threads, paths, variants):
            background = wait_quiet(
                max_background, wait_minutes, f"{variant} {path} t={n_threads}"
            )
            out = subprocess.run(
                worker_cmd(variant, path, n_threads),
                env=env_for(n_threads),
                capture_output=True,
                text=True,
                check=True,
            )
            result = json.loads(out.stdout.splitlines()[-1])
            add_row(variant, path, n_threads, background, result)
    if output:
        with open(output, "w") as handle:
            json.dump({"meta": meta, "rows": rows}, handle, indent=1)


if __name__ == "__main__":
    main()
