"""Wilcoxon DGE benchmark: scbix vs Scanpy vs illico on simulated counts.

Every variant runs in a fresh process, so peak RSS and the cold call (the first
call in the process, not a cold page cache) are not shared. Thread counts are
set through each engine's own knob. scbix stage times come from its opt-in
`SCBIX_TIMING` timer, so they are the committed code's, not a re-implementation.

The orchestrator waits for a quiet machine before each worker (background CPU,
that is every process except the benchmark, below `--max-background` cores) and
each worker samples the background CPU while its timed calls run. The
machine-wide load average is recorded before and after but includes the
benchmark's own threads. Run it on a machine with no other heavy jobs.

    python -m benchmarks.wilcoxon_dge --cells 50000 --genes 10000 \\
        --threads 1 --threads 4 --threads 8 --threads 16 --repeat 5 \\
        --output results.json
"""

import itertools
import json
import os
import platform
import subprocess
import sys
import threading
import time

import click

# variant -> (engine, sparse layout of the input the user passes)
VARIANTS = {
    "scbix": ("scbix", "csr"),
    "scbix-low-memory": ("scbix", "csr"),
    "scbix-csc": ("scbix", "csc"),
    "illico": ("illico", "csr"),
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


def busy_cores(seconds: float) -> float:
    """Machine-wide CPU in use over `seconds`, in cores, from `/proc/stat`."""

    def read() -> tuple[float, float]:
        with open("/proc/stat") as handle:
            f = [float(x) for x in handle.readline().split()[1:]]
        idle = f[3] + f[4]  # idle + iowait
        return sum(f[:8]) - idle, sum(f[:8])

    b0, t0 = read()
    time.sleep(seconds)
    (b1, t1) = read()
    return (b1 - b0) / (t1 - t0) * (os.cpu_count() or 1)


def own_cpu_s() -> float:
    """CPU seconds this process (all threads) has used."""
    with open("/proc/self/stat") as handle:
        f = handle.read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


def background_sampler(stop: threading.Event, out: list[float]) -> None:
    """Append the CPU used by everything except this process, once per 0.5 s."""
    ticks = os.sysconf("SC_CLK_TCK")

    def machine() -> float:
        with open("/proc/stat") as handle:
            f = [float(x) for x in handle.readline().split()[1:]]
        return (sum(f[:8]) - f[3] - f[4]) / ticks

    m0, o0, t0 = machine(), own_cpu_s(), time.perf_counter()
    while not stop.wait(0.5):
        m1, o1, t1 = machine(), own_cpu_s(), time.perf_counter()
        out.append(max(0.0, (m1 - m0) - (o1 - o0)) / (t1 - t0))
        m0, o0, t0 = m1, o1, t1


def rss_mib(field: str) -> float:
    """A `/proc/self/status` memory field (`VmRSS` or `VmHWM`) in MiB."""
    with open("/proc/self/status") as handle:
        line = next(row for row in handle if row.startswith(field))
    return int(line.split()[1]) / 1024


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
            low_memory=variant == "scbix-low-memory",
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


def worker(variant: str, data: str, path: str, threads: int, repeat: int) -> dict:
    """Run the first (cold) call and `repeat` warm calls in this process."""
    import anndata as ad
    import numpy as np
    import scanpy as sc
    from scipy import sparse

    layout = VARIANTS[variant][1]
    to_layout = sparse.csr_matrix if layout == "csr" else sparse.csc_matrix
    adata = ad.read_h5ad(data)
    adata.X = to_layout(adata.X)
    adata.layers["counts"] = to_layout(adata.layers["counts"])
    groups = list(adata.obs["group"].cat.categories)
    lognorm = VARIANTS[variant][0] != "scbix"

    times, peaks, background = [], [], []
    for _ in range(repeat + 1):
        work = adata.copy()
        if lognorm:  # Scanpy and illico rank log-normalised X; scbix takes counts
            sc.pp.normalize_total(work, target_sum=1e4)
            sc.pp.log1p(work)
        # Peak RSS is the call alone: reset the high-water mark after set-up.
        with open("/proc/self/clear_refs", "w") as handle:
            handle.write("5")
        baseline = rss_mib("VmRSS")
        stop, samples = threading.Event(), []
        sampler = threading.Thread(target=background_sampler, args=(stop, samples))
        sampler.start()
        times.append(call(variant, work, path, threads, groups))
        stop.set()
        sampler.join()
        peaks.append(rss_mib("VmHWM") - baseline)
        background += samples
        del work

    warm = np.array(times[1:])
    q1, med, q3 = np.percentile(warm, [25, 50, 75])
    return {
        "cold_s": times[0],
        "warm_s": warm.tolist(),
        "median_s": float(med),
        "q1_s": float(q1),
        "q3_s": float(q3),
        "peak_mib": float(max(peaks)),
        "background_mean_cores": float(np.mean(background)) if background else 0.0,
        "background_max_cores": float(max(background, default=0.0)),
    }


def stage_medians(stderr: str) -> dict[str, float]:
    """Median warm-call stage times from the `SCBIX_TIMING` lines of a worker."""
    rust, py = [], []
    for line in stderr.splitlines():
        if not line.startswith("scbix-timing"):
            continue
        fields = dict(kv.split("=") for kv in line.split()[1:])
        (rust if "engine_s" in fields else py).append(
            {k: float(v) for k, v in fields.items()}
        )
    out: dict[str, float] = {}
    for rows in (rust[1:], py[1:]):  # drop the cold call
        for key in rows[0] if rows else ():
            values = sorted(r[key] for r in rows)
            out[key] = values[len(values) // 2]
    return out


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
@click.option("--threads", multiple=True, type=int, default=(1, 4), show_default=True)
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
@click.option("--worker", "worker_args", nargs=3, hidden=True, default=None)
@click.option("--output", type=click.Path(dir_okay=False), help="JSON results.")
def main(
    cells,
    genes,
    n_groups,
    seed,
    threads,
    variants,
    paths,
    repeat,
    max_background,
    wait_minutes,
    worker_args,
    output,
):
    """Time each variant cold and warm in its own process."""
    if worker_args:
        data, variant, path = worker_args
        (n_threads,) = threads
        click.echo(json.dumps(worker(variant, data, path, n_threads, repeat)))
        return

    import tempfile

    variants = variants or tuple(VARIANTS)
    paths = paths or PATHS
    scratch = tempfile.mkdtemp(prefix="wilcoxon_bench_")
    data = os.path.join(scratch, "sim.h5ad")
    simulate(cells, genes, n_groups, seed).write_h5ad(data)
    meta = {
        "cells": cells,
        "genes": genes,
        "groups": n_groups,
        "seed": seed,
        "repeat": repeat,
        "command": " ".join(
            [sys.executable, "-m", "benchmarks.wilcoxon_dge", *sys.argv[1:]]
        ),
        "versions": versions(),
    }
    rows = []
    for n_threads, path, variant in itertools.product(threads, paths, variants):
        deadline = time.monotonic() + wait_minutes * 60
        while (background := busy_cores(10.0)) > max_background:
            if time.monotonic() > deadline:
                raise click.ClickException(
                    f"machine not quiet: {background:.2f} cores busy for "
                    f"{wait_minutes:.0f} min before {variant} {path} t={n_threads}"
                )
        env = {
            **os.environ,
            "SCBIX_TIMING": "1",
            "RAYON_NUM_THREADS": str(n_threads),
            "NUMBA_NUM_THREADS": str(n_threads),
            "OMP_NUM_THREADS": str(n_threads),
            "OPENBLAS_NUM_THREADS": str(n_threads),
            "MKL_NUM_THREADS": str(n_threads),
        }
        cmd = [
            sys.executable, "-m", "benchmarks.wilcoxon_dge",
            "--worker", data, variant, path,
            "--threads", str(n_threads), "--repeat", str(repeat),
        ]  # fmt: skip
        load_before = os.getloadavg()[0]
        out = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        row = {
            "variant": variant,
            "path": path,
            "threads": n_threads,
            "background_cores_before": background,
            "loadavg1_before": load_before,
            "loadavg1_after": os.getloadavg()[0],
            **json.loads(out.stdout.splitlines()[-1]),
        }
        if VARIANTS[variant][0] == "scbix":
            row["stages_s"] = stage_medians(out.stderr)
        rows.append(row)
        click.echo(json.dumps(row))
    if output:
        with open(output, "w") as handle:
            json.dump({"meta": meta, "rows": rows}, handle, indent=1)


if __name__ == "__main__":
    main()
