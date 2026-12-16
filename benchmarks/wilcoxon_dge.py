"""Wilcoxon DGE benchmark: scbix vs Scanpy vs illico on simulated counts.

Every engine runs in a fresh process so peak RSS and cold (first call, numba
JIT included) versus warm (second call) timings are not shared. Thread counts
are capped through the engines' own knobs. Run on an otherwise quiet machine.

    python -m benchmarks.wilcoxon_dge --cells 50000 --genes 8000 --threads 1 4 8
"""

import itertools
import json
import os
import subprocess
import sys
import time

import click

ENGINES = ("scbix", "scbix-low-memory", "scanpy", "illico")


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


def scbix_steps(adata) -> dict[str, float]:
    """Time scbix's input handling on its own: validation and CSR to CSC.

    These repeat work the call below does, so `validate_s + convert_s` is a
    share of that call's time, not an addition to it.
    """
    from scbix._validate import _counts
    from scbix.tl._wilcoxon import _check_raw_counts

    start = time.perf_counter()
    _check_raw_counts(adata, "counts")
    matrix, _ = _counts(adata, "counts")
    validate = time.perf_counter() - start
    start = time.perf_counter()
    if matrix.format == "csr":
        matrix.tocsc()
    return {"validate_s": validate, "convert_s": time.perf_counter() - start}


def run_engine(engine: str, adata, threads: int) -> tuple[float, float, dict]:
    """One one-vs-rest DGE call over every gene: `(preprocessing_s, test_s, extra)`.

    Scanpy and illico rank log-normalised `X`; scbix derives that layer from
    the counts, so its preprocessing time is zero by construction. `extra`
    holds scbix's validation and conversion times (`scbix-low-memory` skips the
    conversion in the call, but the step is still timed here for reference).
    """
    if engine.startswith("scbix"):
        import scbix

        start = time.perf_counter()
        scbix.tl.rank_genes_groups(
            adata, "group", low_memory=engine == "scbix-low-memory"
        )
        test = time.perf_counter() - start
        # Read the peak before the timing steps below allocate their own copies.
        extra = {"hwm_mib": rss_mib("VmHWM")}
        return 0.0, test, extra | scbix_steps(adata)
    import scanpy as sc

    start = time.perf_counter()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    prep = time.perf_counter() - start
    start = time.perf_counter()
    if engine == "scanpy":
        sc.tl.rank_genes_groups(adata, "group", method="wilcoxon", tie_correct=True)
    else:
        import illico

        illico.asymptotic_wilcoxon(
            adata,
            is_log1p=True,
            group_keys="group",
            n_threads=threads,
            use_continuity=False,
        )
    return prep, time.perf_counter() - start, {}


def rss_mib(field: str) -> float:
    """A `/proc/self/status` memory field (`VmRSS` or `VmHWM`) in MiB."""
    with open("/proc/self/status") as handle:
        line = next(row for row in handle if row.startswith(field))
    return int(line.split()[1]) / 1024


@click.command()
@click.option("--cells", default=20_000, show_default=True)
@click.option("--genes", default=5_000, show_default=True)
@click.option("--groups", "n_groups", default=8, show_default=True)
@click.option("--seed", default=0, show_default=True)
@click.option("--threads", multiple=True, type=int, default=(1, 4), show_default=True)
@click.option(
    "--fmt",
    multiple=True,
    type=click.Choice(["csr", "csc"]),
    default=("csr", "csc"),
    show_default=True,
    help="Sparse layout of X and the counts layer.",
)
@click.option("--repeat", default=3, show_default=True, help="Warm runs per engine.")
@click.option("--data", type=click.Path(dir_okay=False), help="Worker input h5ad.")
@click.option("--engine", type=click.Choice(ENGINES), help="Worker mode, one process.")
@click.option("--output", type=click.Path(dir_okay=False), help="JSON results.")
def main(cells, genes, n_groups, seed, threads, fmt, repeat, data, engine, output):
    """Time each engine cold and warm in its own process."""
    if engine:
        import anndata as ad
        from scipy import sparse

        adata = ad.read_h5ad(data)
        (n_threads,) = threads
        # Layout conversion is set-up, not part of any engine's timing.
        to_layout = sparse.csr_matrix if fmt[0] == "csr" else sparse.csc_matrix
        adata.X = to_layout(adata.X)
        adata.layers["counts"] = to_layout(adata.layers["counts"])
        runs, peaks = [], []
        for _ in range(repeat + 1):
            work = adata.copy()
            # Reset the peak-RSS high-water mark after the copy, so the delta
            # is the engine call alone.
            with open("/proc/self/clear_refs", "w") as handle:
                handle.write("5")
            baseline = rss_mib("VmRSS")
            runs.append(run_engine(engine, work, n_threads))
            peaks.append(runs[-1][2].get("hwm_mib", rss_mib("VmHWM")) - baseline)
        warm = sorted(test for _, test, _ in runs[1:])
        click.echo(
            json.dumps(
                {
                    "cold_test_s": runs[0][1],
                    "warm_test_median_s": warm[len(warm) // 2],
                    "prep_s": runs[1][0],
                    "peak_delta_mib": max(peaks),
                    **{k: v for k, v in runs[-1][2].items() if k != "hwm_mib"},
                }
            )
        )
        return

    import tempfile

    scratch = tempfile.mkdtemp(prefix="wilcoxon_bench_")
    data = os.path.join(scratch, "sim.h5ad")
    simulate(cells, genes, n_groups, seed).write_h5ad(data)
    rows = []
    for n_threads in threads:
        env = {
            **os.environ,
            "RAYON_NUM_THREADS": str(n_threads),
            "NUMBA_NUM_THREADS": str(n_threads),
            "OMP_NUM_THREADS": str(n_threads),
            "OPENBLAS_NUM_THREADS": str(n_threads),
        }
        for name, layout in itertools.product(ENGINES, fmt):
            cmd = [
                sys.executable,
                "-m",
                "benchmarks.wilcoxon_dge",
                "--engine",
                name,
                "--data",
                data,
                "--fmt",
                layout,
                "--repeat",
                str(repeat),
                "--threads",
                str(n_threads),
            ]
            out = subprocess.run(
                cmd, env=env, capture_output=True, text=True, check=True
            )
            row = {
                "engine": name,
                "fmt": layout,
                "threads": n_threads,
                **json.loads(out.stdout.splitlines()[-1]),
            }
            rows.append(row)
            click.echo(json.dumps(row))
    if output:
        with open(output, "w") as handle:
            json.dump(
                {"cells": cells, "genes": genes, "groups": n_groups, "rows": rows},
                handle,
                indent=1,
            )


if __name__ == "__main__":
    main()
