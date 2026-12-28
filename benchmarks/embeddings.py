"""UMAP and t-SNE benchmark: scbix vs umap-learn, scikit-learn and openTSNE.

The input is a folder holding `embedding.npz` (`pca`, `cells`, optionally
`truth`), as written by `seacells_pbmc.py add`. The neighbour graph is built
once with Scanpy, so both UMAPs optimise the same graph. t-SNE implementations
search their own neighbours from the same PCA.

Every variant runs in a fresh process: the first call is the cold one (numba
compilation included), the rest are warm. Quality is the share of each sampled
cell's PCA neighbours that stay neighbours in 2D. Scanpy's seeded UMAP
optimiser is single-threaded in its default layout; `umap-learn-parallel` drops
the seed and `umap-learn-0.6` takes the new layout, and both use every thread.

    python -m benchmarks.embeddings WORK/sim50k --threads 8 --output umap.json

Needs `uv pip install openTSNE` next to the dev group.
"""

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import click

VARIANTS = (
    "umap-learn",
    "umap-learn-parallel",
    "umap-learn-0.6",
    "scbix-umap",
    "sklearn-tsne",
    "scbix-tsne-bh",
    "openTSNE-fft",
    "scbix-tsne-fft",
)
NEIGHBORS = 15
PERPLEXITY = 30
SEED = 42
UMAP_EPOCHS = 200  # umap-learn's own default above 10,000 cells
TSNE_EPOCHS = 1000  # scikit-learn's default
FFT_EPOCHS = 750  # openTSNE: 250 early exaggeration + 500


def knn_preservation(x, embedding, k=NEIGHBORS, sample=2000, seed=0) -> float:
    """Share of the k neighbours in `x` kept in `embedding`, over sampled rows."""
    import numpy as np

    rows = np.random.default_rng(seed).choice(len(x), min(sample, len(x)), False)
    before, after = (neighbours(space, rows, k) for space in (x, embedding))
    kept = [
        len((set(a) & set(b)) - {row}) / k
        for row, a, b in zip(rows, before, after, strict=True)
    ]
    return float(np.mean(kept))


def neighbours(space, rows, k):
    """Indices of the k+1 nearest points (itself included) of each of `rows`."""
    from sklearn.neighbors import NearestNeighbors

    index = NearestNeighbors(n_neighbors=k + 1).fit(space)
    return index.kneighbors(space[rows], return_distance=False)


def embed(variant: str, adata, threads: int):
    """One embedding call; returns the 2D coordinates."""
    if variant.startswith("umap-learn"):
        import scanpy as sc

        # Scanpy's default preset keeps the old layout; without a seed that runs on
        # every thread. The new one is what `Preset.ScanpyV2Preview` uses.
        seed = {"rng": None} if variant == "umap-learn-parallel" else {}
        sc.tl.umap(
            adata,
            maxiter=UMAP_EPOCHS,
            key_added="out",
            compatibility_layout=variant != "umap-learn-0.6",
            **seed,
        )
    elif variant == "scbix-umap":
        import scbix

        scbix.tl.umap(adata, n_epochs=UMAP_EPOCHS, key_added="out")
    elif variant == "sklearn-tsne":
        import scanpy as sc

        sc.tl.tsne(
            adata,
            use="obsm.X_pca",
            perplexity=PERPLEXITY,
            # scbix's step size; scikit-learn's gradient is 4x, hence the / 4
            learning_rate=max(adata.n_obs / 12, 200) / 4,
            n_jobs=threads,
            key_added="out",
        )
    elif variant == "openTSNE-fft":
        from openTSNE import TSNE

        return TSNE(
            perplexity=PERPLEXITY,
            negative_gradient_method="fft",
            # scbix's step size; openTSNE's default is 12x larger after iteration 250
            learning_rate=max(adata.n_obs / 12, 200),
            n_jobs=threads,
            random_state=SEED,
        ).fit(adata.obsm["X_pca"])
    else:
        import scbix

        # the neighbour search matches the other side: exact in scikit-learn,
        # approximate in openTSNE
        approx, epochs, ann = (
            ("barnes_hut", TSNE_EPOCHS, "kmknn")
            if variant == "scbix-tsne-bh"
            else ("fft_3k", FFT_EPOCHS, "ivf")
        )
        scbix.tl.tsne(
            adata,
            perplexity=PERPLEXITY,
            approx=approx,
            n_epochs=epochs,
            ann=ann,
            key_added="out",
        )
    return adata.obsm["out"]


def worker(variant: str, data: str, threads: int, repeat: int) -> dict:
    """Cold call plus `repeat` warm calls, with peak RSS, then the quality score."""
    import multiprocessing

    import anndata as ad
    import numpy as np
    import psutil

    from benchmarks.wilcoxon_dge import sample, summarise

    adata = ad.read_h5ad(data)
    spawn = multiprocessing.get_context("spawn")
    calls = []
    for _ in range(repeat + 1):
        conn, child = spawn.Pipe()
        sampler = spawn.Process(target=sample, args=(os.getpid(), child), daemon=True)
        sampler.start()
        conn.recv()
        load = psutil.getloadavg()[0]
        start = time.perf_counter()
        coords = np.asarray(embed(variant, adata, threads))
        seconds = time.perf_counter() - start
        conn.send("stop")
        calls.append(
            {
                "time_s": seconds,
                "normalise_s": 0.0,
                "loadavg1_before": load,
                "loadavg1_after": psutil.getloadavg()[0],
                **conn.recv(),
            }
        )
        sampler.join()
    result = summarise(calls)
    del result["normalise_s"]
    assert np.isfinite(coords).all()
    result["knn_preservation"] = knn_preservation(adata.obsm["X_pca"], coords)
    return result


def prepare(inputs: Path, data: str) -> int:
    """Write the h5ad every variant reads: the PCA plus one shared kNN graph."""
    import anndata as ad
    import numpy as np
    import pandas as pd
    import scanpy as sc

    with np.load(inputs / "embedding.npz") as arrays:
        pca, cells = arrays["pca"], arrays["cells"]
    adata = ad.AnnData(
        shape=(len(pca), 0), obs=pd.DataFrame(index=cells), obsm={"X_pca": pca}
    )
    sc.pp.neighbors(adata, n_neighbors=NEIGHBORS, use="obsm.X_pca")
    adata.write_h5ad(data)
    return adata.n_obs


@click.command()
@click.argument("inputs", type=click.Path(exists=True, path_type=Path))
@click.option("--threads", default=8, show_default=True)
@click.option("--repeat", default=3, show_default=True, help="Warm calls.")
@click.option("--variant", "variants", multiple=True, type=click.Choice(VARIANTS))
@click.option("--timeout", default=3600.0, show_default=True, help="Per variant, s.")
@click.option("--output", type=click.Path(dir_okay=False), help="JSON results.")
@click.option("--worker", "worker_args", nargs=2, hidden=True, default=None)
def main(inputs, threads, repeat, variants, timeout, output, worker_args):
    """Time every variant on INPUTS, saving after each one."""
    if worker_args:
        variant, data = worker_args
        click.echo(json.dumps(worker(variant, data, threads, repeat)))
        return

    env = {
        **os.environ,
        **dict.fromkeys(
            (
                "RAYON_NUM_THREADS",
                "NUMBA_NUM_THREADS",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            ),
            str(threads),
        ),
    }
    with tempfile.TemporaryDirectory(prefix="embeddings_bench_") as scratch:
        data = os.path.join(scratch, "data.h5ad")
        meta = {
            "inputs": str(inputs),
            "cells": prepare(inputs, data),
            "threads": threads,
            "repeat": repeat,
            "cpu": platform.processor() or platform.machine(),
            "versions": {
                name: version(name)
                for name in (
                    "scbix",
                    "manifolds-rs",
                    "scanpy",
                    "umap-learn",
                    "scikit-learn",
                    "openTSNE",
                )
            },
        }
        rows = []
        for variant in variants or VARIANTS:
            command = [
                sys.executable, "-m", "benchmarks.embeddings", str(inputs),
                "--worker", variant, data,
                "--threads", str(threads), "--repeat", str(repeat),
            ]  # fmt: skip
            try:
                proc = subprocess.run(
                    command, env=env, capture_output=True, text=True, timeout=timeout
                )
                result = (
                    {"status": "ok", **json.loads(proc.stdout.splitlines()[-1])}
                    if proc.returncode == 0
                    else {
                        "status": f"exit {proc.returncode}",
                        "error": proc.stderr[-2000:],
                    }
                )
            except subprocess.TimeoutExpired:
                result = {"status": "timeout"}
            rows.append({"variant": variant, **result})
            click.echo(json.dumps({k: v for k, v in rows[-1].items() if k != "calls"}))
            if output:
                with open(output, "w") as handle:
                    json.dump({"meta": meta, "rows": rows}, handle, indent=1)


if __name__ == "__main__":
    main()
