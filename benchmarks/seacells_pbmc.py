"""Run each SEACells fit in a fresh process on shared embeddings (Linux).

The inputs are the three PBMC sets (`prepare`) or any h5ad with raw counts in
`X` (`add`). `--engines SEACells` runs the original package, which lives in its
own environment: pass its interpreter with `--original-python`
(`pip install SEACells ipywidgets "pynndescent<0.6"`: newer pynndescent returns
a `csr_array`, which its Scanpy cannot read from 8192 cells on).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import resource
import subprocess
import sys
import tarfile
from pathlib import Path
from time import perf_counter

SEED = 42
NEIGHBORS = 15
THREADS = 4
FILES = {"3k": "pbmc3k.tar.gz", "10k": "pbmc10k.h5", "50k": "pbmc68k.tar.gz"}
ENGINES = ("scbix", "Bixverse")
ORIGINAL = "SEACells"
THREAD_VARS = (
    "RAYON_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def read_10x(path):
    import h5py
    import numpy as np
    from scipy import io, sparse

    if path.suffix == ".h5":
        with h5py.File(path) as handle:
            m = handle["matrix"]
            keep = m["features/feature_type"].asstr()[:] == "Gene Expression"
            genes = m["features/id"].asstr()[:][keep]
            cells = m["barcodes"].asstr()[:]
            counts = sparse.csr_matrix(
                (m["data"][:], m["indices"][:], m["indptr"][:]),
                shape=tuple(reversed(m["shape"][:])),
            )[:, keep]
    else:
        with tarfile.open(path) as archive:
            members = {Path(name).name: name for name in archive.getnames()}
            handle = archive.extractfile(members["matrix.mtx"])
            assert handle is not None
            with handle:
                counts = io.mmread(handle, spmatrix=True).T.tocsr()
            handle = archive.extractfile(members["genes.tsv"])
            assert handle is not None
            with handle:
                genes = np.array([line.decode().split("\t")[0] for line in handle])
            handle = archive.extractfile(members["barcodes.tsv"])
            assert handle is not None
            with handle:
                cells = np.array([line.decode().strip() for line in handle])
    counts.sum_duplicates()
    counts.eliminate_zeros()
    counts.sort_indices()
    return counts.astype("uint32", copy=False), cells.astype(str), genes.astype(str)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_inputs(dest, counts, cells, genes, truth=None):
    """Save the counts and the PCA embedding that every engine is given."""
    import numpy as np
    from scipy import sparse
    from scipy.sparse.linalg import svds

    dest.mkdir(parents=True, exist_ok=True)
    keep = np.bincount(counts.indices, minlength=counts.shape[1]) > 0
    counts, genes = counts[:, keep], genes[keep]
    counts.sort_indices()
    scale = 1e4 / np.maximum(np.asarray(counts.sum(axis=1)), 1)
    normalized = counts.astype(np.float32).multiply(scale).tocsr()
    normalized.data = np.log1p(normalized.data)
    left, singular_values, _ = svds(normalized, k=30, rng=SEED)
    pca = np.ascontiguousarray(left[:, ::-1] * singular_values[::-1], dtype=np.float32)
    assert np.isfinite(pca).all()

    labels = {} if truth is None else {"truth": truth}
    np.savez(dest / "embedding.npz", pca=pca, cells=cells, **labels)
    np.save(dest / "genes.npy", genes)
    sparse.save_npz(dest / "counts.npz", counts, compressed=False)
    return {
        "cells": len(cells),
        "genes": len(genes),
        "nnz": counts.nnz,
        "embedding_sha256": hashlib.sha256(pca).hexdigest(),
    }


def prepare(downloads, work):
    import numpy as np

    provenance = {}
    for dataset, filename in FILES.items():
        path = downloads / filename
        counts, cells, genes = read_10x(path)
        if dataset == "50k":
            rows = np.sort(
                np.random.default_rng(SEED).choice(len(cells), 50_000, False)
            )
            counts, cells = counts[rows], cells[rows]
        provenance[dataset] = write_inputs(work / dataset, counts, cells, genes)
        provenance[dataset]["source_sha256"] = sha256(path)
        print(dataset, provenance[dataset], flush=True)
    (work / "inputs.json").write_text(json.dumps(provenance, indent=2))


def add(work, name, h5ad, label_key=None):
    """Prepare one more dataset from an h5ad with raw counts in `X`."""
    import anndata
    from scipy import sparse

    source = anndata.read_h5ad(h5ad)
    provenance = write_inputs(
        work / name,
        sparse.csr_matrix(source.X),
        source.obs_names.to_numpy(dtype=str),
        source.var_names.to_numpy(dtype=str),
        None if label_key is None else source.obs[label_key].to_numpy(dtype=str),
    )
    provenance["source_sha256"] = sha256(h5ad)
    (work / name / "input.json").write_text(json.dumps(provenance, indent=2))
    print(name, provenance, flush=True)


def quality(x, labels, truth=None):
    """Mean squared distance to the metacell centroid, and label purity."""
    import numpy as np

    _, codes = np.unique(labels, return_inverse=True)
    sizes = np.bincount(codes)
    centroids = np.stack([np.bincount(codes, c) for c in x.T], 1) / sizes[:, None]
    scores = {"compactness": float(((x - centroids[codes]) ** 2).sum(1).mean())}
    if truth is not None:
        _, kinds = np.unique(truth, return_inverse=True)
        table = np.zeros((len(sizes), kinds.max() + 1), dtype=np.int64)
        np.add.at(table, (codes, kinds), 1)
        scores["purity"] = float(table.max(1).sum() / len(codes))
    return scores


def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def store_worker(path):
    import bixverse as bv
    import numpy as np
    import polars as pl
    from bixverse import params as bv_params
    from scipy import sparse

    start = perf_counter()
    with np.load(path / "embedding.npz") as data:
        cells = data["cells"]
    counts, genes = sparse.load_npz(path / "counts.npz"), np.load(path / "genes.npy")
    store = bv.io.load_csr(
        path / "store",
        counts,
        pl.DataFrame({"cell_id": cells}),
        pl.DataFrame({"gene_id": genes}),
        qc=bv_params.MinQualityParams(min_unique_genes=0, min_lib_size=0, min_cells=0),
        verbose=False,
    )
    report = {"store_s": perf_counter() - start, "peak_mib": peak_mib()}
    np.testing.assert_array_equal(store.cell_ids(), cells)
    np.testing.assert_array_equal(store.gene_ids(), genes)
    (path / "store.json").write_text(json.dumps(report))


def fit_worker(path, engine, output):
    import numpy as np

    if engine == "Bixverse":
        import bixverse as bv
        from bixverse import params as bv_params
    else:
        import anndata as ad
        import pandas as pd

        if engine == ORIGINAL:
            import SEACells
        else:
            from scbix import _scbix, tl

    start = perf_counter()
    with np.load(path / "embedding.npz") as data:
        x, cells = data["pca"], data["cells"]
        truth = data.get("truth")
    target = round(len(cells) / 50)
    if engine == "Bixverse":
        store = bv.io.load_existing(path / "store")
        params = bv_params.to_rust(
            bv_params.SeacellsParams(n_sea_cells=target, k=NEIGHBORS)
        )
    else:
        obj = ad.AnnData(shape=(len(x), 0), obs=pd.DataFrame(index=cells))
        obj.obsm["X_pca"] = x
    input_s = perf_counter() - start
    start = perf_counter()
    if engine == "scbix":
        extension = _scbix.seacells

        def timed(*args):
            nonlocal native_s
            t = perf_counter()
            result = extension(*args)
            native_s = perf_counter() - t
            return result

        native_s = 0.0
        _scbix.seacells = timed  # ty: ignore[invalid-assignment]
        tl.seacells(
            obj,
            seacells_params=tl.SeacellsParams(
                n_sea_cells=target, knn=tl.KnnParams(k=NEIGHBORS)
            ),
            seed=SEED,
        )
        meta = obj.uns["seacells"]
        rss, converged = meta["rss"], meta["converged"]
        labels = obj.obs["seacells"].cat.codes.to_numpy()
        archetypes = pd.Index(cells).get_indexer(meta["archetype_obs_names"])
    elif engine == ORIGINAL:
        np.random.seed(SEED)
        model = SEACells.core.SEACells(
            obj,
            build_kernel_on="X_pca",
            n_SEACells=target,
            n_neighbors=NEIGHBORS,
            verbose=False,
        )
        model.construct_kernel_matrix()
        model.initialize_archetypes()
        # 0.3.3 raises RuntimeWarning when it has not converged
        with contextlib.suppress(RuntimeWarning):
            model.fit()
        native_s = perf_counter() - start
        assigned = model.get_hard_assignments().loc[cells, "SEACell"]
        labels = pd.factorize(assigned)[0]
        archetypes, rss = np.asarray(model.archetypes), model.RSS_iters
        converged = abs(rss[-1] - rss[-2]) < model.convergence_threshold
    else:
        native_start = perf_counter()
        result = bv._bixverse.seacells(
            str(store.cells_path),
            x,
            None,
            None,
            store.cells_to_keep,
            None,
            params,
            1e5,
            SEED,
            0,
        )
        native_s = perf_counter() - native_start
        labels = np.full(len(cells), -1, dtype=np.int32)
        for i, group in enumerate(result["metacells"]):
            labels[group] = i
        archetypes, rss = result["archetypes"], result["rss"]
        converged = len(rss) > 10 and abs(rss[-1] - rss[-2]) < np.float32(1e-3) * rss[0]
    api_s = perf_counter() - start
    memory = peak_mib()
    assert len(labels) == len(cells) and (labels >= 0).all()
    # the original can leave an archetype without any cell
    assert engine == ORIGINAL or len(archetypes) == len(np.unique(labels))
    assert (archetypes >= 0).all()
    assert np.isfinite(rss).all()
    report = dict(
        input_s=input_s,
        native_s=native_s,
        api_s=api_s,
        peak_mib=memory,
        iterations=len(rss) - 1,
        converged=bool(converged),
        requested=target,
        realised=len(np.unique(labels)),
        status="ok",
        **quality(x, labels, truth),
    )
    np.savez(output.with_suffix(".npz"), labels=labels, archetypes=archetypes, rss=rss)
    output.write_text(json.dumps(report))


def run(work, repetitions, datasets, engines, original_python, timeout, threads):
    from itertools import product

    if sys.platform != "linux":
        raise SystemExit("the benchmark pins CPUs with taskset and needs Linux")
    env = {**os.environ, **dict.fromkeys(THREAD_VARS, str(threads))}
    cpus = sorted(os.sched_getaffinity(0))[:threads]
    pin = ["taskset", "-c", ",".join(map(str, cpus))]
    script = str(Path(__file__).resolve())
    base = [*pin, sys.executable, script]
    original = [*pin, original_python, script]
    errors = []
    for dataset in datasets:
        path = work / dataset
        if "Bixverse" in engines and not (path / "store.json").exists():
            subprocess.run([*base, "store", str(path)], check=True, env=env)
        failed = set()
        for rep, engine in product(range(1, repetitions + 1), engines):
            output = path / f"{engine}-{rep}.json"
            if engine in failed:
                continue
            if output.exists():
                saved = json.loads(output.read_text())["status"]
                if saved != "ok":
                    failed.add(engine)
                    errors.append(f"{dataset} {engine}: {saved} (saved)")
                continue
            with output.with_suffix(".log").open("w") as log:
                start = perf_counter()
                try:
                    proc = subprocess.run(
                        [
                            *(original if engine == ORIGINAL else base),
                            "fit",
                            str(path),
                            engine,
                            str(output),
                        ],
                        env=env,
                        stdout=log,
                        stderr=log,
                        timeout=timeout,
                    )
                    status = f"exit {proc.returncode}" if proc.returncode else "ok"
                except subprocess.TimeoutExpired:
                    status = "timeout"
            elapsed_s = perf_counter() - start
            if status != "ok":
                tail = (
                    output.with_suffix(".log")
                    .read_text(errors="replace")
                    .splitlines()[-7:]
                )
                output.write_text(
                    json.dumps(
                        dict(
                            status=status,
                            elapsed_s=elapsed_s,
                            error=" | ".join(tail),
                        )
                    )
                )
                failed.add(engine)
                errors.append(f"{dataset} {engine}: {status}")
            report = json.loads(output.read_text())
            if status == "ok":
                report["elapsed_s"] = elapsed_s
                output.write_text(json.dumps(report))
            print(dataset, engine, rep, report, flush=True)
    if errors:
        raise SystemExit(f"failed fits: {', '.join(errors)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("downloads", type=Path)
    p.add_argument("work", type=Path)
    p = commands.add_parser("add")
    p.add_argument("work", type=Path)
    p.add_argument("name")
    p.add_argument("h5ad", type=Path)
    p.add_argument("--label-key")
    p = commands.add_parser("run")
    p.add_argument("work", type=Path)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--datasets", nargs="+", default=list(FILES))
    p.add_argument(
        "--engines",
        nargs="+",
        choices=(*ENGINES, ORIGINAL),
        default=list(ENGINES),
    )
    p.add_argument("--original-python", default=sys.executable)
    p.add_argument("--timeout", type=float, default=1200, help="Seconds per fit.")
    p.add_argument("--threads", type=int, default=THREADS)
    for command in ("store", "fit"):
        p = commands.add_parser(command)
        p.add_argument("path", type=Path)
        if command == "fit":
            p.add_argument("engine", choices=(*ENGINES, ORIGINAL))
        if command != "store":
            p.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.downloads, args.work)
    elif args.command == "add":
        add(args.work, args.name, args.h5ad, args.label_key)
    elif args.command == "run":
        run(
            args.work,
            args.repeat,
            args.datasets,
            args.engines,
            args.original_python,
            args.timeout,
            args.threads,
        )
    elif args.command == "store":
        store_worker(args.path)
    elif args.command == "fit":
        fit_worker(args.path, args.engine, args.output)
