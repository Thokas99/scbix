"""Regenerate the Hotspot reference fixture from YosefLab/hotspot (hotspotsc).

Run it in its own environment: hotspotsc 1.1.3 breaks on pandas 3
(`create_modules` fills the diagonal of a read-only array), so pin pandas below 3.

    uv venv --python 3.12 /tmp/hsvenv
    VIRTUAL_ENV=/tmp/hsvenv uv pip install hotspotsc scanpy "pandas<3" click
    /tmp/hsvenv/bin/python tests/reference/make_hotspot_reference.py \
        --data pbmc3k_raw.h5ad

`--data` is the raw PBMC3k counts (`scanpy.datasets.pbmc3k()`). The script writes,
next to itself:

- `hotspot_fixture.h5ad`: counts in X, a PCA and the exact kNN graph in scanpy layout
- `hotspot_expected.npz`: hotspotsc autocorrelation (C, Z, FDR), gene-gene Z and
  module labels for the danb and normal models
- `hotspot_reference.json`: versions, seed and settings
"""

# %% Imports
import json
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import click
import hotspot
import numpy as np
import scanpy as sc
from scipy import sparse

# %% Settings
SEED = 0
N_CELLS = 500
N_GENES = 1000
N_NEIGHBOURS = 15
N_PAIR_GENES = 100
MIN_MODULE_SIZE = 5
FDR_THRESHOLD = 0.05
MODELS = ("danb", "normal")
HERE = Path(__file__).parent


@click.command()
@click.option(
    "--data",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Raw PBMC3k counts as h5ad.",
)
@click.option("--jobs", type=int, default=4, show_default=True)
def main(data: Path, jobs: int) -> None:
    # %% Subset: random cells, then the genes detected in most of them
    full = ad.read_h5ad(data)
    full.var_names_make_unique()
    rng = np.random.default_rng(SEED)
    cells = np.sort(rng.choice(full.n_obs, size=N_CELLS, replace=False))
    sub = full[cells].copy()
    detected = np.asarray((sub.X > 0).sum(axis=0)).ravel()
    keep = np.sort(np.argsort(-detected, kind="stable")[:N_GENES])
    sub = sub[:, keep].copy()
    counts = sparse.csr_matrix(sub.X.astype(np.uint16))

    # %% Embedding: PCA of log-normalised expression, as in docs/vignettes/hotspot.py
    norm = sub.copy()
    sc.pp.normalize_total(norm)
    sc.pp.log1p(norm)
    sc.pp.pca(norm, n_comps=20, random_state=SEED)
    fixture = ad.AnnData(counts, obs=sub.obs[[]].copy(), var=sub.var[[]].copy())
    fixture.obsm["X_pca"] = norm.obsm["X_pca"].astype(np.float32)
    fixture.layers["counts"] = fixture.X.copy()

    # %% Graph: hotspotsc builds the exact kNN graph, scbix receives the same
    # neighbours as a scanpy-style distance matrix (k stored, k + 1 in the params).
    graph = hotspot.Hotspot(
        fixture, layer_key="counts", model="danb", latent_obsm_key="X_pca"
    )
    graph.create_knn_graph(
        weighted_graph=False, n_neighbors=N_NEIGHBOURS, approx_neighbors=False
    )
    neighbours = graph.neighbors.to_numpy()
    pca = fixture.obsm["X_pca"]
    dist = np.linalg.norm(pca[neighbours] - pca[:, None, :], axis=2)
    fixture.obsp["distances"] = sparse.csr_matrix(
        (
            dist.astype(np.float32).ravel(),
            neighbours.ravel(),
            np.arange(0, neighbours.size + 1, N_NEIGHBOURS),
        ),
        shape=(fixture.n_obs, fixture.n_obs),
    )
    fixture.uns["neighbors"] = {
        "connectivities_key": "connectivities",
        "distances_key": "distances",
        "params": {
            "n_neighbors": N_NEIGHBOURS + 1,
            "method": "umap",
            "metric": "euclidean",
        },
    }

    # %% Reference run: autocorrelation, gene-gene Z and modules per model
    expected: dict[str, np.ndarray] = {
        "var_names": fixture.var_names.to_numpy(dtype=str)
    }
    pair_genes: list[str] = []
    for model in MODELS:
        ref = hotspot.Hotspot(
            fixture, layer_key="counts", model=model, latent_obsm_key="X_pca"
        )
        ref.create_knn_graph(
            weighted_graph=False, n_neighbors=N_NEIGHBOURS, approx_neighbors=False
        )
        auto = ref.compute_autocorrelations(jobs=jobs).reindex(fixture.var_names)
        for column in ("C", "Z", "FDR"):
            expected[f"{model}_{column}"] = auto[column].to_numpy()

        # The same genes for both models: the strongest danb autocorrelation.
        if not pair_genes:
            pair_genes = list(auto["Z"].sort_values(ascending=False).index)
            pair_genes = pair_genes[:N_PAIR_GENES]
        z_pairs = ref.compute_local_correlations(pair_genes, jobs=jobs)
        z_pairs = z_pairs.loc[pair_genes, pair_genes]
        expected[f"{model}_pair_z"] = z_pairs.to_numpy()
        # core_only=True is the setting scbix's module assignment follows.
        labels = ref.create_modules(
            min_gene_threshold=MIN_MODULE_SIZE,
            core_only=True,
            fdr_threshold=FDR_THRESHOLD,
        )
        expected[f"{model}_modules"] = labels.loc[pair_genes].to_numpy(dtype=int)
        n_modules = len(set(expected[f"{model}_modules"]) - {-1})
        click.echo(f"{model}: {n_modules} modules over {N_PAIR_GENES} genes")
    expected["pair_genes"] = np.array(pair_genes)

    # %% Save
    # The test rebuilds the layer from X; storing both would double the file.
    del fixture.layers["counts"]
    fixture.write_h5ad(HERE / "hotspot_fixture.h5ad", compression="gzip")
    np.savez_compressed(HERE / "hotspot_expected.npz", **expected)
    meta = {
        "dataset": "PBMC3k raw counts (scanpy.datasets.pbmc3k)",
        "seed": SEED,
        "n_cells": N_CELLS,
        "n_genes": N_GENES,
        "n_neighbours": N_NEIGHBOURS,
        "n_pair_genes": N_PAIR_GENES,
        "min_module_size": MIN_MODULE_SIZE,
        "fdr_threshold": FDR_THRESHOLD,
        "models": list(MODELS),
        "graph": "exact kNN, unweighted, neighborhood_factor 3 (hotspotsc defaults)",
        "versions": {
            name: version(name)
            for name in ("hotspotsc", "scanpy", "anndata", "numpy", "pandas", "scipy")
        },
    }
    (HERE / "hotspot_reference.json").write_text(json.dumps(meta, indent=2) + "\n")
    for name in ("hotspot_fixture.h5ad", "hotspot_expected.npz"):
        click.echo(f"{name}: {(HERE / name).stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
