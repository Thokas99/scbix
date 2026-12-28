"""Hotspot against stored output of YosefLab/hotspot (hotspotsc).

`tests/reference/make_hotspot_reference.py` runs hotspotsc on a 500 x 1000 PBMC3k
subset with the same exact kNN graph scbix reads, and stores its autocorrelation,
gene-gene Z and module labels. These tests compare scbix with those files and never
import hotspotsc. The stored output does not include the Bernoulli model.
"""

# %% Imports
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import scbix as sb

# %% Paths
REFERENCE = Path(__file__).parent / "reference"
Z_ATOL = 1e-3
FDR_THRESHOLD = 0.05


@pytest.fixture(scope="module")
def meta() -> dict:
    return json.loads((REFERENCE / "hotspot_reference.json").read_text())


@pytest.fixture(scope="module")
def expected() -> dict[str, np.ndarray]:
    with np.load(REFERENCE / "hotspot_expected.npz") as f:
        return {key: f[key] for key in f.files}


@pytest.fixture
def adata() -> ad.AnnData:
    a = ad.read_h5ad(REFERENCE / "hotspot_fixture.h5ad")
    a.layers["counts"] = a.X.copy()
    return a


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """True when two labellings are identical up to renaming, i.e. ARI = 1."""
    table = pd.crosstab(a, b).to_numpy() > 0
    return bool(table.sum(axis=0).max() == 1 and table.sum(axis=1).max() == 1)


@pytest.mark.parametrize("model", ["danb", "normal"])
def test_autocorrelation_matches_hotspotsc(adata, expected, model):
    assert list(adata.var_names) == list(expected["var_names"])
    params = sb.tl.HotspotParams(model=model, weighted_graph=False)
    sb.tl.hotspot_autocor(adata, hotspot_params=params, verbose=False)

    z = adata.var["hotspot_z"].to_numpy()
    fdr = adata.var["hotspot_fdr"].to_numpy()
    np.testing.assert_allclose(z, expected[f"{model}_Z"], rtol=0, atol=Z_ATOL)
    flips = (fdr < FDR_THRESHOLD) != (expected[f"{model}_FDR"] < FDR_THRESHOLD)
    assert not flips.any(), adata.var_names[flips].tolist()


@pytest.mark.parametrize("model", ["danb", "normal"])
def test_gene_correlation_and_modules_match_hotspotsc(adata, expected, meta, model):
    genes = [str(g) for g in expected["pair_genes"]]
    params = sb.tl.HotspotParams(model=model, weighted_graph=False)
    sb.tl.hotspot_autocor(adata, hotspot_params=params, verbose=False)
    sb.tl.hotspot_gene_cor(adata, genes=genes, hotspot_params=params, verbose=False)

    entry = adata.uns["hotspot"]["gene_cor"]
    assert list(entry["genes"]) == genes
    np.testing.assert_allclose(
        np.asarray(entry["z"]), expected[f"{model}_pair_z"], rtol=0, atol=Z_ATOL
    )

    sb.tl.hotspot_modules(
        adata, fdr_threshold=meta["fdr_threshold"], min_size=meta["min_module_size"]
    )
    # scbix leaves unassigned genes missing; hotspotsc labels them -1.
    labels = adata.var.loc[genes, "hotspot_module"].astype(object)
    got = pd.to_numeric(labels, errors="coerce").fillna(-1).to_numpy(dtype=int)
    want = expected[f"{model}_modules"]
    assert len(set(want) - {-1}) >= 2, "reference has no modules to compare"
    assert _same_partition(got, want)
