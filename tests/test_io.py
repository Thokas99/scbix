"""scbix.io readers against anndata and scipy."""

import gzip
import shutil

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import io as spio
from scipy import sparse

from scbix import io as sio

pytestmark = pytest.mark.native


@pytest.fixture
def adata() -> ad.AnnData:
    """Mixed AnnData: int counts, float layer, CSC layer, raw, obsp, obs types."""
    rng = np.random.default_rng(7)
    n_obs, n_vars = 200, 50
    counts = sparse.random(
        n_obs, n_vars, density=0.2, format="csr", dtype=np.float32, rng=rng
    )
    counts.data = np.ceil(counts.data * 20)
    a = ad.AnnData(
        X=counts.astype(np.int32),
        obs=pd.DataFrame(
            {
                "cluster": pd.Categorical(rng.choice(["a", "b", "c"], n_obs)),
                "score": rng.standard_normal(n_obs),
                "flag": pd.array(rng.random(n_obs) > 0.5, dtype="boolean"),
            },
            index=[f"c{i}" for i in range(n_obs)],
        ),
        var=pd.DataFrame(index=[f"g{i}" for i in range(n_vars)]),
    )
    a.layers["norm"] = counts.multiply(1 / counts.sum(1).A.clip(1)).tocsr()
    a.layers["csc"] = counts.tocsc().astype(np.float64)
    a.obsm["X_pca"] = rng.standard_normal((n_obs, 5)).astype(np.float32)
    a.obsp["connectivities"] = sparse.random(
        n_obs, n_obs, density=0.05, rng=rng
    ).tocsr()
    a.uns["note"] = "x"
    a.raw = a
    return a


def _assert_same(got: ad.AnnData, want: ad.AnnData) -> None:
    """Compare matrices exactly (format and dtype included) and frames."""
    pairs = [(got.X, want.X), (got.raw.X, want.raw.X)]
    pairs += [(got.layers[k], want.layers[k]) for k in want.layers]
    pairs += [(got.obsp[k], want.obsp[k]) for k in want.obsp]
    for x, y in pairs:
        assert x.format == y.format
        assert x.dtype == y.dtype
        assert (x != y).nnz == 0
    pd.testing.assert_frame_equal(got.obs, want.obs)
    pd.testing.assert_frame_equal(got.var, want.var)
    np.testing.assert_array_equal(got.obsm["X_pca"], want.obsm["X_pca"])
    assert got.uns["note"] == want.uns["note"]


@pytest.mark.parametrize("compression", [None, "gzip", "lzf"])
def test_read_h5ad_matches_anndata(adata, tmp_path, compression):
    path = tmp_path / "a.h5ad"
    adata.write_h5ad(path, compression=compression)
    _assert_same(sio.read_h5ad(path), ad.read_h5ad(path))


@pytest.mark.parametrize("cname", ["lz4", "zstd", "zlib"])
def test_read_h5ad_blosc_matrices(adata, tmp_path, cname):
    # Blosc on the sparse arrays only: anndata cannot read blosc strings back.
    hdf5plugin = pytest.importorskip("hdf5plugin")
    path = tmp_path / "a.h5ad"
    adata.write_h5ad(path)
    with h5py.File(path, "a") as f:
        for group in ["X", "layers/csc", "raw/X"]:
            for key in ["data", "indices", "indptr"]:
                values = f[group][key][:]
                del f[group][key]
                f[group].create_dataset(
                    key,
                    data=values,
                    chunks=(min(64, len(values)),),
                    **hdf5plugin.Blosc(cname=cname),
                )
    _assert_same(sio.read_h5ad(path), ad.read_h5ad(path))


def test_read_zarr_matches_anndata(adata, tmp_path):
    pytest.importorskip("zarr")
    path = tmp_path / "a.zarr"
    adata.write_zarr(path)
    _assert_same(sio.read_zarr(path), ad.read_zarr(path))


@pytest.fixture
def counts() -> sparse.csr_matrix:
    """Integer counts, 30 cells x 40 genes."""
    rng = np.random.default_rng(3)
    m = sparse.random(30, 40, density=0.3, format="csr", rng=rng)
    m.data = np.ceil(m.data * 10)
    return m


@pytest.mark.parametrize("gz", [False, True])
def test_read_mtx_matches_scipy(counts, tmp_path, gz):
    path = tmp_path / "m.mtx"
    spio.mmwrite(path, counts.astype(np.int64), field="integer")
    if gz:
        with path.open("rb") as src, gzip.open(f"{path}.gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
        path = tmp_path / "m.mtx.gz"
    x = sio.read_mtx(path).X
    assert x.format == "csr"
    assert x.dtype == np.float32
    assert x.has_sorted_indices
    assert (x != counts).nnz == 0


def test_read_mtx_rejects_non_counts(tmp_path):
    path = tmp_path / "m.mtx"
    path.write_text("%%MatrixMarket matrix coordinate real general\n2 2 1\n1 1 0.5\n")
    with pytest.raises(ValueError, match="count"):
        sio.read_mtx(path)


def _write_10x(counts: sparse.csr_matrix, path, *, feature_types: list[str]) -> None:
    """Write a Cell Ranger v3 directory: genes x cells mtx, gzipped files."""
    path.mkdir()
    n_cells = counts.shape[0]
    spio.mmwrite(path / "matrix.mtx", counts.T.astype(np.int64), field="integer")
    features = "".join(
        f"ENSG{g}\tsym{g % 7}\t{t}\n" for g, t in enumerate(feature_types)
    )
    (path / "features.tsv").write_text(features)
    (path / "barcodes.tsv").write_text("".join(f"cell{c}\n" for c in range(n_cells)))
    for name in ["matrix.mtx", "features.tsv", "barcodes.tsv"]:
        with (
            (path / name).open("rb") as src,
            gzip.open(path / f"{name}.gz", "wb") as dst,
        ):
            shutil.copyfileobj(src, dst)


def test_read_10x_mtx(counts, tmp_path):
    n_genes = counts.shape[1]
    types = ["Gene Expression"] * (n_genes - 4) + ["Antibody Capture"] * 4
    _write_10x(counts, tmp_path / "tenx", feature_types=types)

    a = sio.read_10x_mtx(tmp_path / "tenx")
    assert a.shape == (counts.shape[0], n_genes - 4)
    assert (counts[:, : n_genes - 4] != a.X).nnz == 0
    assert a.obs_names[0] == "cell0"
    assert a.var_names.is_unique
    assert list(a.var.columns) == ["gene_ids", "feature_types"]

    b = sio.read_10x_mtx(tmp_path / "tenx", var_names="gene_ids", gex_only=False)
    assert b.shape == counts.shape
    assert b.var_names[0] == "ENSG0"
    assert (counts != b.X).nnz == 0
