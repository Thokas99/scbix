"""Fast readers for h5ad, Zarr and Matrix Market (mtx) files.

Drop-in for ``anndata.read_h5ad``, ``anndata.read_zarr``, ``scanpy.read_mtx``
and ``scanpy.read_10x_mtx``. In h5ad and Zarr, sparse matrices (``X``,
layers, ``raw/X``, ``obsp``, ...) are decoded in Rust straight into the
buffers scipy wraps, and everything else goes through ``anndata``'s own
element readers. mtx files are parsed in parallel in Rust.
"""

from __future__ import annotations

import csv
from os import PathLike
from pathlib import Path
from typing import Any, Literal, cast

import anndata
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from anndata.experimental import read_dispatched
from beartype import beartype

from . import _scbix
from .tl._params import CONF

###########
# Globals #
###########

_SPARSE = {"csr_matrix": sp.csr_matrix, "csc_matrix": sp.csc_matrix}
_INT32_MAX = np.iinfo(np.int32).max


@beartype(conf=CONF)
def _narrow_indptr(indices: np.ndarray, indptr: np.ndarray) -> np.ndarray:
    """Match indptr to int32 indices where it fits.

    scipy scans every index to pick a common index dtype when the two differ,
    so narrowing indptr (small) up front keeps the wrap free.
    """
    if (
        indices.dtype == np.int32
        and indptr.dtype != np.int32
        and indptr[-1] <= _INT32_MAX
    ):
        return indptr.astype(np.int32)
    return indptr


@beartype(conf=CONF)
def _read_store(path: Path, root: Any) -> AnnData:
    """Read an AnnData from an open h5ad file or Zarr group."""
    # `root` is an h5py.File or a zarr.Group, typed Any because zarr is not a
    # dependency: anndata on Python 3.10 does not pull it in.
    if any(key.startswith("raw.") for key in root):
        msg = f"{path} uses the pre-0.7 AnnData layout, read it with anndata"
        raise ValueError(msg)

    def callback(read_func: Any, elem_name: str, elem: Any, *, iospec: Any) -> Any:
        if iospec.encoding_type == "anndata" or elem_name.endswith("/"):
            elems: dict[str, Any] = {
                k: read_dispatched(elem[k], callback) for k in elem
            }
            return AnnData(**elems)
        cls = _SPARSE.get(iospec.encoding_type)
        if cls is None:
            return read_func(elem)
        data, indices, indptr = _scbix.read_sparse_arrays(path, elem_name.lstrip("/"))
        n_rows, n_cols = (int(n) for n in elem.attrs["shape"])
        indptr = _narrow_indptr(indices, indptr)
        return cls((data, indices, indptr), shape=(n_rows, n_cols), copy=False)

    return cast("AnnData", read_dispatched(root, callback=callback))


@beartype(conf=CONF)
def read_h5ad(filename: str | PathLike[str]) -> AnnData:
    """Read an h5ad file into memory.

    Same result as ``anndata.read_h5ad(filename)``. Sparse matrices are read
    by Rust: gzip chunks decompress in parallel; uncompressed, lzf and blosc
    datasets are read serially through HDF5.

    Args:
        filename: Path to the ``.h5ad`` file.

    Returns:
        The AnnData object.

    Raises:
        ValueError: If the file uses the pre-0.7 AnnData layout, or a sparse
            matrix uses a filter other than gzip, lzf or blosc.
    """
    path = Path(filename)
    with h5py.File(path, "r") as f:
        return _read_store(path, f)


@beartype(conf=CONF)
def read_zarr(store: str | PathLike[str]) -> AnnData:
    """Read a local Zarr store (v2 or v3) into memory.

    Same result as ``anndata.read_zarr(store)``. Sparse matrices are read by
    Rust (zstd, gzip, zlib and blosc).

    Args:
        store: Path to the Zarr directory.

    Returns:
        The AnnData object.

    Raises:
        ValueError: If the store uses the pre-0.7 AnnData layout.
    """
    import zarr

    path = Path(store)
    return _read_store(path, zarr.open_group(path, mode="r"))


@beartype(conf=CONF)
def _mtx_csr(path: Path, *, cells_as_rows: bool) -> sp.csr_matrix:
    """Parse an mtx file into a cells x genes float32 CSR."""
    data, indices, indptr, shape = _scbix.read_mtx(path, cells_as_rows)
    indptr = _narrow_indptr(indices, indptr)
    return sp.csr_matrix((data, indices, indptr), shape=shape, copy=False)


@beartype(conf=CONF)
def read_mtx(filename: str | PathLike[str]) -> AnnData:
    """Read a Matrix Market file, rows as observations.

    Same orientation as ``scanpy.read_mtx``. The file may be gzipped. Values
    must be non-negative integral counts (``integer``, ``real`` or
    ``pattern`` fields), stored as float32. Entries are sorted within each
    row, and duplicate coordinates are kept, not summed.

    Args:
        filename: Path to the ``.mtx`` or ``.mtx.gz`` file.

    Returns:
        The AnnData object with a CSR ``X``.

    Raises:
        ValueError: If a value is not a non-negative integral count, an entry
            line is malformed, or the number of entries does not match the
            header.
    """
    return AnnData(X=_mtx_csr(Path(filename), cells_as_rows=True))


@beartype(conf=CONF)
def _read_tsv(path: Path) -> pd.DataFrame:
    """Read a headerless tsv as strings, the way scanpy does."""
    return pd.read_csv(
        path, sep="\t", header=None, dtype=str, na_filter=False, quoting=csv.QUOTE_NONE
    )


@beartype(conf=CONF)
def read_10x_mtx(
    path: str | PathLike[str],
    *,
    var_names: Literal["gene_symbols", "gene_ids"] = "gene_symbols",
    make_unique: bool = True,
    gex_only: bool = True,
    prefix: str | None = None,
    compressed: bool = True,
) -> AnnData:
    """Read a 10x Genomics mtx directory.

    Mirrors ``scanpy.read_10x_mtx`` (Cell Ranger v2 and v3+), without the
    h5ad cache. ``X`` is a cells x genes float32 CSR, parsed straight in that
    orientation.

    Args:
        path: Directory with the ``matrix.mtx``, ``features.tsv`` (``genes.tsv``
            for v2) and ``barcodes.tsv`` files.
        var_names: Which feature column becomes the variable index.
        make_unique: Make the variable index unique by appending ``-1``,
            ``-2``, ... when it is ``gene_symbols``.
        gex_only: Keep only ``Gene Expression`` features (v3+).
        prefix: Prefix in front of every file name, e.g. ``patientA_``.
        compressed: Whether the v3+ files are gzipped. ``False`` for STARsolo
            output. No effect on v2 files.

    Returns:
        The AnnData object.

    Raises:
        ValueError: If a matrix value is not a non-negative integral count, an
            entry line is malformed, or the number of entries does not match
            the header.
    """
    path = Path(path)
    prefix = prefix or ""
    is_legacy = (path / f"{prefix}genes.tsv").is_file()
    suffix = "" if is_legacy else (".gz" if compressed else "")

    x = _mtx_csr(path / f"{prefix}matrix.mtx{suffix}", cells_as_rows=False)
    genes = _read_tsv(
        path / f"{prefix}{'genes' if is_legacy else 'features'}.tsv{suffix}"
    )
    barcodes = _read_tsv(path / f"{prefix}barcodes.tsv{suffix}")

    match var_names:
        case "gene_symbols":
            index = pd.Index(genes[1].array)
            var = pd.DataFrame(
                {"gene_ids": genes[0].array},
                index=anndata.utils.make_index_unique(index) if make_unique else index,
            )
        case "gene_ids":
            var = pd.DataFrame(
                {"gene_symbols": genes[1].array}, index=pd.Index(genes[0].array)
            )
        case _:
            msg = "`var_names` needs to be 'gene_symbols' or 'gene_ids'"
            raise ValueError(msg)
    if not is_legacy:
        var["feature_types"] = genes[2].array
    adata = AnnData(X=x, obs=pd.DataFrame(index=pd.Index(barcodes[0].array)), var=var)

    if is_legacy or not gex_only:
        return adata
    gex = (adata.var["feature_types"] == "Gene Expression").to_numpy()
    # Skip the copy when every feature is gene expression, the common case.
    return adata if gex.all() else adata[:, gex].copy()
