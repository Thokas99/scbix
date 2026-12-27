"""Rust implementations of single cell methods for AnnData.

Public API lives in `scbix.tl`, scanpy style, `scbix.io`, fast h5ad, Zarr and
mtx readers, and `scbix.knn`, which re-exports the optional `ann-search`
estimators:

    >>> import scbix as sb
    >>> sb.tl.umap(adata)  # doctest: +SKIP

`tl.umap` and `tl.tsne` come from `manifolds_rs` and need the `manifolds` extra.
"""

from . import io, knn, tl
from ._scbix import __version__

__all__ = ["__version__", "io", "knn", "tl"]
