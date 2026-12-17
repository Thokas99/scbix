"""Rust implementations of single cell methods for AnnData.

Public API lives in `scbix.tl`, scanpy style, and `scbix.knn`, which re-exports
the optional `ann-search` estimators:

    >>> import scbix as sb
    >>> sb.tl.umap(adata)  # doctest: +SKIP

`tl.umap` and `tl.tsne` come from `manifolds_rs` and need the `manifolds` extra.
"""

from . import knn, tl
from ._scbix import __version__

__all__ = ["__version__", "knn", "tl"]
