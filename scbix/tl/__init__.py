"""Tools, scanpy style: `fn(adata, *, ..., key_added=..., copy=False)`.

`umap` and `tsne` (manifolds-rs), `nebula`, `edger` and `edger_binomial`
(edge-rs), `sanity` and `bonsai` (bonsai-rs) are the sibling wheels' own
AnnData functions, imported on first access so their extras stay optional.
"""

from typing import TYPE_CHECKING

from beartype import beartype

from ._doublets import KnnParams, ScdblfinderParams, scdblfinder
from ._external import EXTERNAL, lazy
from ._hotspot import (
    HotspotParams,
    hotspot_autocor,
    hotspot_gene_cor,
    hotspot_modules,
)
from ._seacells import SeacellsParams, seacells

__all__ = [
    "HotspotParams",
    "KnnParams",
    "ScdblfinderParams",
    "SeacellsParams",
    "bonsai",
    "edger",
    "edger_binomial",
    "hotspot_autocor",
    "hotspot_gene_cor",
    "hotspot_modules",
    "nebula",
    "sanity",
    "scdblfinder",
    "seacells",
    "tsne",
    "umap",
]

if TYPE_CHECKING:
    from bonsai_rs._anndata import bonsai, sanity
    from edge_rs import edger, edger_binomial, nebula
    from manifolds_rs import tsne, umap


@beartype
def __getattr__(name: str) -> object:
    if name in EXTERNAL:
        return lazy(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
