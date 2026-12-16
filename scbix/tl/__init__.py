"""Tools, scanpy style: `fn(adata, *, ..., key_added=..., copy=False)`.

`umap` and `tsne` (manifolds-rs), `nebula` (edge-rs), `sanity` and `bonsai`
(bonsai-rs) are the sibling wheels' own AnnData functions, imported on first
access so their extras stay optional.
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
from ._milo import (
    EdgerParams,
    MiloDeParams,
    MiloGroupParams,
    milo_da,
    milo_de,
    milo_group_de,
    milo_group_markers,
    milo_group_nhoods,
    milo_nhoods,
)
from ._seacells import SeacellsParams, seacells

__all__ = [
    "EdgerParams",
    "HotspotParams",
    "KnnParams",
    "MiloDeParams",
    "MiloGroupParams",
    "ScdblfinderParams",
    "SeacellsParams",
    "bonsai",
    "hotspot_autocor",
    "hotspot_gene_cor",
    "hotspot_modules",
    "milo_da",
    "milo_de",
    "milo_group_de",
    "milo_group_markers",
    "milo_group_nhoods",
    "milo_nhoods",
    "nebula",
    "sanity",
    "scdblfinder",
    "seacells",
    "tsne",
    "umap",
]

if TYPE_CHECKING:
    from bonsai_rs._anndata import bonsai, sanity
    from edge_rs import nebula
    from manifolds_rs import tsne, umap


@beartype
def __getattr__(name: str) -> object:
    if name in EXTERNAL:
        return lazy(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
