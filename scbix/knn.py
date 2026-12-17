"""Lazy re-exports of the `ann-search` estimators."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ann_search import (
        CagraGpuIndex,
        ExhaustiveGpuIndex,
        ExhaustiveIndex,
        HnswIndex,
        IvfGpuIndex,
        IvfIndex,
        KmknnIndex,
        NNDescentIndex,
        PipnnGpuIndex,
        PipnnIndex,
        gpu_available,
    )

__all__ = [
    "CagraGpuIndex",
    "ExhaustiveGpuIndex",
    "ExhaustiveIndex",
    "HnswIndex",
    "IvfGpuIndex",
    "IvfIndex",
    "KmknnIndex",
    "NNDescentIndex",
    "PipnnGpuIndex",
    "PipnnIndex",
    "gpu_available",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        return getattr(import_module("ann_search"), name)
    except ImportError as e:
        raise ImportError("scbix.knn requires ann-search: uv add 'scbix[knn]'") from e
