"""Lazy re-exports from the sibling wheels.

The function handed back is the sibling's own object, so its signature and
docstring are the ones maintained there. A missing wheel raises an ImportError
naming the extra.
"""

from collections.abc import Callable
from importlib import import_module

from beartype import beartype

###########
# Globals #
###########

# name -> (module, extra, install note). bonsai_rs has numpy `bonsai` and
# `sanity` at the top level; the AnnData ones live in `_anndata`, public as the
# lazy `bonsai_rs.anndata`.
EXTERNAL: dict[str, tuple[str, str, str]] = {
    "tsne": ("manifolds_rs", "manifolds", ""),
    "umap": ("manifolds_rs", "manifolds", ""),
    "nebula": ("edge_rs", "edge", " (edge-rs needs Python >= 3.11)"),
    "edger": ("edge_rs", "edge", " (edge-rs needs Python >= 3.11)"),
    "edger_binomial": ("edge_rs", "edge", " (edge-rs needs Python >= 3.11)"),
    "bonsai": ("bonsai_rs._anndata", "bonsai", ""),
    "sanity": ("bonsai_rs._anndata", "bonsai", ""),
}


#############
# Functions #
#############


@beartype
def lazy(name: str) -> Callable[..., object]:
    """Import `name` from the wheel that owns it.

    Args:
        name: A key of `EXTERNAL`.

    Returns:
        The sibling wheel's function.

    Raises:
        ImportError: If the wheel or its `anndata` extra is not installed.
    """
    module, extra, note = EXTERNAL[name]
    try:
        return getattr(import_module(module), name)
    except ImportError as e:
        package = module.split(".")[0]
        raise ImportError(
            f"scbix.tl.{name} needs {package}: uv add 'scbix[{extra}]'{note}"
        ) from e
