"""Hotspot gene autocorrelation, pair correlation and modules for AnnData."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal

import numpy as np
import pandas as pd
from anndata import AnnData
from beartype import beartype
from scipy import sparse

from .. import _scbix
from .._validate import LayerRef, _counts, _layer_key
from ._params import CONF, check_ranges

###########
# Globals #
###########

# name -> (low, high, low_open, high_open); `None` values are skipped.
_HOTSPOT_RANGES = {"neighborhood_factor": (0, None, True, True)}

# Result key from the Rust engine -> `var` column suffix.
_AUTOCOR_FIELDS = {
    "gearys_c": "_c",
    "z_score": "_z",
    "pval": "_pval",
    "fdr": "_fdr",
}


@beartype(conf=CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class HotspotParams:
    """Hotspot parameters with bixverse defaults.

    Defaults match ``bixverse.params.HotspotParams``. Its neighbour search
    fields are absent: the graph comes from ``sc.pp.neighbors``.

    Attributes:
        model: Null model for the counts.
        normalise: Centre the counts under the model before scoring.
        weighted_graph: Gaussian kernel on the neighbour distances. ``False``
            gives every edge a weight of one, as the reference implementation.
        neighborhood_factor: Kernel width is the ``ceil(k / neighborhood_factor)``-th
            neighbour distance. Only read when ``weighted_graph`` is ``True``.
    """

    model: Literal["danb", "normal", "bernoulli"] = "danb"
    normalise: bool = True
    weighted_graph: bool = False
    neighborhood_factor: float = 3.0

    def __post_init__(self) -> None:
        check_ranges(self, _HOTSPOT_RANGES)

    def to_rust(self) -> dict[str, Any]:
        """Return the flat parameter mapping accepted by the Rust engine."""
        return asdict(self)


def _check_target(adata: AnnData, key_added: str, copy: bool) -> None:
    """Reject output keys H5AD cannot store and views that cannot be written."""
    if key_added in {"", ".", "_index"} or "/" in key_added or "\0" in key_added:
        raise ValueError("key_added must be a valid H5AD column name")
    if adata.is_view and not copy:
        raise ValueError("Hotspot cannot annotate an AnnData view; use copy=True")


def _hotspot_graph(adata: AnnData, neighbors_key: str) -> tuple[np.ndarray, np.ndarray]:
    """Neighbour graph as ``(cells, k)`` indices and ascending distances."""
    info = adata.uns.get(neighbors_key)
    if not isinstance(info, dict) or info.get("distances_key") not in adata.obsp:
        raise ValueError(
            f"no neighbour graph under uns[{neighbors_key!r}]; "
            "run sc.pp.neighbors first"
        )
    dist = sparse.csr_matrix(adata.obsp[info["distances_key"]])
    k = np.diff(dist.indptr)
    if k[0] == 0 or np.any(k != k[0]):
        raise ValueError(
            "every cell needs the same number of neighbours, at least one; "
            "rerun sc.pp.neighbors after subsetting cells"
        )
    values = dist.data.reshape(-1, k[0])
    order = np.argsort(values, axis=1, kind="stable")
    idx = np.take_along_axis(dist.indices.reshape(-1, k[0]), order, axis=1)
    return (
        np.ascontiguousarray(idx, dtype=np.uint32),
        np.ascontiguousarray(
            np.take_along_axis(values, order, axis=1), dtype=np.float32
        ),
    )


def _kernel_args(
    adata: AnnData, layer: str | None, neighbors_key: str
) -> tuple[Any, ...]:
    """Counts and graph in the argument order of the Rust Hotspot bindings."""
    counts, _ = _counts(adata, layer)
    idx, dist = _hotspot_graph(adata, neighbors_key)
    return (
        counts.data,
        counts.indices.astype(np.int32, copy=False),
        counts.indptr.astype(np.int64, copy=False),
        counts.shape,
        counts.format == "csr",
        idx,
        dist,
    )


@beartype
def hotspot_autocor(
    adata: AnnData,
    *,
    layer: LayerRef = "counts",
    neighbors_key: str = "neighbors",
    hotspot_params: HotspotParams | None = None,
    key_added: str = "hotspot",
    copy: bool = False,
    verbose: bool = True,
) -> AnnData | None:
    """Score every gene for autocorrelation over the neighbour graph (Hotspot).

    Counts are borrowed when they are already canonical uint32: do not mutate
    them during the call.

    Args:
        adata: AnnData with raw integer counts and an ``sc.pp.neighbors`` graph.
        layer: Layer name or AnnData accessor holding the raw counts. Use
            ``None`` or ``A.X`` for X.
        neighbors_key: The ``uns`` key ``sc.pp.neighbors`` wrote.
        hotspot_params: Model and graph settings. ``None`` uses the defaults.
        key_added: Prefix for the ``var`` columns and the ``uns`` entry.
            Existing outputs are replaced.
        copy: Return an annotated copy instead of mutating ``adata``.
        verbose: Print progress.

    Returns:
        The annotated copy when ``copy=True``, otherwise ``None``. Writes
        Geary's C, Z-score, p-value and FDR to ``var[f"{key_added}_c"]``,
        ``_z``, ``_pval`` and ``_fdr``, and the run settings to
        ``uns[key_added]["params"]``. Drops the earlier gene correlations and
        ``var[f"{key_added}_module"]``.

    Raises:
        ValueError: If the counts are not non-negative integers, or the
            neighbour graph is missing or has unequal neighbours per cell.

    References:
        DeTomaso and Yosef, Cell Systems, 2021,
        doi:10.1016/j.cels.2021.04.005.
    """
    _check_target(adata, key_added, copy)
    params = (hotspot_params or HotspotParams()).to_rust()
    layer = _layer_key(layer)
    args = _kernel_args(adata, layer, neighbors_key)
    genes = np.arange(adata.n_vars, dtype=np.uint32)
    result = _scbix.hotspot_autocor(*args, params, genes, int(verbose))

    target = adata.copy() if copy else adata
    order = np.asarray(result["gene_idx"], dtype=np.intp)
    for name, suffix in _AUTOCOR_FIELDS.items():
        column = np.full(adata.n_vars, np.nan)
        column[order] = np.asarray(result[name], dtype=np.float64)
        target.var[f"{key_added}{suffix}"] = column
    # A rerun invalidates the downstream modules along with `uns[key_added]`.
    stale = f"{key_added}_module"
    target.var = target.var[[c for c in target.var.columns if c != stale]]
    target.uns[key_added] = {
        "params": {**params, "layer": layer, "neighbors_key": neighbors_key},
        "cells": _cell_set(adata),
    }
    return target if copy else None


def _cell_set(adata: AnnData) -> str:
    """Order-free fingerprint of the cells: Hotspot ignores cell order."""
    names = "\0".join(sorted(map(str, adata.obs_names)))
    return hashlib.sha256(names.encode()).hexdigest()


def _check_cells(adata: AnnData, entry: dict[str, Any], key_added: str) -> None:
    """Reject results computed on a different set of cells."""
    if entry.get("cells") != _cell_set(adata):
        raise ValueError(
            f"cells changed since the Hotspot run under uns[{key_added!r}]; "
            "rerun hotspot_autocor"
        )


def _check_unique_genes(adata: AnnData) -> None:
    """Reject duplicated gene names, which make name lookups ambiguous."""
    if not adata.var_names.is_unique:
        raise ValueError(
            "var_names must be unique; run adata.var_names_make_unique() first"
        )


def _autocor_settings(adata: AnnData, key_added: str) -> dict[str, Any]:
    """The settings ``hotspot_autocor`` stored under ``key_added``."""
    entry = adata.uns.get(key_added)
    if not isinstance(entry, dict) or "params" not in entry:
        raise ValueError(
            f"no Hotspot run under uns[{key_added!r}]; run hotspot_autocor first"
        )
    _check_cells(adata, entry, key_added)
    return entry["params"]


@beartype
def hotspot_gene_cor(
    adata: AnnData,
    *,
    genes: Sequence[str] | pd.Index | np.ndarray,
    hotspot_params: HotspotParams | None = None,
    key_added: str = "hotspot",
    copy: bool = False,
    verbose: bool = True,
) -> AnnData | None:
    """Pairwise local correlations between the chosen genes (Hotspot).

    Runs on the counts and neighbour graph ``hotspot_autocor`` used. Memory
    grows with the square of ``len(genes)``: pick the autocorrelated genes,
    for example by ``var[f"{key_added}_fdr"]``, rather than the whole
    transcriptome.

    Args:
        adata: AnnData annotated by ``hotspot_autocor`` under ``key_added``.
        genes: Gene names to correlate, as a list, array or ``pd.Index``; sets
            the matrix order.
        hotspot_params: Model and graph settings. ``None`` reuses those of
            ``hotspot_autocor``.
        key_added: The ``hotspot_autocor`` key; results go under
            ``uns[key_added]``.
        copy: Return an annotated copy instead of mutating ``adata``.
        verbose: Print progress.

    Returns:
        The annotated copy when ``copy=True``, otherwise ``None``. Writes
        ``uns[key_added]["gene_cor"]`` with ``genes``, the Z-scores ``z`` and
        correlations ``cor`` (``(genes, genes)``), and the run settings to
        ``uns[key_added]["gene_cor_params"]``.

    Raises:
        ValueError: If ``hotspot_autocor`` has not run under ``key_added`` or
            ran on other cells, ``var_names`` are not unique, ``genes`` is
            empty or has duplicates or names absent from ``var_names``.

    References:
        DeTomaso and Yosef, Cell Systems, 2021,
        doi:10.1016/j.cels.2021.04.005.
    """
    _check_target(adata, key_added, copy)
    settings = _autocor_settings(adata, key_added)
    if hotspot_params is None:
        hotspot_params = HotspotParams(
            **{f.name: settings[f.name] for f in fields(HotspotParams)}
        )
    _check_unique_genes(adata)
    names = np.asarray(genes, dtype=str)
    positions = adata.var_names.get_indexer(names)
    if (
        names.size == 0
        or np.any(positions < 0)
        or np.unique(positions).size < names.size
    ):
        raise ValueError("genes must be unique names from var_names, at least one")

    params = hotspot_params.to_rust()
    layer, neighbors_key = settings["layer"], settings["neighbors_key"]
    args = _kernel_args(adata, layer, neighbors_key)
    result = _scbix.hotspot_gene_cor(
        *args, params, positions.astype(np.uint32), int(verbose)
    )

    target = adata.copy() if copy else adata
    target.uns[key_added]["gene_cor"] = {
        "genes": names,
        "z": result["z"],
        "cor": result["cor"],
    }
    target.uns[key_added]["gene_cor_params"] = {
        **params,
        "layer": layer,
        "neighbors_key": neighbors_key,
    }
    return target if copy else None


@beartype
def hotspot_modules(
    adata: AnnData,
    *,
    fdr_threshold: float = 0.05,
    min_size: int = 10,
    key_added: str = "hotspot",
    copy: bool = False,
) -> AnnData | None:
    """Gene modules from the ``hotspot_gene_cor`` Z-scores (Hotspot).

    Average-linkage clustering of the pair Z-scores, cut as Hotspot's
    ``compute_modules`` does. Reruns cheaply at a new threshold.

    Args:
        adata: AnnData annotated by ``hotspot_gene_cor`` under ``key_added``.
        fdr_threshold: BH level at which a gene pair counts as significant.
        min_size: Minimum genes per module.
        key_added: The ``hotspot_gene_cor`` key.
        copy: Return an annotated copy instead of mutating ``adata``.

    Returns:
        The annotated copy when ``copy=True``, otherwise ``None``. Writes the
        module per gene to ``var[f"{key_added}_module"]`` (categorical, missing
        for unassigned genes and genes outside the correlation), and the
        settings to ``uns[key_added]["modules_params"]``.

    Raises:
        ValueError: If ``hotspot_gene_cor`` has not run under ``key_added``,
            the cells or genes changed since, ``var_names`` are not unique,
            ``fdr_threshold`` is outside (0, 1] or ``min_size`` is below one.

    References:
        DeTomaso and Yosef, Cell Systems, 2021,
        doi:10.1016/j.cels.2021.04.005.
    """
    _check_target(adata, key_added, copy)
    if not 0 < fdr_threshold <= 1:
        raise ValueError("fdr_threshold must be in (0, 1]")
    if min_size < 1:
        raise ValueError("min_size must be at least one")
    entry = adata.uns.get(key_added)
    if not isinstance(entry, dict) or "gene_cor" not in entry:
        raise ValueError(
            f"no gene correlations under uns[{key_added!r}]; run hotspot_gene_cor first"
        )
    _check_cells(adata, entry, key_added)
    _check_unique_genes(adata)
    gene_cor = entry["gene_cor"]
    positions = adata.var_names.get_indexer(gene_cor["genes"])
    if np.any(positions < 0):
        raise ValueError(
            "genes from hotspot_gene_cor are missing from var_names; "
            "rerun hotspot_gene_cor after subsetting"
        )
    z = np.ascontiguousarray(gene_cor["z"], dtype=np.float64)
    labels = _scbix.hotspot_modules(z, float(fdr_threshold), min_size)

    target = adata.copy() if copy else adata
    column = np.full(adata.n_vars, np.nan)
    column[positions] = labels
    target.var[f"{key_added}_module"] = (
        pd.Series(column, index=adata.var_names).astype("Int64").astype("category")
    )
    target.uns[key_added]["modules_params"] = {
        "fdr_threshold": fdr_threshold,
        "min_size": min_size,
    }
    return target if copy else None
