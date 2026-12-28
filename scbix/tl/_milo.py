"""Milo neighbourhoods, DA, grouping and MiloDE on AnnData.

All computation runs in bixverse-rs. State lives in AnnData: the cell by
neighbourhood membership in ``obsm[key_added]`` and everything else in
``uns[key_added]``. Neighbourhood IDs are the zero-based columns of the
membership matrix and never change, including after redundancy filtering.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from anndata import AnnData
from beartype import beartype
from scipy import sparse

from .. import _scbix
from .._validate import CountMatrix, LayerRef, _counts, _layer_key
from ._params import CONF, check_ranges

###########
# Globals #
###########

_EDGER_RANGES = {"min_mean": (0, None, False, True)}
_DE_RANGES = {
    "min_cells_per_sample": (1, None, False, True),
    "min_count": (0, None, False, True),
}
_GROUP_RANGES = {
    "da_fdr": (0, 1, False, False),
    "min_overlap": (1, None, False, True),
    "max_lfc_delta": (0, None, False, True),
    "seed": (0, None, False, True),
}


@beartype(conf=CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class EdgerParams:
    """edgeR quasi-likelihood settings, as ``bixverse_methods::EdgeRQlParams``.

    Attributes:
        norm_method: Library size normalisation.
        filter: Run ``filterByExpr``. Ignored for DA, which never filters.
        min_mean: Drop genes with a mean count below this. ``0`` disables it.
        robust: Robust empirical Bayes squeezing.
        legacy: Use edgeR's pre-4.0 quasi-likelihood pipeline.
    """

    norm_method: Literal["TMM", "TMMwsp", "RLE", "upperquartile", "none"] = "TMM"
    filter: bool = True
    min_mean: float = 0.0
    robust: bool = False
    legacy: bool = False

    def __post_init__(self) -> None:
        check_ranges(self, _EDGER_RANGES)


@beartype(conf=CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class MiloDeParams:
    """MiloDE settings, as ``bixverse_sc::MiloDeParams``.

    Attributes:
        min_cells_per_sample: Cells a sample needs in a neighbourhood to be kept.
        min_count: ``filterByExpr`` minimum count. ``0`` disables the filter.
        edger: edgeR settings. MiloDE defaults to ``robust=True``.
    """

    min_cells_per_sample: int = 3
    min_count: float = 3.0
    edger: EdgerParams = field(default_factory=lambda: EdgerParams(robust=True))

    def __post_init__(self) -> None:
        check_ranges(self, _DE_RANGES)


@beartype(conf=CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class MiloGroupParams:
    """Neighbourhood grouping settings.

    Attributes:
        da_fdr: Neighbourhoods need a spatial FDR strictly below this.
        min_overlap: Minimum shared cells for an edge.
        max_lfc_delta: Maximum logFC difference across an edge. ``None`` is off.
        seed: Louvain seed.
    """

    da_fdr: float = 0.1
    min_overlap: int = 1
    max_lfc_delta: float | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        check_ranges(self, _GROUP_RANGES)


#############
# Functions #
#############


def _state(adata: AnnData, key: str, need: str | None = None) -> dict[str, Any]:
    """Return ``uns[key]``, checking that the step ``need`` has been run."""
    if key not in adata.uns or key not in adata.obsm:
        raise ValueError(f"run milo_nhoods first: no neighbourhoods under {key!r}")
    state = adata.uns[key]
    if need is not None and need not in state:
        raise ValueError(f"run the step that creates {need!r} first")
    return state


def _nhoods(adata: AnnData, key: str) -> dict[str, Any]:
    """Collect the stored neighbourhood arrays in the form the engine takes."""
    state = _state(adata, key)
    membership = sparse.coo_matrix(adata.obsm[key])
    return {
        "rows": membership.row.astype(np.int64),
        "cols": membership.col.astype(np.int64),
        "index_cells": np.asarray(state["index_cells"], dtype=np.int64),
        "sample_counts": np.ascontiguousarray(
            state["sample_counts"], dtype=np.float64
        ).ravel(),
        "overlap": np.asarray(state["overlap"], dtype=np.float64),
        "n_cells": adata.n_obs,
    }


def _sample_codes(adata: AnnData, sample_key: str, design: pd.DataFrame) -> np.ndarray:
    """Map each cell's sample label to its design row."""
    if sample_key not in adata.obs:
        raise ValueError(f"sample_key {sample_key!r} is missing from adata.obs")
    labels = adata.obs[sample_key]
    if labels.isna().any():
        raise ValueError(f"sample_key {sample_key!r} contains missing values")
    rows = pd.Index(design.index.astype(str))
    if not rows.is_unique:
        raise ValueError("design must have one unique row per sample")
    codes = rows.get_indexer(labels.astype(str))
    if (codes < 0).any():
        missing = sorted(set(labels.astype(str)[codes < 0]))
        raise ValueError(f"samples without a design row: {missing}")
    return codes.astype(np.int64)


def _design_args(
    design: pd.DataFrame,
    coef: str | int | None,
    contrast: Mapping[str, float] | Sequence[float] | None,
) -> dict[str, Any]:
    """Validate a sample-level design and turn the test into engine arguments."""
    if (coef is None) == (contrast is None):
        raise ValueError("give exactly one of coef or contrast")
    if not all(pd.api.types.is_numeric_dtype(t) for t in design.dtypes):
        raise TypeError("design must be a numeric model matrix")
    columns = list(design.columns.astype(str))
    out: dict[str, Any] = {
        "design": np.ascontiguousarray(design.to_numpy(dtype=np.float64)).ravel(),
        "n_coef": len(columns),
        "coef": None,
        "contrast": None,
    }
    if coef is not None:
        index = columns.index(str(coef)) if isinstance(coef, str) else coef
        if isinstance(coef, str) and str(coef) not in columns:
            raise ValueError(f"coef {coef!r} is not a design column")
        out["coef"] = [int(index)]
    elif isinstance(contrast, Mapping):
        unknown = set(map(str, contrast)) - set(columns)
        if unknown:
            raise ValueError(f"contrast names not in the design: {sorted(unknown)}")
        out["contrast"] = [float(contrast.get(c, 0.0)) for c in columns]
    elif contrast is not None:
        out["contrast"] = [float(v) for v in contrast]
    return out


def _sample_design(
    adata: AnnData, key: str, sample_key: str | None, design: pd.DataFrame
) -> np.ndarray:
    """Sample codes for DE, checked against the samples used for neighbourhoods."""
    state = _state(adata, key)
    sample_key = sample_key or state["sample_key"]
    codes = _sample_codes(adata, sample_key, design)
    if list(design.index.astype(str)) != list(state["samples"]):
        raise ValueError("design rows must match the samples used in milo_nhoods")
    return codes


def _grouping(state: Mapping[str, Any]) -> dict[str, Any]:
    """Engine arguments for re-deriving the stored grouping."""
    saved = state["grouping"]
    delta = saved["max_lfc_delta"]
    return {
        **saved,
        "max_lfc_delta": None if delta is None or np.isnan(delta) else float(delta),
    }


def _matrix(adata: AnnData, layer: LayerRef) -> tuple[CountMatrix, tuple[str, ...]]:
    """Raw-count buffers for the engine, as uint32 CSR or CSC."""
    return _counts(adata, _layer_key(layer))


def _buffers(counts: CountMatrix) -> tuple[Any, ...]:
    """The five sparse arguments shared by the count-reading engine calls."""
    return (
        counts.data,
        counts.indices.astype(np.int32, copy=False),
        counts.indptr.astype(np.int64, copy=False),
        counts.shape,
        counts.format == "csr",
    )


def _finish(adata: AnnData, copy: bool) -> AnnData | None:
    """The return value of an entry point: the copy, or `None`."""
    return adata if copy else None


@beartype
def milo_nhoods(
    adata: AnnData,
    *,
    sample_key: str,
    use_graph: str = "distances",
    index_cells: Sequence[int] | None = None,
    prop: float = 0.1,
    order: Literal[1, 2] = 2,
    filter_redundant: bool = False,
    key_added: str = "milo",
    copy: bool = False,
    seed: int = 42,
) -> AnnData | None:
    """Build Milo neighbourhoods on an existing kNN graph.

    Anchors are sampled uniformly (no refinement) unless ``index_cells`` is given.
    A neighbourhood holds the anchor, its neighbours in either kNN direction and,
    for ``order=2``, the neighbours of those.

    Args:
        adata: AnnData with a kNN graph in ``obsp[use_graph]``.
        sample_key: ``obs`` column with the biological sample of each cell.
        use_graph: ``obsp`` key of the kNN graph. Its stored entries are the
            edges; scanpy's ``"distances"`` works.
        index_cells: Anchor cell positions. ``None`` samples ``prop`` of the cells.
        prop: Fraction of cells sampled as anchors.
        order: 1 for first-order, 2 for second-order neighbourhoods.
        filter_redundant: Also store a greedy cover (``uns[key_added]["selected"]``)
            to pass to ``milo_de``. All neighbourhoods and their IDs are kept.
        key_added: Key for ``obsm`` (membership) and ``uns`` (everything else).
        copy: Return a modified copy instead of mutating ``adata``.
        seed: Seed for anchor sampling.

    Returns:
        The modified copy when ``copy=True``, otherwise ``None``.

    Raises:
        ValueError: If the graph, sample column or anchors are invalid.

    Stores ``obsm[key_added]`` (sparse cells by neighbourhoods) and
    ``uns[key_added]`` with ``index_cells``, ``sample_counts`` (neighbourhoods by
    samples), ``samples``, ``overlap``, ``selected`` and the run parameters.
    """
    if use_graph not in adata.obsp:
        raise ValueError(f"obsp[{use_graph!r}] not found")
    if sample_key not in adata.obs:
        raise ValueError(f"sample_key {sample_key!r} is missing from adata.obs")
    if adata.obs[sample_key].isna().any():
        raise ValueError(f"sample_key {sample_key!r} contains missing values")
    if not 0 < prop <= 1:
        raise ValueError("prop must be in (0, 1]")
    graph = sparse.csr_matrix(adata.obsp[use_graph])
    labels = adata.obs[sample_key].astype(str)
    samples = sorted(labels.unique())
    codes = pd.Index(samples).get_indexer(labels).astype(np.int64)
    if index_cells is None:
        rng = np.random.default_rng(seed)
        anchors = np.sort(
            rng.choice(adata.n_obs, max(1, round(prop * adata.n_obs)), replace=False)
        )
    else:
        anchors = np.asarray(index_cells, dtype=np.int64)

    res = _scbix.milo_nhoods(
        graph.indptr.astype(np.int64, copy=False),
        graph.indices.astype(np.int64, copy=False),
        anchors.astype(np.int64, copy=False),
        codes,
        len(samples),
        order == 2,
        filter_redundant,
    )
    n_nhoods = len(anchors)
    target = adata.copy() if copy else adata
    target.obsm[key_added] = sparse.csr_matrix(
        (np.ones(len(res["rows"])), (res["rows"], res["cols"])),
        shape=(adata.n_obs, n_nhoods),
    )
    target.uns[key_added] = {
        "index_cells": anchors,
        "samples": samples,
        "sample_key": sample_key,
        "sample_counts": res["sample_counts"].reshape(n_nhoods, len(samples)),
        "overlap": res["overlap"],
        "selected": res["selected"],
        "params": {
            "use_graph": use_graph,
            "order": order,
            "prop": prop,
            "filter_redundant": filter_redundant,
            "seed": seed,
        },
    }
    return _finish(target, copy)


@beartype
def milo_da(
    adata: AnnData,
    *,
    design: pd.DataFrame,
    coef: str | int | None = None,
    contrast: Mapping[str, float] | Sequence[float] | None = None,
    edger_params: EdgerParams | None = None,
    key_added: str = "milo",
    copy: bool = False,
) -> AnnData | None:
    """Differential abundance of neighbourhoods with edgeR QL and spatial FDR.

    Args:
        adata: AnnData processed by ``milo_nhoods``.
        design: Numeric sample-level model matrix, one row per sample, indexed by
            the sample labels (sorted, as in ``uns[key_added]["samples"]``).
        coef: Design column (name or position) to test.
        contrast: Contrast over design columns, as a mapping or a full vector.
        edger_params: edgeR settings. ``None`` uses the defaults. DA never
            filters, whatever ``filter`` says.
        key_added: Key used in ``milo_nhoods``.
        copy: Return a modified copy instead of mutating ``adata``.

    Returns:
        The modified copy when ``copy=True``, otherwise ``None``.

    Raises:
        ValueError: If the design does not match the samples or the test is invalid.

    Stores ``uns[key_added]["da"]``, a table indexed by neighbourhood ID with
    ``anchor``, ``n_cells``, ``log_fc``, ``log_cpm``, ``f_stat``, ``p_val``,
    ``fdr`` and ``spatial_fdr``.
    """
    state = _state(adata, key_added)
    if list(design.index.astype(str)) != list(state["samples"]):
        raise ValueError("design rows must match the samples used in milo_nhoods")
    edger = asdict(edger_params or EdgerParams()) | {"filter": False}
    args = _design_args(design, coef, contrast)
    res = _scbix.milo_da(
        _nhoods(adata, key_added),
        len(design),
        args["design"],
        args["n_coef"],
        args["coef"],
        args["contrast"],
        edger,
    )
    n_nhoods = len(state["index_cells"])
    table = pd.DataFrame(
        {
            "anchor": state["index_cells"],
            "n_cells": np.asarray(adata.obsm[key_added].sum(axis=0))
            .ravel()
            .astype(int),
            **{
                k: res[k]
                for k in ("log_fc", "log_cpm", "f_stat", "p_val", "fdr", "spatial_fdr")
            },
        },
        index=pd.RangeIndex(n_nhoods, name="nhood"),
    )
    target = adata.copy() if copy else adata
    target.uns[key_added]["da"] = table
    return _finish(target, copy)


@beartype
def milo_group_nhoods(
    adata: AnnData,
    *,
    group_params: MiloGroupParams | None = None,
    key_added: str = "milo",
    copy: bool = False,
) -> AnnData | None:
    """Group neighbourhoods by DA direction and overlap.

    Args:
        adata: AnnData processed by ``milo_nhoods`` and ``milo_da``.
        group_params: Grouping settings. ``None`` uses the defaults.
        key_added: Key used in ``milo_nhoods``.
        copy: Return a modified copy instead of mutating ``adata``.

    Returns:
        The modified copy when ``copy=True``, otherwise ``None``.

    Stores ``uns[key_added]["nhood_groups"]`` (group per neighbourhood, ``-1``
    unassigned, plus the unique cell count) and ``obs[f"{key_added}_group"]``,
    the group of cells that belong to exactly one group (for display only:
    ``milo_group_de`` tests the union of a group's neighbourhood cells).
    """
    state = _state(adata, key_added, "da")
    params = group_params or MiloGroupParams()
    da = state["da"]
    delta = np.nan if params.max_lfc_delta is None else params.max_lfc_delta
    grouping = {
        "log_fc": da["log_fc"].to_numpy(dtype=np.float64),
        "spatial_fdr": da["spatial_fdr"].to_numpy(dtype=np.float64),
        "da_fdr": params.da_fdr,
        "min_overlap": params.min_overlap,
        "max_lfc_delta": delta,
        "seed": params.seed,
    }
    res = _scbix.milo_group_nhoods(
        _nhoods(adata, key_added), _grouping({"grouping": grouping})
    )
    assignment = res["assignment"]
    n_groups = len(res["groups"])
    target = adata.copy() if copy else adata
    target.uns[key_added]["grouping"] = grouping
    target.uns[key_added]["nhood_groups"] = pd.DataFrame(
        {"group": assignment, "n_cells": res["nhood_sizes"]},
        index=pd.RangeIndex(len(assignment), name="nhood"),
    )
    # A cell is labelled only if all of its neighbourhoods fall in one group.
    assigned = np.flatnonzero(assignment >= 0)
    onehot = sparse.csr_matrix(
        (np.ones(len(assigned)), (assigned, assignment[assigned])),
        shape=(len(assignment), n_groups),
    )
    hits = (adata.obsm[key_added] @ onehot).toarray() > 0
    label = np.where(hits.sum(axis=1) == 1, hits.argmax(axis=1), -1)
    target.obs[f"{key_added}_group"] = pd.Categorical(
        np.where(label >= 0, label.astype(str), None),
        categories=[str(g) for g in range(n_groups)],
    )
    return _finish(target, copy)


@beartype
def milo_de(
    adata: AnnData,
    *,
    design: pd.DataFrame,
    coef: str | int | None = None,
    contrast: Mapping[str, float] | Sequence[float] | None = None,
    layer: LayerRef = "counts",
    sample_key: str | None = None,
    de_params: MiloDeParams | None = None,
    key_added: str = "milo",
    copy: bool = False,
) -> AnnData | None:
    """Sample-replicated differential expression within each neighbourhood.

    Raw counts are summed per sample and neighbourhood and tested with edgeR QL.
    The FDR is BH across genes within a neighbourhood (``fdr``) and
    overlap-weighted across neighbourhoods for each gene (``spatial_fdr``).
    Neighbourhoods in ``uns[key_added]["selected"]`` are tested if
    ``milo_nhoods(filter_redundant=True)`` was used, otherwise all.

    Args:
        adata: AnnData processed by ``milo_nhoods``.
        design: Numeric sample-level model matrix, one row per sample, indexed by
            the sample labels.
        coef: Design column (name or position) to test.
        contrast: Contrast over design columns, as a mapping or a full vector.
        layer: Raw-count layer. ``None`` or ``A.X`` selects ``X``. The matrix is
            borrowed, not densified.
        sample_key: Sample column. ``None`` reuses the one from ``milo_nhoods``.
        de_params: MiloDE settings. ``None`` uses the defaults.
        key_added: Key used in ``milo_nhoods``.
        copy: Return a modified copy instead of mutating ``adata``.

    Returns:
        The modified copy when ``copy=True``, otherwise ``None``.

    Raises:
        ValueError: If the design, samples or counts are invalid.

    Stores ``uns[key_added]["de"]`` (one row per tested neighbourhood and gene:
    ``nhood``, ``gene``, ``log_fc``, ``f_stat``, ``p_val``, ``fdr``,
    ``spatial_fdr``) and ``uns[key_added]["de_nhoods"]`` (``status``, retained
    samples and cells for every requested neighbourhood).
    """
    state = _state(adata, key_added)
    params = de_params or MiloDeParams()
    codes = _sample_design(adata, key_added, sample_key, design)
    args = _design_args(design, coef, contrast)
    counts, genes = _matrix(adata, layer)
    selected = state["selected"]
    res = _scbix.milo_de(
        *_buffers(counts),
        _nhoods(adata, key_added),
        None if selected is None else np.asarray(selected, dtype=np.int64),
        codes,
        args["design"],
        args["n_coef"],
        args["coef"],
        args["contrast"],
        params.min_cells_per_sample,
        params.min_count,
        asdict(params.edger),
    )
    de = pd.DataFrame(
        {
            "nhood": res["nhood"],
            "gene": np.asarray(genes, dtype=object)[res["gene"]],
            **{k: res[k] for k in ("log_fc", "f_stat", "p_val", "fdr", "spatial_fdr")},
        }
    )
    status = pd.DataFrame(
        {
            "anchor": res["anchors"],
            "status": res["status"],
            "n_samples": [len(s) for s in res["samples"]],
            "n_cells": [sum(n for _, n in s) for s in res["samples"]],
        },
        index=pd.Index(res["nhood_ids"], name="nhood"),
    )
    target = adata.copy() if copy else adata
    target.uns[key_added]["de"] = de
    target.uns[key_added]["de_nhoods"] = status
    return _finish(target, copy)


def _group_args(
    adata: AnnData,
    key: str,
    group: int,
    sample_key: str | None,
    design: pd.DataFrame | None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Common checks for the group-level tests."""
    state = _state(adata, key, "grouping")
    n_groups = int(state["nhood_groups"]["group"].max()) + 1
    if not 0 <= group < n_groups:
        raise ValueError(f"group must be in 0..{n_groups - 1}")
    if design is None:
        sample_key = sample_key or state["sample_key"]
        labels = adata.obs[sample_key].astype(str)
        codes = pd.Index(state["samples"]).get_indexer(labels)
        if (codes < 0).any():
            raise ValueError("cells carry samples unknown to milo_nhoods")
        return state, codes.astype(np.int64)
    return state, _sample_design(adata, key, sample_key, design)


def _group_table(res: Mapping[str, Any], genes: tuple[str, ...]) -> pd.DataFrame:
    """Long table of a group test, restricted to the genes that were tested."""
    kept = np.flatnonzero(res["genes_to_keep"])
    return pd.DataFrame(
        {
            "gene": np.asarray(genes, dtype=object)[kept],
            **{k: res[k] for k in ("log_fc", "log_cpm", "f_stat", "p_val", "fdr")},
        }
    )


@beartype
def milo_group_markers(
    adata: AnnData,
    *,
    group: int,
    baseline: int | None = None,
    layer: LayerRef = "counts",
    sample_key: str | None = None,
    edger_params: EdgerParams | None = None,
    key_added: str = "milo",
    copy: bool = False,
    verbose: bool | int = False,
) -> AnnData | None:
    """Paired markers of a neighbourhood group against a reference.

    Only cells in a single group are used. Samples need cells on both sides;
    each sample has its own fixed effect. Positive log fold changes favour
    ``group``. Groups come from DA on the same data, so treat results as
    exploratory.

    Args:
        adata: AnnData processed by ``milo_group_nhoods``.
        group: Target group.
        baseline: Reference group. ``None`` pools all other groups.
        layer: Raw-count layer. ``None`` or ``A.X`` selects ``X``.
        sample_key: Sample column. ``None`` reuses the one from ``milo_nhoods``.
        edger_params: edgeR settings. ``None`` uses the defaults.
        key_added: Key used in ``milo_nhoods``.
        copy: Return a modified copy instead of mutating ``adata``.
        verbose: Aggregation verbosity.

    Returns:
        The modified copy when ``copy=True``, otherwise ``None``.

    Raises:
        ValueError: If a group is invalid or fewer than two samples are paired.

    Stores the table in ``uns[key_added]["group_markers"]["<group>_vs_<ref>"]``
    and the samples and cells per pseudobulk in its ``.attrs``.
    """
    state, codes = _group_args(adata, key_added, group, sample_key, None)
    if baseline is not None and baseline == group:
        raise ValueError("baseline must differ from group")
    counts, genes = _matrix(adata, layer)
    res = _scbix.milo_group_markers(
        *_buffers(counts),
        _nhoods(adata, key_added),
        _grouping(state),
        group,
        baseline,
        codes,
        asdict(edger_params or EdgerParams()),
        int(verbose),
    )
    table = _group_table(res, genes)
    table.attrs = {"sample_ids": res["sample_ids"], "cell_counts": res["cell_counts"]}
    target = adata.copy() if copy else adata
    name = f"{group}_vs_{'rest' if baseline is None else baseline}"
    target.uns[key_added].setdefault("group_markers", {})[name] = table
    return _finish(target, copy)


@beartype
def milo_group_de(
    adata: AnnData,
    *,
    group: int,
    design: pd.DataFrame,
    coef: str | int | None = None,
    contrast: Mapping[str, float] | Sequence[float] | None = None,
    layer: LayerRef = "counts",
    sample_key: str | None = None,
    edger_params: EdgerParams | None = None,
    key_added: str = "milo",
    copy: bool = False,
    verbose: bool | int = False,
) -> AnnData | None:
    """Design-driven differential expression within one neighbourhood group.

    Counts are summed per sample over the group's cells and tested with edgeR QL.
    Samples without cells in the group drop out of the design; the tested effect
    must stay replicated among the rest. Results are exploratory because the
    group came from DA on the same data.

    Args:
        adata: AnnData processed by ``milo_group_nhoods``.
        group: Group to test.
        design: Numeric sample-level model matrix, one row per sample.
        coef: Design column (name or position) to test.
        contrast: Contrast over design columns, as a mapping or a full vector.
        layer: Raw-count layer. ``None`` or ``A.X`` selects ``X``.
        sample_key: Sample column. ``None`` reuses the one from ``milo_nhoods``.
        edger_params: edgeR settings. ``None`` uses the defaults.
        key_added: Key used in ``milo_nhoods``.
        copy: Return a modified copy instead of mutating ``adata``.
        verbose: Aggregation verbosity.

    Returns:
        The modified copy when ``copy=True``, otherwise ``None``.

    Raises:
        ValueError: If the design is rank deficient or lacks residual
            degrees of freedom.

    Stores the table in ``uns[key_added]["group_de"][str(group)]``.
    """
    state, codes = _group_args(adata, key_added, group, sample_key, design)
    args = _design_args(design, coef, contrast)
    counts, genes = _matrix(adata, layer)
    res = _scbix.milo_group_de(
        *_buffers(counts),
        _nhoods(adata, key_added),
        _grouping(state),
        group,
        codes,
        args["design"],
        args["n_coef"],
        args["coef"],
        args["contrast"],
        asdict(edger_params or EdgerParams()),
        int(verbose),
    )
    table = _group_table(res, genes)
    table.attrs = {"sample_ids": res["sample_ids"], "cell_counts": res["cell_counts"]}
    target = adata.copy() if copy else adata
    target.uns[key_added].setdefault("group_de", {})[str(group)] = table
    return _finish(target, copy)
