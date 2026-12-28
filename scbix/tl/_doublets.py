"""AnnData-facing scDblFinder API and result mapping."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from anndata import AnnData
from beartype import beartype

from .. import _scbix
from .._validate import CountMatrix, LayerRef, _counts, _layer_key
from ._params import CONF, KnnParams, check_ranges

###########
# Globals #
###########

# name -> (low, high, low_open, high_open); `None` values are skipped.
_DOUBLET_RANGES = {
    "n_genes": (1, None, False, True),
    "doublet_ratio": (0, None, True, True),
    "heterotypic_bias": (0, 1, False, False),
    "cluster_resolution": (0, None, True, True),
    "cluster_iters": (1, None, False, True),
    "n_iterations": (1, None, False, True),
    "gbm_n_trees": (1, None, False, True),
    "max_depth": (1, None, False, True),
    "learning_rate": (0, None, True, True),
    "min_samples_leaf": (1, None, False, True),
    "subsample_rate": (0, 1, True, False),
    "cv_folds": (2, None, False, True),
    "cv_early_stop": (1, None, False, True),
    "se_fraction": (0, None, False, True),
    "expected_doublet_rate": (0, 1, True, False),
    "manual_threshold": (0, None, False, True),
    "target_size": (0, None, False, True),
    "no_pcs": (1, None, False, True),
    "e_means_epochs": (0, None, True, True),
}


@beartype(conf=CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class ScdblfinderParams:
    """scDblFinder parameters with Bixverse Python defaults.

    Defaults match ``bixverse.params.ScdblfinderParams``. Configure neighbours
    through ``knn``; its ``k=None`` keeps scDblFinder's automatic choice.
    """

    n_genes: int = 1352
    doublet_ratio: float = 1.0
    heterotypic_bias: float = 1.0
    cluster_resolution: float = 1.0
    cluster_iters: int = 10
    fast_cluster: bool = False
    n_iterations: int = 3
    gbm_n_trees: int = 200
    max_depth: int = 4
    learning_rate: float = 0.3
    min_samples_leaf: int = 20
    subsample_rate: float = 0.75
    cv_folds: int = 5
    cv_early_stop: int = 2
    se_fraction: float = 1.0
    include_pcs: int = 19
    expected_doublet_rate: float | None = None
    cxds_genes: int | None = None
    manual_threshold: float | None = None
    log_transform: bool = True
    mean_center: bool = True
    normalise_variance: bool = False
    target_size: float = 1_000_000.0
    no_pcs: int = 30
    svd_solver: Literal["randomised", "auto", "covariance", "exact"] = "randomised"
    knn: KnnParams = field(default_factory=KnnParams)
    km_type: Literal["emeans", "standard", "minibatch"] = "emeans"
    e_means_epochs: float | None = None
    n_centroids: int | None = None
    k_means_iter: int = 100
    batch_size: int = 4098

    def __post_init__(self) -> None:
        check_ranges(self, _DOUBLET_RANGES)

    def to_rust(self, *, n_cells: int | None = None) -> dict[str, Any]:
        """Return the flat parameter mapping accepted by the Rust engine."""
        params = asdict(self)
        params.update(params.pop("knn"))
        if params["k"] is None:
            params["k"] = 0
        if self.fast_cluster and self.n_centroids is None and n_cells is not None:
            params["n_centroids"] = int(math.sqrt(n_cells) * 4.0)
        return params


_OBS_FIELDS = {
    "predicted_doublets": "",
    "doublet_scores": "_score",
    "cxds_scores": "_cxds",
    "weighted": "_weighted",
    "cluster_labels": "_cluster",
}


def _write_result(
    adata: AnnData,
    result: Mapping[str, Any],
    *,
    genes: tuple[str, ...],
    params: ScdblfinderParams,
    layer: str | None,
    key_added: str,
    seed: int,
    return_features: bool = False,
    grouped: dict[str, Any] | None = None,
) -> None:
    """Write cell-aligned Bixverse results into AnnData."""
    summary = grouped
    if summary is None:
        summary = {
            "threshold": float(result["threshold"]),
            "detected_doublet_rate": float(result["detected_doublet_rate"]),
            "selected_genes": [genes[i] for i in result["selected_genes"]],
        }

    feature_names = feature_mat = None
    if return_features:
        feature_names = list(result["feature_names"])
        feature_mat = np.asarray(result["feature_mat"])

    for name, suffix in _OBS_FIELDS.items():
        adata.obs[f"{key_added}{suffix}"] = np.asarray(result[name])
    feature_key = f"{key_added}_features"
    adata.uns[key_added] = {
        "params": params.to_rust(n_cells=adata.n_obs),
        "layer": layer,
        "seed": seed,
        "return_features": return_features,
        "feature_names": feature_names,
        **summary,
    }
    if feature_mat is not None:
        adata.obsm[feature_key] = feature_mat
    elif feature_key in adata.obsm:
        del adata.obsm[feature_key]


@beartype
def scdblfinder(
    adata: AnnData,
    *,
    layer: LayerRef = "counts",
    key_added: str = "scDblFinder",
    copy: bool = False,
    scdblfinder_params: ScdblfinderParams | None = None,
    return_features: bool = False,
    group_by: str | None = None,
    seed: int = 42,
    verbose: bool | int = True,
) -> AnnData | None:
    """Call doublets on an AnnData count matrix using Bixverse scDblFinder.

    The count buffers are borrowed, not copied: do not mutate ``adata`` during
    the call.

    Args:
        adata: In-memory AnnData with raw integer counts.
        layer: Layer name or AnnData accessor. Use ``None`` or ``A.X`` for X.
        key_added: Prefix for the observation columns and uns entry.
        copy: Return a modified copy instead of mutating ``adata``.
        scdblfinder_params: Parameters matching
            ``bixverse.params.ScdblfinderParams``. ``None`` uses its defaults.
        return_features: Store classifier features in ``obsm``.
        group_by: Observation column defining independent sample runs.
        seed: Random seed.
        verbose: ``False``/``0`` for silent, ``True``/``1`` for progress, or ``2``
            for detailed progress.

    Returns:
        ``None`` when ``copy=False``; otherwise the modified AnnData copy.

    Raises:
        TypeError: If inputs or parameters have the wrong types.
        ValueError: If the selected matrix does not contain raw integer counts,
            or it or one of the groups is all zero.

    On completion, ``obs[key_added]`` stores calls; score, CXDS, weighted score,
    and cluster labels use ``_score``, ``_cxds``, ``_weighted``, and ``_cluster``
    suffixes. ``uns[key_added]`` stores parameters and run metadata. Requested
    features are stored in ``obsm[f"{key_added}_features"]``.
    """
    if not key_added:
        raise ValueError("key_added must be a non-empty string")
    if seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not 0 <= verbose <= 2:
        raise ValueError("verbose must be False/0, True/1, or 2")

    params = scdblfinder_params or ScdblfinderParams()
    layer = _layer_key(layer)
    matrix, genes = _counts(adata, layer)
    groups = _group_rows(adata, group_by) if group_by is not None else None
    if groups is not None:
        # `_counts` only rejects an all-zero matrix; one empty group hangs too.
        depth = np.asarray(matrix.sum(axis=1)).ravel()
        for name, rows in groups.items():
            if not depth[rows].any():
                raise ValueError(f"Group {name!r} has only zero counts")

    def run(counts: CountMatrix, level: int) -> dict[str, Any]:
        return _scbix.scdblfinder(
            counts.data,
            counts.indices.astype(np.int32, copy=False),
            counts.indptr.astype(np.int64, copy=False),
            counts.shape,
            counts.format == "csr",
            params.to_rust(n_cells=counts.shape[0]),
            return_features,
            seed,
            level,
        )

    grouped = None
    if groups is None:
        result = run(matrix, int(verbose))
    else:
        result, grouped = _combine_groups(
            groups,
            {
                name: run(matrix[rows], max(0, verbose - 1))
                for name, rows in groups.items()
            },
            genes,
            return_features,
        )
        grouped.update(
            group_by=group_by,
            params={g: params.to_rust(n_cells=len(rows)) for g, rows in groups.items()},
        )

    target = adata.copy() if copy else adata
    _write_result(
        target,
        result,
        genes=genes,
        params=params,
        layer=layer,
        key_added=key_added,
        seed=seed,
        return_features=return_features,
        grouped=grouped,
    )
    return target if copy else None


def _group_rows(adata: AnnData, group_by: str) -> dict[str, np.ndarray]:
    """Find observation indices for each capture."""
    if group_by not in adata.obs:
        raise ValueError(f"group_by column {group_by!r} is missing from adata.obs")
    column = adata.obs[group_by]
    if column.isna().any():
        raise ValueError(f"group_by column {group_by!r} contains missing values")
    labels = column.astype(str).to_numpy()
    order = np.argsort(labels, kind="stable")
    names, starts = np.unique(labels[order], return_index=True)
    groups = dict(zip(names.tolist(), np.split(order, starts[1:]), strict=True))
    for name, rows in groups.items():
        if len(rows) < 50:
            raise ValueError(f"Group {name!r} has fewer than 50 cells")
    for name, rows in groups.items():
        if len(rows) < 500:
            warnings.warn(f"Group {name!r} has fewer than 500 cells", stacklevel=3)
    return groups


def _combine_groups(
    groups: dict[str, np.ndarray],
    results: dict[str, dict[str, Any]],
    genes: tuple[str, ...],
    return_features: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Restore observation order and gather per-capture metadata."""
    first = next(iter(results.values()))
    n_obs = sum(len(rows) for rows in groups.values())
    combined = {}
    for key in _OBS_FIELDS:
        clusters = key == "cluster_labels"
        values = np.empty(n_obs, dtype=object if clusters else first[key].dtype)
        for group, rows in groups.items():
            vector = np.asarray(results[group][key])
            values[rows] = (
                [f"{group}_{label}" for label in vector] if clusters else vector
            )
        combined[key] = values.astype(str) if clusters else values

    metadata: dict[str, Any] = {
        key: {g: float(r[key]) for g, r in results.items()}
        for key in ("threshold", "detected_doublet_rate")
    }
    metadata["selected_genes"] = {
        g: [genes[i] for i in r["selected_genes"]] for g, r in results.items()
    }
    if return_features:
        names = first["feature_names"]
        features = np.empty((n_obs, len(names)), dtype=first["feature_mat"].dtype)
        for group, rows in groups.items():
            features[rows] = results[group]["feature_mat"]
        combined.update(feature_names=names, feature_mat=features)
    return combined, metadata
