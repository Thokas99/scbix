"""Palantir pseudotime and fate probabilities for AnnData."""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from anndata import AnnData
from beartype import beartype

from .. import _scbix
from .._validate import RepRef, _rep_key
from ._params import CONF, KnnParams, check_ranges

###########
# Globals #
###########

# bixverse's `PalantirParams` default neighbour count for the diffusion graph.
_DEFAULT_K = 15

# name -> (low, high, low_open, high_open); `None` values are skipped.
_PALANTIR_RANGES = {
    "n_dcs": (3, None, False, True),
    "n_eigs": (3, None, False, True),
    "geodesic_knn": (6, None, False, True),
    "num_waypoints": (1, None, False, True),
    "max_iterations": (2, None, False, True),
    "branch_prob_threshold": (0, 1, False, False),
    "lanczos_basis_size": (1, None, False, True),
    "lanczos_max_restarts": (1, None, False, True),
    "lanczos_tol": (0, None, True, True),
}


@beartype(conf=CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class PalantirParams:
    """Palantir parameters with bixverse defaults.

    Defaults match ``bixverse.params.PalantirParams``. Configure the diffusion
    graph through ``knn``; its ``k=None`` means 15 neighbours. Palantir builds a
    second graph on the multiscale space, sized by ``geodesic_knn``.

    Attributes:
        n_dcs: Diffusion components to compute, the trivial one excluded.
            palantir's ``n_components`` includes it, so its 5 is 4 here. Try a
            lower value if terminal states are not detected.
        n_eigs: Eigenvectors to retain, the trivial one included, so ``3``
            leaves two components. ``None`` picks the count from the largest
            eigengap.
        geodesic_knn: Neighbours of the geodesic graph, self included.
            bixverse calls it ``knn``.
        num_waypoints: Target waypoint count. Memory grows with the waypoints
            times the cells.
        scale_components: Min-max scale each multiscale component to [0, 1].
        use_early_cell_as_start: Use ``early_cell`` as given. ``False`` moves it
            to the nearest diffusion-map boundary cell, palantir's default.
        max_iterations: Iteration cap of the pseudotime refinement.
        branch_prob_threshold: Fate probabilities below this are zeroed
            without renormalising, so rows can sum to less than one.
        lanczos_basis_size: Krylov basis size of the eigensolver. ``None``
            derives it.
        lanczos_max_restarts: Maximum eigensolver restarts.
        lanczos_tol: Relative residual tolerance of the eigensolver.
        knn: Nearest-neighbour settings of the diffusion graph.
    """

    n_dcs: int = 10
    n_eigs: int | None = None
    geodesic_knn: int = 30
    num_waypoints: int = 1200
    scale_components: bool = True
    use_early_cell_as_start: bool = True
    max_iterations: int = 25
    branch_prob_threshold: float = 0.01
    lanczos_basis_size: int | None = None
    lanczos_max_restarts: int = 64
    lanczos_tol: float = 1e-08
    knn: KnnParams = field(default_factory=KnnParams)

    def __post_init__(self) -> None:
        check_ranges(self, _PALANTIR_RANGES)

    def to_rust(self) -> dict[str, Any]:
        """Return the flat parameter mapping accepted by the Rust engine."""
        params = asdict(self)
        knn = params.pop("knn")
        params["knn"] = params.pop("geodesic_knn")
        params.update(knn)
        if params["k"] is None:
            params["k"] = _DEFAULT_K
        return params


@beartype
def palantir(
    adata: AnnData,
    *,
    early_cell: str,
    terminal_states: list[str] | None = None,
    palantir_params: PalantirParams | None = None,
    use_rep: RepRef = "X_pca",
    seed: int = 42,
    copy: bool = False,
) -> AnnData | None:
    """Fit Palantir pseudotime and fate probabilities on an embedding.

    Results go under the keys of the palantir package, so its own functions
    (`select_branch_cells`, `plot_palantir_results`, ...) run on them. The
    embedding is borrowed when it is already C-contiguous float32: do not
    mutate it during the call.

    Args:
        adata: AnnData containing a dense embedding.
        early_cell: `obs_names` entry of the early cell.
        terminal_states: `obs_names` of the terminal cells. `None` detects them.
        palantir_params: Trajectory and neighbour settings. `None` uses the
            defaults.
        use_rep: Embedding name or an AnnData `A.obsm[...]` accessor.
        seed: Seed for the neighbour search, eigensolver and waypoint sampler.
        copy: Return an annotated copy.

    Returns:
        The annotated copy when requested, otherwise None. Writes
        `obs["palantir_pseudotime"]`, `obs["palantir_entropy"]`,
        `obsm["palantir_fate_probabilities"]` (a DataFrame with one column per
        terminal cell), `uns["palantir_waypoints"]`,
        `uns["palantir_start_cell"]`, and the parameters and fit diagnostics to
        `uns["palantir"]`. Existing outputs are replaced.

    Raises:
        ValueError: If the embedding, cell names or settings are invalid, or no
            terminal state is detected.

    References:
        Setty et al., Nat. Biotechnol., 2019, doi:10.1038/s41587-019-0068-4.
    """
    if adata.is_view and not copy:
        raise ValueError("Palantir cannot annotate an AnnData view; use copy=True")
    if seed < 0:
        raise ValueError("seed must be a non-negative integer")
    use_rep = _rep_key(use_rep)
    if use_rep not in adata.obsm:
        raise ValueError(f"Embedding {use_rep!r} is missing from adata.obsm")
    embedding = np.asarray(adata.obsm[use_rep])
    if embedding.ndim != 2 or embedding.dtype.kind not in "fiu":
        raise ValueError("use_rep must refer to a dense two-dimensional real embedding")
    embedding = np.ascontiguousarray(embedding, dtype=np.float32)
    n_obs, n_dims = embedding.shape
    if n_obs < 2 or n_dims == 0:
        raise ValueError("use_rep must contain at least two cells and one component")
    if not np.isfinite(embedding).all():
        raise ValueError("use_rep must contain only finite float32 values")
    if not adata.obs_names.is_unique:
        raise ValueError("obs_names must be unique")

    params = (palantir_params or PalantirParams()).to_rust()
    if not 1 <= params["k"] < n_obs:
        raise ValueError("k must be positive and smaller than n_obs")

    names = [early_cell, *(terminal_states or [])]
    missing = [name for name in names if name not in adata.obs_names]
    if missing:
        raise ValueError(f"Cells missing from adata.obs_names: {missing}")
    rows = adata.obs_names.get_indexer(names)
    result = _scbix.palantir(
        embedding,
        int(rows[0]),
        None if terminal_states is None else rows[1:].tolist(),
        params,
        seed,
    )
    if not result["eigen_converged"]:
        warnings.warn(
            "the diffusion eigensolver did not converge, so the pseudotime and fate "
            "probabilities are unreliable; raise lanczos_max_restarts",
            stacklevel=2,
        )

    target = adata.copy() if copy else adata
    target.obs["palantir_pseudotime"] = result["pseudotime"]
    target.obs["palantir_entropy"] = result["entropy"]
    target.obsm["palantir_fate_probabilities"] = pd.DataFrame(
        result["branch_probs"],
        index=target.obs_names,
        columns=target.obs_names.take(result["terminal_states"]).astype(str),
    )
    target.uns["palantir_waypoints"] = np.asarray(
        target.obs_names.take(result["waypoints"]), dtype=str
    )
    target.uns["palantir_start_cell"] = str(target.obs_names[result["start_cell"]])
    target.uns["palantir"] = {
        "params": {**params, "use_rep": use_rep, "seed": seed},
        "n_iter": result["n_iter"],
        "converged": result["converged"],
        "eigen_converged": result["eigen_converged"],
        "eigen_residual": result["eigen_residual"],
        "repair_edges": result["repair_edges"],
        "stranded_waypoints": result["stranded_waypoints"],
    }
    return target if copy else None
