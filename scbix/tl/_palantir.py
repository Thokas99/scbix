"""Palantir pseudotime and fate probabilities for AnnData."""

from __future__ import annotations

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

# Same checks as bixverse's Python layer; the engine validates the rest.
_PALANTIR_RANGES = {
    "n_dcs": (3, None, False, True),
    "n_eigs": (3, None, False, True),
    "num_waypoints": (1, None, False, True),
    "branch_prob_threshold": (0, 1, False, False),
}


@beartype(conf=CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class PalantirParams:
    """Palantir parameters with bixverse defaults.

    Defaults match ``bixverse.params.PalantirParams``. Configure the diffusion
    graph through ``knn``; its ``k=None`` means 15 neighbours. Palantir builds a
    second graph on the multiscale space, sized by ``geodesic_knn``.

    Attributes:
        n_dcs: Usable diffusion components to compute, 10 as in bixverse. With
            ``n_eigs=None`` the eigengap rule (largest gap between consecutive
            eigenvalues, falling back to 3, as in palantir's
            ``determine_multiscale_space``) chooses among the ``n_dcs + 1``
            eigenvalues computed. A larger ``n_dcs`` therefore widens the
            window compared with palantir's tutorial, which computes 5
            eigenvectors. Auto-detection of terminal states can be less
            reliable at the default; a lower ``n_dcs`` (4 on palantir's marrow
            data) helped in one tested case, which is not a general rule.
        n_eigs: Eigenvectors to retain, the trivial one included, so ``3``
            leaves two components. ``None`` picks the count from the largest
            eigengap.
        geodesic_knn: Neighbours of the geodesic graph, self included.
        num_waypoints: Target waypoint count. Memory is about 14.4 KB per cell
            at 1200 waypoints (around 14 GB at 1M cells) and scales with the
            waypoint count.
        scale_components: Min-max scale each multiscale component to [0, 1].
        use_early_cell_as_start: Use ``early_cell`` as given. palantir's
            ``run_palantir`` defaults to ``False`` and moves it to the nearest
            diffusion-map boundary cell, so the same ``early_cell`` can give
            different results there. The cell a run used is written to
            ``uns["palantir_start_cell"]``.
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
    early_cell: str,
    *,
    terminal_states: list[str] | None = None,
    palantir_params: PalantirParams | None = None,
    use_rep: RepRef = "X_pca",
    seed: int = 42,
    copy: bool = False,
) -> AnnData | None:
    """Fit Palantir on an embedding in `adata.obsm`.

    Results go under the keys of the palantir package (1.4.5), so its own
    functions run on them: `select_branch_cells`, `plot_branch_selection`,
    `plot_terminal_state_probs` and `plot_palantir_results`. Existing values
    under these keys are replaced.

    - `obs["palantir_pseudotime"]`, `obs["palantir_entropy"]`
    - `obsm["palantir_fate_probabilities"]`: DataFrame indexed by `obs_names`,
      one column per terminal state (the terminal cell's name)
    - `uns["palantir_waypoints"]`: waypoint cell names
    - `uns["palantir_start_cell"]`: the start cell the run used, which is
      `early_cell` unless `use_early_cell_as_start=False`

    Fate probabilities below `branch_prob_threshold` are set to zero without
    renormalising, so a row can sum to less than one; lower the threshold to
    keep more mass, or use `select_branch_cells(eps=...)` to choose branch
    cells. Entropy is computed before the threshold.

    Palantir's plots need `obsm["X_umap"]`, or `embedding_basis=` pointing at
    another embedding. Gene trends and MAGIC imputation are not covered.

    Args:
        adata: AnnData containing a dense embedding, for example diffusion or
            PCA components.
        early_cell: `obs_names` entry of the early cell.
        terminal_states: `obs_names` of the terminal cells. `None` detects them
            and raises if it finds none, where palantir returns no fate
            probabilities. If it raises, pass the states, raise
            `num_waypoints` or try a lower `n_dcs` (see `PalantirParams`).
        palantir_params: Trajectory and neighbour settings.
        use_rep: Embedding name or an AnnData `A.obsm[...]` accessor.
        seed: Seed for the neighbour search, eigensolver and waypoint sampler.
        copy: Return an annotated copy.

    Returns:
        The annotated copy when requested, otherwise None.

    Raises:
        ValueError: If the embedding, cell names or settings are invalid.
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
    return target if copy else None
