# Type stub for the compiled `_scbix` extension. Mirrors src/lib.rs.

import os
from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray

__version__: str

def check_counts(
    values: NDArray[np.float32 | np.float64 | np.int32 | np.int64 | np.uint32],
) -> None: ...
def check_values(
    values: NDArray[np.float32 | np.float64 | np.int32 | np.int64 | np.uint32],
) -> None: ...
def counts_to_u32(
    values: NDArray[np.float32 | np.float64 | np.int32 | np.int64],
) -> NDArray[np.uint32]: ...
def scdblfinder(
    data: NDArray[np.uint32],
    indices: NDArray[np.int32],
    indptr: NDArray[np.int64],
    shape: tuple[int, int],
    is_csr: bool,
    params: dict[str, object],
    return_features: bool,
    seed: int,
    verbose: int,
) -> dict[str, object]: ...
def hotspot_autocor(
    data: NDArray[np.uint32],
    indices: NDArray[np.int32],
    indptr: NDArray[np.int64],
    shape: tuple[int, int],
    is_csr: bool,
    knn_indices: NDArray[np.uint32],
    knn_dist: NDArray[np.float32],
    params: dict[str, object],
    genes: NDArray[np.uint32],
    verbose: int,
) -> dict[str, NDArray[np.generic]]: ...
def hotspot_gene_cor(
    data: NDArray[np.uint32],
    indices: NDArray[np.int32],
    indptr: NDArray[np.int64],
    shape: tuple[int, int],
    is_csr: bool,
    knn_indices: NDArray[np.uint32],
    knn_dist: NDArray[np.float32],
    params: dict[str, object],
    genes: NDArray[np.uint32],
    verbose: int,
) -> dict[str, NDArray[np.float64]]: ...
def hotspot_modules(
    z: NDArray[np.float64],
    fdr_threshold: float,
    min_size: int,
) -> NDArray[np.float64]: ...

class _SeacellsResult(TypedDict):
    assignments: NDArray[np.uintp]
    occupied: list[int]
    archetypes: NDArray[np.uintp]
    rss: NDArray[np.float32]
    n_iter: int
    converged: bool

def seacells(
    embedding: NDArray[np.float32],
    params: dict[str, object],
    seed: int,
) -> _SeacellsResult: ...

class _PalantirResult(TypedDict):
    pseudotime: NDArray[np.float32]
    entropy: NDArray[np.float32]
    branch_probs: NDArray[np.float32]
    terminal_states: list[int]
    waypoints: list[int]
    start_cell: int
    n_iter: int
    converged: bool
    eigen_converged: bool
    eigen_residual: float
    repair_edges: int
    stranded_waypoints: int

def palantir(
    embedding: NDArray[np.float32],
    early_cell: int,
    terminal_states: list[int] | None,
    params: dict[str, object],
    seed: int,
) -> _PalantirResult: ...

class _WilcoxonResult(TypedDict):
    lfc: NDArray[np.float32]
    auroc: NDArray[np.float32]
    pts: NDArray[np.float32]
    pts_rest: NDArray[np.float32]
    scores: NDArray[np.float64]
    pvals: NDArray[np.float64]
    pvals_adj: NDArray[np.float64]

def wilcoxon_dge(
    data: NDArray[np.float32 | np.float64 | np.int32 | np.int64 | np.uint32],
    indices: NDArray[np.int32],
    indptr: NDArray[np.int64],
    shape: tuple[int, int],
    is_csr: bool,
    labels: NDArray[np.uint32],
    n_groups: int,
    reference: bool,
    min_proportion: float,
    tie_correct: bool,
    normalise: bool,
) -> _WilcoxonResult: ...
def specific_markers(
    data: NDArray[np.uint32] | NDArray[np.float32],
    indices: NDArray[np.int32],
    indptr: NDArray[np.int64],
    shape: tuple[int, int],
    is_csr: bool,
    groups: list[list[int]],
    references: list[int],
    min_proportion: float,
    alternative: str,
    tie_correct: bool,
    per_comparison: bool,
    cache_transpose: bool,
    verbose: int,
) -> tuple[NDArray[np.bool_], list[dict[str, NDArray[Any]]]]: ...
def read_sparse_arrays(
    path: str | os.PathLike[str], group: str
) -> tuple[
    NDArray[Any],
    NDArray[np.int32 | np.int64 | np.uint32],
    NDArray[np.int32 | np.int64 | np.uint32],
]: ...
def read_mtx(
    path: str | os.PathLike[str], cells_as_rows: bool
) -> tuple[
    NDArray[np.float32], NDArray[np.int32], NDArray[np.int64], tuple[int, int]
]: ...
def milo_nhoods(
    knn_indptr: NDArray[np.int64],
    knn_indices: NDArray[np.int64],
    index_cells: NDArray[np.int64],
    sample_ids: NDArray[np.int64],
    n_samples: int,
    second_order: bool,
    filter_redundant: bool,
) -> dict[str, Any]: ...
def milo_da(
    nhoods: dict[str, Any],
    n_samples: int,
    design: NDArray[np.float64],
    n_coef: int,
    coef: list[int] | None,
    contrast: list[float] | None,
    edger: dict[str, object],
) -> dict[str, Any]: ...
def milo_group_nhoods(
    nhoods: dict[str, Any], grouping: dict[str, Any]
) -> dict[str, Any]: ...
def milo_de(
    data: NDArray[np.uint32],
    indices: NDArray[np.int32],
    indptr: NDArray[np.int64],
    shape: tuple[int, int],
    is_csr: bool,
    nhoods: dict[str, Any],
    selected: NDArray[np.int64] | None,
    sample_ids: NDArray[np.int64],
    design: NDArray[np.float64],
    n_coef: int,
    coef: list[int] | None,
    contrast: list[float] | None,
    min_cells_per_sample: int,
    min_count: float,
    edger: dict[str, object],
) -> dict[str, Any]: ...
def milo_group_markers(
    data: NDArray[np.uint32],
    indices: NDArray[np.int32],
    indptr: NDArray[np.int64],
    shape: tuple[int, int],
    is_csr: bool,
    nhoods: dict[str, Any],
    grouping: dict[str, Any],
    group: int,
    baseline: int | None,
    sample_ids: NDArray[np.int64],
    edger: dict[str, object],
    verbose: int,
) -> dict[str, Any]: ...
def milo_group_de(
    data: NDArray[np.uint32],
    indices: NDArray[np.int32],
    indptr: NDArray[np.int64],
    shape: tuple[int, int],
    is_csr: bool,
    nhoods: dict[str, Any],
    grouping: dict[str, Any],
    group: int,
    sample_ids: NDArray[np.int64],
    design: NDArray[np.float64],
    n_coef: int,
    coef: list[int] | None,
    contrast: list[float] | None,
    edger: dict[str, object],
    verbose: int,
) -> dict[str, Any]: ...
