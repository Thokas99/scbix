# Type stub for the compiled `_scbix` extension. Mirrors src/lib.rs.

from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray

__version__: str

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
