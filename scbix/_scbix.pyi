# Type stub for the compiled `_scbix` extension. Mirrors src/lib.rs.

from typing import TypedDict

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

class _WilcoxonResult(TypedDict):
    lfc: NDArray[np.float32]
    auroc: NDArray[np.float32]
    pts: NDArray[np.float32]
    pts_rest: NDArray[np.float32]
    scores: NDArray[np.float64]
    pvals: NDArray[np.float64]
    pvals_adj: NDArray[np.float64]

def wilcoxon_dge(
    data: NDArray[np.uint32],
    indices: NDArray[np.int32],
    indptr: NDArray[np.int64],
    shape: tuple[int, int],
    is_csr: bool,
    groups: list[list[int]],
    reference: list[int] | None,
    min_proportion: float,
    verbose: int,
) -> _WilcoxonResult: ...
