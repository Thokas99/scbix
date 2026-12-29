"""Parameter records shared by the tools: the kNN settings and the range check."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from beartype import BeartypeConf, beartype

###########
# Globals #
###########

CONF = BeartypeConf(is_pep484_tower=True)

# name -> (low, high, low_open, high_open); `None` values are skipped.
_KNN_RANGES = {
    "k": (0, None, False, True),
    "n_trees": (1, None, False, True),
    "search_budget": (1, None, False, True),
    "delta": (0, 1, False, False),
    "diversify_prob": (0, 1, False, False),
    "epsilon": (0, None, False, True),
    "m": (1, None, False, True),
    "ef_construction": (1, None, False, True),
    "ef_search": (1, None, False, True),
    "pipnn_r": (1, None, False, True),
    "pipnn_ef_search": (1, None, False, True),
    "n_list": (1, None, False, True),
    "n_probe": (1, None, False, True),
}

#############
# Functions #
#############


def check_ranges(
    params: object, ranges: Mapping[str, tuple[float, float | None, bool, bool]]
) -> None:
    """Check the numeric ranges of a parameter record.

    Args:
        params: The dataclass to check.
        ranges: Field name to `(low, high, low_open, high_open)`.

    Raises:
        ValueError: If a field is not finite or falls outside its range.
    """
    for name, (low, high, low_open, high_open) in ranges.items():
        value = getattr(params, name)
        if value is None:
            continue
        low_ok = value > low if low_open else value >= low
        high_ok = high is None or (value < high if high_open else value <= high)
        if not (math.isfinite(value) and low_ok and high_ok):
            raise ValueError(f"{name}={value} is outside its allowed range")


@beartype(conf=CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class KnnParams:
    """Nearest-neighbour settings, shared by scDblFinder, SEACells and Palantir.

    Field names and defaults match the kNN fields of the bixverse params.

    Attributes:
        k: Number of neighbours. `None` takes the method's default: automatic
            (`0`) for scDblFinder, 25 for SEACells, 15 for Palantir.
        knn_method: Nearest-neighbour search.
        ann_dist: Distance metric.
        n_trees: Annoy: number of trees.
        search_budget: Annoy: search budget per tree. `None` is `n_trees * k * 20`.
        delta: NN-Descent: early termination criterion.
        diversify_prob: NN-Descent: diversification probability.
        epsilon: NN-Descent: search bound relaxation for queries against an
            index; higher buys recall for time. `None` is the library default.
            Only used where a query runs against an NN-Descent index, not for
            the graph of a self kNN.
        m: HNSW: connections per layer.
        ef_construction: HNSW: candidate list size during construction.
        ef_search: HNSW: candidate list size at query time.
        pipnn_r: PiPNN: maximum out-degree of the graph. `None` is 32.
        pipnn_ef_search: PiPNN: beam width of the search, the recall knob.
        n_list: IVF and kmknn: number of lists. `None` is `sqrt(n)`.
        n_probe: IVF: number of lists to probe. `None` is `sqrt(n_list)`.
    """

    k: int | None = None
    knn_method: Literal[
        "kmknn", "hnsw", "annoy", "nndescent", "pipnn", "ivf", "exhaustive"
    ] = "kmknn"
    ann_dist: Literal["euclidean", "cosine"] = "euclidean"
    n_trees: int = 50
    search_budget: int | None = None
    delta: float = 0.001
    diversify_prob: float = 0.0
    epsilon: float | None = None
    m: int = 16
    ef_construction: int = 200
    ef_search: int = 100
    pipnn_r: int | None = None
    pipnn_ef_search: int = 64
    n_list: int | None = None
    n_probe: int | None = None

    def __post_init__(self) -> None:
        check_ranges(self, _KNN_RANGES)
