import sys

import numpy as np
import pytest

import scbix as sb

GPU_ESTIMATORS = ("CagraGpuIndex", "ExhaustiveGpuIndex", "IvfGpuIndex", "PipnnGpuIndex")
CPU_ESTIMATORS = (
    "HnswIndex",
    "IvfIndex",
    "KmknnIndex",
    "PipnnIndex",
    "NNDescentIndex",
    "ExhaustiveIndex",
)


@pytest.mark.parametrize("name", (*CPU_ESTIMATORS, *GPU_ESTIMATORS, "gpu_available"))
def test_knn_exports_the_ann_search_estimators(name: str) -> None:
    ann_search = pytest.importorskip("ann_search")
    index_type = getattr(sb.knn, name)
    assert index_type is getattr(ann_search, name)


@pytest.mark.parametrize("name", (*CPU_ESTIMATORS, *GPU_ESTIMATORS))
def test_index_accepts_numpy_embeddings(name: str) -> None:
    pytest.importorskip("ann_search")
    if name in GPU_ESTIMATORS and not sb.knn.gpu_available():
        pytest.skip("No WGPU adapter")
    index_type = getattr(sb.knn, name)
    embedding = np.random.default_rng(42).normal(size=(128, 16)).astype(np.float32)
    index = index_type(n_neighbors=5).fit(embedding)
    distances, indices = index.kneighbors(embedding[:3])
    assert distances.shape == indices.shape == (3, 5)
    assert np.isfinite(distances).all()
    np.testing.assert_array_equal(indices[:, 0], np.arange(3))


@pytest.mark.parametrize("metric", ("euclidean", "cosine", "sqeuclidean"))
def test_kmknn_matches_exact_search_with_ties(metric: str) -> None:
    pytest.importorskip("ann_search")
    embedding = np.random.default_rng(42).normal(size=(128, 16)).astype(np.float32)
    embedding[1] = embedding[0]
    queries = embedding[:8]

    kmknn = sb.knn.KmknnIndex(n_neighbors=5, metric=metric).fit(embedding)
    exact = sb.knn.ExhaustiveIndex(n_neighbors=5, metric=metric).fit(embedding)
    distances, indices = kmknn.kneighbors(queries)
    exact_distances, _ = exact.kneighbors(queries)

    assert distances.shape == indices.shape == (len(queries), 5)
    assert np.all((indices >= 0) & (indices < len(embedding)))
    assert np.all(np.diff(distances, axis=1) >= -1e-6)
    np.testing.assert_allclose(
        np.sort(distances, axis=1),
        np.sort(exact_distances, axis=1),
        rtol=1e-5,
        atol=1e-6,
    )


# Default parameters, 8 Gaussian clusters in 20 dimensions, k = 15, 200 held-out
# queries. Over seeds 0 to 9 the lowest recall was 0.9990 (Hnsw), 0.9993 (Pipnn),
# 0.9867 (NNDescent) and 0.9777 (Ivf), and repeat runs were identical. A broken
# index falls far below 0.95, which leaves Ivf 2.8 points of headroom.
@pytest.mark.parametrize(
    "name", ("HnswIndex", "IvfIndex", "PipnnIndex", "NNDescentIndex")
)
def test_approximate_estimators_recall_exact_neighbours(name: str) -> None:
    pytest.importorskip("ann_search")
    k = 15
    rng = np.random.default_rng(0)
    centres = rng.normal(scale=4.0, size=(8, 20))
    points = centres[rng.integers(0, 8, 2200)] + rng.normal(size=(2200, 20))
    train, queries = points[:2000].astype(np.float32), points[2000:].astype(np.float32)

    _, exact = sb.knn.ExhaustiveIndex(n_neighbors=k).fit(train).kneighbors(queries)
    _, found = getattr(sb.knn, name)(n_neighbors=k).fit(train).kneighbors(queries)

    recall = np.mean(
        [len(set(f) & set(e)) / k for f, e in zip(found, exact, strict=True)]
    )
    assert recall >= 0.95, recall


@pytest.mark.parametrize("name", ("HnswIndex", "KmknnIndex"))
def test_knn_missing_extra_has_an_install_hint(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "ann_search", None)

    with pytest.raises(ImportError, match=r"scbix\[knn\]"):
        _ = getattr(sb.knn, name)


@pytest.mark.parametrize("name", (*CPU_ESTIMATORS, *GPU_ESTIMATORS))
def test_index_is_a_scanpy_neighbors_transformer(name: str) -> None:
    pytest.importorskip("ann_search")
    if name in GPU_ESTIMATORS and not sb.knn.gpu_available():
        pytest.skip("No WGPU adapter")
    sc = pytest.importorskip("scanpy")
    index_type = getattr(sb.knn, name)
    adata = sc.AnnData(np.random.default_rng(42).normal(size=(128, 16)))

    sc.pp.neighbors(adata, n_neighbors=5, transformer=index_type(n_neighbors=5))

    assert adata.obsp["distances"].shape == (128, 128)
    assert adata.obsp["connectivities"].shape == (128, 128)
