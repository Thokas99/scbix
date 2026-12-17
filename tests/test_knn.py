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
