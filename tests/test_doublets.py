"""scDblFinder validation, AnnData output, and Bixverse parity fixtures."""

from dataclasses import asdict
from inspect import signature

import anndata as ad
import numpy as np
import pytest
from beartype.roar import BeartypeCallHintParamViolation
from scipy import sparse

from scbix import _scbix
from scbix._validate import _counts
from scbix.tl import KnnParams, ScdblfinderParams, scdblfinder
from scbix.tl._doublets import _write_result


def _native(counts, params, return_features=False):
    """Call the extension directly on a CSR or CSC matrix."""
    return _scbix.scdblfinder(
        counts.data.astype(np.uint32),
        counts.indices.astype(np.int32),
        counts.indptr.astype(np.int64),
        counts.shape,
        counts.format == "csr",
        params,
        return_features,
        42,
        0,
    )


def test_parameter_defaults_and_conversion():
    params = ScdblfinderParams()
    rust = params.to_rust()

    assert rust["n_genes"] == 1352
    assert rust["heterotypic_bias"] == 1.0
    assert rust["mean_center"] is True
    assert rust["normalise_variance"] is False
    assert rust["target_size"] == 1_000_000.0
    assert rust["svd_solver"] == "randomised"
    assert rust["e_means_epochs"] is None


def test_parameter_defaults_match_bixverse(bixverse):
    bixverse_params = bixverse.params

    assert ScdblfinderParams().to_rust() == asdict(bixverse_params.ScdblfinderParams())


def test_fast_cluster_centroid_default():
    params = ScdblfinderParams(fast_cluster=True)

    assert params.to_rust(n_cells=100)["n_centroids"] == 40
    assert params.to_rust()["n_centroids"] is None


def test_nested_knn_parameters_flatten_at_rust_boundary():
    assert KnnParams().k is None
    assert ScdblfinderParams().to_rust()["k"] == 0
    assert ScdblfinderParams(knn=KnnParams(knn_method="hnsw")).to_rust()["k"] == 0
    rust = ScdblfinderParams(knn=KnnParams(k=9, knn_method="hnsw")).to_rust()
    assert rust["k"] == 9
    assert rust["knn_method"] == "hnsw"
    assert "knn" not in rust
    with pytest.raises(ValueError, match="k="):
        KnnParams(k=-1)


@pytest.mark.parametrize("kwargs", [{"heterotypic_bias": 1.1}, {"n_genes": 0}])
def test_parameter_ranges(kwargs):
    with pytest.raises(ValueError):
        ScdblfinderParams(**kwargs)


@pytest.mark.parametrize(
    ("params", "kwargs"),
    [(ScdblfinderParams, {"n_genes": 1.5}), (KnnParams, {"knn_method": "bad"})],
)
def test_parameter_types(params, kwargs):
    with pytest.raises(BeartypeCallHintParamViolation):
        params(**kwargs)


def test_single_algorithm_configuration():
    parameters = signature(scdblfinder).parameters
    assert "scdblfinder_params" in parameters
    assert "n_genes" not in parameters


@pytest.mark.parametrize("sparse_format", ["csr", "csc"])
def test_sparse_counts_preserve_format(scdblfinder_adata, sparse_format):
    source = scdblfinder_adata.layers["counts"].asformat(sparse_format)
    scdblfinder_adata.layers["counts"] = source

    matrix, genes = _counts(scdblfinder_adata, "counts")

    assert matrix.format == sparse_format
    assert matrix.data.dtype == np.uint32
    assert genes[0] == "gene_0"
    for buffer in ("indices", "indptr"):
        assert np.shares_memory(getattr(matrix, buffer), getattr(source, buffer))

    source = source.astype(np.uint32)
    scdblfinder_adata.layers["counts"] = source
    matrix, _ = _counts(scdblfinder_adata, "counts")
    assert matrix is source


@pytest.mark.parametrize(
    ("dtype", "counts", "expected"),
    [
        ("uint16", [40_000, 40_000, 5], 80_000),
        ("int32", [2, 3, 5], 5),
        ("uint32", [2**32 - 1, 0, 5], 2**32 - 1),
        ("uint32", [2**32 - 1, 1, 5], "fit in uint32"),
        ("float64", [-1, 3, 5], "non-negative integer"),
        ("float64", [0.5, 0.5, 5], "non-negative integer"),
        ("float64", [np.nan, 3, 5], "non-negative integer"),
        ("float64", [np.inf, 3, 5], "non-negative integer"),
    ],
)
@pytest.mark.parametrize("format", ["csr", "csc"])
def test_duplicate_counts_are_checked_without_mutating_input(
    dtype, counts, expected, format
):
    source = getattr(sparse, f"{format}_matrix")(
        (np.array(counts, dtype=dtype), [1, 1, 0], [0, 3, 3]), shape=(2, 2)
    )
    before = [buffer.copy() for buffer in (source.data, source.indices, source.indptr)]
    adata = ad.AnnData(X=source)
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            _counts(adata, None)
    else:
        matrix, _ = _counts(adata, None)
        assert matrix.has_canonical_format
        assert matrix.data.tolist() == [5, expected]

    assert adata.X is source
    assert not source.has_canonical_format
    for buffer, original in zip(
        (source.data, source.indices, source.indptr), before, strict=True
    ):
        np.testing.assert_array_equal(buffer, original)


@pytest.mark.parametrize("sparse_format", ["csr", "csc"])
@pytest.mark.parametrize("buffer", ["indices", "indptr"])
def test_malformed_compressed_counts_rejected_before_grouping(
    scdblfinder_adata, sparse_format, buffer
):
    adata = scdblfinder_adata
    counts = adata.layers["counts"].asformat(sparse_format).copy()
    adata.layers["counts"] = counts
    getattr(counts, buffer)[-1] = -1
    with pytest.raises(ValueError, match="invalid compressed sparse buffers"):
        scdblfinder(adata, group_by="batch", verbose=False)


@pytest.mark.parametrize("buffer", ["indices", "indptr"])
def test_fractional_sparse_index_buffers_are_rejected(scdblfinder_adata, buffer):
    counts = scdblfinder_adata.layers["counts"]
    assert counts.has_canonical_format
    values = getattr(counts, buffer).astype(np.float64)
    values[1] += 0.5
    setattr(counts, buffer, values)
    with pytest.raises(ValueError, match="invalid compressed sparse buffers"):
        _counts(scdblfinder_adata, "counts")


def test_dense_counts_are_converted_without_changing_input(scdblfinder_adata):
    dense = scdblfinder_adata.copy()
    original = dense.layers["counts"].toarray()
    dense.layers["counts"] = original

    matrix, _ = _counts(dense, "counts")

    assert matrix.format == "csr"
    np.testing.assert_array_equal(dense.layers["counts"], original)


def test_missing_layer_reports_available_layers(scdblfinder_adata):
    with pytest.raises(ValueError, match="available layers: counts"):
        _counts(scdblfinder_adata, "missing")


def test_x_and_named_raw_layer(scdblfinder_adata):
    adata = scdblfinder_adata
    adata.raw = adata
    with pytest.raises(ValueError, match="available layers"):
        _counts(adata, "raw")
    adata.layers["raw"] = adata.X
    assert (_counts(adata, None)[0] != _counts(adata, "raw")[0]).nnz == 0


@pytest.mark.parametrize("copy", [False, True])
def test_grouping_order_and_copy(scdblfinder_adata, monkeypatch, copy):
    adata = scdblfinder_adata
    adata.obs["batch"] = ["b", "a"] * 64
    counts = adata.layers["counts"].tolil()
    counts[:, 0] = np.arange(1, 129).reshape(-1, 1)
    adata.layers["counts"] = counts.tocsr()
    sizes = []

    def native(data, indices, indptr, shape, is_csr, params, features, seed, verbose):
        assert is_csr
        matrix = sparse.csr_matrix((data, indices, indptr), shape=shape)
        values = matrix[:, 0].toarray().ravel()
        sizes.append((len(values), params["n_centroids"], seed, verbose))
        return dict(
            predicted_doublets=values % 2 == 0,
            doublet_scores=values,
            cxds_scores=values,
            weighted=values,
            cluster_labels=np.zeros(len(values), dtype=int),
            threshold=float(values[0]),
            detected_doublet_rate=0.0,
            selected_genes=[0],
            feature_names=["first"],
            feature_mat=values[:, None],
        )

    monkeypatch.setattr(_scbix, "scdblfinder", native, raising=False)
    with pytest.warns(UserWarning, match="fewer than 500"):
        output = scdblfinder(
            adata,
            group_by="batch",
            copy=copy,
            return_features=True,
            scdblfinder_params=ScdblfinderParams(fast_cluster=True),
        )
    target = output if copy else adata
    assert target is not None
    assert (output is None) == (not copy)
    assert ("scDblFinder" in adata.obs) == (not copy)
    assert sizes == [(64, 32, 42, 0)] * 2
    np.testing.assert_array_equal(target.obs["scDblFinder_score"], np.arange(1, 129))
    assert target.obs["scDblFinder_cluster"].tolist() == ["b_0", "a_0"] * 64
    np.testing.assert_array_equal(
        target.obsm["scDblFinder_features"][:, 0], np.arange(1, 129)
    )
    assert target.uns["scDblFinder"]["threshold"] == {"a": 2.0, "b": 1.0}


def test_group_validation(scdblfinder_adata):
    adata = scdblfinder_adata
    with pytest.raises(ValueError, match="missing from"):
        scdblfinder(adata, group_by="missing")
    adata.obs["batch"] = [None] + ["b"] * 127
    with pytest.raises(ValueError, match="missing values"):
        scdblfinder(adata, group_by="batch")
    adata.obs["batch"] = ["a"] + ["b"] * 127
    with pytest.raises(ValueError, match="fewer than 50"):
        scdblfinder(adata, group_by="batch")


@pytest.mark.parametrize("bad_count", [-1, 0.5, float("nan"), float("inf")])
def test_counts_validation_rejects_non_counts(scdblfinder_adata, bad_count):
    invalid = scdblfinder_adata.copy()
    matrix = invalid.layers["counts"].toarray().astype(float)
    matrix[0, 0] = bad_count
    invalid.layers["counts"] = matrix

    with pytest.raises(ValueError, match="non-negative integers"):
        _counts(invalid, "counts")


def test_write_result_uses_obs_and_uns_conventions(scdblfinder_adata):
    n_obs = scdblfinder_adata.n_obs
    result = {
        "predicted_doublets": np.zeros(n_obs, dtype=bool),
        "doublet_scores": np.linspace(0.0, 1.0, n_obs),
        "cxds_scores": np.zeros(n_obs),
        "weighted": np.ones(n_obs),
        "threshold": 0.5,
        "cluster_labels": np.zeros(n_obs, dtype=np.uint32),
        "detected_doublet_rate": 0.0,
        "selected_genes": np.asarray([0, 2], dtype=np.uint32),
        "feature_names": ["feature_0"],
        "feature_mat": np.ones((n_obs, 1), dtype=np.float32),
    }

    _write_result(
        scdblfinder_adata,
        result,
        genes=tuple(scdblfinder_adata.var_names),
        params=ScdblfinderParams(),
        layer="counts",
        key_added="scDblFinder",
        seed=42,
        return_features=True,
    )

    assert "scDblFinder" in scdblfinder_adata.obs
    assert "scDblFinder_score" in scdblfinder_adata.obs
    assert "scDblFinder_cxds" in scdblfinder_adata.obs
    assert "scDblFinder_weighted" in scdblfinder_adata.obs
    assert "scDblFinder_cluster" in scdblfinder_adata.obs
    assert scdblfinder_adata.uns["scDblFinder"]["selected_genes"] == [
        "gene_0",
        "gene_2",
    ]
    assert scdblfinder_adata.uns["scDblFinder"]["seed"] == 42
    assert scdblfinder_adata.obsm["scDblFinder_features"].shape == (n_obs, 1)


@pytest.mark.native
def test_scdblfinder_functional(scdblfinder_adata):
    adata = scdblfinder_adata
    before = adata.copy()
    assert scdblfinder(adata, layer="counts", verbose=False) is None
    repeated = scdblfinder(before, layer="counts", verbose=False, copy=True)
    assert repeated is not None
    for name in ("scDblFinder", "scDblFinder_score"):
        np.testing.assert_array_equal(adata.obs[name], repeated.obs[name])
    assert adata.obs_names.equals(before.obs_names)
    assert adata.var.equals(before.var)
    for matrix, original in (
        (adata.X, before.X),
        (adata.layers["counts"], before.layers["counts"]),
    ):
        for attr in ("data", "indices", "indptr"):
            np.testing.assert_array_equal(
                getattr(matrix, attr), getattr(original, attr)
            )


@pytest.mark.native
def test_native_rejects_invalid_parameters(scdblfinder_adata):
    params = ScdblfinderParams().to_rust()
    params["n_genes"] = "invalid"
    with pytest.raises(ValueError, match="invalid scDblFinder parameters"):
        _native(scdblfinder_adata.layers["counts"], params)


@pytest.mark.native
def test_native_result_contract(scdblfinder_adata):
    result = _native(
        scdblfinder_adata.layers["counts"], ScdblfinderParams().to_rust(), True
    )
    calls = result["predicted_doublets"]
    assert isinstance(calls, np.ndarray) and calls.dtype == np.bool_
    for name in ("doublet_scores", "cxds_scores", "weighted"):
        values = result[name]
        assert isinstance(values, np.ndarray)
        assert values.shape == (scdblfinder_adata.n_obs,)
        assert values.dtype.kind in "iuf"
        assert np.isfinite(values).all()
    clusters = result["cluster_labels"]
    assert isinstance(clusters, np.ndarray) and clusters.dtype.kind in "iu"
    selected = result["selected_genes"]
    assert isinstance(selected, np.ndarray)
    assert selected.ndim == 1 and selected.dtype.kind in "iu"
    assert np.all((selected >= 0) & (selected < scdblfinder_adata.n_vars))
    threshold, rate = result["threshold"], result["detected_doublet_rate"]
    assert isinstance(threshold, float) and np.isfinite(threshold)
    assert isinstance(rate, float) and 0 <= rate <= 1
    names, features = result["feature_names"], result["feature_mat"]
    assert isinstance(names, list) and all(isinstance(name, str) for name in names)
    assert isinstance(features, np.ndarray)
    assert features.shape == (scdblfinder_adata.n_obs, len(names))
    assert features.dtype.kind in "iuf" and np.isfinite(features).all()


@pytest.mark.parametrize(
    ("dtype", "bad_count", "message"),
    [
        ("int32", -(2**31), "non-negative integer"),
        ("int64", 2**32 + 1, "fit in uint32"),
        ("float64", -1.0, "non-negative integer"),
        ("float64", 0.5, "non-negative integer"),
        ("float64", np.nan, "non-negative integer"),
        ("float64", np.inf, "non-negative integer"),
        ("float64", float(2**32), "fit in uint32"),
        # 80-bit on x86-64, where a float64 cast would round this to 1.
        ("longdouble", 1 + np.finfo(np.longdouble).eps, "non-negative integer"),
    ],
)
def test_canonical_sparse_counts_reject_lossy_casts(
    scdblfinder_adata, dtype, bad_count, message
):
    counts = scdblfinder_adata.layers["counts"].astype(dtype)
    counts.data[0] = bad_count
    scdblfinder_adata.layers["counts"] = counts
    assert counts.has_canonical_format
    with pytest.raises(ValueError, match=message):
        _counts(scdblfinder_adata, "counts")


@pytest.mark.native
@pytest.mark.parametrize("sparse_format", ["csr", "csc"])
def test_native_rejects_malformed_sparse_buffers(scdblfinder_adata, sparse_format):
    counts = scdblfinder_adata.layers["counts"].asformat(sparse_format).copy()
    params = ScdblfinderParams().to_rust()
    counts.indices[0] = -1
    with pytest.raises(ValueError, match="indices must be in range"):
        _native(counts, params)
    counts.indptr[0] = -1
    with pytest.raises(ValueError, match="invalid sparse offset"):
        _native(counts, params)


@pytest.mark.native
@pytest.mark.parametrize("sparse_format", ["csr", "csc"])
@pytest.mark.parametrize("use_defaults", [False, True])
def test_scdblfinder_wrapper_matches_bixverse_wheel(
    bixverse, scdblfinder_adata, tmp_path, sparse_format, use_defaults
):
    """Wrapper consistency, not validation.

    Both sides run the same bixverse-sc engine, so this checks scbix's parameter
    handling and AnnData plumbing only. It says nothing about agreement with R
    scDblFinder.
    """
    bv = bixverse
    pl = pytest.importorskip("polars")
    from bixverse.params import MinQualityParams
    from bixverse.params import ScdblfinderParams as BixverseParams

    adata = scdblfinder_adata.copy()
    counts = sparse.csr_matrix(adata.layers["counts"])
    obs = pl.DataFrame(
        {
            "cell_id": adata.obs_names.to_list(),
            "batch": adata.obs["batch"].to_list(),
        }
    )
    var = pl.DataFrame(
        {
            "gene_id": adata.var_names.to_list(),
            "gene_symbol": adata.var["gene_symbol"].to_list(),
        }
    )
    # Bixverse's API requires its own store; scbix continues to receive AnnData.
    reference_store = bv.io.load_csr(
        tmp_path / "bixverse-reference",
        counts,
        obs,
        var,
        qc=MinQualityParams(min_unique_genes=0, min_lib_size=0, min_cells=0),
        verbose=False,
    )
    params = None
    if not use_defaults:
        params = ScdblfinderParams(
            n_genes=48,
            no_pcs=12,
            include_pcs=8,
            n_iterations=2,
            gbm_n_trees=20,
            min_samples_leaf=5,
            cv_folds=3,
        )
    reference = bv.doublets.scdblfinder(
        reference_store,
        scdblfinder_params=BixverseParams(**params.to_rust()) if params else None,
        return_features=True,
        seed=17,
        streaming=True,
        verbose=False,
    )

    adata.layers["counts"] = counts.asformat(sparse_format)
    result = scdblfinder(
        adata,
        layer="counts",
        scdblfinder_params=params,
        return_features=True,
        seed=17,
        verbose=False,
    )

    assert result is None
    np.testing.assert_array_equal(
        adata.obs["scDblFinder"], reference.predicted_doublets
    )
    np.testing.assert_allclose(adata.obs["scDblFinder_score"], reference.doublet_score)
    np.testing.assert_allclose(adata.obs["scDblFinder_cxds"], reference.cxds_scores)
    np.testing.assert_allclose(adata.obs["scDblFinder_weighted"], reference.weighted)
    np.testing.assert_array_equal(
        adata.obs["scDblFinder_cluster"], reference.cluster_labels
    )
    assert adata.uns["scDblFinder"]["threshold"] == pytest.approx(reference.threshold)
    features = reference.features.drop("cell_id")
    assert adata.uns["scDblFinder"]["feature_names"] == features.columns
    assert adata.uns["scDblFinder"]["detected_doublet_rate"] == pytest.approx(
        reference.detected_doublet_rate
    )
    np.testing.assert_allclose(
        adata.obsm["scDblFinder_features"],
        features.to_numpy(),
    )


@pytest.mark.native
@pytest.mark.parametrize(
    "dtype", ["float32", "float64", "int32", "int64", "uint16", "uint32"]
)
@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
@pytest.mark.parametrize("offset_dtype", ["int32", "int64"])
def test_sparse_dtypes(scdblfinder_adata, dtype, index_dtype, offset_dtype):
    csr = scdblfinder_adata.layers["counts"].astype(dtype)
    params = ScdblfinderParams(
        n_genes=30,
        no_pcs=8,
        include_pcs=5,
        n_iterations=1,
        gbm_n_trees=10,
    )
    scores = []
    for counts in (csr, csr.tocsc()):
        counts.indices = counts.indices.astype(index_dtype)
        counts.indptr = counts.indptr.astype(offset_dtype)
        before = tuple(x.copy() for x in (counts.data, counts.indices, counts.indptr))
        scdblfinder_adata.layers["counts"] = counts
        result = scdblfinder(
            scdblfinder_adata, scdblfinder_params=params, copy=True, verbose=False
        )
        assert result is not None
        for array, expected in zip(
            (counts.data, counts.indices, counts.indptr), before, strict=True
        ):
            assert array.dtype == expected.dtype
            np.testing.assert_array_equal(array, expected)
        scores.append(result.obs["scDblFinder_score"].to_numpy())

    np.testing.assert_array_equal(scores[0], scores[1])


@pytest.mark.native
@pytest.mark.parametrize("sparse_format", ["csr", "csc"])
def test_native_grouped_matches_independent_calls(scdblfinder_adata, sparse_format):
    adata = scdblfinder_adata
    adata.layers["counts"] = adata.layers["counts"].asformat(sparse_format)
    adata.obs["batch"] = ["b", "a"] * 64
    params = ScdblfinderParams(
        n_genes=24,
        no_pcs=8,
        include_pcs=5,
        n_iterations=1,
        gbm_n_trees=10,
    )
    with pytest.warns(UserWarning, match="fewer than 500"):
        grouped = scdblfinder(
            adata, group_by="batch", scdblfinder_params=params, copy=True, verbose=False
        )
    assert grouped is not None
    for group in ("a", "b"):
        mask = adata.obs["batch"] == group
        independent = scdblfinder(
            adata[mask], scdblfinder_params=params, copy=True, verbose=False
        )
        assert independent is not None
        np.testing.assert_array_equal(
            grouped.obs["scDblFinder_score"][mask],
            independent.obs["scDblFinder_score"],
        )
        resolved = grouped.uns["scDblFinder"]["params"][group]
        assert resolved["n_genes"] == 24
        assert resolved["manual_threshold"] is None
        assert resolved["no_pcs"] == 8
        assert resolved["gbm_n_trees"] == 10


@pytest.mark.native
def test_layer_accessors_match_string_inputs(scdblfinder_adata):
    acc = pytest.importorskip("anndata.acc")
    adata = scdblfinder_adata
    for accessor, key in ((acc.A.X, None), (acc.A.layers["counts"], "counts")):
        actual = scdblfinder(adata, layer=accessor, copy=True, verbose=False)
        expected = scdblfinder(adata, layer=key, copy=True, verbose=False)
        assert actual is not None and expected is not None
        np.testing.assert_array_equal(
            actual.obs["scDblFinder_score"], expected.obs["scDblFinder_score"]
        )
        assert actual.uns["scDblFinder"]["layer"] == key
