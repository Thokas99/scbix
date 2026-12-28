"""All-zero counts are rejected up front by every entry point that reads counts.

Unguarded, ``scdblfinder`` never returns and ``hotspot_autocor`` panics in Rust.
"""

import faulthandler

import numpy as np
import pytest
from scipy import sparse

import scbix as sb


@pytest.fixture(autouse=True)
def watchdog():
    # A regression would hang inside native code, where a Python signal handler
    # cannot run. faulthandler's watchdog thread can, and it ends the process.
    faulthandler.dump_traceback_later(60, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


def _zeroed(shape):
    rows, cols = np.indices(shape).reshape(2, -1)
    return {
        "csr": sparse.csr_matrix(shape, dtype=np.float32),
        "csc": sparse.csc_matrix(shape, dtype=np.float32),
        "dense": np.zeros(shape, dtype=np.float32),
        # every entry stored explicitly as zero: nnz > 0 but nothing counted
        "stored_zeros": sparse.csr_matrix(
            (np.zeros(rows.size, np.float32), (rows, cols)), shape=shape
        ),
    }


@pytest.mark.parametrize("kind", ["csr", "csc", "dense", "stored_zeros"])
def test_scdblfinder_rejects_all_zero(scdblfinder_adata, kind):
    layer = scdblfinder_adata.layers["counts"]
    scdblfinder_adata.layers["counts"] = _zeroed(layer.shape)[kind]
    with pytest.raises(ValueError, match="all zero"):
        sb.tl.scdblfinder(scdblfinder_adata, verbose=0)


@pytest.mark.filterwarnings("ignore:Group .* has fewer than 500 cells")
@pytest.mark.parametrize("to_format", [sparse.csr_matrix, sparse.csc_matrix])
def test_scdblfinder_rejects_all_zero_group(scdblfinder_adata, to_format):
    counts = scdblfinder_adata.layers["counts"].toarray()
    counts[(scdblfinder_adata.obs["batch"] == "b").to_numpy()] = 0
    scdblfinder_adata.layers["counts"] = to_format(counts)
    with pytest.raises(ValueError, match="Group 'b' has only zero counts"):
        sb.tl.scdblfinder(scdblfinder_adata, group_by="batch", verbose=0)


@pytest.mark.parametrize("kind", ["csr", "csc", "dense", "stored_zeros"])
def test_hotspot_autocor_rejects_all_zero(hotspot_adata, kind):
    hotspot_adata.layers["counts"] = _zeroed(hotspot_adata.shape)[kind]
    with pytest.raises(ValueError, match="all zero"):
        sb.tl.hotspot_autocor(hotspot_adata, verbose=False)


def test_hotspot_gene_cor_rejects_all_zero(hotspot_adata):
    sb.tl.hotspot_autocor(hotspot_adata, verbose=False)
    counts = hotspot_adata.layers["counts"]
    hotspot_adata.layers["counts"] = sparse.csr_matrix(counts.shape, dtype=np.float32)
    with pytest.raises(ValueError, match="all zero"):
        sb.tl.hotspot_gene_cor(hotspot_adata, genes=["g0", "g1"], verbose=False)
