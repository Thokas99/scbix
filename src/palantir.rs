//! In-memory CPU Palantir over a borrowed cell embedding.
//!
//! Python validates the embedding, the cell indices and the parameters;
//! bixverse-sc validates the kNN graph and the trajectory settings.

use bixverse_sc::{
    sc_processing::knn::generate_knn_with_dist,
    sc_trajectory::palantir::{PalantirParams, run_palantir},
};
use faer::MatRef;
use numpy::{IntoPyArray, PyReadonlyArray2, PyUntypedArrayMethods, ndarray::Array2};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

/// Run Palantir on a cell embedding and return cell-aligned results.
///
/// ### Params
///
/// * `embedding` - C-contiguous cells by components
/// * `early_cell` - 0-based row of the early cell
/// * `terminal_states` - Optional 0-based rows of the terminal states; `None`
///   detects them
/// * `params` - Flat `PalantirParams` mapping
/// * `seed` - Seed for the neighbour search, the eigensolver and the sampler
///
/// ### Returns
///
/// Dict with `pseudotime` and `entropy` per cell, `branch_probs` (cells by
/// terminal states), `terminal_states`, `waypoints` and `start_cell` as 0-based
/// rows, plus the refinement, eigensolver and graph diagnostics.
#[pyfunction]
pub(crate) fn palantir<'py>(
    py: Python<'py>,
    embedding: PyReadonlyArray2<'py, f32>,
    early_cell: usize,
    terminal_states: Option<Vec<usize>>,
    params: &Bound<'py, PyDict>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let params: PalantirParams = pythonize::depythonize(params.as_any())
        .map_err(|err| PyValueError::new_err(format!("invalid Palantir parameters: {err}")))?;
    let shape = embedding.shape();
    let mat = MatRef::from_row_major_slice(embedding.as_slice()?, shape[0], shape[1]);
    let res = py
        .detach(|| {
            let (indices, distances) =
                generate_knn_with_dist(mat, &params.knn_params, true, false, seed as usize, false)
                    .map_err(|err| format!("Palantir neighbour search failed: {err}"))?;
            let distances = distances.ok_or("Palantir neighbour search returned no distances")?;
            run_palantir(
                &indices,
                &distances,
                early_cell,
                terminal_states.as_deref(),
                params,
                seed,
                0,
            )
            .map_err(|err| format!("Palantir failed: {err}"))
        })
        .map_err(PyValueError::new_err)?;

    let bp = &res.branch_probs;
    let branch_probs = Array2::from_shape_fn((bp.nrows(), bp.ncols()), |(i, j)| bp[(i, j)]);

    let out = PyDict::new(py);
    out.set_item("pseudotime", res.pseudotime.into_pyarray(py))?;
    out.set_item("entropy", res.entropy.into_pyarray(py))?;
    out.set_item("branch_probs", branch_probs.into_pyarray(py))?;
    out.set_item("terminal_states", res.terminal_states)?;
    out.set_item("start_cell", res.start_cell)?;
    out.set_item("waypoints", res.waypoints)?;
    out.set_item("n_iter", res.iterations)?;
    out.set_item("converged", res.converged)?;
    out.set_item("eigen_converged", res.eigen_converged)?;
    out.set_item("eigen_residual", res.eigen_residual)?;
    out.set_item("repair_edges", res.repair_edges)?;
    out.set_item("stranded_waypoints", res.stranded_waypoints)?;
    Ok(out)
}
