//! Python bindings behind `scbix`.
//!
//! Assembles the `_scbix` extension module: `__version__` and the pyfunctions
//! from the modules below.

use pyo3::prelude::*;

mod counts;
mod doublets;
mod hotspot;
mod io;
mod mann_whitney;
mod milo;
mod palantir;
mod seacells;
mod wilcoxon;

/// The `_scbix` extension module.
#[pymodule]
fn _scbix(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(counts::check_counts, m)?)?;
    m.add_function(wrap_pyfunction!(counts::check_values, m)?)?;
    m.add_function(wrap_pyfunction!(counts::counts_to_u32, m)?)?;
    m.add_function(wrap_pyfunction!(doublets::scdblfinder, m)?)?;
    m.add_function(wrap_pyfunction!(hotspot::hotspot_autocor, m)?)?;
    m.add_function(wrap_pyfunction!(hotspot::hotspot_gene_cor, m)?)?;
    m.add_function(wrap_pyfunction!(hotspot::hotspot_modules, m)?)?;
    m.add_function(wrap_pyfunction!(io::read_mtx, m)?)?;
    m.add_function(wrap_pyfunction!(io::read_sparse_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(seacells::seacells, m)?)?;
    m.add_function(wrap_pyfunction!(palantir::palantir, m)?)?;
    m.add_function(wrap_pyfunction!(milo::milo_nhoods, m)?)?;
    m.add_function(wrap_pyfunction!(milo::milo_da, m)?)?;
    m.add_function(wrap_pyfunction!(milo::milo_group_nhoods, m)?)?;
    m.add_function(wrap_pyfunction!(milo::milo_de, m)?)?;
    m.add_function(wrap_pyfunction!(milo::milo_group_markers, m)?)?;
    m.add_function(wrap_pyfunction!(milo::milo_group_de, m)?)?;
    m.add_function(wrap_pyfunction!(wilcoxon::specific_markers, m)?)?;
    m.add_function(wrap_pyfunction!(wilcoxon::wilcoxon_dge, m)?)?;
    Ok(())
}
