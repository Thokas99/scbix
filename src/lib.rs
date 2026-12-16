//! Python bindings behind `scbix`.
//!
//! Assembles the `_scbix` extension module: `__version__` and the pyfunctions
//! from the modules below.

use pyo3::prelude::*;

mod doublets;
mod hotspot;
mod seacells;
mod wilcoxon;

/// The `_scbix` extension module.
#[pymodule]
fn _scbix(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(doublets::scdblfinder, m)?)?;
    m.add_function(wrap_pyfunction!(hotspot::hotspot_autocor, m)?)?;
    m.add_function(wrap_pyfunction!(hotspot::hotspot_gene_cor, m)?)?;
    m.add_function(wrap_pyfunction!(hotspot::hotspot_modules, m)?)?;
    m.add_function(wrap_pyfunction!(seacells::seacells, m)?)?;
    m.add_function(wrap_pyfunction!(wilcoxon::wilcoxon_dge, m)?)?;
    Ok(())
}
