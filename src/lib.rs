//! Python bindings behind `scbix`.
//!
//! Assembles the `_scbix` extension module: `__version__` and the pyfunctions
//! from the modules below.

use pyo3::prelude::*;

mod doublets;
mod milo;
mod seacells;

/// The `_scbix` extension module.
#[pymodule]
fn _scbix(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(doublets::scdblfinder, m)?)?;
    m.add_function(wrap_pyfunction!(seacells::seacells, m)?)?;
    m.add_function(wrap_pyfunction!(milo::milo_nhoods, m)?)?;
    m.add_function(wrap_pyfunction!(milo::milo_da, m)?)?;
    m.add_function(wrap_pyfunction!(milo::milo_group_nhoods, m)?)?;
    m.add_function(wrap_pyfunction!(milo::milo_de, m)?)?;
    m.add_function(wrap_pyfunction!(milo::milo_group_markers, m)?)?;
    m.add_function(wrap_pyfunction!(milo::milo_group_de, m)?)?;
    Ok(())
}
