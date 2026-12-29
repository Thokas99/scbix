//! Readers behind `scbix.io`.
//!
//! h5ad and Zarr arrays are decoded by bixverse-sc-data in their stored type,
//! narrow integers widened to 32 bits; gzip h5ad chunks inflate in parallel.
//! mtx goes through its parallel text parser. Every buffer moves into numpy
//! without a copy.

use std::path::PathBuf;

use bixverse_sc_data::h5::ann_store::{AnnArray, AnnFile};
use bixverse_sc_data::h5::chunked::Stored;
use bixverse_sc_data::mtx::read_mtx_csr;
use numpy::IntoPyArray;
use pyo3::{exceptions::PyValueError, prelude::*};

/// A 1-D array in the type numpy gets.
enum Values {
    /// `int32` values, also any narrower signed integer
    I32(Vec<i32>),
    /// `int64` values, also `uint64`
    I64(Vec<i64>),
    /// `uint32` values, also any narrower unsigned integer
    U32(Vec<u32>),
    /// `float32` values
    F32(Vec<f32>),
    /// `float64` values
    F64(Vec<f64>),
}

impl Values {
    /// Read a whole 1-D array in its stored type.
    ///
    /// Integers narrower than 32 bits widen to 32 and `uint64` reads as
    /// `int64`; neither changes a count or an index.
    ///
    /// ### Params
    ///
    /// * `arr` - The array
    /// * `len` - Its length
    /// * `key` - Its path, for the error
    ///
    /// ### Returns
    ///
    /// The values, or the reason the array cannot be read.
    fn read(arr: &AnnArray, len: usize, key: &str) -> Result<Self, String> {
        let range = 0..len;
        let read = match arr.stored() {
            Some(Stored::I8 | Stored::I16 | Stored::I32) => arr.read(range).map(Self::I32),
            Some(Stored::I64 | Stored::U64) => arr.read(range).map(Self::I64),
            Some(Stored::U8 | Stored::U16 | Stored::U32) => arr.read(range).map(Self::U32),
            Some(Stored::F32) => arr.read(range).map(Self::F32),
            Some(Stored::F64) => arr.read(range).map(Self::F64),
            None => return Err(format!("{key}: not a numeric array")),
        };
        read.map_err(|err| format!("{key}: {err}"))
    }

    /// Hand the buffer to numpy.
    ///
    /// ### Params
    ///
    /// * `py` - The Python token
    ///
    /// ### Returns
    ///
    /// The numpy array, owning the buffer.
    fn into_numpy<'py>(self, py: Python<'py>) -> Bound<'py, PyAny> {
        match self {
            Self::I32(v) => v.into_pyarray(py).into_any(),
            Self::I64(v) => v.into_pyarray(py).into_any(),
            Self::U32(v) => v.into_pyarray(py).into_any(),
            Self::F32(v) => v.into_pyarray(py).into_any(),
            Self::F64(v) => v.into_pyarray(py).into_any(),
        }
    }
}

/// Read the `data`, `indices` and `indptr` arrays of a sparse group.
///
/// ### Params
///
/// * `path` - The h5ad file or Zarr store
/// * `group` - The sparse group, e.g. `"X"` or `"layers/counts"`
///
/// ### Returns
///
/// `(data, indices, indptr)` in their stored types.
#[pyfunction]
pub fn read_sparse_arrays<'py>(
    py: Python<'py>,
    path: PathBuf,
    group: &str,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (data, indices, indptr) = py
        .detach(|| {
            let file = AnnFile::open(&path).map_err(|err| err.to_string())?;
            let read = |name: &str| {
                let key = format!("{group}/{name}");
                let len = file
                    .shape(&key)
                    .map_err(|err| format!("{key}: {err}"))?
                    .iter()
                    .product();
                let arr = file.array(&key).map_err(|err| format!("{key}: {err}"))?;
                Values::read(&arr, len, &key)
            };
            Ok::<_, String>((read("data")?, read("indices")?, read("indptr")?))
        })
        .map_err(PyValueError::new_err)?;
    Ok((
        data.into_numpy(py),
        indices.into_numpy(py),
        indptr.into_numpy(py),
    ))
}

/// `(data, indices, indptr, shape)` of a CSR handed to Python.
type PyCsr<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    (usize, usize),
);

/// Read an mtx file as a cells x genes CSR.
///
/// ### Params
///
/// * `path` - Plain or gzipped mtx
/// * `cells_as_rows` - Whether the file's rows are cells
///
/// ### Returns
///
/// `(data, indices, indptr, shape)`: `float32` counts, `int32` gene indices,
/// `int64` offsets.
#[pyfunction]
pub fn read_mtx<'py>(py: Python<'py>, path: PathBuf, cells_as_rows: bool) -> PyResult<PyCsr<'py>> {
    let (data, indices, indptr, shape) = py
        .detach(|| {
            let csr =
                read_mtx_csr::<_, f32>(&path, cells_as_rows).map_err(|err| err.to_string())?;
            if csr.shape.1 > i32::MAX as usize {
                return Err(format!("{} genes do not fit int32 indices", csr.shape.1));
            }
            // Same width, so both collects reuse the allocation. scipy wants
            // signed indices and would copy unsigned ones.
            let indices: Vec<i32> = csr.indices.into_iter().map(|g| g as i32).collect();
            let indptr: Vec<i64> = csr.indptr.into_iter().map(|p| p as i64).collect();
            Ok((csr.data, indices, indptr, csr.shape))
        })
        .map_err(|err: String| PyValueError::new_err(err))?;
    Ok((
        data.into_pyarray(py).into_any(),
        indices.into_pyarray(py).into_any(),
        indptr.into_pyarray(py).into_any(),
        shape,
    ))
}
