//! Checked conversion of count values to `u32`.
//!
//! Every entry point takes `u32` counts, AnnData mostly stores floats. The check
//! and the cast share one parallel pass, so the values are read once.

use num_traits::AsPrimitive;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::prelude::*;

/// Values per parallel task. Large enough that scheduling is negligible, small
/// enough to balance across threads. Not tuned.
const CHUNK_SIZE: usize = 1 << 16;

/// Stored counts in one of the dtypes the Python side passes on.
#[derive(FromPyObject)]
pub(crate) enum CountValues<'py> {
    /// `float32` values
    F32(PyReadonlyArray1<'py, f32>),
    /// `float64` values
    F64(PyReadonlyArray1<'py, f64>),
    /// `int32` values
    I32(PyReadonlyArray1<'py, i32>),
    /// `int64` values
    I64(PyReadonlyArray1<'py, i64>),
    /// `uint32` values
    U32(PyReadonlyArray1<'py, u32>),
}

/// Cast counts to `u32`, rejecting any value the cast would change.
///
/// The round trip goes through `f64`, which holds every `u32` exactly. The cast
/// to `u32` saturates and sends NaN to zero, so negative, fractional,
/// non-finite and too large values all fail to come back. `i64` values beyond
/// 2^53 round in `f64`, but stay far outside `u32`.
///
/// ### Params
///
/// * `values` - Stored counts
///
/// ### Returns
///
/// The counts as `u32`, or the reason they were rejected.
fn cast_counts<T>(values: &[T]) -> Result<Vec<u32>, &'static str>
where
    T: AsPrimitive<f64> + Send + Sync,
{
    let mut out = vec![0u32; values.len()];
    let (lossless, bits) = out
        .par_chunks_mut(CHUNK_SIZE)
        .zip(values.par_chunks(CHUNK_SIZE))
        .map(|(out, values)| {
            let (mut lossless, mut bits) = (true, 0u32);
            for (o, &v) in out.iter_mut().zip(values) {
                let v: f64 = v.as_();
                *o = v as u32;
                lossless &= f64::from(*o) == v;
                bits |= *o;
            }
            (lossless, bits)
        })
        .reduce(|| (true, 0), |a, b| (a.0 & b.0, a.1 | b.1));

    verdict(values, lossless, bits).map(|()| out)
}

/// Why counts are rejected, if they are.
///
/// ### Params
///
/// * `values` - Stored counts
/// * `lossless` - Every value survives the cast to `u32`
/// * `bits` - The cast values or-ed together
///
/// ### Returns
///
/// `Ok`, or the reason the counts were rejected.
fn verdict<T>(values: &[T], lossless: bool, bits: u32) -> Result<(), &'static str>
where
    T: AsPrimitive<f64> + Send + Sync,
{
    if !lossless {
        let is_integer = |&v: &T| {
            let v: f64 = v.as_();
            v >= 0.0 && v.fract() == 0.0
        };
        return Err(if values.par_iter().all(is_integer) {
            "counts must fit in uint32"
        } else {
            "counts must be finite, non-negative integers; normalised or scaled data is not counts, select the raw counts layer"
        });
    }
    // An all-zero matrix sends scDblFinder into an endless loop (0/0 library
    // ratio) and panics Hotspot.
    if bits == 0 {
        return Err("the selected count matrix is all zero");
    }
    Ok(())
}

/// Check counts as [`cast_counts`] does, without the copy.
///
/// ### Params
///
/// * `values` - Stored counts
///
/// ### Returns
///
/// `Ok`, or the reason the counts were rejected.
fn validate_counts<T>(values: &[T]) -> Result<(), &'static str>
where
    T: AsPrimitive<f64> + Send + Sync,
{
    let (lossless, bits) = values
        .par_chunks(CHUNK_SIZE)
        .map(|values| {
            values.iter().fold((true, 0u32), |(lossless, bits), &v| {
                let v: f64 = v.as_();
                let cast = v as u32;
                (lossless & (f64::from(cast) == v), bits | cast)
            })
        })
        .reduce(|| (true, 0), |a, b| (a.0 & b.0, a.1 | b.1));
    verdict(values, lossless, bits)
}

/// Check stored counts without casting them.
///
/// ### Params
///
/// * `values` - C-contiguous stored counts
///
/// ### Returns
///
/// `None`, or a `ValueError` as [`counts_to_u32`] raises.
#[pyfunction]
pub(crate) fn check_counts(py: Python<'_>, values: CountValues<'_>) -> PyResult<()> {
    /// Check one borrowed array with the GIL released.
    fn run<T>(py: Python<'_>, values: &PyReadonlyArray1<'_, T>) -> PyResult<()>
    where
        T: numpy::Element + AsPrimitive<f64> + Send + Sync,
    {
        let values = values.as_slice()?;
        py.detach(|| validate_counts(values))
            .map_err(PyValueError::new_err)
    }
    match &values {
        CountValues::F32(v) => run(py, v),
        CountValues::F64(v) => run(py, v),
        CountValues::I32(v) => run(py, v),
        CountValues::I64(v) => run(py, v),
        CountValues::U32(v) => run(py, v),
    }
}

/// Check stored expression values: finite and non-negative.
///
/// ### Params
///
/// * `values` - C-contiguous stored values
///
/// ### Returns
///
/// `None`, or a `ValueError` naming the problem.
#[pyfunction]
pub(crate) fn check_values(py: Python<'_>, values: CountValues<'_>) -> PyResult<()> {
    /// Check one borrowed array with the GIL released.
    fn run<T>(py: Python<'_>, values: &PyReadonlyArray1<'_, T>) -> PyResult<()>
    where
        T: numpy::Element + AsPrimitive<f64> + Send + Sync,
    {
        let values = values.as_slice()?;
        // NaN fails `>= 0.0`.
        let valid = py.detach(|| {
            values.par_chunks(CHUNK_SIZE).all(|chunk| {
                chunk.iter().all(|&v| {
                    let v: f64 = v.as_();
                    v >= 0.0 && v.is_finite()
                })
            })
        });
        if valid {
            Ok(())
        } else {
            Err(PyValueError::new_err(
                "values must be finite and non-negative; scaled data is not supported",
            ))
        }
    }
    match &values {
        CountValues::F32(v) => run(py, v),
        CountValues::F64(v) => run(py, v),
        CountValues::I32(v) => run(py, v),
        CountValues::I64(v) => run(py, v),
        CountValues::U32(v) => run(py, v),
    }
}

/// Check stored counts and cast them to `uint32`.
///
/// ### Params
///
/// * `values` - C-contiguous stored counts
///
/// ### Returns
///
/// The counts as `uint32`, or a `ValueError` if they are all zero or do not
/// cast losslessly.
#[pyfunction]
pub(crate) fn counts_to_u32<'py>(
    py: Python<'py>,
    values: CountValues<'py>,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    /// Cast one borrowed array with the GIL released.
    fn run<T>(py: Python<'_>, values: &PyReadonlyArray1<'_, T>) -> PyResult<Vec<u32>>
    where
        T: numpy::Element + AsPrimitive<f64> + Send + Sync,
    {
        let values = values.as_slice()?;
        py.detach(|| cast_counts(values))
            .map_err(PyValueError::new_err)
    }
    let out = match &values {
        CountValues::F32(v) => run(py, v),
        CountValues::F64(v) => run(py, v),
        CountValues::I32(v) => run(py, v),
        CountValues::I64(v) => run(py, v),
        CountValues::U32(v) => run(py, v),
    }?;
    Ok(out.into_pyarray(py))
}
