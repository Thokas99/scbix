//! Python entry points for the Bixverse Mann-Whitney (Wilcoxon rank-sum) DGE.
//!
//! Both borrow the compressed sparse counts Python hands over. `wilcoxon_dge`
//! tests each group against the rest or one reference with the kernel in
//! `mann_whitney` and returns genes-wide matrices. `specific_markers` runs the
//! bixverse engine, tests each group against every other group separately and
//! returns the kept genes only.

use bixverse_sc::sc_analysis::dge_pathway_scores::{
    DgeAurocMultiRes, calculate_dge_one_vs_many_auroc,
};
use bixverse_sc_data::prelude::ScDataErrors;
use bixverse_sc_data::store::chunk::norm_value;
use bixverse_sc_data::store::in_memory::{InMemoryCounts, NormLayer};
use num_traits::ToPrimitive;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, ndarray::Array2};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use rayon::prelude::*;

use crate::counts::CountValues;
use crate::mann_whitney::{Against, Counts, STORE_TARGET, test_groups};

/// Cells per partial sum in [`label_log_sums`].
///
/// Fixed, never derived from the thread count: it fixes the floating point
/// summation order, so the result is bit-identical at any thread count.
const CHUNK_CELLS: usize = 4096;

/// Blocks computed in parallel before their sums are added to the accumulator.
///
/// Bounds the partial tables of the CSR path to `GROUP_BLOCKS * n_genes *
/// n_labels` doubles. Fixed for the same reason as [`CHUNK_CELLS`]; the block
/// sums are still added strictly in block order, so it does not change a bit.
const GROUP_BLOCKS: usize = 16;

/// Library size of every cell.
fn library_sizes(
    values: &[u32],
    indices: &[i32],
    indptr: &[usize],
    is_csr: bool,
    n_cells: usize,
) -> Vec<f32> {
    if is_csr {
        (0..n_cells)
            .into_par_iter()
            .map(|cell| {
                values[indptr[cell]..indptr[cell + 1]]
                    .iter()
                    .map(|&v| v as f32)
                    .sum()
            })
            .collect()
    } else {
        let mut library = vec![0.0f32; n_cells];
        let nnz = *indptr.last().unwrap_or(&0);
        for (&cell, &v) in indices[..nnz].iter().zip(&values[..nnz]) {
            library[cell as usize] += v as f32;
        }
        library
    }
}

/// Per-label sums of the ranked values, `(n_genes, n_labels)`.
///
/// `term(k, cell)` is the ranked value of stored entry `k`, which belongs to
/// `cell`. `labels` gives each cell's label. For every gene and label the values
/// are summed in ascending cell order within blocks of [`CHUNK_CELLS`] cells,
/// and the block sums are then added in block order. CSR parallelises over
/// blocks of rows, [`GROUP_BLOCKS`] at a time, and CSC over genes. Both follow
/// that same order, so CSR and CSC input of the same matrix (CSC with sorted
/// indices) give identical bits.
fn label_sums(
    indices: &[i32],
    indptr: &[usize],
    is_csr: bool,
    (n_cells, n_genes): (usize, usize),
    labels: &[usize],
    n_labels: usize,
    term: impl Fn(usize, usize) -> f64 + Sync,
) -> Array2<f64> {
    let mut sums = vec![0.0f64; n_genes * n_labels];
    if is_csr {
        let n_blocks = n_cells.div_ceil(CHUNK_CELLS);
        for first in (0..n_blocks).step_by(GROUP_BLOCKS) {
            let partials: Vec<Vec<f64>> = (first..(first + GROUP_BLOCKS).min(n_blocks))
                .into_par_iter()
                .map(|block| {
                    let mut part = vec![0.0f64; n_genes * n_labels];
                    let cells = block * CHUNK_CELLS..((block + 1) * CHUNK_CELLS).min(n_cells);
                    for cell in cells {
                        for k in indptr[cell]..indptr[cell + 1] {
                            part[indices[k] as usize * n_labels + labels[cell]] += term(k, cell);
                        }
                    }
                    part
                })
                .collect();
            for part in &partials {
                for (total, p) in sums.iter_mut().zip(part) {
                    *total += p;
                }
            }
        }
    } else {
        sums.par_chunks_mut(n_labels)
            .enumerate()
            .for_each(|(gene, total)| {
                let mut part = vec![0.0f64; n_labels];
                let mut chunk = 0;
                for (k, &cell) in indices
                    .iter()
                    .enumerate()
                    .take(indptr[gene + 1])
                    .skip(indptr[gene])
                {
                    let cell = cell as usize;
                    if cell / CHUNK_CELLS != chunk {
                        for (t, p) in total.iter_mut().zip(part.iter_mut()) {
                            *t += std::mem::take(p);
                        }
                        chunk = cell / CHUNK_CELLS;
                    }
                    part[labels[cell]] += term(k, cell);
                }
                for (t, p) in total.iter_mut().zip(&part) {
                    *t += p;
                }
            });
    }
    Array2::from_shape_vec((n_genes, n_labels), sums).expect("sums has n_genes * n_labels entries")
}

/// Scanpy's `logfoldchanges`: `log2((expm1(mean_group) + 1e-9) / (expm1(mean_other) + 1e-9))`,
/// with the means taken over the log1p CP10k values, for group `row`.
///
/// `other` is the label of the reference group, or `None` for every cell outside
/// the group. `sums` is `(n_genes, n_labels)`, see [`label_log_sums`].
fn log2_fold_changes(
    sums: &Array2<f64>,
    counts: &[usize],
    row: usize,
    other: Option<usize>,
) -> Vec<f32> {
    let n_group = counts[row] as f64;
    let n_other = other.map_or(counts.iter().sum::<usize>() - counts[row], |l| counts[l]) as f64;
    (0..sums.nrows())
        .map(|gene| {
            let group = sums[(gene, row)];
            let other_sum = other.map_or_else(|| sums.row(gene).sum() - group, |l| sums[(gene, l)]);
            let up = (group / n_group).exp_m1() + 1e-9;
            let down = (other_sum / n_other).exp_m1() + 1e-9;
            (up / down).log2() as f32
        })
        .collect()
}

/// Copy Python's sparse offsets into the width the engine takes.
///
/// ### Params
///
/// * `indptr` - The sparse offsets.
///
/// ### Returns
///
/// The offsets, or a `ValueError` if one is negative.
fn offsets(indptr: &PyReadonlyArray1<'_, i64>) -> PyResult<Vec<usize>> {
    indptr
        .as_slice()?
        .iter()
        .map(|&p| usize::try_from(p))
        .collect::<Result<_, _>>()
        .map_err(|_| PyValueError::new_err("invalid sparse offset"))
}

/// Label every cell with the position of its group in `members`.
///
/// ### Params
///
/// * `members` - Cell indices of each group.
/// * `n_cells` - Cells in the matrix.
///
/// ### Returns
///
/// `(labels, counts)`: the label per cell and the cells per label. Cells
/// outside every group share one extra, last label.
fn label_cells(members: &[&[usize]], n_cells: usize) -> (Vec<usize>, Vec<usize>) {
    let outside = members.len();
    let mut labels = vec![outside; n_cells];
    let mut counts = vec![0usize; outside + 1];
    for (label, cells) in members.iter().enumerate() {
        counts[label] = cells.len();
        for &cell in *cells {
            labels[cell] = label;
        }
    }
    counts[outside] = labels.iter().filter(|&&l| l == outside).count();
    (labels, counts)
}

/// Mann-Whitney DGE of every group against the rest, or against `reference`.
///
/// `lfc` follows Scanpy.
///
/// ### Params
///
/// * `data`, `indices`, `indptr`, `shape`, `is_csr` - Borrowed compressed sparse
///   counts over `(cells, genes)`. Do not mutate them during the call.
/// * `labels` - Label per cell: a group in `0..n_groups`, `n_groups` for the
///   reference if there is one, and the last label for any other cell.
/// * `n_groups` - Groups to test.
/// * `reference` - Test against the cells labelled `n_groups` instead of every
///   cell outside the group.
/// * `min_proportion` - A gene is tested if expressed in at least this
///   fraction of either side. `0.0` keeps every gene.
/// * `tie_correct` - Correct the variance of the test for ties.
/// * `normalise` - `data` holds raw counts, ranked as
///   `ln1p(count / library_size * 1e4)`. Otherwise the values are ranked as
///   stored and must be non-negative.
///
/// ### Returns
///
/// A dict of `(n_groups, n_genes)` arrays: `lfc` (Scanpy's log2 fold change),
/// `pts`, `pts_rest`, given for every gene, and `auroc`, `scores`, `pvals`,
/// `pvals_adj`, `NaN` where a gene was not tested.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn wilcoxon_dge<'py>(
    py: Python<'py>,
    data: CountValues<'py>,
    indices: PyReadonlyArray1<'py, i32>,
    indptr: PyReadonlyArray1<'py, i64>,
    shape: (usize, usize),
    is_csr: bool,
    labels: PyReadonlyArray1<'py, u32>,
    n_groups: usize,
    reference: bool,
    min_proportion: f32,
    tie_correct: bool,
    normalise: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let indptr = offsets(&indptr)?;
    let indices = indices.as_slice()?;
    let labels = labels.as_slice()?;
    let against = if reference {
        Against::Reference(n_groups)
    } else {
        Against::Rest
    };
    let mut sizes = vec![0usize; n_groups + usize::from(reference) + 1];
    for &label in labels {
        sizes[label as usize] += 1;
    }
    // One kernel per count type, so AnnData's floats are read in place.
    macro_rules! run {
        ($values:expr) => {{
            let counts = Counts {
                values: $values.as_slice()?,
                indices,
                indptr: &indptr,
                is_csr,
                shape,
            };
            py.detach(|| {
                test_groups(
                    &counts,
                    labels,
                    &sizes,
                    n_groups,
                    against,
                    min_proportion,
                    tie_correct,
                    normalise,
                )
            })
        }};
    }
    let tables = match &data {
        CountValues::F32(v) => run!(v),
        CountValues::F64(v) => run!(v),
        CountValues::I32(v) => run!(v),
        CountValues::I64(v) => run!(v),
        CountValues::U32(v) => run!(v),
    };

    let out = PyDict::new(py);
    out.set_item("lfc", tables.lfc.into_pyarray(py))?;
    out.set_item("auroc", tables.auroc.into_pyarray(py))?;
    out.set_item("pts", tables.pts.into_pyarray(py))?;
    out.set_item("pts_rest", tables.pts_rest.into_pyarray(py))?;
    out.set_item("scores", tables.scores.into_pyarray(py))?;
    out.set_item("pvals", tables.pvals.into_pyarray(py))?;
    out.set_item("pvals_adj", tables.pvals_adj.into_pyarray(py))?;
    Ok(out)
}

/// Stack equally long rows into a `(n_rows, n_cols)` array.
///
/// ### Params
///
/// * `rows` - The rows.
///
/// ### Returns
///
/// The stacked array.
fn stack<T: Copy>(rows: &[Vec<T>]) -> Array2<T> {
    let n_cols = rows.first().map_or(0, Vec::len);
    Array2::from_shape_vec((rows.len(), n_cols), rows.concat()).expect("rows have equal length")
}

/// What `specific_markers` ranks.
#[derive(FromPyObject)]
pub(crate) enum MarkerValues<'py> {
    /// Raw counts, ranked as `ln1p(count / library_size * 1e4)`.
    Counts(PyReadonlyArray1<'py, u32>),
    /// Non-negative values, ranked as stored.
    Stored(PyReadonlyArray1<'py, f32>),
}

/// The borrowed values of [`MarkerValues`].
#[derive(Clone, Copy)]
enum Ranked<'a> {
    /// Raw counts.
    Counts(&'a [u32]),
    /// Values ranked as stored.
    Stored(&'a [f32]),
}

/// Run the bixverse one-vs-many engine on borrowed counts.
#[allow(clippy::too_many_arguments)]
fn one_vs_many<T: Copy + ToPrimitive + Send + Sync>(
    matrix: Result<InMemoryCounts<'_, T, i32>, ScDataErrors>,
    cache_transpose: bool,
    groups: &[Vec<usize>],
    references: &[usize],
    min_proportion: f32,
    alternative: &str,
    tie_correct: bool,
    verbose: usize,
) -> Result<Vec<DgeAurocMultiRes>, String> {
    let mut matrix = matrix.map_err(|err| err.to_string())?;
    if cache_transpose {
        matrix = matrix.with_minor_cache();
    }
    calculate_dge_one_vs_many_auroc(
        &matrix.genes(),
        groups,
        references,
        min_proportion,
        alternative,
        tie_correct,
        verbose,
    )
    .map_err(|err| err.to_string())
}

/// Mann-Whitney DGE of every reference group against each other group separately.
///
/// Reads the counts and takes the ranks as [`wilcoxon_dge`] does. Genes are
/// filtered once, over all groups, so every comparison covers the same genes.
///
/// ### Params
///
/// * `data`, `indices`, `indptr`, `shape`, `is_csr` - Borrowed compressed sparse
///   counts over `(cells, genes)`. Do not mutate them during the call.
/// * `groups` - Cell indices of every group. Cells in no group are ignored.
/// * `references` - Positions in `groups` of the groups to report.
/// * `min_proportion` - A gene is tested if expressed in at least this
///   fraction of any group. `0.0` keeps every gene.
/// * `alternative` - `"twosided"`, `"greater"` or `"less"`.
/// * `tie_correct` - Correct the variance of the test for ties.
/// * `per_comparison` - Also return the statistics against each rival.
/// * `cache_transpose` - Hold the full transpose if the test reads across the
///   layout, instead of transposing block by block.
/// * `verbose` - Engine verbosity, `0` to `2`.
///
/// ### Returns
///
/// `(genes_to_keep, arms)`: the mask over all genes and one dict per reference
/// with the summaries over the kept genes. `worst_rival` is a position among the
/// rivals, which are the other groups in order. With `per_comparison` each dict
/// also holds `(n_rivals, n_kept)` arrays, `lfc` being Scanpy's log2 fold change.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn specific_markers<'py>(
    py: Python<'py>,
    data: MarkerValues<'py>,
    indices: PyReadonlyArray1<'py, i32>,
    indptr: PyReadonlyArray1<'py, i64>,
    shape: (usize, usize),
    is_csr: bool,
    groups: Vec<Vec<usize>>,
    references: Vec<usize>,
    min_proportion: f32,
    alternative: &str,
    tie_correct: bool,
    per_comparison: bool,
    cache_transpose: bool,
    verbose: usize,
) -> PyResult<(Bound<'py, PyArray1<bool>>, Vec<Bound<'py, PyDict>>)> {
    let indptr = offsets(&indptr)?;
    let indices = indices.as_slice()?;
    let ranked = match &data {
        MarkerValues::Counts(v) => Ranked::Counts(v.as_slice()?),
        MarkerValues::Stored(v) => Ranked::Stored(v.as_slice()?),
    };

    let arms = py
        .detach(|| -> Result<Vec<DgeAurocMultiRes>, String> {
            let sums = per_comparison.then(|| {
                let members: Vec<&[usize]> = groups.iter().map(Vec::as_slice).collect();
                let (labels, sizes) = label_cells(&members, shape.0);
                let sum = |term: &(dyn Fn(usize, usize) -> f64 + Sync)| {
                    label_sums(indices, &indptr, is_csr, shape, &labels, sizes.len(), term)
                };
                let sums = match ranked {
                    Ranked::Counts(values) => {
                        let library = library_sizes(values, indices, &indptr, is_csr, shape.0);
                        sum(&|k, cell| {
                            f64::from(norm_value(values[k] as f32, library[cell], STORE_TARGET))
                        })
                    }
                    Ranked::Stored(values) => sum(&|k, _| f64::from(values[k])),
                };
                (sums, sizes)
            });
            let mut arms = match ranked {
                Ranked::Counts(values) => one_vs_many(
                    InMemoryCounts::new(
                        values,
                        indices,
                        indptr.clone(),
                        is_csr,
                        shape,
                        NormLayer::Derived {
                            target_size: STORE_TARGET,
                        },
                        None,
                    ),
                    cache_transpose,
                    &groups,
                    &references,
                    min_proportion,
                    alternative,
                    tie_correct,
                    verbose,
                )?,
                Ranked::Stored(values) => {
                    // The engine checks integer counts beside a stored layer but
                    // only ranks the layer, so placeholders stand in for them.
                    let placeholders = vec![1u8; values.len()];
                    one_vs_many(
                        InMemoryCounts::new(
                            &placeholders,
                            indices,
                            indptr.clone(),
                            is_csr,
                            shape,
                            NormLayer::Stored(values),
                            None,
                        ),
                        cache_transpose,
                        &groups,
                        &references,
                        min_proportion,
                        alternative,
                        tie_correct,
                        verbose,
                    )?
                }
            };
            // The engine's fold change is a difference of log means; report Scanpy's.
            if let Some((sums, sizes)) = &sums {
                for (arm, &reference) in arms.iter_mut().zip(&references) {
                    let rivals = (0..groups.len()).filter(|&g| g != reference);
                    for (lfc, rival) in arm.lfc.iter_mut().zip(rivals) {
                        *lfc = log2_fold_changes(sums, sizes, reference, Some(rival))
                            .into_iter()
                            .zip(&arm.genes_to_keep)
                            .filter_map(|(value, &keep)| keep.then_some(value))
                            .collect();
                    }
                }
            }
            Ok(arms)
        })
        .map_err(PyValueError::new_err)?;

    let genes_to_keep = arms
        .first()
        .map(|arm| arm.genes_to_keep.clone())
        .ok_or_else(|| PyValueError::new_err("no reference group"))?;
    let dicts = arms
        .into_iter()
        .map(|arm| {
            let out = PyDict::new(py);
            if per_comparison {
                out.set_item("auroc", stack(&arm.auroc).into_pyarray(py))?;
                out.set_item("lfc", stack(&arm.lfc).into_pyarray(py))?;
                out.set_item("pts_rival", stack(&arm.prop_other).into_pyarray(py))?;
                out.set_item("scores", stack(&arm.z_scores).into_pyarray(py))?;
                out.set_item("pvals", stack(&arm.p_vals).into_pyarray(py))?;
                out.set_item("pvals_adj", stack(&arm.fdr).into_pyarray(py))?;
            }
            out.set_item("pts", arm.prop_ref.into_pyarray(py))?;
            out.set_item("median_auroc", arm.median_auroc.into_pyarray(py))?;
            out.set_item("min_auroc", arm.min_auroc.into_pyarray(py))?;
            out.set_item("mean_auroc", arm.mean_auroc.into_pyarray(py))?;
            out.set_item("max_auroc", arm.max_auroc.into_pyarray(py))?;
            out.set_item("worst_rival", arm.worst_comparison.into_pyarray(py))?;
            out.set_item("min_rank", arm.min_rank.into_pyarray(py))?;
            out.set_item("simes_p", arm.simes_p.into_pyarray(py))?;
            out.set_item("simes_fdr", arm.simes_fdr.into_pyarray(py))?;
            out.set_item("max_p", arm.max_p.into_pyarray(py))?;
            out.set_item("max_p_fdr", arm.max_p_fdr.into_pyarray(py))?;
            Ok(out)
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok((genes_to_keep.into_pyarray(py), dicts))
}
