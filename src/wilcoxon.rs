//! Python entry point for the Bixverse Mann-Whitney (Wilcoxon rank-sum) DGE.
//!
//! Borrows the compressed sparse counts Python hands over; `InMemoryCounts`
//! validates them. One call returns every requested group as a row of
//! genes-wide matrices, genes the engine filtered out being `NaN`.

use bixverse_sc::sc_analysis::dge_pathway_scores::{
    DgeMannWhitneyRes, calculate_dge_grps_mann_whitney, calculate_dge_one_vs_rest_mann_whitney,
};
use bixverse_sc_data::store::in_memory::{InMemoryCounts, NormLayer};
use numpy::{
    IntoPyArray, PyReadonlyArray1,
    ndarray::{Array2, ArrayView1},
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use rayon::prelude::*;

/// Library-size target of the derived log1p CP10k layer the ranks are taken on.
const STORE_TARGET: f32 = 10_000.0;

/// Test alternative; Scanpy's Wilcoxon is two-sided only.
const ALTERNATIVE: &str = "twosided";

/// Genes-wide result matrices, one row per tested group.
struct Tables {
    /// Scanpy's log2 fold change, see [`log2_fold_changes`].
    lfc: Array2<f32>,
    /// AUROC of the group against the comparison cells.
    auroc: Array2<f32>,
    /// Fraction of group cells expressing the gene.
    pts: Array2<f32>,
    /// Fraction of comparison cells expressing the gene.
    pts_rest: Array2<f32>,
    /// Tie-corrected Mann-Whitney Z-scores.
    scores: Array2<f64>,
    /// P-values.
    pvals: Array2<f64>,
    /// Benjamini-Hochberg adjusted p-values over the tested genes.
    pvals_adj: Array2<f64>,
}

impl Tables {
    /// All-`NaN` tables for `n_rows` groups over `n_genes` genes.
    fn new(n_rows: usize, n_genes: usize) -> Self {
        let shape = (n_rows, n_genes);
        Self {
            lfc: Array2::from_elem(shape, f32::NAN),
            auroc: Array2::from_elem(shape, f32::NAN),
            pts: Array2::from_elem(shape, f32::NAN),
            pts_rest: Array2::from_elem(shape, f32::NAN),
            scores: Array2::from_elem(shape, f64::NAN),
            pvals: Array2::from_elem(shape, f64::NAN),
            pvals_adj: Array2::from_elem(shape, f64::NAN),
        }
    }

    /// Scatter one engine result, kept genes only, into row `row`.
    fn fill(&mut self, row: usize, res: &DgeMannWhitneyRes) {
        let kept = res
            .genes_to_keep
            .iter()
            .enumerate()
            .filter_map(|(gene, &keep)| keep.then_some(gene));
        for (i, gene) in kept.enumerate() {
            self.auroc[(row, gene)] = res.auroc[i];
            self.pts[(row, gene)] = res.prop1[i];
            self.pts_rest[(row, gene)] = res.prop2[i];
            self.scores[(row, gene)] = res.z_scores[i];
            self.pvals[(row, gene)] = res.p_vals[i];
            self.pvals_adj[(row, gene)] = res.fdr[i];
        }
    }
}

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

/// Per-label sums of `ln1p(count / library_size * STORE_TARGET)`, `(n_genes, n_labels)`.
///
/// `labels` gives each cell's label. For every gene and label the values are
/// summed in ascending cell order within blocks of [`CHUNK_CELLS`] cells, and the
/// block sums are then added in block order. CSR parallelises over blocks of
/// rows, [`GROUP_BLOCKS`] at a time, and CSC over genes. Both follow that same
/// order, so CSR and CSC input of the same matrix (CSC with sorted indices) give
/// identical bits.
fn label_log_sums(
    values: &[u32],
    indices: &[i32],
    indptr: &[usize],
    is_csr: bool,
    (n_cells, n_genes): (usize, usize),
    labels: &[usize],
    n_labels: usize,
) -> Array2<f64> {
    let library: Vec<u64> = if is_csr {
        (0..n_cells)
            .into_par_iter()
            .map(|cell| {
                values[indptr[cell]..indptr[cell + 1]]
                    .iter()
                    .map(|&v| u64::from(v))
                    .sum()
            })
            .collect()
    } else {
        let mut library = vec![0u64; n_cells];
        let nnz = indptr[n_genes];
        for (&cell, &v) in indices[..nnz].iter().zip(&values[..nnz]) {
            library[cell as usize] += u64::from(v);
        }
        library
    };
    let scale: Vec<f64> = library
        .iter()
        .map(|&lib| f64::from(STORE_TARGET) / lib as f64)
        .collect();
    let term = |k: usize, cell: usize| (f64::from(values[k]) * scale[cell]).ln_1p();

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

/// Mann-Whitney DGE of every group against the rest, or against `reference`.
///
/// `groups` holds the cell indices of each group. With `reference=None` each
/// group is tested against all other grouped cells in one pass over the gene
/// layout; otherwise `reference` is the cell indices of the comparison group.
/// Ranks are taken on `ln1p(count / library_size * 1e4)`; `lfc` follows Scanpy.
///
/// ### Params
///
/// * `data`, `indices`, `indptr`, `shape`, `is_csr` - Borrowed compressed sparse
///   counts over `(cells, genes)`. Do not mutate them during the call.
/// * `groups` - Cell indices of each group to test.
/// * `reference` - Cell indices of the comparison group, or `None` for rest.
/// * `min_proportion` - A gene is tested if expressed in at least this
///   fraction of either side. `0.0` keeps every gene.
/// * `verbose` - Engine verbosity, `0` to `2`.
///
/// ### Returns
///
/// A dict of `(n_groups, n_genes)` arrays: `lfc` (Scanpy's log2 fold change,
/// computed for every gene, tested or not), `auroc`, `pts`, `pts_rest`,
/// `scores`, `pvals`, `pvals_adj`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn wilcoxon_dge<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, u32>,
    indices: PyReadonlyArray1<'py, i32>,
    indptr: PyReadonlyArray1<'py, i64>,
    shape: (usize, usize),
    is_csr: bool,
    groups: Vec<Vec<usize>>,
    reference: Option<Vec<usize>>,
    min_proportion: f32,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let indptr = indptr
        .as_slice()?
        .iter()
        .map(|&p| usize::try_from(p))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| PyValueError::new_err("invalid sparse offset"))?;
    let values = data.as_slice()?;
    let indices = indices.as_slice()?;

    let tables = py
        .detach(|| -> Result<Tables, String> {
            // Cells outside every group and the reference share one extra label.
            let n_labels = groups.len() + usize::from(reference.is_some()) + 1;
            let mut labels = vec![n_labels - 1; shape.0];
            let mut counts = vec![0usize; n_labels];
            let members = groups.iter().chain(reference.iter());
            for (label, cells) in members.enumerate() {
                counts[label] = cells.len();
                for &cell in cells {
                    labels[cell] = label;
                }
            }
            counts[n_labels - 1] = labels.iter().filter(|&&l| l == n_labels - 1).count();
            let start = std::time::Instant::now();
            let sums = label_log_sums(values, indices, &indptr, is_csr, shape, &labels, n_labels);
            let sums_s = start.elapsed().as_secs_f64();
            let matrix = InMemoryCounts::new(
                values,
                indices,
                indptr,
                is_csr,
                shape,
                NormLayer::Derived {
                    target_size: STORE_TARGET,
                },
                None,
            )
            .map_err(|err| err.to_string())?;
            let mut tables = Tables::new(groups.len(), shape.1);
            let start = std::time::Instant::now();
            let other = reference.as_ref().map(|_| groups.len());
            for row in 0..groups.len() {
                let lfc = log2_fold_changes(&sums, &counts, row, other);
                tables.lfc.row_mut(row).assign(&ArrayView1::from(&lfc));
            }
            let sums_s = sums_s + start.elapsed().as_secs_f64();
            let start = std::time::Instant::now();
            match &reference {
                None => {
                    let results = calculate_dge_one_vs_rest_mann_whitney(
                        &matrix.genes(),
                        &groups,
                        min_proportion,
                        ALTERNATIVE,
                        verbose,
                    )
                    .map_err(|err| err.to_string())?;
                    for (row, res) in results.iter().enumerate() {
                        tables.fill(row, res);
                    }
                }
                Some(reference) => {
                    let cells = matrix.cells();
                    for (row, group) in groups.iter().enumerate() {
                        let res = calculate_dge_grps_mann_whitney(
                            &cells,
                            group,
                            reference,
                            min_proportion,
                            ALTERNATIVE,
                            verbose,
                        )
                        .map_err(|err| err.to_string())?;
                        tables.fill(row, &res);
                    }
                }
            }
            if std::env::var_os("SCBIX_TIMING").is_some() {
                eprintln!(
                    "scbix-timing fold_change_s={sums_s:.4} engine_s={:.4}",
                    start.elapsed().as_secs_f64()
                );
            }
            Ok(tables)
        })
        .map_err(PyValueError::new_err)?;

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
