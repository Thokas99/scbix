//! Mann-Whitney (Wilcoxon rank-sum) test of many groups at once, on raw counts
//! or on non-negative values as stored.
//!
//! Every gene is sorted once and swept once. The sweep yields the rank sums, the
//! tie terms and the per-group sums behind the fold change, for every group
//! against the rest or against one reference, in time linear in the gene's
//! counts and independent of the number of groups.
//!
//! CSR counts are never transposed as a whole. Genes are cut into batches, and
//! each task gathers its own batch out of the rows, so the working memory is a
//! fraction of the input.

use std::ops::Range;

use bixverse_core::core::math::stats::{p_adjust_fdr, z_scores_to_pval};
use bixverse_sc_data::store::chunk::norm_value;
use num_traits::AsPrimitive;
use numpy::ndarray::Array2;
use rayon::prelude::*;

/// Library-size target of the derived log1p CP10k layer the ranks are taken on.
pub(crate) const STORE_TARGET: f32 = 10_000.0;

/// Gene batches the counts are cut into. More batches balance better and need
/// less memory, at the cost of one offset per cell and batch.
const N_BATCHES: usize = 64;

/// Counts up to this one have their normalised value tabulated per cell. Most
/// stored counts are this small, so it saves most of the logarithms.
const TABLE_COUNTS: usize = 8;

/// Borrowed compressed sparse counts over `(cells, genes)`.
///
/// Indices are sorted and unique per run. Stored zeros are allowed.
pub(crate) struct Counts<'a, T> {
    /// Stored counts, non-negative integers in any type.
    pub values: &'a [T],
    /// Gene of each count for CSR, cell for CSC.
    pub indices: &'a [i32],
    /// Run offsets.
    pub indptr: &'a [usize],
    /// `true` for CSR, `false` for CSC.
    pub is_csr: bool,
    /// `(cells, genes)`.
    pub shape: (usize, usize),
}

/// The label of every cell and the one whose cells take no part in the test.
#[derive(Clone, Copy)]
struct Labels<'a> {
    /// Label per cell.
    of: &'a [u32],
    /// Label of the ignored cells, `u32::MAX` if every cell counts.
    ignored: u32,
}

impl Labels<'_> {
    /// Whether the cell takes part.
    #[inline]
    fn used(&self, cell: usize) -> bool {
        self.of[cell] != self.ignored
    }
}

/// What every group is tested against.
#[derive(Clone, Copy)]
pub(crate) enum Against {
    /// Every cell outside the group, labelled or not.
    Rest,
    /// The cells with this label.
    Reference(usize),
}

/// The statistics of one group at one gene. `auroc` and `score` are `NaN` where
/// the gene was filtered.
#[derive(Clone, Copy)]
struct Row {
    /// Scanpy's log2 fold change.
    lfc: f32,
    /// AUROC of the group against the comparison cells.
    auroc: f32,
    /// Fraction of group cells expressing the gene.
    pts: f32,
    /// Fraction of comparison cells expressing the gene.
    pts_rest: f32,
    /// Mann-Whitney Z-score.
    score: f64,
}

/// Genes-wide result matrices, one row per tested group.
pub(crate) struct Tables {
    /// Scanpy's log2 fold change.
    pub lfc: Array2<f32>,
    /// AUROC of the group against the comparison cells.
    pub auroc: Array2<f32>,
    /// Fraction of group cells expressing the gene.
    pub pts: Array2<f32>,
    /// Fraction of comparison cells expressing the gene.
    pub pts_rest: Array2<f32>,
    /// Mann-Whitney Z-scores.
    pub scores: Array2<f64>,
    /// Two-sided p-values.
    pub pvals: Array2<f64>,
    /// Benjamini-Hochberg adjusted p-values over the tested genes.
    pub pvals_adj: Array2<f64>,
}

///////////////////
// Normalisation //
///////////////////

/// `ln1p(count / library_size * STORE_TARGET)` per cell, small counts tabulated.
struct LogNorm {
    /// Library size per cell.
    library: Vec<f32>,
    /// Values of the counts `1..=TABLE_COUNTS`, row-major per cell.
    table: Vec<f32>,
}

impl LogNorm {
    /// Sum the library sizes and tabulate the small counts of the used cells.
    ///
    /// ### Params
    ///
    /// * `counts` - The counts.
    /// * `labels` - The cells to cover. The others must not be looked up.
    ///
    /// ### Returns
    ///
    /// The normaliser.
    fn new<T: AsPrimitive<f32> + Sync>(counts: &Counts<T>, labels: Labels) -> Self {
        let n_cells = counts.shape.0;
        let library: Vec<f32> = if counts.is_csr {
            counts
                .indptr
                .par_windows(2)
                .enumerate()
                .map(|(cell, w)| {
                    let row = if labels.used(cell) { w[0]..w[1] } else { 0..0 };
                    counts.values[row].iter().map(|&v| v.as_()).sum()
                })
                .collect()
        } else {
            let mut library = vec![0.0f32; n_cells];
            for (&cell, &v) in counts.indices.iter().zip(counts.values) {
                library[cell as usize] += v.as_();
            }
            library
        };
        let mut table = vec![0.0f32; n_cells * TABLE_COUNTS];
        table
            .par_chunks_mut(TABLE_COUNTS)
            .zip(&library)
            .enumerate()
            .filter(|&(cell, _)| labels.used(cell))
            .for_each(|(_, (row, &lib))| {
                for (i, value) in row.iter_mut().enumerate() {
                    *value = norm_value((i + 1) as f32, lib, STORE_TARGET);
                }
            });
        Self { library, table }
    }

    /// The normalised value of a non-zero count.
    #[inline]
    fn value(&self, cell: usize, count: f32) -> f32 {
        if count <= TABLE_COUNTS as f32 {
            self.table[cell * TABLE_COUNTS + count as usize - 1]
        } else {
            norm_value(count, self.library[cell], STORE_TARGET)
        }
    }
}

/// How stored values become the values ranked.
enum Scale {
    /// Ranked as stored. Non-negative, checked in Python.
    Stored,
    /// Raw counts, ranked as `ln1p(count / library_size * STORE_TARGET)`.
    LogNorm(LogNorm),
}

impl Scale {
    /// The ranked value of a non-zero stored value.
    #[inline]
    fn value(&self, cell: usize, stored: f32) -> f32 {
        match self {
            Self::Stored => stored,
            Self::LogNorm(norm) => norm.value(cell, stored),
        }
    }
}

/// A value and its label in one sortable word. Bits of non-negative `f32`s
/// order like the values.
#[inline]
fn pack(value: f32, label: u32) -> u64 {
    u64::from(value.to_bits()) << 32 | u64::from(label)
}

///////////
// Sweep //
///////////

/// `t^3 - t` of a tie block, exact.
#[inline]
fn tie(t: u64) -> u128 {
    let t = u128::from(t);
    t * t * t - t
}

/// Per-thread accumulators of one gene, indexed by label.
struct Sweep<'a> {
    /// Cells per label. The last label is the cells in no tested group.
    sizes: &'a [usize],
    /// The comparison.
    against: Against,
    /// Cells over all labels.
    n_total: usize,
    /// Correct the variance for ties.
    tie_correct: bool,
    /// A gene is tested if expressed in this fraction of either side.
    min_proportion: f32,
    /// Non-zero cells.
    nnz: Vec<u64>,
    /// Sum of the normalised values.
    sum: Vec<f64>,
    /// `sum` over all labels.
    sum_total: f64,
    /// Twice the rank sum (rest) or twice U (reference).
    twice: Vec<u64>,
    /// Tie term of the label alone, reference only.
    tie_own: Vec<u128>,
    /// `sum (r^2 e + r e^2)` with the reference, reference only.
    tie_cross: Vec<u128>,
    /// Tie term over all cells, rest only.
    tie_all: u128,
    /// Cells of each label in the current tie block, reference only.
    equal: Vec<u64>,
    /// Labels in the current tie block, reference only.
    active: Vec<usize>,
}

impl<'a> Sweep<'a> {
    /// Allocate the accumulators.
    fn new(sizes: &'a [usize], against: Against, tie_correct: bool, min_proportion: f32) -> Self {
        let n = sizes.len();
        Self {
            sizes,
            against,
            n_total: sizes.iter().sum(),
            tie_correct,
            min_proportion,
            nnz: vec![0; n],
            sum: vec![0.0; n],
            sum_total: 0.0,
            twice: vec![0; n],
            tie_own: vec![0; n],
            tie_cross: vec![0; n],
            tie_all: 0,
            equal: vec![0; n],
            active: Vec::with_capacity(n),
        }
    }

    /// Test every group at one gene.
    ///
    /// ### Params
    ///
    /// * `entries` - The gene's packed non-zeros, sorted in place.
    /// * `n_groups` - Tested groups, the labels `0..n_groups`.
    /// * `out` - One row per group is appended.
    fn gene(&mut self, entries: &mut [u64], n_groups: usize, out: &mut Vec<Row>) {
        self.nnz.fill(0);
        self.sum.fill(0.0);
        // Entries arrive in cell order from either layout, so the sums are
        // bit-identical between CSR and CSC.
        for &entry in entries.iter() {
            let label = entry as u32 as usize;
            self.nnz[label] += 1;
            self.sum[label] += f64::from(f32::from_bits((entry >> 32) as u32));
        }
        self.sum_total = self.sum.iter().sum();
        let expressed = entries.len() as u64;
        if (0..n_groups).any(|g| self.tested(g, expressed)) {
            entries.sort_unstable();
            self.twice.fill(0);
            match self.against {
                Against::Rest => self.rank_all(entries),
                Against::Reference(reference) => self.rank_reference(entries, reference),
            }
        }
        out.extend((0..n_groups).map(|g| self.row(g, expressed)));
    }

    /// Accumulate the rank sums of every label among all cells.
    fn rank_all(&mut self, entries: &[u64]) {
        // The implicit zeros are the lowest tie block.
        let zeros = (self.n_total - entries.len()) as u64;
        for ((twice, &size), &nnz) in self.twice.iter_mut().zip(self.sizes).zip(&self.nnz) {
            *twice = (size as u64 - nnz) * (zeros + 1);
        }
        self.tie_all = if zeros > 1 { tie(zeros) } else { 0 };
        let mut below = zeros;
        for block in entries.chunk_by(|a, b| a >> 32 == b >> 32) {
            let t = block.len() as u64;
            for &entry in block {
                self.twice[entry as u32 as usize] += 2 * below + t + 1;
            }
            if t > 1 {
                self.tie_all += tie(t);
            }
            below += t;
        }
    }

    /// Accumulate U and the tie terms of every label against `reference`.
    fn rank_reference(&mut self, entries: &[u64], reference: usize) {
        self.tie_own.fill(0);
        self.tie_cross.fill(0);
        let mut below = 0;
        for label in 0..self.sizes.len() {
            self.equal[label] = self.sizes[label] as u64 - self.nnz[label];
            self.active.push(label);
        }
        self.close_block(reference, &mut below);
        for block in entries.chunk_by(|a, b| a >> 32 == b >> 32) {
            if let [entry] = block {
                let label = *entry as u32 as usize;
                if label == reference {
                    below += 1;
                } else {
                    self.twice[label] += 2 * below;
                }
                continue;
            }
            for &entry in block {
                let label = entry as u32 as usize;
                if self.equal[label] == 0 {
                    self.active.push(label);
                }
                self.equal[label] += 1;
            }
            self.close_block(reference, &mut below);
        }
    }

    /// Fold a tie block into the accumulators, `below` being the reference cells
    /// under it.
    fn close_block(&mut self, reference: usize, below: &mut u64) {
        let r = self.equal[reference];
        for &label in &self.active {
            let e = self.equal[label];
            self.twice[label] += e * (2 * *below + r);
            if e > 0 {
                self.tie_own[label] += tie(e);
            }
            self.tie_cross[label] += u128::from(r) * u128::from(e) * u128::from(r + e);
        }
        for label in self.active.drain(..) {
            self.equal[label] = 0;
        }
        *below += r;
    }

    /// Fractions of group `g` and of its comparison cells expressing the gene.
    /// `expressed` is the cells of any label expressing it.
    fn proportions(&self, g: usize, expressed: u64) -> (f32, f32) {
        let (n2, nnz2) = match self.against {
            Against::Rest => (self.n_total - self.sizes[g], expressed - self.nnz[g]),
            Against::Reference(r) => (self.sizes[r], self.nnz[r]),
        };
        let pts = self.nnz[g] as f32 / self.sizes[g] as f32;
        let pts_rest = nnz2 as f32 / n2 as f32;
        (pts, pts_rest)
    }

    /// Whether group `g` is tested: either side reaches `min_proportion`.
    fn tested(&self, g: usize, expressed: u64) -> bool {
        let (pts, pts_rest) = self.proportions(g, expressed);
        pts >= self.min_proportion || pts_rest >= self.min_proportion
    }

    /// The statistics of group `g` from the accumulators.
    fn row(&self, g: usize, expressed: u64) -> Row {
        let n1 = self.sizes[g];
        let (n2, sum2) = match self.against {
            Against::Rest => (self.n_total - n1, self.sum_total - self.sum[g]),
            Against::Reference(r) => (self.sizes[r], self.sum[r]),
        };
        let (n1, n2) = (n1 as f64, n2 as f64);
        let lfc = {
            let up = (self.sum[g] / n1).exp_m1() + 1e-9;
            let down = (sum2 / n2).exp_m1() + 1e-9;
            (up / down).log2() as f32
        };
        let (pts, pts_rest) = self.proportions(g, expressed);
        if !self.tested(g, expressed) {
            return Row {
                lfc,
                auroc: f32::NAN,
                pts,
                pts_rest,
                score: f64::NAN,
            };
        }
        let (twice_u, tie_term) = match self.against {
            Against::Rest => (
                self.twice[g] - (self.sizes[g] * (self.sizes[g] + 1)) as u64,
                self.tie_all,
            ),
            Against::Reference(r) => (
                self.twice[g],
                self.tie_own[g] + self.tie_own[r] + 3 * self.tie_cross[g],
            ),
        };
        let u = twice_u as f64 / 2.0;
        let n = n1 + n2;
        let tie_term = if self.tie_correct {
            tie_term as f64
        } else {
            0.0
        };
        let variance = (n1 * n2 / 12.0) * ((n + 1.0) - tie_term / (n * (n - 1.0)));
        Row {
            lfc,
            auroc: (u / (n1 * n2)) as f32,
            pts,
            pts_rest,
            // A gene constant over both sides has no variance.
            score: if variance <= 0.0 {
                0.0
            } else {
                (u - n1 * n2 / 2.0) / variance.sqrt()
            },
        }
    }
}

/////////////
// Batches //
/////////////

/// Cut the genes into consecutive batches of similar count.
///
/// ### Params
///
/// * `gene_nnz` - Stored counts per gene.
///
/// ### Returns
///
/// Non-empty gene ranges covering every gene.
fn plan_batches(gene_nnz: &[usize]) -> Vec<Range<usize>> {
    let target = gene_nnz.iter().sum::<usize>().div_ceil(N_BATCHES).max(1);
    let (mut batches, mut start, mut held) = (Vec::new(), 0, 0);
    for (gene, &nnz) in gene_nnz.iter().enumerate() {
        held += nnz;
        if held >= target || gene + 1 == gene_nnz.len() {
            batches.push(start..gene + 1);
            (start, held) = (gene + 1, 0);
        }
    }
    batches
}

/// Stored counts per gene over the used cells of CSR counts.
fn csr_gene_nnz<T: Sync>(counts: &Counts<T>, labels: Labels) -> Vec<usize> {
    let (n_cells, n_genes) = counts.shape;
    let chunk = n_cells.div_ceil(rayon::current_num_threads() * 4).max(1);
    (0..n_cells)
        .into_par_iter()
        .with_min_len(chunk)
        .fold(
            || vec![0usize; n_genes],
            |mut nnz, cell| {
                if labels.used(cell) {
                    for &gene in &counts.indices[counts.indptr[cell]..counts.indptr[cell + 1]] {
                        nnz[gene as usize] += 1;
                    }
                }
                nnz
            },
        )
        .reduce(
            || vec![0; n_genes],
            |mut a, b| {
                a.iter_mut().zip(&b).for_each(|(a, b)| *a += b);
                a
            },
        )
}

/// Where each batch starts in the CSR row of each used cell, relative to the row.
///
/// ### Returns
///
/// Row-major `(n_cells, n_batches + 1)`.
fn csr_spans<T: Sync>(counts: &Counts<T>, labels: Labels, batches: &[Range<usize>]) -> Vec<u32> {
    let width = batches.len() + 1;
    let mut spans = vec![0u32; counts.shape.0 * width];
    spans
        .par_chunks_mut(width)
        .zip(counts.indptr.par_windows(2))
        .enumerate()
        .filter(|&(cell, _)| labels.used(cell))
        .for_each(|(_, (spans, w))| {
            let genes = &counts.indices[w[0]..w[1]];
            let mut at = 0;
            for (span, batch) in spans[1..].iter_mut().zip(batches) {
                at += genes[at..].partition_point(|&g| (g as usize) < batch.end);
                *span = at as u32;
            }
        });
    spans
}

/// Test every group at every gene.
///
/// ### Params
///
/// * `counts` - The counts.
/// * `labels` - Label per cell: a group in `0..n_groups`, the reference, or
///   `sizes.len() - 1` for any other cell.
/// * `sizes` - Cells per label.
/// * `n_groups` - Groups to test.
/// * `against` - The comparison. Against a reference, other cells are ignored.
/// * `min_proportion` - A gene is tested if expressed in at least this fraction
///   of either side.
/// * `tie_correct` - Correct the variance for ties.
/// * `normalise` - Rank `ln1p(count / library_size * STORE_TARGET)` of raw
///   counts instead of the values as stored.
///
/// ### Returns
///
/// The results of every group.
#[allow(clippy::too_many_arguments)]
pub(crate) fn test_groups<T: AsPrimitive<f32> + Sync>(
    counts: &Counts<T>,
    labels: &[u32],
    sizes: &[usize],
    n_groups: usize,
    against: Against,
    min_proportion: f32,
    tie_correct: bool,
    normalise: bool,
) -> Tables {
    let (n_cells, n_genes) = counts.shape;
    let labels = Labels {
        of: labels,
        ignored: match against {
            Against::Rest => u32::MAX,
            Against::Reference(_) => sizes.len() as u32 - 1,
        },
    };
    let scale = if normalise {
        Scale::LogNorm(LogNorm::new(counts, labels))
    } else {
        Scale::Stored
    };
    let gene_nnz = if counts.is_csr {
        csr_gene_nnz(counts, labels)
    } else {
        counts.indptr.windows(2).map(|w| w[1] - w[0]).collect()
    };
    let batches = plan_batches(&gene_nnz);
    let spans = if counts.is_csr {
        csr_spans(counts, labels, &batches)
    } else {
        Vec::new()
    };
    let width = batches.len() + 1;

    // Against a reference the ignored cells are gone before the sweep.
    let mut swept = sizes.to_vec();
    if let Against::Reference(_) = against {
        swept[sizes.len() - 1] = 0;
    }

    let rows: Vec<Vec<Row>> = batches
        .par_iter()
        .enumerate()
        .map_init(
            || {
                (
                    Sweep::new(&swept, against, tie_correct, min_proportion),
                    Vec::<u64>::new(),
                )
            },
            |(sweep, entries), (b, genes)| {
                let mut out = Vec::with_capacity(genes.len() * n_groups);
                if counts.is_csr {
                    let mut starts = vec![0usize; genes.len()];
                    let mut total = 0;
                    for (start, &nnz) in starts.iter_mut().zip(&gene_nnz[genes.clone()]) {
                        *start = total;
                        total += nnz;
                    }
                    let mut ends = starts.clone();
                    entries.resize(total, 0);
                    for cell in 0..n_cells {
                        if !labels.used(cell) {
                            continue;
                        }
                        let row = counts.indptr[cell];
                        let span = &spans[cell * width + b..];
                        for k in row + span[0] as usize..row + span[1] as usize {
                            let count = counts.values[k].as_();
                            if count == 0.0 {
                                continue;
                            }
                            let end = &mut ends[counts.indices[k] as usize - genes.start];
                            entries[*end] = pack(scale.value(cell, count), labels.of[cell]);
                            *end += 1;
                        }
                    }
                    for (&start, &end) in starts.iter().zip(&ends) {
                        sweep.gene(&mut entries[start..end], n_groups, &mut out);
                    }
                } else {
                    for gene in genes.clone() {
                        entries.clear();
                        for k in counts.indptr[gene]..counts.indptr[gene + 1] {
                            let cell = counts.indices[k] as usize;
                            let count = counts.values[k].as_();
                            if labels.used(cell) && count > 0.0 {
                                entries.push(pack(scale.value(cell, count), labels.of[cell]));
                            }
                        }
                        sweep.gene(entries, n_groups, &mut out);
                    }
                }
                out
            },
        )
        .collect();

    let rows = rows.concat();
    let table = |field: fn(&Row) -> f32| {
        Array2::from_shape_fn((n_groups, n_genes), |(g, gene)| {
            field(&rows[gene * n_groups + g])
        })
    };
    let scores = Array2::from_shape_fn((n_groups, n_genes), |(g, gene)| {
        rows[gene * n_groups + g].score
    });
    let mut pvals = Array2::from_elem((n_groups, n_genes), f64::NAN);
    let mut pvals_adj = pvals.clone();
    for g in 0..n_groups {
        let kept: Vec<usize> = (0..n_genes).filter(|&i| !scores[(g, i)].is_nan()).collect();
        let z: Vec<f64> = kept.iter().map(|&i| scores[(g, i)]).collect();
        let p = z_scores_to_pval(&z, "twosided");
        let adjusted = p_adjust_fdr(&p);
        for ((&gene, p), q) in kept.iter().zip(p).zip(adjusted) {
            pvals[(g, gene)] = p;
            pvals_adj[(g, gene)] = q;
        }
    }
    Tables {
        lfc: table(|r| r.lfc),
        auroc: table(|r| r.auroc),
        pts: table(|r| r.pts),
        pts_rest: table(|r| r.pts_rest),
        scores,
        pvals,
        pvals_adj,
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use bixverse_sc::sc_analysis::dge_pathway_scores::{
        DgeMannWhitneyRes, calculate_dge_grps_mann_whitney, calculate_dge_one_vs_rest_mann_whitney,
    };
    use bixverse_sc_data::store::in_memory::{InMemoryCounts, NormLayer};

    /// One row of the tables equals the engine's result on the genes it kept.
    fn assert_row(tables: &Tables, row: usize, engine: &DgeMannWhitneyRes) {
        let mut kept = 0;
        for (gene, &keep) in engine.genes_to_keep.iter().enumerate() {
            let at = (row, gene);
            assert_eq!(!keep, tables.scores[at].is_nan());
            if keep {
                assert_eq!(tables.scores[at], engine.z_scores[kept]);
                assert_eq!(tables.pvals[at], engine.p_vals[kept]);
                assert_eq!(tables.pvals_adj[at], engine.fdr[kept]);
                assert_eq!(tables.auroc[at], engine.auroc[kept]);
                assert_eq!(tables.pts[at], engine.prop1[kept]);
                assert_eq!(tables.pts_rest[at], engine.prop2[kept]);
                kept += 1;
            }
        }
        assert!(kept > 0);
    }

    #[test]
    fn test_groups_match_the_bixverse_engine() {
        let (n_cells, n_genes) = (300, 90);
        let (mut values, mut indices, mut indptr) = (Vec::new(), Vec::new(), vec![0]);
        for cell in 0..n_cells {
            for gene in 0..n_genes {
                // Deterministic counts, from empty genes to ones above the table.
                let hash = (cell * 7919 + gene * 104_729 + cell * gene * 31) % 1009;
                let count = hash % (gene + 1) / 4;
                if count > 0 {
                    values.push(count as u32);
                    indices.push(gene as i32);
                }
            }
            indptr.push(values.len());
        }
        let shape = (n_cells, n_genes);
        let counts = Counts {
            values: &values,
            indices: &indices,
            indptr: &indptr,
            is_csr: true,
            shape,
        };
        let engine = InMemoryCounts::new(
            &values,
            &indices,
            indptr.clone(),
            true,
            shape,
            NormLayer::Derived {
                target_size: STORE_TARGET,
            },
            None,
        )
        .unwrap();
        let labels: Vec<u32> = (0..n_cells).map(|c| (c * c % 13 % 4) as u32).collect();
        let groups: Vec<Vec<usize>> = (0..4)
            .map(|g| (0..n_cells).filter(|&c| labels[c] == g).collect())
            .collect();
        let sizes: Vec<usize> = groups.iter().map(Vec::len).collect();

        for (min_proportion, tie_correct) in [(0.0, true), (0.3, false)] {
            // Labels 0 to 2 are tested, 3 is the other cells.
            let rest = test_groups(
                &counts,
                &labels,
                &sizes,
                3,
                Against::Rest,
                min_proportion,
                tie_correct,
                true,
            );
            let expected = calculate_dge_one_vs_rest_mann_whitney(
                &engine.genes(),
                &groups,
                min_proportion,
                "twosided",
                tie_correct,
                0,
            )
            .unwrap();
            for (row, expected) in expected.iter().take(3).enumerate() {
                assert_row(&rest, row, expected);
            }
            // Labels 0 and 1 against 2, the cells of 3 ignored.
            let pairs = test_groups(
                &counts,
                &labels,
                &sizes,
                2,
                Against::Reference(2),
                min_proportion,
                tie_correct,
                true,
            );
            for row in 0..2 {
                let expected = calculate_dge_grps_mann_whitney(
                    &engine.cells(),
                    &groups[row],
                    &groups[2],
                    min_proportion,
                    "twosided",
                    tie_correct,
                    0,
                )
                .unwrap();
                assert_row(&pairs, row, &expected);
            }
        }
    }
}
