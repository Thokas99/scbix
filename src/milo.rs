//! Python entry points for Milo neighbourhoods, DA, grouping and MiloDE.
//!
//! Thin adapters over `bixverse_sc::sc_analysis::milo`: Python hands over
//! borrowed sparse buffers and flat index arrays, Rust does all of the
//! computation. Neighbourhood state travels as a dict of arrays
//! (`rows`, `cols`, `index_cells`, `sample_counts`, `overlap`, `n_cells`), so
//! nothing but plain NumPy data is kept between calls.

use bixverse_methods::methods::dge_bulk::{EdgeRDgeRes, EdgeRQlParams, run_edger_ql};
use bixverse_sc::sc_analysis::milo::{
    DeDesign, MiloDeParams, MiloGroupDgeRes, MiloNhoodGroups, MiloRNhoods, NhoodOrder,
    build_milo_nhoods, build_nhood_graph, de_nhoods, filter_redundant_nhoods, group_nhoods,
    nhood_group_dge, nhood_group_markers, spatial_fdr,
};
use bixverse_sc_data::store::in_memory::{InMemoryCounts, NormLayer};
use edge_rs::glm::test::Tested;
use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

/// Raw counts are all MiloDE reads; the derived norm layer is never used.
const UNUSED_TARGET: f32 = 10_000.0;

fn err<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn usize_vec(values: PyReadonlyArray1<'_, i64>) -> PyResult<Vec<usize>> {
    values
        .as_slice()?
        .iter()
        .map(|&v| usize::try_from(v).map_err(|_| PyValueError::new_err("negative index")))
        .collect()
}

/// Fetch and convert one dict entry.
fn item<'py, T>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py>,
    for<'a> <T as FromPyObject<'a, 'py>>::Error: Into<PyErr>,
{
    let value = dict
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing key {key:?}")))?;
    value.extract::<T>().map_err(Into::into)
}

/// Rebuild the membership state from its dict. `kth_distances` is unused by
/// the Milo routines that run from Python and stays empty.
fn nhoods_from(dict: &Bound<'_, PyDict>) -> PyResult<MiloRNhoods> {
    let rows = usize_vec(item(dict, "rows")?)?;
    let cols = usize_vec(item(dict, "cols")?)?;
    let sample_counts: PyReadonlyArray1<f64> = item(dict, "sample_counts")?;
    let overlap: PyReadonlyArray1<f64> = item(dict, "overlap")?;
    Ok(MiloRNhoods {
        index_cells: usize_vec(item(dict, "index_cells")?)?,
        nhoods_x: vec![1.0; rows.len()],
        nhoods_i: rows,
        nhoods_j: cols,
        n_cells: item(dict, "n_cells")?,
        kth_distances: Vec::new(),
        sample_counts: sample_counts.as_slice()?.to_vec(),
        nhood_overlap: overlap.as_slice()?.to_vec(),
    })
}

fn edger_from(params: &Bound<'_, PyDict>) -> PyResult<EdgeRQlParams> {
    pythonize::depythonize(params.as_any())
        .map_err(|e| PyValueError::new_err(format!("invalid edgeR parameters: {e}")))
}

/// One coefficient/contrast spec: `coef` indices, or one contrast vector.
fn tested_from(coef: Option<Vec<usize>>, contrast: Option<Vec<f64>>) -> PyResult<Tested> {
    match (coef, contrast) {
        (Some(coef), None) => Ok(Tested::Coef(coef)),
        (None, Some(values)) => Ok(Tested::Contrast {
            values,
            n_contrasts: 1,
        }),
        _ => Err(PyValueError::new_err(
            "give exactly one of coef or contrast",
        )),
    }
}

/// Borrow sparse counts; `cell_major` is true for CSR.
fn counts<'a>(
    data: &'a PyReadonlyArray1<'_, u32>,
    indices: &'a PyReadonlyArray1<'_, i32>,
    indptr: &PyReadonlyArray1<'_, i64>,
    shape: (usize, usize),
    cell_major: bool,
) -> PyResult<InMemoryCounts<'a, u32, i32>> {
    let indptr = usize_vec_ref(indptr)?;
    InMemoryCounts::new(
        data.as_slice()?,
        indices.as_slice()?,
        indptr,
        cell_major,
        shape,
        NormLayer::Derived {
            target_size: UNUSED_TARGET,
        },
        None,
    )
    .map_err(err)
}

fn usize_vec_ref(values: &PyReadonlyArray1<'_, i64>) -> PyResult<Vec<usize>> {
    values
        .as_slice()?
        .iter()
        .map(|&v| usize::try_from(v).map_err(|_| PyValueError::new_err("invalid sparse offset")))
        .collect()
}

fn edger_to_dict<'py>(py: Python<'py>, res: EdgeRDgeRes) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("genes_to_keep", res.genes_to_keep.into_pyarray(py))?;
    out.set_item("log_fc", res.log_fc.into_pyarray(py))?;
    out.set_item("log_cpm", res.log_cpm.into_pyarray(py))?;
    out.set_item("f_stat", res.f_stat.into_pyarray(py))?;
    out.set_item("p_val", res.p_val.into_pyarray(py))?;
    out.set_item("fdr", res.fdr.into_pyarray(py))?;
    Ok(out)
}

fn group_res_to_dict<'py>(py: Python<'py>, res: MiloGroupDgeRes) -> PyResult<Bound<'py, PyDict>> {
    let out = edger_to_dict(py, res.dge)?;
    out.set_item("group", res.group)?;
    out.set_item("sample_ids", res.sample_ids)?;
    out.set_item("cell_counts", res.cell_counts)?;
    Ok(out)
}

fn order_from(second: bool) -> NhoodOrder {
    if second {
        NhoodOrder::Second
    } else {
        NhoodOrder::First
    }
}

/// Recompute the DA-guided groups; the grouping is deterministic given `seed`,
/// so Python stores its inputs instead of the Rust object.
fn groups_from(nhoods: &MiloRNhoods, grouping: &Bound<'_, PyDict>) -> PyResult<MiloNhoodGroups> {
    let log_fc: PyReadonlyArray1<f64> = item(grouping, "log_fc")?;
    let fdr: PyReadonlyArray1<f64> = item(grouping, "spatial_fdr")?;
    let graph = build_nhood_graph(nhoods).map_err(err)?;
    group_nhoods(
        &graph,
        log_fc.as_slice()?,
        fdr.as_slice()?,
        item(grouping, "da_fdr")?,
        item(grouping, "min_overlap")?,
        item(grouping, "max_lfc_delta")?,
        item(grouping, "seed")?,
    )
    .map_err(err)
}

/// Build neighbourhoods from a kNN adjacency (CSR indptr/indices over cells).
///
/// Returns the COO membership, per-sample counts, overlap totals and, if
/// requested, the greedy-cover selection of neighbourhood indices.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn milo_nhoods<'py>(
    py: Python<'py>,
    knn_indptr: PyReadonlyArray1<'py, i64>,
    knn_indices: PyReadonlyArray1<'py, i64>,
    index_cells: PyReadonlyArray1<'py, i64>,
    sample_ids: PyReadonlyArray1<'py, i64>,
    n_samples: usize,
    second_order: bool,
    filter_redundant: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let indptr = usize_vec(knn_indptr)?;
    let indices = usize_vec(knn_indices)?;
    let adjacency: Vec<Vec<usize>> = indptr
        .windows(2)
        .map(|w| {
            indices
                .get(w[0]..w[1])
                .map(<[usize]>::to_vec)
                .ok_or_else(|| PyValueError::new_err("invalid kNN offsets"))
        })
        .collect::<PyResult<_>>()?;
    let anchors = usize_vec(index_cells)?;
    let samples = usize_vec(sample_ids)?;
    let (nhoods, selected) = py
        .detach(|| {
            let nhoods = build_milo_nhoods(
                &adjacency,
                &anchors,
                &samples,
                n_samples,
                order_from(second_order),
            )?;
            let selected = if filter_redundant {
                Some(filter_redundant_nhoods(&nhoods)?)
            } else {
                None
            };
            Ok::<_, bixverse_sc::errors::ScErrors>((nhoods, selected))
        })
        .map_err(err)?;

    let to_i64 = |v: Vec<usize>| v.into_iter().map(|x| x as i64).collect::<Vec<_>>();
    let out = PyDict::new(py);
    out.set_item("rows", to_i64(nhoods.nhoods_i).into_pyarray(py))?;
    out.set_item("cols", to_i64(nhoods.nhoods_j).into_pyarray(py))?;
    out.set_item("sample_counts", nhoods.sample_counts.into_pyarray(py))?;
    out.set_item("overlap", nhoods.nhood_overlap.into_pyarray(py))?;
    out.set_item("selected", selected.map(|s| to_i64(s).into_pyarray(py)))?;
    Ok(out)
}

/// Per-neighbourhood DA: edgeR QL on the sample counts, then Milo's spatial FDR.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn milo_da<'py>(
    py: Python<'py>,
    nhoods: &Bound<'py, PyDict>,
    n_samples: usize,
    design: PyReadonlyArray1<'py, f64>,
    n_coef: usize,
    coef: Option<Vec<usize>>,
    contrast: Option<Vec<f64>>,
    edger: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let nhoods = nhoods_from(nhoods)?;
    let tested = tested_from(coef, contrast)?;
    let params = edger_from(edger)?;
    let n_nhoods = nhoods.index_cells.len();
    let design = design.as_slice()?;
    let (res, spatial) = py.detach(|| {
        let res = run_edger_ql(
            &nhoods.sample_counts,
            n_nhoods,
            n_samples,
            design,
            n_coef,
            &tested,
            &params,
        )
        .map_err(err)?;
        let spatial = spatial_fdr(&res.p_val, &nhoods.nhood_overlap).map_err(err)?;
        Ok::<_, PyErr>((res, spatial))
    })?;
    let out = edger_to_dict(py, res)?;
    out.set_item("spatial_fdr", spatial.into_pyarray(py))?;
    Ok(out)
}

/// Group neighbourhoods by DA direction and overlap.
#[pyfunction]
pub(crate) fn milo_group_nhoods<'py>(
    py: Python<'py>,
    nhoods: &Bound<'py, PyDict>,
    grouping: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let nhoods = nhoods_from(nhoods)?;
    let groups = groups_from(&nhoods, grouping)?;
    let sizes = build_nhood_graph(&nhoods).map_err(err)?.sizes().to_vec();
    let assignment: Vec<i64> = groups
        .assignments()
        .iter()
        .map(|g| g.map_or(-1, |g| g as i64))
        .collect();
    let members: Vec<_> = groups
        .groups()
        .iter()
        .map(|g| (g.nhoods.clone(), g.cells.len(), g.exclusive_cells.len()))
        .collect();
    let out = PyDict::new(py);
    out.set_item("assignment", assignment.into_pyarray(py))?;
    out.set_item("nhood_sizes", sizes)?;
    out.set_item("groups", members)?;
    Ok(out)
}

/// MiloDE: sample-replicated edgeR QL within each selected neighbourhood.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn milo_de<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, u32>,
    indices: PyReadonlyArray1<'py, i32>,
    indptr: PyReadonlyArray1<'py, i64>,
    shape: (usize, usize),
    is_csr: bool,
    nhoods: &Bound<'py, PyDict>,
    selected: Option<PyReadonlyArray1<'py, i64>>,
    sample_ids: PyReadonlyArray1<'py, i64>,
    design: PyReadonlyArray1<'py, f64>,
    n_coef: usize,
    coef: Option<Vec<usize>>,
    contrast: Option<Vec<f64>>,
    min_cells_per_sample: usize,
    min_count: f64,
    edger: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let matrix = counts(&data, &indices, &indptr, shape, is_csr)?;
    let nhoods = nhoods_from(nhoods)?;
    let selected = selected.map(usize_vec).transpose()?;
    let samples = usize_vec(sample_ids)?;
    let mut params = MiloDeParams::new(min_cells_per_sample, min_count);
    params.edger = edger_from(edger)?;
    let design = DeDesign {
        design: design.as_slice()?.to_vec(),
        n_coef,
        tested: tested_from(coef, contrast)?,
    };
    let genes: Vec<usize> = (0..shape.1).collect();
    let results = py
        .detach(|| {
            de_nhoods(
                &matrix.cells(),
                &genes,
                &nhoods,
                selected.as_deref(),
                &samples,
                &design,
                &params,
            )
        })
        .map_err(err)?;

    let (mut nhood, mut gene) = (Vec::new(), Vec::new());
    let (mut log_fc, mut f_stat, mut p, mut fdr, mut sfdr) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut hood_ids, mut anchors, mut status, mut samples_used) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for hood in results {
        hood_ids.push(hood.nhood as i64);
        anchors.push(hood.anchor as i64);
        status.push(format!("{:?}", hood.status));
        samples_used.push(hood.samples);
        for g in hood.genes {
            nhood.push(hood.nhood as i64);
            gene.push(g.gene as i64);
            log_fc.push(g.log_fc);
            f_stat.push(g.f_stat);
            p.push(g.p_value);
            fdr.push(g.fdr);
            sfdr.push(g.spatial_fdr);
        }
    }
    let out = PyDict::new(py);
    out.set_item("nhood", nhood.into_pyarray(py))?;
    out.set_item("gene", gene.into_pyarray(py))?;
    out.set_item("log_fc", log_fc.into_pyarray(py))?;
    out.set_item("f_stat", f_stat.into_pyarray(py))?;
    out.set_item("p_val", p.into_pyarray(py))?;
    out.set_item("fdr", fdr.into_pyarray(py))?;
    out.set_item("spatial_fdr", sfdr.into_pyarray(py))?;
    out.set_item("nhood_ids", hood_ids.into_pyarray(py))?;
    out.set_item("anchors", anchors.into_pyarray(py))?;
    out.set_item("status", status)?;
    out.set_item("samples", samples_used)?;
    Ok(out)
}

/// Markers of one neighbourhood group against a reference group or the rest.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn milo_group_markers<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, u32>,
    indices: PyReadonlyArray1<'py, i32>,
    indptr: PyReadonlyArray1<'py, i64>,
    shape: (usize, usize),
    is_csr: bool,
    nhoods: &Bound<'py, PyDict>,
    grouping: &Bound<'py, PyDict>,
    group: usize,
    baseline: Option<usize>,
    sample_ids: PyReadonlyArray1<'py, i64>,
    edger: &Bound<'py, PyDict>,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let matrix = counts(&data, &indices, &indptr, shape, is_csr)?;
    let nhoods = nhoods_from(nhoods)?;
    let groups = groups_from(&nhoods, grouping)?;
    let samples = usize_vec(sample_ids)?;
    let params = edger_from(edger)?;
    let genes: Vec<usize> = (0..shape.1).collect();
    let res = py
        .detach(|| {
            nhood_group_markers(
                &matrix.genes(),
                &genes,
                &groups,
                group,
                baseline,
                &samples,
                &params,
                verbose,
            )
        })
        .map_err(err)?;
    group_res_to_dict(py, res)
}

/// Design-driven DE within one neighbourhood group.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn milo_group_de<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, u32>,
    indices: PyReadonlyArray1<'py, i32>,
    indptr: PyReadonlyArray1<'py, i64>,
    shape: (usize, usize),
    is_csr: bool,
    nhoods: &Bound<'py, PyDict>,
    grouping: &Bound<'py, PyDict>,
    group: usize,
    sample_ids: PyReadonlyArray1<'py, i64>,
    design: PyReadonlyArray1<'py, f64>,
    n_coef: usize,
    coef: Option<Vec<usize>>,
    contrast: Option<Vec<f64>>,
    edger: &Bound<'py, PyDict>,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let matrix = counts(&data, &indices, &indptr, shape, is_csr)?;
    let nhoods = nhoods_from(nhoods)?;
    let groups = groups_from(&nhoods, grouping)?;
    let samples = usize_vec(sample_ids)?;
    let params = edger_from(edger)?;
    let tested = tested_from(coef, contrast)?;
    let design = design.as_slice()?.to_vec();
    let genes: Vec<usize> = (0..shape.1).collect();
    let res = py
        .detach(|| {
            nhood_group_dge(
                &matrix.genes(),
                &genes,
                &groups,
                group,
                &samples,
                &design,
                n_coef,
                &tested,
                &params,
                verbose,
            )
        })
        .map_err(err)?;
    group_res_to_dict(py, res)
}
