"""AnnData-facing Wilcoxon DGE: Scanpy-shaped marker genes and one-vs-each markers."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from anndata import AnnData
from beartype import beartype

from .. import _scbix
from .._validate import LayerRef, _counts, _layer_key, _values

_MIN_GROUP_CELLS = 2

_SUMMARY_FIELDS = (
    "pts",
    "median_auroc",
    "min_auroc",
    "mean_auroc",
    "max_auroc",
    "min_rank",
    "simes_p",
    "simes_fdr",
    "max_p",
    "max_p_fdr",
)

# `per_comparison` column -> result key from the Rust engine.
_COMPARISON_FIELDS = {
    "auroc": "auroc",
    "scores": "scores",
    "logfoldchanges": "lfc",
    "pvals": "pvals",
    "pvals_adj": "pvals_adj",
    "pts_rival": "pts_rival",
}


@beartype
def _group_cells(
    adata: AnnData, groupby: str
) -> tuple[list[str], np.ndarray, list[np.ndarray]]:
    """Category names, category code per cell (-1 if missing) and cells per category."""
    if groupby not in adata.obs:
        raise ValueError(f"groupby {groupby!r} not found in adata.obs")
    labels = adata.obs[groupby].astype("category").cat.remove_unused_categories()
    codes = labels.cat.codes.to_numpy()
    categories = [str(c) for c in labels.cat.categories]
    return (
        categories,
        codes,
        [np.flatnonzero(codes == i) for i in range(len(categories))],
    )


@beartype
def rank_genes_groups(
    adata: AnnData,
    groupby: str,
    *,
    groups: Literal["all"] | list[str] = "all",
    reference: str = "rest",
    layer: LayerRef = None,
    use_raw: bool = False,
    normalise: bool = False,
    n_genes: int | None = None,
    tie_correct: bool = True,
    corr_method: Literal["benjamini-hochberg"] = "benjamini-hochberg",
    min_proportion: float = 0.0,
    pts: bool = False,
    key_added: str = "rank_genes_groups",
    copy: bool = False,
) -> AnnData | None:
    """Rank genes per group with the Wilcoxon (Mann-Whitney U) test.

    Counterpart of ``scanpy.tl.rank_genes_groups(method="wilcoxon")``, and the
    result in ``adata.uns[key_added]`` is read by ``scanpy.get`` and
    ``scanpy.pl.rank_genes_groups*``. As in Scanpy, ``X`` is read by default
    and should hold log-normalised values. The buffers are borrowed, not
    copied, when they are canonical CSR or CSC: do not mutate ``adata``
    during the call.

    Differences from Scanpy:

    * ``use_raw`` defaults to ``False``, not to "use ``.raw`` if present".
    * ``normalise=True`` ranks raw counts on the log1p CP10k scale without a
      normalised copy of the matrix.
    * Values are ranked in single precision. Negative values, i.e. scaled
      data, are rejected.
    * Ties are corrected by default (Scanpy's default is ``tie_correct=False``).
      P-values use the normal approximation.
    * ``logfoldchanges`` follows Scanpy, ``log2((expm1(mean_group) + 1e-9) /
      (expm1(mean_other) + 1e-9))``, with the means taken over the ranked
      values. It is computed for every gene, tested or not, and is not changed
      by ``min_proportion``.
    * Adjusted p-values are Benjamini-Hochberg over the tested genes.

    Args:
        adata: In-memory AnnData.
        groupby: ``obs`` column defining the groups. Cells with a missing value
            are never tested, but, as in Scanpy, count as "rest".
        groups: ``"all"`` or the categories to test.
        reference: ``"rest"`` (every other cell, including cells in groups not
            listed in ``groups``) or one category to compare against.
        layer: Layer name or AnnData accessor. ``None`` or ``A.X`` reads
            ``X``.
        use_raw: Read ``adata.raw.X`` instead. Excludes ``layer``.
        normalise: The selected matrix holds raw integer counts: rank
            ``ln1p(count / library_size * 1e4)``, which gives the same ranks as
            ``normalize_total(target_sum=1e4)`` + ``log1p``. Library sizes are
            summed over the matrix's genes, so point it at all genes (a counts
            layer before HVG subsetting, or ``.raw``). ``False`` ranks the values
            as stored, which must be non-negative (log-normalised, not scaled).
        n_genes: Genes kept per group, ``None`` for all.
        tie_correct: Correct the variance of the test for ties. ``False`` gives
            Scanpy's default, with smaller absolute scores.
        corr_method: Multiple-testing correction, Benjamini-Hochberg only.
        min_proportion: Test only genes expressed in at least this fraction of
            the group or the comparison cells. ``0.0`` tests every gene.
        pts: Also store ``pts`` and ``pts_rest``, the fractions of expressing
            cells, as data frames. Given for every gene, tested or not.
        key_added: Key in ``adata.uns``.
        copy: Return a modified copy instead of mutating ``adata``.

    Returns:
        ``None`` when ``copy=False``; otherwise the modified AnnData copy.

    Raises:
        TypeError: If inputs have the wrong types.
        ValueError: If a group or the reference is unknown, a group or the cells
            it is compared against number fewer than two, or the matrix does not
            hold non-negative values (raw integer counts with ``normalise``).
    """
    if n_genes is not None and n_genes < 1:
        raise ValueError("n_genes must be positive")
    if not 0.0 <= min_proportion <= 1.0:
        raise ValueError("min_proportion must lie in [0, 1]")

    categories, codes, members = _group_cells(adata, groupby)
    sizes = dict(zip(categories, map(len, members), strict=True))

    selected = categories if groups == "all" else groups
    unknown = [g for g in [*selected, reference] if g != "rest" and g not in sizes]
    if unknown:
        raise ValueError(f"not categories of {groupby!r}: {unknown}")
    selected = [g for g in selected if g != reference]
    small = [
        g for g in [*selected, reference] if sizes.get(g, np.inf) < _MIN_GROUP_CELLS
    ]
    if reference == "rest":
        small += [
            f"rest of {g}"
            for g in selected
            if adata.n_obs - sizes[g] < _MIN_GROUP_CELLS
        ]
    if not selected or small:
        raise ValueError(f"need groups with at least 2 cells; too small: {small}")

    if normalise:
        matrix, genes = _counts(adata, _layer_key(layer), use_raw=use_raw, cast=False)
    else:
        matrix, genes = _values(adata, _layer_key(layer), use_raw)
    # Label the tested groups in order, then the reference, then other cells.
    # Against the rest those others count, unlabelled ones too, as in Scanpy.
    tested = [*selected, *([reference] if reference != "rest" else [])]
    labels = np.full(len(codes), len(tested), dtype=np.uint32)
    for label, group in enumerate(tested):
        labels[members[categories.index(group)]] = label
    res = _scbix.wilcoxon_dge(
        matrix.data,
        matrix.indices.astype(np.int32, copy=False),
        matrix.indptr.astype(np.int64, copy=False),
        matrix.shape,
        matrix.format == "csr",
        labels,
        len(selected),
        reference != "rest",
        min_proportion,
        tie_correct,
        normalise,
    )

    # Scanpy orders genes by descending score; untested genes (NaN) go last.
    scores = res["scores"]
    order = np.argsort(-np.nan_to_num(scores, nan=-np.inf), axis=1, kind="stable")
    order = order[:, :n_genes]

    def table(
        name: Literal["scores", "pvals", "pvals_adj", "lfc"], dtype: str
    ) -> np.ndarray:
        values = np.take_along_axis(res[name], order, axis=1)
        return np.rec.fromarrays(list(values.astype(dtype)), names=selected)

    names = np.rec.fromarrays(
        list(np.asarray(genes, dtype=object)[order]), names=selected
    )
    out: dict = {
        "params": {
            "groupby": groupby,
            "reference": reference,
            "method": "wilcoxon",
            "use_raw": use_raw,
            "layer": _layer_key(layer),
            "normalise": normalise,
            "corr_method": corr_method,
            "tie_correct": tie_correct,
        },
        "names": names,
        "scores": table("scores", "float32"),
        "pvals": table("pvals", "float64"),
        "pvals_adj": table("pvals_adj", "float64"),
        "logfoldchanges": table("lfc", "float32"),
    }
    if pts:
        for name in ("pts", "pts_rest"):
            out[name] = pd.DataFrame(res[name].T, index=list(genes), columns=selected)

    adata = adata.copy() if copy else adata
    adata.uns[key_added] = out
    return adata if copy else None


@beartype
def find_specific_markers(
    adata: AnnData,
    groupby: str,
    *,
    groups: Literal["all"] | list[str] = "all",
    layer: LayerRef = None,
    use_raw: bool = False,
    normalise: bool = False,
    alternative: Literal["greater", "less", "twosided"] = "greater",
    tie_correct: bool = True,
    min_proportion: float = 0.05,
    per_comparison: bool = False,
    low_memory: bool = False,
    key_added: str = "specific_markers",
    copy: bool = False,
    verbose: bool | int = False,
) -> AnnData | None:
    """Find markers that hold up against every other group separately.

    :func:`rank_genes_groups` pools all other cells into one "rest", which the
    largest groups dominate. Here each group is tested against each other group
    (its rivals) on its own with the Wilcoxon (Mann-Whitney U) test, and the
    results are summarised per gene: a high ``min_auroc`` means the gene
    separates the group from all of them. The matrix is read, and ranks taken,
    as in :func:`rank_genes_groups`.

    Writes ``adata.uns[key_added]`` with the ``params`` and a ``summary`` data
    frame, one row per group and tested gene in ``var`` order:

    * ``group``, ``names``, and ``pts``, the fraction of expressing cells.
    * ``median_auroc``, ``min_auroc``, ``mean_auroc``, ``max_auroc`` over the
      rivals, and ``worst_rival``, the one giving ``min_auroc``.
    * ``min_rank``: the gene's best rank by AUROC against any single rival.
    * ``simes_p``, ``simes_fdr``: the gene differs from at least one rival.
    * ``max_p``, ``max_p_fdr``: the gene differs from every rival.

    Args:
        adata: In-memory AnnData.
        groupby: ``obs`` column defining the groups. Cells with a missing value
            are ignored.
        groups: ``"all"`` or the categories to report. Every category stays a
            rival either way.
        layer: Layer name or AnnData accessor. ``None`` or ``A.X`` reads
            ``X``.
        use_raw: Read ``adata.raw.X`` instead. Excludes ``layer``.
        normalise: The selected matrix holds raw integer counts: rank
            ``ln1p(count / library_size * 1e4)``, which gives the same ranks as
            ``normalize_total(target_sum=1e4)`` + ``log1p``. Library sizes are
            summed over the matrix's genes, so point it at all genes (a counts
            layer before HVG subsetting, or ``.raw``). ``False`` ranks the values
            as stored, which must be non-negative (log-normalised, not scaled).
        alternative: Test alternative. ``"greater"`` asks for genes higher in the
            group.
        tie_correct: Correct the variance of the test for ties.
        min_proportion: Test only genes expressed in at least this fraction of any
            group. ``0.0`` tests every gene.
        per_comparison: Also store a ``per_comparison`` data frame, one row per
            group, rival and tested gene, with ``auroc``, ``scores``,
            ``logfoldchanges`` (Scanpy's definition), ``pvals``, ``pvals_adj``,
            ``pts`` and ``pts_rival``. It grows with the square of the number of
            groups. The engine holds these statistics either way, about 36 bytes
            per group, rival and tested gene; ``False`` only skips the data frame.
        low_memory: The test reads gene by gene, so by default CSR input is
            transposed once and the transpose is held for the call, about 12 bytes
            per stored value on top of the input. ``True`` transposes block by
            block instead, which is slower. The results are identical.
        key_added: Key in ``adata.uns``.
        copy: Return a modified copy instead of mutating ``adata``.
        verbose: ``False``/``0`` for silent, ``True``/``1`` for progress, or ``2``
            for detailed progress.

    Returns:
        ``None`` when ``copy=False``; otherwise the modified AnnData copy.

    Raises:
        TypeError: If inputs have the wrong types.
        ValueError: If a group is unknown, there are fewer than two categories,
            any category has fewer than two cells, no gene passes
            ``min_proportion``, or the matrix does not hold non-negative values
            (raw integer counts with ``normalise``).

    References:
        Soneson and Robinson, Nat Methods, 2018; Lun et al., F1000Research, 2016.
    """
    if not 0.0 <= min_proportion <= 1.0:
        raise ValueError("min_proportion must lie in [0, 1]")
    categories, _, members = _group_cells(adata, groupby)
    selected = categories if groups == "all" else groups
    unknown = [g for g in selected if g not in categories]
    if unknown:
        raise ValueError(f"not categories of {groupby!r}: {unknown}")
    if not selected or len(categories) < 2:
        raise ValueError("need at least one group to report and two categories")
    small = [
        c for c, m in zip(categories, members, strict=True) if len(m) < _MIN_GROUP_CELLS
    ]
    if small:
        raise ValueError(f"need groups with at least 2 cells; too small: {small}")

    if normalise:
        matrix, genes = _counts(adata, _layer_key(layer), use_raw=use_raw)
        data = matrix.data
    else:
        matrix, genes = _values(adata, _layer_key(layer), use_raw)
        # The engine reads uint32 as counts and float32 as values.
        data = matrix.data.astype(np.float32, copy=False)
    references = [categories.index(g) for g in selected]
    keep, arms = _scbix.specific_markers(
        data,
        matrix.indices.astype(np.int32, copy=False),
        matrix.indptr.astype(np.int64, copy=False),
        matrix.shape,
        matrix.format == "csr",
        [m.tolist() for m in members],
        references,
        min_proportion,
        alternative,
        tie_correct,
        per_comparison,
        not low_memory,
        int(verbose),
    )
    if not keep.any():
        raise ValueError("no gene passes min_proportion in any group")

    n_kept, n_rivals = int(keep.sum()), len(categories) - 1
    gene_codes, gene_names = pd.factorize(np.asarray(genes, dtype=object)[keep])
    rivals = [np.delete(np.arange(n_rivals + 1), r) for r in references]

    from_codes = pd.Categorical.from_codes
    out: dict = {
        "params": {
            "groupby": groupby,
            "method": "wilcoxon",
            "layer": _layer_key(layer),
            "use_raw": use_raw,
            "normalise": normalise,
            "alternative": alternative,
            "tie_correct": tie_correct,
            "min_proportion": min_proportion,
        },
        "summary": pd.DataFrame(
            {
                "group": from_codes(np.repeat(references, n_kept), categories),
                "names": from_codes(np.tile(gene_codes, len(arms)), gene_names),
                **{
                    name: np.concatenate([arm[name] for arm in arms])
                    for name in _SUMMARY_FIELDS
                },
                "worst_rival": from_codes(
                    np.concatenate(
                        [
                            r[arm["worst_rival"]]
                            for r, arm in zip(rivals, arms, strict=True)
                        ]
                    ),
                    categories,
                ),
            }
        ),
    }
    if per_comparison:
        out["per_comparison"] = pd.DataFrame(
            {
                "group": from_codes(
                    np.repeat(references, n_kept * n_rivals), categories
                ),
                "rival": from_codes(
                    np.repeat(np.concatenate(rivals), n_kept), categories
                ),
                "names": from_codes(
                    np.tile(gene_codes, len(arms) * n_rivals), gene_names
                ),
                **{
                    column: np.concatenate([arm[field].ravel() for arm in arms])
                    for column, field in _COMPARISON_FIELDS.items()
                },
                "pts": np.concatenate([np.tile(arm["pts"], n_rivals) for arm in arms]),
            }
        )

    adata = adata.copy() if copy else adata
    adata.uns[key_added] = out
    return adata if copy else None
