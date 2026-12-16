"""AnnData-facing Wilcoxon DGE, shaped like `scanpy.tl.rank_genes_groups`."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from anndata import AnnData
from beartype import beartype

from .. import _scbix
from .._validate import LayerRef, _counts, _layer_key

_MIN_GROUP_CELLS = 2


@beartype
def rank_genes_groups(
    adata: AnnData,
    groupby: str,
    *,
    groups: Literal["all"] | list[str] = "all",
    reference: str = "rest",
    layer: LayerRef = "counts",
    n_genes: int | None = None,
    tie_correct: bool = True,
    corr_method: Literal["benjamini-hochberg"] = "benjamini-hochberg",
    min_proportion: float = 0.0,
    pts: bool = False,
    key_added: str = "rank_genes_groups",
    copy: bool = False,
    verbose: bool | int = False,
) -> AnnData | None:
    """Rank genes per group with the Bixverse Wilcoxon (Mann-Whitney U) test.

    Counterpart of ``scanpy.tl.rank_genes_groups(method="wilcoxon")``, and the
    result in ``adata.uns[key_added]`` is read by ``scanpy.get`` and
    ``scanpy.pl.rank_genes_groups*``. The count buffers are borrowed, not
    copied, when they are canonical uint32 CSR or CSC: do not mutate ``adata``
    during the call.

    Differences from Scanpy, all inherited from the Rust engine:

    * Ranks are taken on ``ln1p(count / library_size * 1e4)`` derived from the
      raw counts, so pass raw integer counts, not ``X`` after ``log1p``. This
      gives the same ranks as ``normalize_total(target_sum=1e4)`` + ``log1p``.
    * Ties are always corrected (``tie_correct=True``, Scanpy's default is
      ``False``). P-values use the normal approximation.
    * ``logfoldchanges`` is the difference of mean ``ln1p`` CPM between group
      and comparison cells, not Scanpy's ``log2`` ratio of mean expression.
    * Adjusted p-values are Benjamini-Hochberg over the tested genes.

    Args:
        adata: In-memory AnnData with raw integer counts.
        groupby: ``obs`` column defining the groups. Cells with a missing value
            are never tested, but, as in Scanpy, count as "rest".
        groups: ``"all"`` or the categories to test.
        reference: ``"rest"`` (every other cell, including cells in groups not
            listed in ``groups``) or one category to compare against.
        layer: Layer name or AnnData accessor. Use ``None`` or ``A.X`` for X.
        n_genes: Genes kept per group, ``None`` for all.
        tie_correct: Must be ``True``; the engine has no uncorrected variant.
        corr_method: Multiple-testing correction, Benjamini-Hochberg only.
        min_proportion: Test only genes expressed in at least this fraction of
            the group or the comparison cells. ``0.0`` tests every gene.
        pts: Also store ``pts`` and ``pts_rest``, the fractions of expressing
            cells, as data frames.
        key_added: Key in ``adata.uns``.
        copy: Return a modified copy instead of mutating ``adata``.
        verbose: ``False``/``0`` for silent, ``True``/``1`` for progress, or ``2``
            for detailed progress.

    Returns:
        ``None`` when ``copy=False``; otherwise the modified AnnData copy.

    Raises:
        TypeError: If inputs have the wrong types.
        ValueError: If a group or the reference is unknown or has fewer than two
            cells, or the matrix does not contain raw integer counts.
    """
    if not tie_correct:
        raise ValueError("tie_correct=False is not supported by the engine")
    if groupby not in adata.obs:
        raise ValueError(f"groupby {groupby!r} not found in adata.obs")
    if n_genes is not None and n_genes < 1:
        raise ValueError("n_genes must be positive")
    if not 0.0 <= min_proportion <= 1.0:
        raise ValueError("min_proportion must lie in [0, 1]")

    labels = adata.obs[groupby].astype("category")
    categories = [str(c) for c in labels.cat.categories]
    codes = labels.cat.codes.to_numpy()
    members = [np.flatnonzero(codes == i) for i in range(len(categories))]
    sizes = dict(zip(categories, map(len, members), strict=True))

    selected = categories if groups == "all" else groups
    unknown = [g for g in [*selected, reference] if g != "rest" and g not in sizes]
    if unknown:
        raise ValueError(f"not categories of {groupby!r}: {unknown}")
    selected = [g for g in selected if g != reference]
    small = [
        g for g in [*selected, reference] if sizes.get(g, np.inf) < _MIN_GROUP_CELLS
    ]
    if not selected or small:
        raise ValueError(f"need groups with at least 2 cells; too small: {small}")

    matrix, genes = _counts(adata, _layer_key(layer))
    if reference == "rest":
        # One pass over every category, so "rest" is every other cell. Cells
        # without a label are an extra untested group: Scanpy keeps them in "rest".
        unlabelled = np.flatnonzero(codes < 0)
        every = [*members, *([unlabelled] if unlabelled.size else [])]
        res = _scbix.wilcoxon_dge(
            matrix.data,
            matrix.indices.astype(np.int32, copy=False),
            matrix.indptr.astype(np.int64, copy=False),
            matrix.shape,
            matrix.format == "csr",
            [m.tolist() for m in every],
            None,
            min_proportion,
            int(verbose),
        )
        rows = [categories.index(g) for g in selected]
    else:
        res = _scbix.wilcoxon_dge(
            matrix.data,
            matrix.indices.astype(np.int32, copy=False),
            matrix.indptr.astype(np.int64, copy=False),
            matrix.shape,
            matrix.format == "csr",
            [members[categories.index(g)].tolist() for g in selected],
            members[categories.index(reference)].tolist(),
            min_proportion,
            int(verbose),
        )
        rows = list(range(len(selected)))

    # Scanpy orders genes by descending score; untested genes (NaN) go last.
    scores = res["scores"][rows]
    order = np.argsort(-np.nan_to_num(scores, nan=-np.inf), axis=1, kind="stable")
    order = order[:, :n_genes]

    def table(
        name: Literal["scores", "pvals", "pvals_adj", "lfc"], dtype: str
    ) -> np.ndarray:
        values = np.take_along_axis(res[name][rows], order, axis=1)
        return np.rec.fromarrays(list(values.astype(dtype)), names=selected)

    names = np.rec.fromarrays(
        list(np.asarray(genes, dtype="U50")[order]), names=selected
    )
    out: dict = {
        "params": {
            "groupby": groupby,
            "reference": reference,
            "method": "wilcoxon",
            "use_raw": False,
            "layer": _layer_key(layer),
            "corr_method": corr_method,
            "tie_correct": True,
        },
        "names": names,
        "scores": table("scores", "float32"),
        "pvals": table("pvals", "float64"),
        "pvals_adj": table("pvals_adj", "float64"),
        "logfoldchanges": table("lfc", "float32"),
    }
    if pts:
        for name in ("pts", "pts_rest"):
            out[name] = pd.DataFrame(
                res[name][rows].T, index=list(genes), columns=selected
            )

    adata = adata.copy() if copy else adata
    adata.uns[key_added] = out
    return adata if copy else None
