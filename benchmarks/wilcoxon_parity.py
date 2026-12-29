"""PBMC 3k parity: scbix vs Scanpy, illico and scipy, max abs and max rel separately.

Builds PBMC 3k with the vignette's preprocessing (Leiden clusters on a throwaway
log-normalised copy), runs `tl.rank_genes_groups` on the raw counts for every
cluster against the rest and against cluster 0, and compares scores, p-values,
adjusted p-values and logfoldchanges with Scanpy (`tie_correct=True`), illico
(`use_continuity=False`) and scipy's asymptotic Mann-Whitney on both the engine's
float32 log1p CP10k layer and Scanpy's. Also records how the two layers differ
in ties and ranks.

    python -m benchmarks.wilcoxon_parity parity.json
"""

import functools
import json
import warnings

import click
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats

warnings.filterwarnings("ignore")
import illico  # noqa: E402

import scbix  # noqa: E402


@click.command()
@click.argument("output", type=click.Path(dir_okay=False))
def main(output):
    """Write the parity table and tie evidence to OUTPUT as JSON."""
    adata = sc.datasets.pbmc3k()
    adata.var_names_make_unique()
    sc.pp.filter_genes(adata, min_cells=3)
    adata.layers["counts"] = adata.X.copy()
    work = adata.copy()
    sc.pp.normalize_total(work, target_sum=1e4)
    sc.pp.log1p(work)
    sc.pp.highly_variable_genes(work, n_top_genes=2000)
    sc.pp.pca(work, mask_var="highly_variable")
    sc.pp.neighbors(work)
    sc.tl.leiden(work, resolution=0.5, flavor="igraph", n_iterations=2)
    adata.obs["leiden"] = work.obs["leiden"]

    counts = adata.layers["counts"].toarray().astype(np.float64)
    genes = np.asarray(adata.var_names)
    labels = adata.obs["leiden"].astype(str).to_numpy()
    cats = sorted(set(labels), key=int)

    # Scanpy's own layer: float32 normalize_total + log1p.
    sc_adata = adata.copy()
    sc_adata.X = sc_adata.layers["counts"].copy()
    sc.pp.normalize_total(sc_adata, target_sum=1e4)
    sc.pp.log1p(sc_adata)
    layer_scanpy = sc_adata.X.toarray()  # float32
    # The engine's layer: f64 log1p(count / lib * 1e4), rounded to f32.
    lib = counts.sum(axis=1, keepdims=True)
    layer_engine = np.log1p(counts / lib * 1e4).astype(np.float32)

    def bh(p):
        return stats.false_discovery_control(p, method="bh")

    def scipy_stats(layer, mask_a, mask_b):
        """Per-gene asymptotic Mann-Whitney (tie-corrected), signed z and BH."""
        x = layer[mask_a].astype(np.float64)
        y = layer[mask_b].astype(np.float64)
        res = stats.mannwhitneyu(
            x, y, axis=0, method="asymptotic", use_continuity=False
        )
        n1, n2 = x.shape[0], y.shape[0]
        # Constant genes give NaN in scipy; the engine and Scanpy report z = 0, p = 1.
        p = np.nan_to_num(res.pvalue, nan=1.0)
        z = np.sign(res.statistic - n1 * n2 / 2) * stats.norm.isf(
            np.clip(p, 1e-300, 1) / 2
        )
        z = np.nan_to_num(z, nan=0.0)
        z[p < 1e-290] = np.nan  # |z| > ~37: p underflows, z cannot be inverted from it
        return pd.DataFrame({"scores": z, "pvals": p, "pvals_adj": bh(p)}, index=genes)

    def lfc_numpy(mask_a, mask_b):
        """Scanpy's log2 fold change re-derived independently in f64."""
        ln = np.log1p(counts / lib * 1e4)
        up = np.expm1(ln[mask_a].mean(0)) + 1e-9
        down = np.expm1(ln[mask_b].mean(0)) + 1e-9
        return pd.Series(np.log2(up / down), index=genes)

    def diff(a, b):
        """Max abs and max rel difference of `a` against `b`; rel skips b == 0."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        keep = ~np.isnan(b)
        a, b = a[keep], b[keep]
        d = np.abs(a - b)
        nz = b != 0
        rel = d[nz] / np.abs(b[nz])
        i = int(np.argmax(rel)) if rel.size else 0
        return {
            "max_abs": float(d.max()),
            "max_rel": float(rel.max()) if rel.size else 0.0,
            "rel_at_ref": float(np.abs(b[nz])[i]) if rel.size else 0.0,
        }

    def record(acc, key, a, b):
        """Append the difference of `a` against reference `b` under `key`."""
        acc.setdefault(key, []).append(diff(a, b))

    def pool(per_group):
        """Max over groups of each metric."""
        out = {}
        for k in ("max_abs", "max_rel"):
            out[k] = max(g[k] for g in per_group)
        worst = max(per_group, key=lambda g: g["max_rel"])
        out["rel_at_ref"] = worst["rel_at_ref"]
        return out

    results = {}
    for path in ("rest", "ref0"):
        reference = "rest" if path == "rest" else "0"
        groups = cats if path == "rest" else [c for c in cats if c != "0"]

        scbix.tl.rank_genes_groups(
            adata,
            "leiden",
            groups=groups,
            reference=reference,
            layer="counts",
            normalise=True,
        )
        sc.tl.rank_genes_groups(
            sc_adata,
            "leiden",
            groups=groups,
            reference=reference,
            method="wilcoxon",
            tie_correct=True,
            use_raw=False,
            key_added="sc",
        )
        ill = illico.asymptotic_wilcoxon(
            sc_adata,
            is_log1p=True,
            group_keys="leiden",
            reference=None if path == "rest" else "0",
            use_continuity=False,
        )

        acc = {}
        bins = {}
        for g in groups:
            m_a = labels == g
            m_b = ~m_a if path == "rest" else labels == "0"
            ours = sc.get.rank_genes_groups_df(adata, g).set_index("names").loc[genes]
            theirs = (
                sc.get.rank_genes_groups_df(sc_adata, g, key="sc")
                .set_index("names")
                .loc[genes]
            )
            il = ill.xs(g, level=0).loc[genes]
            sp_e = scipy_stats(layer_engine, m_a, m_b)
            sp_s = scipy_stats(layer_scanpy, m_a, m_b)
            ref_lfc = lfc_numpy(m_a, m_b)
            zz = np.abs(sp_e["scores"].to_numpy())
            rel = (
                np.abs(ours["pvals"].to_numpy() - sp_e["pvals"].to_numpy())
                / sp_e["pvals"].to_numpy()
            )
            for lo, hi in [
                (0, 2),
                (2, 4),
                (4, 5),
                (5, 6),
                (6, 6.5),
                (6.5, 8),
                (8, 12),
                (12, 37),
            ]:
                m = (zz >= lo) & (zz < hi) & np.isfinite(rel)
                if m.any():
                    b = bins.setdefault(f"{lo}-{hi}", {"n": 0, "max_rel": 0.0})
                    b["n"] += int(m.sum())
                    b["max_rel"] = max(b["max_rel"], float(rel[m].max()))
            il_adj = pd.Series(bh(il["p_value"].to_numpy()), index=genes)

            add = functools.partial(record, acc)

            for f, col_s, col_i in (
                ("scores", "scores", "z_score"),
                ("pvals", "pvals", "p_value"),
            ):
                add(f"{f} | scbix vs Scanpy", ours[col_s], theirs[col_s])
                add(f"{f} | scbix vs illico", ours[col_s], il[col_i])
                add(f"{f} | scbix vs scipy(engine f32 layer)", ours[col_s], sp_e[f])
                add(
                    f"{f} | control: Scanpy vs scipy(Scanpy layer)",
                    theirs[col_s],
                    sp_s[f],
                )
                add(f"{f} | control: illico vs scipy(Scanpy layer)", il[col_i], sp_s[f])
                add(
                    f"{f} | control: scipy(engine) vs scipy(Scanpy layer)",
                    sp_e[f],
                    sp_s[f],
                )
            add("pvals_adj | scbix vs Scanpy", ours["pvals_adj"], theirs["pvals_adj"])
            add(
                "pvals_adj | scbix vs illico (BH of illico p)",
                ours["pvals_adj"],
                il_adj,
            )
            add(
                "pvals_adj | scbix vs scipy(engine f32 layer)",
                ours["pvals_adj"],
                sp_e["pvals_adj"],
            )
            add(
                "pvals_adj | control: Scanpy vs scipy(Scanpy layer)",
                theirs["pvals_adj"],
                sp_s["pvals_adj"],
            )
            add(
                "logfoldchanges | scbix vs Scanpy",
                ours["logfoldchanges"],
                theirs["logfoldchanges"],
            )
            add(
                "logfoldchanges | scbix vs numpy f64 re-derivation",
                ours["logfoldchanges"],
                ref_lfc,
            )
            add(
                "logfoldchanges | control: Scanpy vs numpy f64 re-derivation",
                theirs["logfoldchanges"],
                ref_lfc,
            )
        results[path] = {k: pool(v) for k, v in acc.items()}
        results[path + "_pbins"] = bins

    # Tie evidence: layers differ in how many cells share a value per gene.
    def nd(layer):
        return np.array([np.unique(layer[:, j]).size for j in range(layer.shape[1])])

    nd_s, nd_e = nd(layer_scanpy), nd(layer_engine)
    diff_cells = layer_scanpy != layer_engine
    ties = {
        "entries_where_f32_values_differ": int(diff_cells.sum()),
        "entries_total": int(diff_cells.size),
        "cells_x_genes_differing_fraction": float(diff_cells.mean()),
        "genes_with_different_distinct_value_count": int((nd_s != nd_e).sum()),
        "genes_total": int(nd_s.size),
        "max_abs_layer_difference": float(
            np.abs(layer_scanpy.astype(np.float64) - layer_engine).max()
        ),
    }
    from scipy.stats import rankdata

    same_rank = np.array(
        [
            np.array_equal(rankdata(layer_scanpy[:, j]), rankdata(layer_engine[:, j]))
            for j in range(len(genes))
        ]
    )
    gap = {}
    for g in cats:
        m_a = labels == g
        a_ = scipy_stats(layer_engine, m_a, ~m_a)["scores"].to_numpy()
        b_ = scipy_stats(layer_scanpy, m_a, ~m_a)["scores"].to_numpy()
        ok = ~np.isnan(a_) & ~np.isnan(b_)
        d_ = np.abs(a_ - b_)
        gap[g] = {
            "max_gap_rank_identical_genes": float(d_[ok & same_rank].max()),
            "max_gap_rank_differing_genes": float(d_[ok & ~same_rank].max()),
        }
    ties["genes_with_identical_ranks_in_both_layers"] = int(same_rank.sum())
    ties["genes_with_different_ranks"] = int((~same_rank).sum())
    ties["score_gap_by_group_rest"] = gap
    with open(output, "w") as handle:
        json.dump({"parity": results, "ties": ties}, handle, indent=1)
    print(json.dumps(ties, indent=1))


if __name__ == "__main__":
    main()
