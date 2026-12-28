# %% [markdown]
# # Wilcoxon marker genes
#
# `sb.tl.rank_genes_groups` runs a Wilcoxon (Mann-Whitney U) test in
# Rust and writes its result to `adata.uns["rank_genes_groups"]` in the shape
# `sc.tl.rank_genes_groups` uses, so `sc.get.rank_genes_groups_df` and
# `sc.pl.rank_genes_groups*` read it unchanged.
#
# It follows Scanpy's API: by default it ranks `X` as stored, so run it after
# `normalize_total` and `log1p`, or point it at another matrix with `layer` or
# `use_raw`. Two things differ:
#
# - ties are corrected by default, so compare with `tie_correct=True` in Scanpy
#   (Scanpy defaults to `False`), or pass `tie_correct=False` here;
# - values are ranked in single precision and must be non-negative. Scaled data
#   raises an error.
#
# `logfoldchanges` is Scanpy's `log2` fold change, from the means of the ranked
# values.

# %%
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="IProgress not found")

import numpy as np
import scanpy as sc

import scbix as sb

adata = sc.datasets.pbmc3k()
adata.var_names_make_unique()
sc.pp.filter_genes(adata, min_cells=3)
adata.layers["counts"] = adata.X.copy()

# The usual Scanpy workflow. X ends up log1p CP10k, the counts stay in a layer.
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.pca(adata, mask_var="highly_variable")
sc.pp.neighbors(adata)
sc.tl.leiden(adata, resolution=0.5, flavor="igraph", n_iterations=2)

# %% [markdown]
# ## One versus rest
#
# Unlisted groups stay in the "rest" cells.

# %%
sb.tl.rank_genes_groups(adata, "leiden", pts=True)
sc.get.rank_genes_groups_df(adata, "0").head()

# %%
sc.pl.rank_genes_groups(adata, n_genes=10, sharey=False)

# %% [markdown]
# ## Straight from raw counts
#
# Only have counts? `normalise=True` ranks `ln1p(count / library size * 1e4)`
# on the fly, without a normalised copy of the matrix. Same ranks as
# `normalize_total(target_sum=1e4)` + `log1p`. The library sizes are summed over
# the genes of the matrix you pass, so hand it all genes: a counts layer from
# before any HVG subsetting, or `.raw`. On an HVG-only object they'd be HVG
# library sizes, and the ranks would change.

# %%
sb.tl.rank_genes_groups(
    adata, "leiden", layer="counts", normalise=True, key_added="from_counts"
)
sc.get.rank_genes_groups_df(adata, "0", key="from_counts").head()

# %% [markdown]
# ## Against a reference group
#
# `reference` compares each listed group with one category, and `groups`
# restricts the output.

# %%
sb.tl.rank_genes_groups(
    adata, "leiden", groups=["1", "2"], reference="0", key_added="vs_0"
)
sc.get.rank_genes_groups_df(adata, "1", key="vs_0").head()

# %% [markdown]
# ## Against every other group separately
#
# "Rest" is dominated by the largest clusters, so a gene shared with one small
# cluster can still rank high. `find_specific_markers` tests each cluster
# against every other one and summarises the AUROCs per gene. A high `min_auroc`
# means the gene separates the cluster from all of them; `worst_rival` is the
# cluster it separates least well from.

# %%
sb.tl.find_specific_markers(adata, "leiden")
summary = adata.uns["specific_markers"]["summary"]
columns = ["names", "pts", "median_auroc", "min_auroc", "worst_rival", "max_p_fdr"]
summary[summary["group"] == "0"].nlargest(5, "min_auroc")[columns]

# %% [markdown]
# ## Agreement with Scanpy

# %%
ref = adata.copy()
sc.tl.rank_genes_groups(
    ref, "leiden", method="wilcoxon", tie_correct=True, use_raw=False
)
ours = sc.get.rank_genes_groups_df(adata, "0").set_index("names")
theirs = sc.get.rank_genes_groups_df(ref, "0").set_index("names").loc[ours.index]
print("max |score difference|:", float(np.abs(ours.scores - theirs.scores).max()))
print("max |p-value difference|:", float(np.abs(ours.pvals - theirs.pvals).max()))
print(
    "max |logfoldchange difference|:",
    float(np.abs(ours.logfoldchanges - theirs.logfoldchanges).max()),
)
