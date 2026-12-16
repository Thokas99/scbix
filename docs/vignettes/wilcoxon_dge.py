# %% [markdown]
# # Wilcoxon marker genes
#
# `sb.tl.rank_genes_groups` runs the bixverse Rust Wilcoxon (Mann-Whitney U)
# engine and writes its result to `adata.uns["rank_genes_groups"]` in the shape
# `sc.tl.rank_genes_groups` uses, so `sc.get.rank_genes_groups_df` and
# `sc.pl.rank_genes_groups*` read it unchanged.
#
# Three things differ from Scanpy, all inherited from the engine:
#
# - it takes **raw integer counts** and ranks `ln1p(count / library size * 1e4)`
#   itself, so there is no `normalize_total` or `log1p` step;
# - ties are always corrected, so compare with `tie_correct=True` in Scanpy
#   (Scanpy defaults to `False`);
# - `logfoldchanges` is a difference of mean `ln1p` CPM, not Scanpy's `log2`
#   ratio of mean expression. Scores, p-values and rankings are comparable.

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

# Clusters from the usual Scanpy workflow, on a throwaway log-normalised copy.
work = adata.copy()
sc.pp.normalize_total(work, target_sum=1e4)
sc.pp.log1p(work)
sc.pp.highly_variable_genes(work, n_top_genes=2000)
sc.pp.pca(work, mask_var="highly_variable")
sc.pp.neighbors(work)
sc.tl.leiden(work, resolution=0.5, flavor="igraph", n_iterations=2)
adata.obs["leiden"] = work.obs["leiden"]

# %% [markdown]
# ## One versus rest
#
# `layer="counts"` is the default. Unlisted groups stay in the "rest" cells.

# %%
sb.tl.rank_genes_groups(adata, "leiden", pts=True)
sc.get.rank_genes_groups_df(adata, "0").head()

# %%
sc.pl.rank_genes_groups(adata, n_genes=10, sharey=False)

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
# ## Agreement with Scanpy

# %%
ref = work.copy()
ref.raw = None
sc.tl.rank_genes_groups(
    ref, "leiden", method="wilcoxon", tie_correct=True, use_raw=False
)
ours = sc.get.rank_genes_groups_df(adata, "0").set_index("names")
theirs = sc.get.rank_genes_groups_df(ref, "0").set_index("names").loc[ours.index]
print("max |score difference|:", float(np.abs(ours.scores - theirs.scores).max()))
print("max |p-value difference|:", float(np.abs(ours.pvals - theirs.pvals).max()))
