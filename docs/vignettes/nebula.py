# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
# ---

# %% [markdown]
# # NEBULA differential expression on AnnData
#
# `sb.tl.nebula` is the [edge-rs](https://bixverse.github.io/edge-rs/) AnnData
# function, re-exported without a wrapper. It fits a negative binomial gamma
# mixed model to raw counts, with cells nested within donors. This keeps the
# cell-level measurements while modelling donor-to-donor variation.
#
# Install it with `uv add 'scbix[nebula]'`. edge-rs requires Python 3.11 or
# later; Scanpy is not needed.

# %%
import gzip
import shutil
import urllib.request
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

import scbix as sb

# %% [markdown]
# ## Data and experimental design
#
# [Kang et al.](https://doi.org/10.1038/nbt.4042) split PBMCs from each of
# eight lupus donors into control and IFN-beta-stimulated aliquots. The donor,
# not the cell, is the independent experimental unit. The paired design is
# represented by donor as the random effect and stimulation as a fixed effect.
#
# The pinned example file contains raw counts in `X`. A CSR counts layer lets
# edge-rs borrow the matrix buffers; `float32` and `float64` avoid a dtype
# conversion.

# %%
DATA_URL = (
    "https://github.com/GregorLueg/bixverse-data/releases/download/"
    "v1.0.0/kang18_8vs8.h5ad.gz"
)
data_dir = Path("data")
data_path = data_dir / "kang18_8vs8.h5ad"

if not data_path.exists():
    data_dir.mkdir(exist_ok=True)
    with (
        urllib.request.urlopen(DATA_URL) as response,
        gzip.open(response) as source,
        data_path.open("wb") as destination,
    ):
        shutil.copyfileobj(source, destination)

adata = ad.read_h5ad(data_path)
adata.layers["counts"] = sparse.csr_matrix(adata.X).astype(np.float32, copy=False)
adata.var_names = adata.var["SYMBOL"].astype(str)
adata.var_names_make_unique()
adata.obs["ind"] = adata.obs["ind"].astype(str)
adata.obs["stim"] = adata.obs["stim"].astype("category")

adata

# %% [markdown]
# ## Choose cells and genes before fitting
#
# We analyse singlets annotated as CD14+ monocytes. `mask_obs` selects those
# cells during the fit, so there is no need to copy the whole AnnData object.
# Keep every gene in the counts layer: the default offset is each cell's
# library size over all genes. Choosing genes to fit does not change it.
#
# Gene selection uses only expression, never the stimulation labels. Here we
# take the 1000 most highly expressed genes detected in at least 5% of the
# selected cells. Consequently, the FDR below applies to this candidate set,
# not to a transcriptome-wide analysis.

# %%
monocytes = (adata.obs["multiplets"] == "singlet") & adata.obs["cell"].eq(
    "CD14+ Monocytes"
)
mono_counts = adata.layers["counts"][monocytes.to_numpy()]
detected = np.asarray((mono_counts > 0).mean(axis=0)).ravel()
mean_count = np.asarray(mono_counts.mean(axis=0)).ravel()

order = np.argsort(-mean_count, kind="stable")
genes = adata.var_names[order][detected[order] >= 0.05][:1000]

mono_obs = adata.obs.loc[monocytes]
pd.crosstab(mono_obs["ind"], mono_obs["stim"])

# %% [markdown]
# The table is the design check: every donor should contribute enough cells to
# both arms. Thousands of cells do not turn eight donors into thousands of
# biological replicates. NEBULA accounts for donor-level dependence, but eight
# donors still provide limited replication and uncertainty about donor
# variability.

# %% [markdown]
# ## Fit once, then test
#
# Formulaic treatment-codes `stim` against its first category, `ctrl`. Inspect
# the coefficient names rather than guessing them. The donor column is passed
# as `subject_key`; it does not also belong in this formula.

# %%
fit = sb.tl.nebula(
    adata,
    subject_key="ind",
    design="~ stim",
    genes=genes,
    mask_obs=monocytes,
)
fit.coef_names

# %%
res = fit.test(coef="stim[T.stim]")
res["log2_fc"] = res["log_fc"] / np.log(2)
res.sort_values("z", key=np.abs, ascending=False).head(10)

# %% [markdown]
# `log_fc` is on the natural-log scale; `log2_fc` is the easier fold-change
# scale for interpretation. Ranking by absolute Wald statistic avoids ties
# when very small p-values underflow to zero. `fit.test()` can test other
# coefficients or contrasts without refitting the genes.

# %% [markdown]
# ## Check inference and fit quality together
#
# A small FDR does not rescue a failed or boundary fit. Convergence codes at or
# below -20 indicate likely failure. `sigma_at_bound` marks a donor variance at
# its boundary; inspect those estimates rather than discarding or interpreting
# them automatically.

# %%
summary = pd.Series(
    {
        "genes_tested": len(res),
        "fdr_below_0.05": int((res["fdr"] < 0.05).sum()),
        "likely_convergence_failures": int((res["convergence"] <= -20).sum()),
        "subject_variance_at_bound": int(res["sigma_at_bound"].sum()),
    }
)
summary

# %% [markdown]
# The supported conclusion is a stimulation-associated expression change in
# CD14+ monocytes for these selected genes in this experiment. It is not a
# clinical effect estimate, and it does not establish that the same ranking
# holds in other populations or cell types.

# %% [markdown]
# ## Performance without changing the analysis
#
# - Pass a CSR `float32` or `float64` counts layer and a boolean `mask_obs` to
#   avoid unnecessary matrix copies.
# - Restrict work with `genes`; use `gene_block_size` to bound temporary memory,
#   not as a speed knob.
# - Keep the returned fit and call `test()` for each contrast instead of
#   calling `nebula()` again.
# - Leave `device="cpu"` for this categorical-only design. edge-rs already uses
#   its faster CPU path here. GPU stage two is useful for some continuous,
#   wide designs, but it uses `float32` and should be benchmarked on the actual
#   data rather than assumed to be faster.
