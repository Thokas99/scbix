# %% [markdown]
# # Doublet detection with scDblFinder
#
# A doublet forms when two cells share a droplet and are sequenced under one
# barcode. Their combined expression can look like an intermediate cell
# state. scDblFinder trains a classifier using artificial doublets and the
# observed profiles to flag likely doublets before downstream analysis.
#
# Install `scbix`, `scanpy>=1.13`, `matplotlib`, and `pooch` in a Python 3.13
# environment. The scDblFinder engine ships with the base scbix package.
# The same [demuxlet PBMC dataset](https://bixverse.github.io/bixverse-rs/vignettes/doublet_detection/)
# used by Bixverse has 14,619 barcodes and genotype-based calls for comparison.

# %%
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="IProgress not found")

import pandas as pd
import pooch
import scanpy as sc

import scbix as sb

members = [
    "demuxlet_PBMCs/" + name
    for name in ("matrix.mtx", "genes.tsv", "barcodes.tsv", "demuxlet_calls.tsv")
]
files = pooch.retrieve(
    "https://github.com/GregorLueg/bixverse-data/releases/download/v1.0.0/demuxlet_PBMCs.tar.gz",
    known_hash="sha256:fa6db3adafb58e496e2eec25d98c792c26863fbe883d38cd88dec8050f171f3c",
    fname="demuxlet_PBMCs.tar.gz",
    processor=pooch.Untar(members=members),
)
folder = Path(files[0]).parent
adata = sc.io.read_mtx(folder / "matrix.mtx")
adata.obs_names = pd.read_csv(folder / "barcodes.tsv", header=None)[0]
adata.var_names = pd.read_csv(folder / "genes.tsv", sep="\t", header=None)[1]
adata.var_names_make_unique()
adata.layers["counts"] = adata.X.copy()
adata

# %% [markdown]
# Supply raw, non-negative integer-valued counts as a CSR or CSC matrix in
# `layers["counts"]`. For another layer, pass its name as `layer`. Use
# `layer=None` when raw counts are in `X`. No normalisation or PCA is needed
# before fitting. With multiple captures, set `group_by` to an `obs` column
# that identifies the capture. If you have an expected doublet rate, supply
# it through `sb.tl.ScdblfinderParams(expected_doublet_rate=...)`.

# %%
sb.tl.scdblfinder(adata, seed=42, verbose=False)
info = adata.uns["scDblFinder"]
info["threshold"], info["detected_doublet_rate"]

# %% [markdown]
# `obs["scDblFinder"]` is the predicted doublet flag and
# `obs["scDblFinder_score"]` is the classifier score. Run metadata and fitted
# threshold are in `uns["scDblFinder"]`. Compare the predicted flags with
# demuxlet calls where demuxlet assigned an unambiguous label. Demuxlet can
# identify doublets from different donors. Same-donor doublets can also be
# present, so this comparison measures agreement with the genotype calls.

# %%
reference = pd.read_csv(folder / "demuxlet_calls.tsv", sep="\t", index_col="Barcode")
calls = reference["Call"].reindex(adata.obs_names)
labelled = calls.isin(["SNG", "DBL"])
pd.crosstab(calls[labelled], adata.obs.loc[labelled, "scDblFinder"])

# %% [markdown]
# In this run, scDblFinder flagged 1,280 of the 1,565 demuxlet doublets.
# Plot the calls alongside the continuous score to see where flagged cells
# fall in the PBMC embedding.

# %%
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.pca(adata, 30, rng=42)
sc.pp.neighbors(adata, use="obsm.X_pca", rng=42)
sc.tl.umap(adata, rng=42)
adata.obs["Call"] = adata.obs["scDblFinder"].map({True: "doublet", False: "singlet"})
sc.pl.umap(adata, color=["scDblFinder_score", "Call"])

# %% [markdown]
# Review the score and calls alongside the embedding and capture metadata
# before removing flagged barcodes. To retain singlets, subset with
# `adata[~adata.obs["scDblFinder"]].copy()`.
#
# Reference: [Germain et al., Doublet identification in single-cell sequencing data
# using scDblFinder](https://doi.org/10.12688/f1000research.73600.2).
