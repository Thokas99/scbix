# Export the MiloDE example (Tal1 chimera, 2,889 cells) for the scbix vignette.
# Usage: Rscript export_milo_embryo.R path/to/sce_mouseEmbryo.rda out_dir
args <- commandArgs(trailingOnly = TRUE)
suppressPackageStartupMessages(library(SingleCellExperiment))
load(args[1])
dir.create(args[2], showWarnings = FALSE, recursive = TRUE)
sce <- sce_mouseEmbryo
Matrix::writeMM(counts(sce), file.path(args[2], "counts.mtx"))
write.csv(as.data.frame(colData(sce))[, c("sample", "tomato", "stage")],
          file.path(args[2], "obs.csv"))
write.csv(data.frame(symbol = rowData(sce)$SYMBOL, row.names = rownames(sce)),
          file.path(args[2], "var.csv"))
write.csv(reducedDim(sce, "pca.corrected"), file.path(args[2], "pca.csv"))
