# One round of PR3's perf probe on the oracle side: susie(X, y, L = 10), timed after one untimed
# fit so the byte compiler has run. Prints the wall time, the iteration count and final ELBO (so
# the caller can check both sides did the same work) and the process's peak resident memory.
#
#   Rscript oracle/ibss/perf.R <N3finemapping|unmappable_data>              one round
#   Rscript oracle/ibss/perf.R <N3finemapping|unmappable_data> <dump-dir>   write X and y for the
#                                                                           Rust bench instead
suppressPackageStartupMessages(library(susieR))
args <- commandArgs(trailingOnly = TRUE)
if (!length(args)) stop("usage: oracle/ibss/perf.R <N3finemapping|unmappable_data> [dump-dir]")
if (args[1] == "N3finemapping") {
  data(N3finemapping, package = "susieR")
  X <- N3finemapping$X
  y <- N3finemapping$Y[, 1]
} else if (args[1] == "unmappable_data") {
  data(unmappable_data, package = "susieR")
  X <- unmappable_data$X
  y <- unmappable_data$y
} else {
  stop("unknown dataset ", args[1])
}

if (length(args) > 1) {
  dir.create(args[2], recursive = TRUE, showWarnings = FALSE)
  writeBin(as.vector(X), file.path(args[2], "X.f64"), size = 8L, endian = "little")
  writeBin(as.vector(y), file.path(args[2], "y.f64"), size = 8L, endian = "little")
  writeLines(as.character(dim(X)), file.path(args[2], "dim.txt"))
  quit(save = "no")
}

invisible(susie(X, y, L = 10))
elapsed <- system.time(fit <- susie(X, y, L = 10))[["elapsed"]]
status <- readLines("/proc/self/status")
peak_kb <- as.numeric(gsub("[^0-9]", "", grep("^VmHWM:", status, value = TRUE)))
cat(sprintf("oracle_seconds %.4f\n", elapsed))
cat(sprintf("oracle_niter %d\n", fit$niter))
cat(sprintf("oracle_elbo %.17g\n", fit$elbo[length(fit$elbo)]))
cat(sprintf("oracle_peak_kb %.0f\n", peak_kb))
