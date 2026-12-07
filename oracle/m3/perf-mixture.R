# One round of PR9c's perf probe on the oracle side: susie(X, y, L = 10,
# prior_variance_grid = var(y) * c(0.01, 0.05, 0.2)) on N3finemapping, timed after one untimed
# fit so the byte compiler has run. Prints the wall time, the iteration count and final objective (so the caller
# can check both sides did the same work) and the process's peak resident memory.
#
#   Rscript oracle/m3/perf-mixture.R              one round
#   Rscript oracle/m3/perf-mixture.R <dump-dir>   write X, y and the grid for the Python side
suppressPackageStartupMessages(library(susieR))
args <- commandArgs(trailingOnly = TRUE)
data(N3finemapping, package = "susieR")
X <- N3finemapping$X
y <- N3finemapping$Y[, 1]
grid <- var(y) * c(0.01, 0.05, 0.2)

if (length(args) > 0) {
  dir.create(args[1], recursive = TRUE, showWarnings = FALSE)
  con <- file(file.path(args[1], "X.f64"), "wb")
  for (j in seq_len(ncol(X))) writeBin(X[, j], con, size = 8L, endian = "little")
  close(con)
  writeBin(as.vector(y), file.path(args[1], "y.f64"), size = 8L, endian = "little")
  writeBin(grid, file.path(args[1], "grid.f64"), size = 8L, endian = "little")
  writeLines(as.character(nrow(X)), file.path(args[1], "n.txt"))
  quit(save = "no")
}

fit_once <- function() {
  suppressWarnings(suppressMessages(susie(X, y, L = 10, prior_variance_grid = grid)))
}
invisible(fit_once())
elapsed <- system.time(fit <- fit_once())[["elapsed"]]
status <- readLines("/proc/self/status")
peak_kb <- as.numeric(gsub("[^0-9]", "", grep("^VmHWM:", status, value = TRUE)))
cat(sprintf("oracle_seconds %.4f\n", elapsed))
cat(sprintf("oracle_niter %d\n", fit$niter))
cat(sprintf("oracle_elbo %.17g\n", fit$elbo[length(fit$elbo)]))
cat(sprintf("oracle_peak_kb %.0f\n", peak_kb))
