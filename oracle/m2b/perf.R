# One round of PR8's perf probe on the oracle side: susie_rss_lambda(z, R, n, lambda = "estimate",
# L = 10) at p = 1000, timed after one untimed fit so the byte compiler has run, and
# eigen(R, symmetric = TRUE) alone. Prints the wall times, the iteration count and final ELBO (so
# the caller can check both sides did the same work) and the process's peak resident memory.
#
#   Rscript oracle/m2b/perf.R              one round
#   Rscript oracle/m2b/perf.R <dump-dir>   write z, R and n for the Python side instead
#
# The data are the first 1000 columns of N3finemapping (n = 574), so R has a null space and
# lambda = "estimate" is positive.
suppressPackageStartupMessages(library(susieR))
args <- commandArgs(trailingOnly = TRUE)
data(N3finemapping, package = "susieR")
X <- N3finemapping$X[, 1:1000]
y <- N3finemapping$Y[, 1]
u <- univariate_regression(X, y)
z <- u$betahat / u$sebetahat
n <- nrow(X)
R <- cor(X)
rm(X)

if (length(args) > 0) {
  dir.create(args[1], recursive = TRUE, showWarnings = FALSE)
  con <- file(file.path(args[1], "R.f64"), "wb")
  for (j in seq_len(ncol(R))) writeBin(R[, j], con, size = 8L, endian = "little")
  close(con)
  writeBin(as.vector(z), file.path(args[1], "z.f64"), size = 8L, endian = "little")
  writeLines(as.character(n), file.path(args[1], "n.txt"))
  quit(save = "no")
}

fit_once <- function() {
  suppressWarnings(suppressMessages(susie_rss_lambda(z, R, n = n, lambda = "estimate", L = 10)))
}
invisible(fit_once())
elapsed <- system.time(fit <- fit_once())[["elapsed"]]
eigen_elapsed <- system.time(e <- eigen(R, symmetric = TRUE))[["elapsed"]]
status <- readLines("/proc/self/status")
peak_kb <- as.numeric(gsub("[^0-9]", "", grep("^VmHWM:", status, value = TRUE)))
cat(sprintf("oracle_seconds %.4f\n", elapsed))
cat(sprintf("oracle_eigen_seconds %.4f\n", eigen_elapsed))
cat(sprintf("oracle_niter %d\n", fit$niter))
cat(sprintf("oracle_elbo %.17g\n", fit$elbo[length(fit$elbo)]))
cat(sprintf("oracle_peak_kb %.0f\n", peak_kb))
