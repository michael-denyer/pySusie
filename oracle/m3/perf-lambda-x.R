# One round of PR9h's perf probe on the oracle side: susie_rss_lambda(z, X = X, n = 574, L = 10,
# lambda = "estimate") on N3finemapping, with z from univariate_regression(X, Y[, 1]), the call of
# the lambda_x probe in oracle/probes/pr9-baselines.R. The fit takes seconds, so the round times one
# fit after one untimed fit, which lets the byte compiler run. It prints the iteration count and
# final objective, so the caller can check both sides did the same work, the process's peak
# resident memory after the fits, and the median of three calls of the svd step alone,
# svd(standardize_X(X), nu = 0), as eigen_from_X makes it.
#
#   Rscript oracle/m3/perf-lambda-x.R              one round
#   Rscript oracle/m3/perf-lambda-x.R <dump-dir>   write z, X, standardize_X(X) and their sizes
suppressPackageStartupMessages(library(susieR))
args <- commandArgs(trailingOnly = TRUE)
data(N3finemapping, package = "susieR")
X <- N3finemapping$X
u <- univariate_regression(X, N3finemapping$Y[, 1])
z <- u$betahat / u$sebetahat
n <- nrow(X)

if (length(args) > 0) {
  dir.create(args[1], recursive = TRUE, showWarnings = FALSE)
  writeBin(as.vector(z), file.path(args[1], "z.f64"), size = 8L, endian = "little")
  writeBin(as.vector(X), file.path(args[1], "X.f64"), size = 8L, endian = "little")
  writeBin(as.vector(susieR:::standardize_X(X)), file.path(args[1], "Xs.f64"), size = 8L,
           endian = "little")
  writeLines(format(c(nrow(X), ncol(X), n)), file.path(args[1], "dims.txt"))
  quit(save = "no")
}

fit_once <- function() {
  suppressWarnings(suppressMessages(susie_rss_lambda(z = z, X = X, n = n, L = 10,
                                                     lambda = "estimate")))
}
invisible(fit_once())
elapsed <- system.time(fit <- fit_once())[["elapsed"]]
status <- readLines("/proc/self/status")
peak_kb <- as.numeric(gsub("[^0-9]", "", grep("^VmHWM:", status, value = TRUE)))
Xs <- susieR:::standardize_X(X)
svd_seconds <- median(replicate(3, system.time(svd(Xs, nu = 0))[["elapsed"]]))
cat(sprintf("oracle_seconds %.4f\n", elapsed))
cat(sprintf("oracle_niter %d\n", fit$niter))
cat(sprintf("oracle_elbo %.17g\n", fit$elbo[length(fit$elbo)]))
cat(sprintf("oracle_peak_kb %.0f\n", peak_kb))
cat(sprintf("oracle_svd_seconds %.4f\n", svd_seconds))
