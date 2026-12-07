# One round of PR4's perf probe on the oracle side: susie_rss(z, R, n, L = 10), timed after one
# untimed fit so the byte compiler has run. Prints the wall time, the iteration count and final
# ELBO (so the caller can check both sides did the same work) and the process's peak resident
# memory.
#
#   Rscript oracle/sumstats/perf.R <N3finemapping|sim5000>              one round
#   Rscript oracle/sumstats/perf.R <N3finemapping|sim5000> <dump-dir>   write z, R and n for the
#                                                                       Rust bench instead
#
# N3finemapping is 574 by 1001 with z from univariate_regression. sim5000 is a seeded 600 by 5000
# design in blocks of 20 correlated columns with three effects, and z from the marginal
# correlations.
suppressPackageStartupMessages(library(susieR))
args <- commandArgs(trailingOnly = TRUE)
if (!length(args)) stop("usage: oracle/sumstats/perf.R <N3finemapping|sim5000> [dump-dir]")
if (args[1] == "N3finemapping") {
  data(N3finemapping, package = "susieR")
  X <- N3finemapping$X
  y <- N3finemapping$Y[, 1]
  u <- univariate_regression(X, y)
  z <- u$betahat / u$sebetahat
} else if (args[1] == "sim5000") {
  set.seed(1)
  n <- 600
  p <- 5000
  block <- (seq_len(p) - 1L) %/% 20L + 1L
  X <- sqrt(0.6) * matrix(rnorm(n * max(block)), n, max(block))[, block] +
    sqrt(0.4) * matrix(rnorm(n * p), n, p)
  beta <- numeric(p)
  beta[c(300, 2100, 4400)] <- c(0.5, -0.4, 0.3)
  y <- drop(X %*% beta) + rnorm(n)
  r <- drop(cor(X, y))
  z <- r * sqrt((n - 2) / (1 - r^2))
} else {
  stop("unknown dataset ", args[1])
}
n <- nrow(X)
R <- cor(X)
rm(X)

if (length(args) > 1) {
  dir.create(args[2], recursive = TRUE, showWarnings = FALSE)
  con <- file(file.path(args[2], "R.f64"), "wb")
  for (j in seq_len(ncol(R))) writeBin(R[, j], con, size = 8L, endian = "little")
  close(con)
  writeBin(as.vector(z), file.path(args[2], "z.f64"), size = 8L, endian = "little")
  writeLines(as.character(n), file.path(args[2], "n.txt"))
  quit(save = "no")
}

fit_once <- function() suppressMessages(susie_rss(z, R, n = n, L = 10))
invisible(fit_once())
elapsed <- system.time(fit <- fit_once())[["elapsed"]]
# Linux only; on macOS oracle/macos/perf.sh reads the peak from /usr/bin/time instead.
peak_kb <- if (file.exists("/proc/self/status")) {
  as.numeric(gsub("[^0-9]", "", grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE)))
} else NA
cat(sprintf("oracle_seconds %.4f\n", elapsed))
cat(sprintf("oracle_niter %d\n", fit$niter))
cat(sprintf("oracle_elbo %.17g\n", fit$elbo[length(fit$elbo)]))
cat(sprintf("oracle_peak_kb %.0f\n", peak_kb))
