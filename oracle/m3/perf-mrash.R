# One round of PR9k's perf probe on the oracle side, on N3finemapping: mr.ash(X, y), or
# mr.ash.rss on the univariate summary statistics at tol = 1e-4, timed after one untimed fit so
# the byte compiler has run. Prints the wall time, the iteration count and the last objective
# (so the caller can check both sides did the same work) and the process's peak resident memory.
#
#   Rscript oracle/m3/perf-mrash.R mr.ash | mr.ash.rss   one round
#   Rscript oracle/m3/perf-mrash.R dump <dir>            write the inputs for the Python side
suppressPackageStartupMessages(library(susieR))
args <- commandArgs(trailingOnly = TRUE)
data(N3finemapping, package = "susieR")
X <- N3finemapping$X
y <- N3finemapping$Y[, 1]
n <- nrow(X)

if (args[1] == "dump") {
  u <- univariate_regression(X, y)
  dir.create(args[2], recursive = TRUE, showWarnings = FALSE)
  put <- function(name, v) writeBin(as.double(v), file.path(args[2], name), size = 8L, endian = "little")
  put("X.f64", X)
  put("y.f64", y)
  put("bhat.f64", u$betahat)
  put("shat.f64", u$sebetahat)
  put("R.f64", cor(X))
  put("var_y.f64", var(y))
  writeLines(as.character(n), file.path(args[2], "n.txt"))
  quit(save = "no")
}

if (args[1] == "mr.ash") {
  fit_once <- function() suppressWarnings(mr.ash(X, y, verbose = FALSE))
} else {
  u <- univariate_regression(X, y)
  R <- cor(X)
  fit_once <- function() {
    mr.ash.rss(bhat = u$betahat, shat = u$sebetahat, R = R, var_y = var(y), n = n,
               s0 = (2^((0:24) / 25) - 1)^2 * n / (n - 1), w0 = rep(1 / 25, 25), tol = 1e-4,
               max_iter = 1000)
  }
}
invisible(fit_once())
elapsed <- system.time(fit <- fit_once())[["elapsed"]]
status <- readLines("/proc/self/status")
peak_kb <- as.numeric(gsub("[^0-9]", "", grep("^VmHWM:", status, value = TRUE)))
cat(sprintf("oracle_seconds %.4f\n", elapsed))
cat(sprintf("oracle_niter %d\n", as.integer(fit$iter)))
cat(sprintf("oracle_objective %.17g\n", fit$varobj[length(fit$varobj)]))
cat(sprintf("oracle_peak_kb %.0f\n", peak_kb))
