# One round of PR9g's perf probe on the oracle side: susie(X, y) on a sparse dgCMatrix, timed
# after one untimed fit so the byte compiler has run. Prints the wall time, the iteration count
# and final objective (so the caller can check both sides did the same work) and the process's
# peak resident memory.
#
#   Rscript oracle/m3/perf-sparse.R <design>              one round
#   Rscript oracle/m3/perf-sparse.R <design> <dump-dir>   write X's slots and y for Python
#
# <design> is "vignette", the 1000 by 1000 design with 99% zeros of sparse_susie_eval.Rmd, or
# "large", 10000 by 5000 with 99.5% zeros, whose dense copy is 400 MB.
suppressPackageStartupMessages(library(susieR))
args <- commandArgs(trailingOnly = TRUE)
set.seed(1)
if (args[1] == "vignette") {
  n <- 1000; p <- 1000
  beta <- rep(0, p); beta[c(1, 300, 400, 1000)] <- 10
  X <- matrix(rbinom(n * p, 1, 0.01), n, p)
  y <- as.vector(X %*% beta + rnorm(n))
  X <- Matrix::Matrix(X, sparse = TRUE)
} else if (args[1] == "large") {
  # Built from triplets, so no dense copy is ever made here.
  n <- 10000; p <- 5000
  nnz <- round(n * p * 0.005)
  cell <- sort(sample.int(n * p, nnz))
  X <- Matrix::sparseMatrix(i = (cell - 1) %% n + 1, j = (cell - 1) %/% n + 1,
                            x = sample(c(1, 2), nnz, replace = TRUE, prob = c(0.8, 0.2)),
                            dims = c(n, p))
  beta <- rep(0, p); beta[c(10, 2000, 4500)] <- 2
  y <- as.vector(X %*% beta) + rnorm(n)
} else {
  stop("design is vignette or large")
}

if (length(args) > 1) {
  dir.create(args[2], recursive = TRUE, showWarnings = FALSE)
  writeBin(X@p, file.path(args[2], "p.i32"), size = 4L, endian = "little")
  writeBin(X@i, file.path(args[2], "i.i32"), size = 4L, endian = "little")
  writeBin(X@x, file.path(args[2], "x.f64"), size = 8L, endian = "little")
  writeBin(y, file.path(args[2], "y.f64"), size = 8L, endian = "little")
  writeLines(as.character(dim(X)), file.path(args[2], "dim.txt"))
  quit(save = "no")
}

fit_once <- function() suppressWarnings(suppressMessages(susie(X, y)))
invisible(fit_once())
elapsed <- system.time(fit <- fit_once())[["elapsed"]]
status <- readLines("/proc/self/status")
peak_kb <- as.numeric(gsub("[^0-9]", "", grep("^VmHWM:", status, value = TRUE)))
cat(sprintf("oracle_seconds %.4f\n", elapsed))
cat(sprintf("oracle_niter %d\n", fit$niter))
cat(sprintf("oracle_elbo %.17g\n", fit$elbo[length(fit$elbo)]))
cat(sprintf("oracle_peak_kb %.0f\n", peak_kb))
