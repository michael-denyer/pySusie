# Captures mixsqp 0.3-54's tsvd(X, tol) on the oracle, with R's random-number state before and
# after each call, as raw little-endian binary for crates/susie-core/tests/tsvd.rs.
#
#   SUSIE_ORACLE_OUT=<dir> oracle/run.sh oracle/m2b/tsvd_capture.R <case> [<case> ...]
#   SUSIE_ORACLE_OUT=<dir> oracle/run.sh oracle/m2b/tsvd_capture.R --synthetic
#
# A <case> names a directory under tests/fixtures/m2b/diagnostics holding z (f64), R (f64) and
# n (i32) as v0001.f64, v0002.f64 and v0003.i32, and a manifest whose "seed" the fixture was
# generated under. The script runs kriging_rss on it under that seed, with mixsqp's tsvd
# replaced by a wrapper that records every call, so X is the matrix mixsqp hands tsvd after it
# normalizes the likelihoods and drops all-zero columns.
#
# --synthetic instead calls tsvd directly on small random matrices: one that is low rank, one
# whose rank-1 tiny problem keeps columns 1:2, and two on which irlba warns, so tsvd returns NULL.
#
# Layout, per call out/<case>/c<k>/: x.f64 (column-major), dim.i32 (nrow, ncol), tol.f64,
# seed_before.i32, seed_after.i32, and either rank.i32 with u.f64 and v.f64 (U and V of the
# result, nrow by rank and ncol by rank) or rank.i32 holding -1 when tsvd returned NULL.
suppressPackageStartupMessages(library(susieR))

stopifnot(packageVersion("irlba") == "2.3.7", packageVersion("mixsqp") == "0.3.54")

fixtures <- "tests/fixtures/m2b/diagnostics"
args <- commandArgs(trailingOnly = TRUE)

wr <- function(x, path, int = FALSE) {
  if (int) {
    writeBin(as.integer(x), path, size = 4L, endian = "little")
  } else {
    writeBin(as.double(x), path, size = 8L, endian = "little")
  }
}

rd <- function(path, n, int = FALSE) {
  readBin(path, what = if (int) "integer" else "double", n = n,
          size = if (int) 4L else 8L, endian = "little")
}

rng_state <- function() get(".Random.seed", envir = globalenv())

ns <- asNamespace("mixsqp")
tsvd_orig <- get("tsvd", envir = ns)
state <- new.env()

capture <- function(X, tol) {
  state$k <- state$k + 1L
  dir <- file.path(state$dir, sprintf("c%d", state$k))
  dir.create(dir, recursive = TRUE)
  wr(X, file.path(dir, "x.f64"))
  wr(dim(X), file.path(dir, "dim.i32"), int = TRUE)
  wr(tol, file.path(dir, "tol.f64"))
  wr(rng_state(), file.path(dir, "seed_before.i32"), int = TRUE)
  out <- tsvd_orig(X, tol)
  wr(rng_state(), file.path(dir, "seed_after.i32"), int = TRUE)
  if (is.null(out)) {
    wr(-1L, file.path(dir, "rank.i32"), int = TRUE)
  } else {
    wr(ncol(out$U), file.path(dir, "rank.i32"), int = TRUE)
    wr(out$U, file.path(dir, "u.f64"))
    wr(out$V, file.path(dir, "v.f64"))
  }
  out
}

start_case <- function(name) {
  state$dir <- file.path("out", name)
  state$k <- 0L
  dir.create(state$dir, recursive = TRUE)
}

if (identical(args, "--synthetic")) {
  synthetic <- function(name, X, seed) {
    start_case(name)
    set.seed(seed)
    out <- capture(X, 1e-6)
    message(sprintf("%s: %s", name, if (is.null(out)) "NULL" else ncol(out$U)))
  }
  set.seed(21)
  low_rank <- tcrossprod(matrix(runif(50 * 3), 50, 3), matrix(runif(20 * 3), 20, 3)) +
    matrix(runif(50 * 20), 50, 20) * 1e-9
  set.seed(22)
  rank1_five <- outer(runif(30), runif(5))
  set.seed(23)
  full_five <- matrix(runif(30 * 5), 30, 5)
  set.seed(24)
  full_six <- matrix(runif(30 * 6), 30, 6)
  synthetic("s-low-rank", low_rank, 201L)
  synthetic("s-rank1-five-columns", rank1_five, 202L)
  synthetic("s-null-five-columns", full_five, 203L)
  synthetic("s-null-six-columns", full_six, 204L)
} else {
  unlockBinding("tsvd", ns)
  assign("tsvd", capture, envir = ns)
  for (case in args) {
    src <- file.path(fixtures, case)
    manifest <- readLines(file.path(src, "manifest.json"))
    seed <- as.integer(sub('.*"seed": *([0-9-]+).*', "\\1",
                           grep('"seed":', manifest, value = TRUE)[1]))
    p <- as.integer(file.size(file.path(src, "v0001.f64")) / 8)
    z <- rd(file.path(src, "v0001.f64"), p)
    R <- matrix(rd(file.path(src, "v0002.f64"), p * p), p, p)
    n <- rd(file.path(src, "v0003.i32"), 1L, int = TRUE)
    start_case(case)
    set.seed(seed)
    kriging_rss(z = z, R = R, n = n)
    message(sprintf("%s: seed %d, %d tsvd calls", case, seed, state$k))
  }
}
