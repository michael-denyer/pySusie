# Captures irlba 2.3.7 calls on the oracle, with R's random-number state before and after each
# call, as raw little-endian binary for crates/susie-core/tests/irlba.rs.
#
#   SUSIE_ORACLE_OUT=<dir> oracle/run.sh oracle/m2b/irlba_capture.R <case> [<case> ...]
#   SUSIE_ORACLE_OUT=<dir> oracle/run.sh oracle/m2b/irlba_capture.R --synthetic
#
# A <case> names a directory under tests/fixtures/m2b/diagnostics holding z (f64), R (f64) and
# n (i32) as v0001.f64, v0002.f64 and v0003.i32, and a manifest whose "seed" the fixture was
# generated under. The script runs kriging_rss on it under that seed, with mixsqp's imported
# irlba replaced by a wrapper that records every call tsvd makes.
#
# --synthetic instead calls irlba(X, nv, tol, svtol) directly on small random matrices chosen to
# reach each branch: base svd for min(m, n) < 6, the clamp of work to min(m, n), the invariant
# subspace draws, and each warning. It also writes eps2.f64, the bits of eps^(4/5), and under
# out/rnorm/ the draws of set.seed(s); rnorm(n) with the state after them.
#
# Layout, per case directory out/<case>/: a.f64 (the matrix, column-major) and dim.i32 (nrow,
# ncol), then per call c<k>/: args.f64 (nv, tol, svtol), seed_before.i32, and either the result
# (d.f64, u.f64, v.f64, iter_mprod.i32, seed_after.i32) or condition.txt with the first message
# R signalled and seed_after.i32 at that moment. For fixtures, logLR.f64 is kriging's output.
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

irlba_orig <- irlba::irlba
state <- new.env()

# Records one call into state$dir. The first warning or error is written with the RNG state at
# that moment and re-signalled, so tsvd's tryCatch sees it as before.
capture <- function(A, nv, tol, svtol) {
  if (is.null(state$a)) {
    state$a <- A
    wr(A, file.path(state$dir, "a.f64"))
    wr(dim(A), file.path(state$dir, "dim.i32"), int = TRUE)
  }
  stopifnot(identical(A, state$a))
  state$k <- state$k + 1L
  dir <- file.path(state$dir, sprintf("c%d", state$k))
  dir.create(dir, recursive = TRUE)
  wr(c(nv, tol, svtol), file.path(dir, "args.f64"))
  wr(rng_state(), file.path(dir, "seed_before.i32"), int = TRUE)
  first <- function(cond) {
    if (!file.exists(file.path(dir, "condition.txt"))) {
      writeLines(conditionMessage(cond), file.path(dir, "condition.txt"))
      wr(rng_state(), file.path(dir, "seed_after.i32"), int = TRUE)
    }
  }
  ans <- withCallingHandlers(irlba_orig(A, nv, tol = tol, svtol = svtol),
                             warning = first, error = first)
  if (!file.exists(file.path(dir, "condition.txt"))) {
    wr(ans$d, file.path(dir, "d.f64"))
    wr(ans$u, file.path(dir, "u.f64"))
    wr(ans$v, file.path(dir, "v.f64"))
    wr(c(ans$iter, ans$mprod), file.path(dir, "iter_mprod.i32"), int = TRUE)
    wr(rng_state(), file.path(dir, "seed_after.i32"), int = TRUE)
  }
  ans
}

start_case <- function(name) {
  state$dir <- file.path("out", name)
  state$k <- 0L
  state$a <- NULL
  dir.create(state$dir, recursive = TRUE)
}

if (identical(args, "--synthetic")) {
  eps2 <- .Machine$double.eps^(4 / 5)
  wr(eps2, "out/eps2.f64")
  quietly <- function(expr) tryCatch(withCallingHandlers(expr, warning = function(w)
    invokeRestart("muffleWarning")), error = function(e) NULL)
  synthetic <- function(name, A, calls, seed) {
    start_case(name)
    set.seed(seed)
    for (call in calls) quietly(capture(A, call$nv, call$tol, call$svtol))
    message(sprintf("%s: %d calls", name, state$k))
  }
  set.seed(11)
  full <- matrix(runif(40 * 12), 40, 12)
  set.seed(12)
  rank1 <- outer(runif(30), runif(9))
  set.seed(13)
  narrow <- matrix(runif(20 * 8), 20, 8)
  set.seed(14)
  five <- matrix(runif(30 * 5), 30, 5)
  std <- function(nv, tol = 1, svtol = 1e-8) list(nv = nv, tol = tol, svtol = svtol)
  # Each case's calls run in sequence from its seed, so later calls start where earlier ones
  # left the stream.
  synthetic("s-full", full, list(std(2), std(4), std(5, svtol = 1e-12)), 101L)
  synthetic("s-narrow-work", narrow, list(std(2), std(3)), 102L)
  synthetic("s-rank1-invariant", rank1, list(std(2), std(2, tol = 1e-17)), 103L)
  synthetic("s-five-columns", five, list(std(2), std(4)), 104L)
  synthetic("s-not-converged", full, list(std(2, svtol = 0)), 105L)
  synthetic("s-null-space", full * 1e-20, list(std(2)), 106L)
  synthetic("s-too-many", narrow, list(std(8)), 107L)
  # The start vector alone: set.seed(s); rnorm(n), and the state after it.
  dir.create("out/rnorm")
  for (s in c(1L, 1911057921L, -7L)) {
    for (n in c(41L, 84L, 500L)) {
      set.seed(s)
      wr(rnorm(n), sprintf("out/rnorm/s%d-n%d.f64", s, n))
      wr(rng_state(), sprintf("out/rnorm/s%d-n%d.seed.i32", s, n), int = TRUE)
    }
  }
} else {
  imports <- parent.env(asNamespace("mixsqp"))
  unlockBinding("irlba", imports)
  assign("irlba", function(A, nv, tol, svtol) capture(A, nv, tol, svtol), envir = imports)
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
    res <- kriging_rss(z = z, R = R, n = n)$conditional_dist
    wr(res$logLR, file.path(state$dir, "logLR.f64"))
    message(sprintf("%s: seed %d, %d irlba calls", case, seed, state$k))
  }
}
