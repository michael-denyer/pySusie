# mixsqp on the full likelihood matrix, step by step, for the kriging fixtures.
#
#   oracle/run.sh oracle/m2b/mixsqp_full_l.R
#
# For each kriging fixture under tests/fixtures/m2b/diagnostics, reruns the fixture's call with
# its seed and captures the log-likelihood matrix kriging_rss() passes to mixsqp(). Three
# synthetic matrices join them: one whose components have disjoint supports; one with an
# all-zero column and few enough entries that Armadillo forms the Hessian with its own dots; and
# the first 8 columns of k-fr-quiet's with 4 all-zero columns between them, where the active-set
# limit, min(20, m + 1) for the m columns before the zero ones are dropped, binds only if m
# counts them.
# It then runs mixsqp() on each matrix with control = list(tol.svd = 0), which keeps mixsqp on
# the matrix itself (no truncated SVD and no random stream), and writes one golden case per
# matrix to out/mixsqp/<case>, which tests/fixtures/m2b/mixsqp holds: the input matrix, the
# weights and the progress table, plus the weights after the EM warm-up and after one SQP
# iteration with 1 and with 20 active-set iterations, taken from mixsqp's own compiled routines
# as mixsqp() calls them.
suppressPackageStartupMessages(library(susieR))
source("oracle/R/golden.R")

fixtures <- "tests/fixtures/m2b/diagnostics"
kriging <- c("fuzz-20261211-f00086", "k-fr", "k-fr-quiet", "k-mm-allele-clean", "k-mm-allele-flip")
call <- "mixsqp(L, log = TRUE, control = list(tol.svd = 0, verbose = FALSE))"
read_leaf <- function(dir, leaf) {
  what <- if (leaf$kind == "f64") "double" else "integer"
  n <- prod(unlist(leaf$shape))
  readBin(file.path(dir, leaf$file), what = what, n = n, size = if (what == "double") 8 else 4,
          endian = "little")
}

imports <- parent.env(asNamespace("susieR"))
mixsqp_installed <- mixsqp::mixsqp
captured <- NULL
unlockBinding("mixsqp", imports)
assign("mixsqp", function(L, log = FALSE, control = list()) {
  captured <<- L
  mixsqp_installed(L, log = log, control = control)
}, envir = imports)

# mixsqp()'s preparation of the problem for log = TRUE and its default controls, as
# R/mixsqp.R 0.3-54 does it before calling the compiled code.
prepare <- function(A) {
  L <- mixsqp:::normalize.loglikelihoods(A)
  m0 <- ncol(L)
  w <- mixsqp:::verify.weights(L, rep(1, nrow(L)))
  x0 <- mixsqp:::verify.estimate(rep(1, m0), L)
  nonzero <- which(apply(L, 2, max) > 0)
  if (length(nonzero) < m0) {
    L <- L[, nonzero]
    x0 <- x0[nonzero]
    x0 <- x0 / sum(x0)
  }
  list(L = L, w = w, x0 = x0, z = rep(0, nrow(L)), eps = rep(1e-8 - min(0, min(L)), nrow(L)),
       activeset = min(20, m0 + 1), U = matrix(0, nrow(L), 1), V = matrix(0, ncol(L), 1))
}

sqp <- function(p, x, maxiter, activeset) {
  mixsqp:::mixsqp_rcpp(p$L, p$U, p$V, p$w, p$z, x, FALSE, TRUE, 1e-8, 1e-10, 1e-8, 1e-14, 0.01,
                       0.75, 1e-8, 10, p$eps, maxiter, activeset, FALSE)
}

capture <- function(case) {
  dir <- file.path(fixtures, case)
  man <- jsonlite::fromJSON(file.path(dir, "manifest.json"), simplifyVector = FALSE)
  inputs <- lapply(man$inputs$items, read_leaf, dir = dir)
  p <- length(inputs[[1]])
  set.seed(man$seed)
  captured <<- NULL
  invisible(suppressMessages(suppressWarnings(
    kriging_rss(z = inputs[[1]], R = matrix(inputs[[2]], p, p), n = inputs[[3]]))))
  list(A = captured, seed = man$seed)
}

disjoint <- matrix(-Inf, 10, 2)
disjoint[1:7, 1] <- 0
disjoint[8:10, 2] <- 0
zero_column <- outer(sin(0:7 * 0.37) * 3, 0.5 * 1.6^(0:5),
                     function(x, sd) -0.5 * (x / sd)^2 - log(sd))
zero_column[, 4] <- -Inf

matrices <- lapply(setNames(kriging, kriging), capture)
interleaved <- matrix(-Inf, nrow(matrices[["k-fr-quiet"]]$A), 12)
interleaved[, c(1, 2, 4, 5, 7, 8, 10, 11)] <- matrices[["k-fr-quiet"]]$A[, 1:8]
matrices <- c(matrices,
              list("synthetic-disjoint" = list(A = disjoint, seed = NULL),
                   "synthetic-zero-column" = list(A = zero_column, seed = NULL),
                   "k-fr-quiet-zero-columns" = list(A = interleaved, seed = NULL)))

for (case in names(matrices)) {
  A <- matrices[[case]]$A
  pr <- prepare(A)
  em <- mixsqp:::run.mixem.updates(pr$L, pr$w, pr$x0, pr$z, 10, pr$eps, 1e-8, FALSE)
  one <- sqp(pr, em$x, 1L, 1L)
  twenty <- sqp(pr, em$x, 1L, 20L)
  full <- sqp(pr, em$x, 1000L, pr$activeset)
  fit <- suppressWarnings(mixsqp_installed(A, log = TRUE,
                                           control = list(tol.svd = 0, verbose = FALSE)))
  # The steps above are the ones mixsqp() takes.
  stopifnot(identical(fit$progress$objective[-(1:10)], drop(full$objective)),
            identical(fit$x[fit$x > 0], (drop(full$x) / sum(full$x))[drop(full$x) > 0]))

  progress <- lapply(as.list(fit$progress), as.double)
  output <- list(x = unname(fit$x), status = fit$status, progress = progress,
                 em_x = em$x, sqp1_activeset1_x = drop(one$x), sqp1_activeset20_x = drop(twenty$x))
  write_golden_case(file.path("out", "mixsqp", case), case, call, list(L = A), output,
                    seed = matrices[[case]]$seed)
  message(sprintf("%s: %d by %d, %d SQP iterations, %d non-zero weights, %s", case, nrow(A),
                  ncol(A), length(full$objective), sum(fit$x > 0), fit$status))
}
