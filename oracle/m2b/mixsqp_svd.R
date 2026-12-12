# mixsqp with its default truncated SVD, step by step, for the kriging cases.
#
#   oracle/run.sh oracle/m2b/mixsqp_svd.R
#
# kriging_rss() calls mixsqp(L, log = TRUE, control = list(verbose = FALSE)). With the default
# tol.svd, mixsqp() hands L to tsvd() when L keeps more than four columns, and when the factors U
# and V have lower rank than L, it runs on tcrossprod(U, V) and the factors. For each kriging case
# of oracle/m2b/kriging_case.R, this reruns the case under its seed with mixsqp's tsvd wrapped to
# keep what it returned, and captures the matrix kriging_rss() passes to mixsqp() and that call's
# result. It then replays the call's steps on the same factors with mixsqp's own compiled routines,
# checks that they reproduce the call's weights and progress table, and writes one golden case per
# matrix to out/mixsqp-svd/<case>, which tests/fixtures/m2b/mixsqp-svd holds:
#   rank      columns of U and V, -1 when tsvd returned NULL, -2 when mixsqp did not call it
#   use_svd   whether mixsqp ran on the factors
#   U, V      what tsvd returned, or NULL
#   e         the safeguard eps - min(0, min(L)), with L = tcrossprod(U, V) on the factors
#   em_x      the weights after the 10 EM steps
#   sqp_x     the weights after each SQP iteration, one column per iteration
#   x, status, progress   the call's weights, status and progress table
suppressPackageStartupMessages(library(susieR))
source("oracle/m2b/kriging_case.R")

call <- "mixsqp(L, log = TRUE, control = list(verbose = FALSE))"

imports <- parent.env(asNamespace("susieR"))
mixsqp_installed <- mixsqp::mixsqp
ns <- asNamespace("mixsqp")
tsvd_installed <- get("tsvd", envir = ns)
state <- new.env()

unlockBinding("mixsqp", imports)
assign("mixsqp", function(L, log = FALSE, control = list()) {
  stopifnot(is.null(state$A))
  state$A <- L
  state$fit <- mixsqp_installed(L, log = log, control = control)
  state$fit
}, envir = imports)
unlockBinding("tsvd", ns)
assign("tsvd", function(X, tol) {
  stopifnot(!state$tsvd_called)
  state$tsvd_called <- TRUE
  state$tsvd <- tsvd_installed(X, tol)
  state$tsvd
}, envir = ns)

# mixsqp()'s preparation of the problem for log = TRUE and its default controls, as
# R/mixsqp.R 0.3-54 does it before the SVD.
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
  list(L = L, w = w, x0 = x0, z = rep(0, nrow(L)), activeset = min(20, m0 + 1))
}

for (case in kriging_case_ids) {
  state$A <- NULL
  state$tsvd_called <- FALSE
  state$tsvd <- NULL
  res <- suppressMessages(suppressWarnings(run_kriging_case(case)))
  A <- state$A
  fit <- state$fit
  pr <- prepare(A)
  n <- nrow(pr$L)
  m <- ncol(pr$L)
  stopifnot(state$tsvd_called == (m > 4))
  rank <- if (!state$tsvd_called) -2L else if (is.null(state$tsvd)) -1L else ncol(state$tsvd$U)
  use_svd <- rank > 0L && rank < m
  if (use_svd) {
    U <- state$tsvd$U
    V <- state$tsvd$V
    L <- tcrossprod(U, V)
    eps <- 1e-8 - min(0, min(tcrossprod(U, V)))
  } else {
    U <- matrix(0, n, 1)
    V <- matrix(0, m, 1)
    L <- pr$L
    eps <- 1e-8 - min(0, min(L))
  }
  e <- rep(eps, n)
  em <- mixsqp:::run.mixem.updates(L, pr$w, pr$x0, pr$z, 10, e, 1e-8, FALSE)
  sqp <- function(maxiter) {
    mixsqp:::mixsqp_rcpp(L, U, V, pr$w, pr$z, em$x, use_svd, TRUE, 1e-8, 1e-10, 1e-8, 1e-14,
                         0.01, 0.75, 1e-8, 10, e, maxiter, pr$activeset, FALSE)
  }
  full <- sqp(1000L)
  iters <- length(full$objective)
  sqp_x <- vapply(seq_len(iters), function(k) drop(sqp(k)$x), numeric(m))
  # The steps above are the ones the call took.
  stopifnot(identical(fit$progress$objective[1:10], em$progress$objective),
            identical(fit$progress$objective[-(1:10)], drop(full$objective)),
            identical(fit$x[fit$x > 0], (drop(full$x) / sum(full$x))[drop(full$x) > 0]),
            identical(sqp_x[, iters], drop(full$x)))

  output <- list(x = unname(fit$x), status = fit$status,
                 progress = lapply(as.list(fit$progress), as.double), rank = rank,
                 use_svd = use_svd, U = if (rank > 0L) unname(state$tsvd$U),
                 V = if (rank > 0L) unname(state$tsvd$V), e = eps, em_x = em$x, sqp_x = sqp_x)
  write_golden_case(file.path("out", "mixsqp-svd", case), case, call, list(L = A), output,
                    seed = res$seed)
  message(sprintf("%s: %d by %d, tsvd rank %d, %s, %d SQP iterations, %s", case, nrow(A),
                  ncol(A), rank, if (use_svd) "on the factors" else "on L", iters, fit$status))
}
