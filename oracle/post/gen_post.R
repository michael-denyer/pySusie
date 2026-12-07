# Writes PR5 golden cases in format v1 (docs/golden-format.md) under out/post-<slice>/.
#
#   oracle/run.sh oracle/post/gen_post.R <fixtures|full> [slice ...]
#
# Slices: rfast, pnorm, crafted, fits, sampled. `fixtures` writes the small cases committed under
# tests/fixtures/post/. `full` adds N3finemapping, data_small, simulate_regression seeds 1 to 20 and
# purity sampling seeds 1 to 50, for corpus/post/, which is generated and never committed.
#
# A fit case stores the fitted arrays and the X, Xcorr or XtX that susie_get_cs saw inside the fit
# as `inputs`. Its `output` holds the fit's own `sets` and `pip`, and one entry per getter call:
# the function, the arguments passed explicitly (every other argument takes its R default), the
# returned value, the error text or NULL, and every message and warning in order. Each call that
# can sample sets its seed first, so the Rust side replays the draws.
source("oracle/R/golden.R")
suppressPackageStartupMessages(library(susieR))
source(file.path(oracle_susier_src, "tests/testthat/helper_testthat.R"))

args <- commandArgs(trailingOnly = TRUE)
mode <- if (length(args)) args[[1]] else "fixtures"
stopifnot(mode %in% c("fixtures", "full"))
slices <- if (length(args) > 1) args[-1] else c("rfast", "pnorm", "crafted", "fits", "sampled")
full <- mode == "full"

write_case <- function(slice, id, call, inputs, output, seed = NULL) {
  write_golden_case(file.path("out", paste0("post-", slice), id), id, call, inputs, output,
                    seed = seed)
}

# Evaluates expr and keeps its value, its error message and every message and warning in order.
capture <- function(expr) {
  cls <- character()
  txt <- character()
  err <- NULL
  value <- tryCatch(withCallingHandlers(expr,
    message = function(m) {
      cls <<- c(cls, "message"); txt <<- c(txt, conditionMessage(m)); invokeRestart("muffleMessage")
    },
    warning = function(w) {
      cls <<- c(cls, "warning"); txt <<- c(txt, conditionMessage(w)); invokeRestart("muffleWarning")
    }),
    error = function(e) { err <<- conditionMessage(e); NULL })
  list(value = value, error = err, messages = list(class = cls, text = txt))
}

# One getter call. `args` names what the Rust side must pass; matrices are named by their input.
getter <- function(fn, args, expr, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  c(list(fn = fn, args = c(args, list(seed = seed))), capture(expr))
}

# ---------------------------------------------------------------------------------------------
# rfast: Rfast::colmeans, rowsums, cora, upper_tri, med and is.symmetric, and susieR's safe_cor
# and safe_cov2cor, on random matrices.

gen_rfast <- function() {
  set.seed(505)
  shapes <- list(c(2, 2), c(3, 3), c(2, 3), c(3, 2), c(5, 4), c(7, 5), c(36, 6), c(37, 5),
                 c(100, 20))
  if (full) shapes <- c(shapes, list(c(574, 30), c(1000, 50), c(47, 200)))
  for (s in shapes) {
    n <- s[1]; p <- s[2]
    x <- matrix(rnorm(n * p, 0.3, 2) * 10^runif(n * p, -3, 3), n, p)
    xc <- x
    xc[, 1] <- 2.5   # constant column: safe_cor's crossprod fallback
    m2 <- (t(x) - Rfast::colmeans(x))^2
    cr <- Rfast::cora(x)
    id <- sprintf("rfast-%dx%d", n, p)
    write_case("rfast", id, "Rfast kernels and safe_cor on x, xc and m2",
               list(x = x, xc = xc, m2 = m2), list(
      colmeans = Rfast::colmeans(x), rowsums = Rfast::rowsums(m2), cora = cr,
      upper_tri = Rfast::upper_tri(cr), safe_cor = susieR:::safe_cor(x),
      safe_cor_const = susieR:::safe_cor(xc), safe_cov2cor = susieR:::safe_cov2cor(crossprod(x)),
      safe_cov2cor_const = susieR:::safe_cov2cor(crossprod(xc - 2.5))))
  }

  # colmeans when the paired sum overflows (Armadillo's running mean) and with Inf or NaN.
  big <- matrix(c(1.7e308, 1.7e308, 1.0, -3, 1.6e308, 1.5e308, 2, 1, Inf, 1, 2, 3, NaN, 1, 2, 3,
                  -Inf, 1.7e308, 1.7e308, 1), 4, 5)
  write_case("rfast", "rfast-colmeans-overflow", "Rfast::colmeans(x)", list(x = big),
             list(colmeans = Rfast::colmeans(big)))

  # med over many short vectors: lengths, then the values concatenated.
  set.seed(506)
  k <- if (full) 20000 else 2000
  lens <- sample(2:12, k, replace = TRUE)
  vals <- lapply(lens, function(len) abs(rnorm(len)) * 10^runif(len, -18, 0))
  write_case("rfast", "rfast-med", "Rfast::med(v) per vector",
             list(lens = as.integer(lens), values = unlist(vals)),
             list(med = vapply(vals, Rfast::med, 0)))

  M <- matrix(rnorm(25), 5, 5)
  S <- crossprod(M)
  one_ulp <- S; one_ulp[2, 4] <- one_ulp[2, 4] * (1 + 2^-52)
  nan_pair <- S; nan_pair[1, 3] <- nan_pair[3, 1] <- NaN
  zeros <- S; zeros[1, 2] <- 0; zeros[2, 1] <- -0
  diag_nan <- S; diag_nan[2, 2] <- NaN
  # Rfast reads x(j, i) as offset j + nrow * i with no row check: a tall matrix compares its
  # leading block, a wide one compares entries of other columns.
  mats <- list(S = S, one_ulp = one_ulp, nan_pair = nan_pair, zeros = zeros, diag_nan = diag_nan,
               M = M, tall = rbind(S, 1), tall_asym = rbind(one_ulp, 1), wide = cbind(S, 1),
               wide_const = matrix(0.5, 5, 6))
  write_case("rfast", "rfast-symmetric", "Rfast::is.symmetric(m) and upper_tri(M)", mats,
             list(is_symmetric = vapply(mats, Rfast::is.symmetric, NA),
                  upper_tri_M = Rfast::upper_tri(M)))
}

# ---------------------------------------------------------------------------------------------
# pnorm: every branch of pnorm_both, both tails, log.p, and the argument checks in pnorm5.

gen_pnorm <- function() {
  set.seed(606)
  step <- if (full) 0.001 else 0.05
  eps <- .Machine$double.eps * 0.5
  b1 <- 0.67448975
  b2 <- sqrt(32)
  edge <- c(NA, NaN, Inf, -Inf, 0, -0, 5e-324, 1e-300, eps, eps * (1 - 2^-53), eps * (1 + 2^-52),
            b1, b1 * (1 - 2^-53), b1 * (1 + 2^-52), b2, b2 * (1 - 2^-53), b2 * (1 + 2^-52),
            8.2924, 8.2924 * (1 - 2^-53), 38.4674, 38.4674 * (1 - 2^-53), 38.4674 * (1 + 2^-52),
            1e170, 1e171, 1.89615038e154, 1e300)
  grid <- c(edge, -edge, seq(-45, 45, by = step), rnorm(if (full) 20000 else 400) * 10^runif(if (full) 20000 else 400, -3, 1.5),
            (round(runif(50, 1, 38) * 16) + 0.5) / 16)
  pairs <- list(c(0, 1), c(1.5, 0.3), c(-2, 2.5), c(0, 1e-300), c(0, 0), c(3, 0), c(0, -1),
                c(0, Inf), c(Inf, 1), c(-Inf, 1), c(NaN, 1), c(NA, 1), c(0, NaN), c(0, NA),
                c(1e308, 1e-10))
  for (k in seq_along(pairs)) {
    mu <- pairs[[k]][1]; s <- pairs[[k]][2]
    id <- sprintf("pnorm-pair%02d", k)
    calls <- list()
    for (lower in c(TRUE, FALSE)) for (lg in c(FALSE, TRUE)) {
      nm <- sprintf("%s_%s", if (lower) "lower" else "upper", if (lg) "log" else "p")
      calls[[nm]] <- capture(pnorm(grid, mu, s, lower.tail = lower, log.p = lg))
    }
    write_case("pnorm", id, "pnorm(q, mean, sd, lower.tail, log.p)", list(q = grid, mean = mu, sd = s),
               calls)
  }
  # The lfsr call shape: q = 0 with vectors of means and sds, including sd = 0, a negative sd,
  # NA and NaN, and q itself non-finite.
  mu <- c(0, 1, -1, 0, 2, NA, NaN, 3, Inf, -Inf, 1e-300, -1e-300)
  sd <- c(1, 0, 0, 0, -1, 1, 1, NaN, 1, 1, 1e-300, 1e-310)
  write_case("pnorm", "pnorm-vectorized", "pnorm(q, mean = mu, sd = sd)",
             list(mu = mu, sd = sd, q = c(0, Inf, -Inf, NaN)), list(
    zero = capture(pnorm(0, mean = mu, sd = sd)),
    inf = capture(pnorm(Inf, mean = mu, sd = sd)),
    neginf = capture(pnorm(-Inf, mean = mu, sd = sd)),
    nan = capture(pnorm(NaN, mean = mu, sd = sd))))
}

# ---------------------------------------------------------------------------------------------
# Fit cases.

# The arrays a fit carries into the getters.
fit_arrays <- function(fit) {
  nm <- c("alpha", "mu", "mu2", "V", "lbf", "null_index", "elbo", "niter", "sigma2", "intercept",
          "X_column_scale_factors", "fitted")
  lapply(setNames(nm, nm), function(k) fit[[k]])
}

# A square matrix too large to store whole keeps only the rows and columns in `keep` (1-based);
# the Rust side fills the rest with +Inf, so any read outside them shows up in a purity sum.
store_square <- function(M, keep) {
  if (is.null(M) || nrow(M) <= 2000) return(M)
  keep <- sort(unique(keep))
  list(n = nrow(M), index = as.integer(keep), block = M[keep, keep, drop = FALSE])
}

# Every variable any effect's set could hold at the given coverages: a superset of what purity reads.
cs_candidates <- function(alpha, coverages) {
  unique(unlist(lapply(coverages, function(cv) which(susieR:::in_CS(alpha, cv) != 0, arr.ind = TRUE)[, 2])))
}

# Runs `expr` (a susie or susie_rss call) after set.seed(seed), recording what susie_get_cs saw.
fit_traced <- function(expr, seed) {
  seen <- new.env()
  assign(".post_seen", seen, envir = .GlobalEnv)
  trace("susie_get_cs", where = asNamespace("susieR"), print = FALSE, tracer = quote({
    s <- .GlobalEnv$.post_seen
    s$X <- if (is.null(X)) NULL else unname(as.matrix(X))
    s$Xcorr <- Xcorr
    s$args <- list(coverage = coverage, min_abs_corr = min_abs_corr,
                   median_abs_corr = median_abs_corr, n_purity = n_purity,
                   check_symmetric = check_symmetric)
    s$rng_untouched <- identical(.GlobalEnv$.Random.seed, .GlobalEnv$.post_seed_state)
  }))
  on.exit(untrace("susie_get_cs", where = asNamespace("susieR")))
  set.seed(seed)
  assign(".post_seed_state", .Random.seed, envir = .GlobalEnv)
  fit <- expr
  list(fit = fit, seen = seen)
}

# `require_sampling` stops unless some set inside the fit is larger than the fit's n_purity, so
# fit$sets drew from set.seed(seed) (D4).
gen_fit_case <- function(id, call, fit_expr, seed, X, R = NULL, newx = NULL,
                         sample_seeds = 1:5, xcorr_calls = TRUE, slice = "fits",
                         require_sampling = FALSE) {
  tr <- fit_traced(fit_expr, seed)
  fit <- tr$fit
  seen <- tr$seen
  sampled_in_fit <- NULL
  if (require_sampling) {
    live <- which(fit$V > 1e-9)
    big <- vapply(live, function(l) sum(susieR:::in_CS_x(fit$alpha[l, ], seen$args$coverage)), 0)
    sampled_in_fit <- any(big > seen$args$n_purity)
    if (!sampled_in_fit) stop(id, ": no set inside the fit exceeds n_purity")
  }
  scaled <- inherits(seen$Xcorr, "scaled_XtX")
  data_xtx <- if (scaled) seen$Xcorr$XtX else NULL
  data_xcorr <- if (scaled) NULL else seen$Xcorr
  rss <- is.null(fit$fitted)
  # Xcorr for the getter calls: the R the RSS fit took, or cor(X) for an individual fit.
  Xcorr <- if (!is.null(R)) R else if (xcorr_calls && ncol(X) <= 2000) cor(X) else NULL

  calls <- list()
  cs <- function(name, corr, ..., seed = NULL) {
    opts <- list(...)
    m <- switch(corr, none = list(), X = list(X = X), Xcorr = list(Xcorr = Xcorr),
                XtX = list(Xcorr = structure(list(XtX = data_xtx), class = "scaled_XtX"),
                           check_symmetric = FALSE))
    calls[[name]] <<- getter("susie_get_cs", c(list(corr = corr), opts),
                             do.call(susie_get_cs, c(list(fit), m, opts)), seed = seed)
  }
  purity_corr <- if (rss) "Xcorr" else "X"
  cs("default", purity_corr, seed = 1)
  for (cv in c(0.5, 0.9, 0.99)) cs(sprintf("coverage_%g", cv), purity_corr, coverage = cv, seed = 1)
  for (mac in c(0, 0.2, 0.8)) cs(sprintf("min_abs_corr_%g", mac), purity_corr, min_abs_corr = mac, seed = 1)
  cs("min_abs_corr_null", purity_corr, min_abs_corr = NULL, seed = 1)
  cs("median_only", purity_corr, min_abs_corr = NULL, median_abs_corr = 0.6, seed = 1)
  cs("min_and_median", purity_corr, median_abs_corr = 0.6, seed = 1)
  cs("squared", purity_corr, squared = TRUE, seed = 1)
  cs("no_dedup", purity_corr, dedup = FALSE, seed = 1)
  cs("no_corr", "none")
  cs("no_corr_coverage_0.5", "none", coverage = 0.5)
  cs("X_all", "X", n_purity = -1)
  cs("X_cap_1e6", "X", n_purity = 1e6, seed = 1)
  cs("X_npurity_na", "X", n_purity = NA_real_)
  if (!is.null(Xcorr)) {
    cs("Xcorr", "Xcorr")
    cs("Xcorr_unchecked", "Xcorr", check_symmetric = FALSE)
    cs("Xcorr_squared_median", "Xcorr", squared = TRUE, min_abs_corr = NULL, median_abs_corr = 0.3)
  }
  if (scaled) cs("XtX", "XtX")

  # Purity sampling: every cap below the largest candidate set, one call per seed.
  sizes <- vapply(seq_len(nrow(fit$alpha)), function(l) sum(susieR:::in_CS_x(fit$alpha[l, ], 0.95)), 0)
  sizes <- sizes[fit$V > 1e-9]
  for (k in c(2, 3, 5, 10, 25)) {
    if (!length(sizes) || max(sizes) <= k) next
    for (s in sample_seeds) cs(sprintf("sampled_n%d_seed%d", k, s), "X", n_purity = k, seed = s)
  }

  g <- function(name, fn, args, expr) calls[[name]] <<- getter(fn, args, expr)
  for (prune in c(FALSE, TRUE)) for (tol in c(1e-9, 0, 0.1, 1)) {
    g(sprintf("pip_prune%d_tol%g", prune, tol), "susie_get_pip",
      list(prune_by_cs = prune, prior_tol = tol), susie_get_pip(fit, prune_by_cs = prune, prior_tol = tol))
  }
  g("pip_alpha", "susie_get_pip_alpha", list(), susie_get_pip(fit$alpha))
  for (tol in c(1e-9, 0.1, 1e6)) {
    g(sprintf("posterior_mean_tol%g", tol), "susie_get_posterior_mean", list(prior_tol = tol),
      susie_get_posterior_mean(fit, prior_tol = tol))
    g(sprintf("posterior_sd_tol%g", tol), "susie_get_posterior_sd", list(prior_tol = tol),
      susie_get_posterior_sd(fit, prior_tol = tol))
  }
  g("lfsr", "susie_get_lfsr", list(), susie_get_lfsr(fit))
  g("objective", "susie_get_objective", list(), susie_get_objective(fit))
  g("objective_all", "susie_get_objective", list(last_only = FALSE), susie_get_objective(fit, last_only = FALSE))
  g("niter", "susie_get_niter", list(), susie_get_niter(fit))
  g("prior_variance", "susie_get_prior_variance", list(), susie_get_prior_variance(fit))
  g("residual_variance", "susie_get_residual_variance", list(), susie_get_residual_variance(fit))
  g("summary", "summary", list(), summary(fit))
  g("coef", "coef", list(), coef(fit))
  g("predict", "predict", list(), predict(fit))
  g("predict_coef", "predict", list(type = "coefficients"), predict(fit, type = "coefficients"))
  if (!is.null(newx)) g("predict_newx", "predict", list(newx = "newx"), predict(fit, newx))

  keep <- cs_candidates(fit$alpha, c(0.5, 0.9, 0.95, 0.99))
  inputs <- c(fit_arrays(fit), list(
    fit_args = seen$args, rng_untouched = seen$rng_untouched,
    data_X = seen$X, data_Xcorr = store_square(data_xcorr, keep),
    data_XtX = store_square(data_xtx, keep),
    X = X, Xcorr = store_square(Xcorr, keep), newx = newx))
  if (require_sampling) inputs$sampled_in_fit <- sampled_in_fit
  write_case(slice, id, call, inputs, list(sets = fit$sets, pip = fit$pip, calls = calls), seed = seed)
}

zscores <- function(X, y) with(univariate_regression(X, y), betahat / sebetahat)

# Columns in blocks that share a latent factor, so credible sets span several variables.
simulate_ld <- function(n, p, block, noise = 0.35) {
  f <- matrix(rnorm(n * ceiling(p / block)), n)
  X <- f[, rep(seq_len(ncol(f)), each = block)[1:p]] + matrix(rnorm(n * p, sd = noise), n)
  X <- scale(X)
  beta <- rep(0, p); beta[c(3, block * 2 + 2, block * 4 + 1)] <- c(1, -0.8, 0.6)
  list(X = X, y = drop(X %*% beta + rnorm(n)))
}

gen_fits <- function() {
  seeds <- if (full) 1:20 else 1:3
  sample_seeds <- if (full) 1:50 else 1:5
  for (s in seeds) {
    set.seed(s)
    sim <- simulate_regression(n = 100, p = 50, k = 3)
    X <- sim$X; y <- sim$y
    R <- cor(X); z <- zscores(X, y)
    gen_fit_case(sprintf("sim%02d-susie", s), "susie(X, y)", susie(X, y), s, X,
                 newx = X[1:5, ], sample_seeds = sample_seeds)
    gen_fit_case(sprintf("sim%02d-rss", s), "susie_rss(z, R, n = 100)", susie_rss(z, R, n = 100), s, X,
                 R = R, sample_seeds = sample_seeds)
    if (s <= 5) {
      gen_fit_case(sprintf("sim%02d-null", s), "susie(X, y, null_weight = 0.2)",
                   susie(X, y, null_weight = 0.2), s, X, newx = X[1:5, ], sample_seeds = sample_seeds,
                   xcorr_calls = FALSE)
      gen_fit_case(sprintf("sim%02d-rss-noN", s), "susie_rss(z, R)", susie_rss(z, R), s, X, R = R,
                   sample_seeds = sample_seeds)
    }
  }
  ld_seeds <- if (full) 1:5 else 1:2
  for (s in ld_seeds) {
    set.seed(100 + s)
    sim <- simulate_ld(120, 60, 6)
    X <- sim$X; y <- sim$y
    gen_fit_case(sprintf("ld%02d-susie", s), "susie(X, y)", susie(X, y), s, X, newx = X[1:5, ],
                 sample_seeds = sample_seeds)
    # n_purity = 3 inside the fit, so fit$sets draws from set.seed(seed) (D4).
    gen_fit_case(sprintf("ld%02d-susie-npurity3", s), "susie(X, y, n_purity = 3)",
                 susie(X, y, n_purity = 3), 7 + s, X, sample_seeds = sample_seeds)
    gen_fit_case(sprintf("ld%02d-rss", s), "susie_rss(z, R, n = 120)",
                 susie_rss(zscores(X, y), cor(X), n = 120), s, X, R = cor(X), sample_seeds = sample_seeds)
  }
  if (full) {
    data(N3finemapping, package = "susieR")
    X <- unname(N3finemapping$X); y <- as.vector(N3finemapping$Y[, 1])
    gen_fit_case("n3-susie", "susie(X, y)", susie(X, y), 1, X, newx = X[1:5, ], sample_seeds = sample_seeds)
    R <- cor(X)
    gen_fit_case("n3-rss", "susie_rss(z, R, n = 574)", susie_rss(zscores(X, y), R, n = nrow(X)), 1, X,
                 R = R, sample_seeds = sample_seeds)
    rm(R); gc()
    data(data_small, package = "susieR")
    X <- unname(data_small$X); y <- as.vector(data_small$y)
    gen_fit_case("data-small-susie", "susie(X, y)", susie(X, y), 1, X, newx = X[1:5, ],
                 sample_seeds = sample_seeds)
    R <- cor(X)
    gen_fit_case("data-small-rss", "susie_rss(z, R, n = 47)", susie_rss(zscores(X, y), R, n = nrow(X)), 1,
                 X, R = R, sample_seeds = sample_seeds)
    rm(R); gc()
  }
}

# Fits whose own sets subsample purity: n_purity below a set's size inside susie(), so fit$sets
# reproduces only from set.seed before the fit (D4).
gen_sampled <- function() {
  sample_seeds <- if (full) 1:50 else 1:5
  for (s in 1:2) {
    set.seed(200 + s)
    sim <- simulate_ld(120, 60, 10, noise = 0.05)
    X <- sim$X; y <- sim$y
    gen_fit_case(sprintf("tight%02d-susie-npurity2", s), "susie(X, y, n_purity = 2)",
                 susie(X, y, n_purity = 2), 20 + s, X, sample_seeds = sample_seeds,
                 slice = "sampled", require_sampling = TRUE)
  }
  if (full) {
    data(N3finemapping, package = "susieR")
    X <- unname(N3finemapping$X); y <- as.vector(N3finemapping$Y[, 1])
    gen_fit_case("n3-susie-npurity5", "susie(X, y, n_purity = 5)", susie(X, y, n_purity = 5), 3, X,
                 sample_seeds = sample_seeds, xcorr_calls = FALSE, slice = "sampled",
                 require_sampling = TRUE)
  }
}

# ---------------------------------------------------------------------------------------------
# Crafted fits: hand-built alpha, V and null_index that real fits rarely reach.

crafted_fit <- function(alpha, V = rep(1, nrow(alpha)), null_index = 0, mu = NULL, mu2 = NULL,
                        lbf = NULL, elbo = c(-10, -5, -4), intercept = 0.5,
                        X_column_scale_factors = rep(1, ncol(alpha))) {
  alpha <- unname(alpha)
  L <- nrow(alpha); p <- ncol(alpha)
  if (is.null(mu)) mu <- matrix(seq(-1, 1, length.out = L * p), L, p)
  if (is.null(mu2)) mu2 <- mu^2 + 0.25
  if (is.null(lbf)) lbf <- seq_len(L) * 1.5
  structure(list(alpha = alpha, mu = mu, mu2 = mu2, V = V, lbf = lbf, null_index = null_index,
                 elbo = elbo, niter = length(elbo), sigma2 = 1.3, intercept = intercept,
                 X_column_scale_factors = X_column_scale_factors, fitted = NULL),
            class = c("susie", "list"))
}

normalize_rows <- function(a) a / rowSums(a)

# A row, and a coverage, where 80-bit and binary64 cumsums disagree on how many terms stay below
# coverage. 0.5 + (0.25 + 2^-54) is a tie that binary64 rounds to 0.75 while 80-bit keeps it, and
# the third term lands binary64 on a second tie, so the two sums end one ULP apart.
ulp_row <- function() {
  u <- 2^-53
  d <- 0.95
  if (as.integer(substr(sprintf("%a", d), 17, 17)) %% 2) d <- d - u   # even last hex digit
  x <- c(0.5, 0.25 + 2^-54, (d - 0.75) + 2^-54, 0.03, 0.01, 0.005, 0.003, 0.002)
  s <- 0; c64 <- numeric(length(x))
  for (i in seq_along(x)) { s <- s + x[i]; c64[i] <- s }
  coverage <- cumsum(x)[3]
  if (.Machine$sizeof.longdouble > 8L) {
    stopifnot(coverage == d + u, c64[3] == d, sum(cumsum(x) < coverage) != sum(c64 < coverage))
  }
  list(x = x, coverage = coverage)
}

gen_crafted <- function() {
  set.seed(707)
  n <- 40
  base_X <- matrix(rnorm(n * 8), n, 8)
  base_X[, 2] <- base_X[, 1] + rnorm(n, sd = 0.1)
  base_X[, 3] <- base_X[, 1] + rnorm(n, sd = 0.3)
  # `sets_args` names the susie_get_cs arguments (seed 1) whose result the fit carries as `sets`,
  # with its pip, so prune_by_cs and summary see them.
  case <- function(id, fit, X = NULL, Xcorr = NULL, calls, sets_args = NULL) {
    write_case("crafted", id, "getters on a hand-built fit",
               c(fit_arrays(fit), list(X = X, Xcorr = Xcorr, sets_args = sets_args)), list(calls = calls))
  }
  with_sets <- function(fit, X, ...) {
    set.seed(1)
    fit$sets <- if (is.null(X)) susie_get_cs(fit, ...) else susie_get_cs(fit, X = X, ...)
    fit$pip <- susie_get_pip(fit)
    fit
  }
  cs_call <- function(fit, corr, X, Xcorr, ...) {
    opts <- list(...)
    m <- switch(corr, none = list(), X = list(X = X), Xcorr = list(Xcorr = Xcorr))
    getter("susie_get_cs", c(list(corr = corr), opts), do.call(susie_get_cs, c(list(fit), m, opts)),
           seed = 1)
  }
  pip_call <- function(fit, prune = FALSE, tol = 1e-9) {
    getter("susie_get_pip", list(prune_by_cs = prune, prior_tol = tol),
           susie_get_pip(fit, prune_by_cs = prune, prior_tol = tol))
  }

  # Effect 1 is dropped for its V; effect 2 equals it and is dropped as its duplicate.
  a <- rbind(c(0.6, 0.38, 0.01, 0.005, 0.003, 0.002, 0, 0),
             c(0.6, 0.38, 0.01, 0.005, 0.003, 0.002, 0, 0),
             c(0.01, 0.01, 0.01, 0.9, 0.05, 0.01, 0.005, 0.005))
  f <- crafted_fit(a, V = c(0, 1, 1))
  case("dedup-filtered", f, X = base_X, calls = list(
    none = cs_call(f, "none"), none_no_dedup = cs_call(f, "none", dedup = FALSE),
    X = cs_call(f, "X", base_X), X_no_dedup = cs_call(f, "X", base_X, dedup = FALSE),
    pip = pip_call(f)))

  # Ties at and across the coverage cut: the stable descending order keeps the lower index.
  a <- rbind(c(0.25, 0.25, 0.25, 0.25, 0, 0, 0, 0),
             c(0.2, 0.4, 0.2, 0.2, 0, 0, 0, 0),
             c(0, 0, 0.1, 0, 0.45, 0, 0.45, 0),
             c(0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125))
  f <- crafted_fit(a)
  case("ties", f, X = base_X, calls = list(
    none_0.6 = cs_call(f, "none", coverage = 0.6), none_0.5 = cs_call(f, "none", coverage = 0.5),
    X_0.6 = cs_call(f, "X", base_X, coverage = 0.6, min_abs_corr = 0),
    none_dedup_off = cs_call(f, "none", coverage = 0.6, dedup = FALSE)))

  # cumsum exactly at coverage, one ULP either side, and a row where 80-bit and binary64
  # accumulation disagree.
  a <- rbind(c(0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.0078125))
  f <- crafted_fit(a)
  calls <- list(
    exact = cs_call(f, "none", coverage = 0.75),
    below = cs_call(f, "none", coverage = 0.75 * (1 - 2^-53)),
    above = cs_call(f, "none", coverage = 0.75 * (1 + 2^-52)))
  ulp <- ulp_row()
  fu <- crafted_fit(rbind(ulp$x, rev(ulp$x)))
  case("ulp-accumulator", fu, X = base_X, calls = list(
    none = cs_call(fu, "none", coverage = ulp$coverage),
    X = cs_call(fu, "X", base_X, coverage = ulp$coverage, min_abs_corr = 0),
    pip = pip_call(fu)))
  case("coverage-boundary", f, calls = calls)

  # Rows whose alpha never reaches coverage, coverage 1, a singleton and an empty result.
  a <- rbind(rep(0.05, 8), c(0.99, rep(0.01 / 7, 7)), normalize_rows(rbind(1:8))[1, ])
  f <- crafted_fit(a)
  case("never-singleton", f, X = base_X, calls = list(
    none = cs_call(f, "none"), X = cs_call(f, "X", base_X, min_abs_corr = 0),
    cover1 = cs_call(f, "none", coverage = 1), cover1_X = cs_call(f, "X", base_X, coverage = 1, min_abs_corr = 0)))
  fe <- crafted_fit(a, V = c(1e-9, 0, 1e-12))
  case("empty", fe, X = base_X, calls = list(
    none = cs_call(fe, "none"), X = cs_call(fe, "X", base_X), pip = pip_call(fe),
    pip_prune = pip_call(fe, prune = TRUE),
    mean = getter("susie_get_posterior_mean", list(), susie_get_posterior_mean(fe)),
    sd = getter("susie_get_posterior_sd", list(), susie_get_posterior_sd(fe))))

  # Xcorr that is not symmetric, symmetrized with a warning unless check_symmetric = FALSE.
  a <- rbind(c(0.5, 0.3, 0.15, 0.05, 0, 0, 0, 0), c(0, 0, 0, 0, 0.1, 0.1, 0.4, 0.4))
  f <- crafted_fit(a)
  xc <- cor(base_X)
  xc[1, 2] <- xc[1, 2] + 0.05
  xc[3, 1] <- xc[3, 1] * (1 + 2^-52)
  case("nonsymmetric-xcorr", f, Xcorr = xc, calls = list(
    checked = cs_call(f, "Xcorr", Xcorr = xc), unchecked = cs_call(f, "Xcorr", Xcorr = xc, check_symmetric = FALSE),
    checked_squared = cs_call(f, "Xcorr", Xcorr = xc, squared = TRUE)))

  # A constant column inside a set: safe_cor's fallback, exact (2.5) and inexact (0.1) constants.
  Xc <- base_X
  Xc[, 2] <- 2.5
  Xc[, 5] <- 0.1
  a <- rbind(c(0.5, 0.3, 0.15, 0.05, 0, 0, 0, 0), c(0, 0, 0, 0, 0.45, 0.05, 0.45, 0.05))
  f <- crafted_fit(a)
  case("constant-column", f, X = Xc, calls = list(
    X = cs_call(f, "X", Xc, min_abs_corr = 0), X_sq = cs_call(f, "X", Xc, squared = TRUE, min_abs_corr = 0)))

  # The null column inside a set drops that set, and PIP drops the column.
  a <- rbind(c(0.1, 0.05, 0, 0, 0, 0, 0, 0.85), c(0.7, 0.25, 0.05, 0, 0, 0, 0, 0))
  f <- crafted_fit(a, null_index = 8)
  case("null-in-cs", f, X = base_X, calls = list(
    none = cs_call(f, "none"), X = cs_call(f, "X", base_X), pip = pip_call(f),
    pip_prune_no_sets = pip_call(f, prune = TRUE),
    summary_no_sets = getter("summary", list(), summary(f))))

  # One effect; one variable (apply() returns a vector there, so in_CS transposes it to 1 by L).
  f1 <- crafted_fit(rbind(c(0.7, 0.2, 0.05, 0.05, 0, 0, 0, 0)))
  case("one-effect", f1, X = base_X, calls = list(none = cs_call(f1, "none"), X = cs_call(f1, "X", base_X),
                                                    pip = pip_call(f1)))
  fp <- crafted_fit(matrix(c(1, 0.6, 0.97), 3, 1))
  case("one-variable", fp, X = base_X[, 1, drop = FALSE], calls = list(
    none = cs_call(fp, "none"), X = cs_call(fp, "X", base_X[, 1, drop = FALSE]), pip = pip_call(fp)))

  # Argument errors and a NaN purity.
  a <- rbind(c(0.5, 0.3, 0.15, 0.05, 0, 0, 0, 0))
  f <- crafted_fit(a)
  xn <- cor(base_X); xn[1, 3] <- xn[3, 1] <- NaN
  case("errors", f, X = base_X, Xcorr = xn, calls = list(
    min_high = cs_call(f, "none", min_abs_corr = 1.5),
    median_negative = cs_call(f, "none", median_abs_corr = -0.1),
    npurity_na = cs_call(f, "X", base_X, n_purity = NA_real_),
    nan_purity = cs_call(f, "Xcorr", Xcorr = xn)))

  # V that is not numeric keeps every effect; posterior summaries without scale factors or
  # intercept; a decreasing objective; lfsr with a point mass and a negative variance.
  a <- rbind(c(0.5, 0.3, 0.15, 0.05, 0, 0, 0, 0), c(0, 0, 0, 0, 0.1, 0.1, 0.4, 0.4))
  mu <- rbind(c(0, 0.5, -0.5, 1, 0, 0, 0, 0), c(0, 0, 0, 0, 1, -1, 2, 3))
  mu2 <- mu^2 + 0.1
  mu2[1, 1] <- 0
  mu2[2, 8] <- 8.9
  fv <- crafted_fit(a, V = NULL, mu = mu, mu2 = mu2, elbo = c(-10, -5, -5.5), intercept = NA,
                    X_column_scale_factors = NULL)
  case("v-null-hints", fv, X = base_X, calls = list(
    none = cs_call(fv, "none"), pip = pip_call(fv),
    mean = getter("susie_get_posterior_mean", list(), susie_get_posterior_mean(fv)),
    sd = getter("susie_get_posterior_sd", list(), susie_get_posterior_sd(fv)),
    lfsr = getter("susie_get_lfsr", list(), susie_get_lfsr(fv)),
    objective = getter("susie_get_objective", list(), susie_get_objective(fv)),
    objective_tol = getter("susie_get_objective", list(warning_tol = 1), susie_get_objective(fv, warning_tol = 1)),
    coef = getter("coef", list(), coef(fv)),
    predict_newx = getter("predict", list(newx = "X"), predict(fv, base_X))))

  # Error and warning paths: NaN coverage, a non-square Xcorr, a NaN V, X narrower than the sets,
  # a NaN ELBO and a negative posterior variance. One row of X is left out: get_purity then calls
  # Rfast::med on an empty vector, which segfaults the oracle.
  a <- rbind(c(0.5, 0.3, 0.15, 0.05, 0, 0, 0, 0), c(0, 0, 0, 0, 0.1, 0.1, 0.4, 0.4))
  f <- crafted_fit(a)
  case("error-paths", f, Xcorr = cor(base_X)[, 1:7], calls = list(
    coverage_nan = cs_call(f, "none", coverage = NaN),
    nonsquare_xcorr = cs_call(f, "Xcorr", Xcorr = cor(base_X)[, 1:7])))
  # Non-square Xcorr that Rfast::is.symmetric rejects: a tall one with an asymmetric leading block
  # and a wide one, then `Xcorr + t(Xcorr)` fails. A constant wide one passes, and purity reads
  # only the first 7 columns.
  for (nc in list(list("tall-asym", xc[, 1:7]), list("wide", cor(base_X)[1:7, ])))
    case(paste0("nonsquare-xcorr-", nc[[1]]), f, Xcorr = nc[[2]],
         calls = list(checked = cs_call(f, "Xcorr", Xcorr = nc[[2]])))
  f7 <- crafted_fit(rbind(c(0.5, 0.3, 0.15, 0.05, 0, 0, 0, 0), c(0, 0, 0, 0, 0.5, 0.3, 0.15, 0.05)))
  case("nonsquare-xcorr-wide-const", f7, Xcorr = matrix(0.9, 7, 8),
       calls = list(checked = cs_call(f7, "Xcorr", Xcorr = matrix(0.9, 7, 8))))
  fn <- crafted_fit(a, V = c(NaN, 1), elbo = c(-10, NaN, -4))
  case("v-nan", fn, calls = list(
    none = cs_call(fn, "none"), pip = pip_call(fn),
    objective = getter("susie_get_objective", list(), susie_get_objective(fn))))
  case("narrow-x", f, X = base_X[, 1:2], calls = list(X = cs_call(f, "X", base_X[, 1:2])))
  mu <- matrix(2, 2, 8)
  fs <- crafted_fit(a, mu = mu, mu2 = mu * 0 + 0.01)
  case("sd-negative", fs, calls = list(
    sd = getter("susie_get_posterior_sd", list(), susie_get_posterior_sd(fs)),
    lfsr = getter("susie_get_lfsr", list(), susie_get_lfsr(fs))))

  # A fit that carries its sets: absolute purity, squared purity, and none (no X).
  for (variant in list(list(id = "sets-abs", args = list(corr = "X", min_abs_corr = 0)),
                       list(id = "sets-squared", args = list(corr = "X", min_abs_corr = 0, squared = TRUE)),
                       list(id = "sets-no-corr", args = list(corr = "none")))) {
    opts <- variant$args[setdiff(names(variant$args), "corr")]
    fx <- do.call(with_sets, c(list(crafted_fit(a), if (variant$args$corr == "X") base_X else NULL), opts))
    case(variant$id, fx, X = base_X, sets_args = variant$args, calls = list(
      sets = do.call(cs_call, c(list(fx, variant$args$corr, base_X), opts)),
      summary = getter("summary", list(), summary(fx)),
      pip_prune = pip_call(fx, prune = TRUE),
      pip = pip_call(fx)))
  }
}

for (slice in slices) {
  get(paste0("gen_", slice))()
  cat("post-", slice, ": ", length(list.dirs(file.path("out", paste0("post-", slice)), recursive = FALSE)),
      " cases\n", sep = "")
}
