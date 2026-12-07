# Writes constructor golden cases in format v1 (docs/golden-format.md) under out/ctor-<slice>/.
#
#   oracle/run.sh oracle/constructors/gen.R <fixtures|full> [slice ...]
#
# Slices: individual, ss, rss, perf. `fixtures` writes the small cases committed under
# tests/fixtures/constructors/. `full` adds the shipped datasets at full size (N2finemapping,
# N3finemapping, data_small, FinemappingConvergence, SummaryConsistency and, for perf,
# unmappable_data) for corpus/constructors/, which is generated and never committed.
#
# Each case captures what the entry point builds before it starts IBSS: susie() and susie_rss()
# with init_only = TRUE, and susie_ss() stopped just before susie_workhorse(). That is the
# constructor's list(data, params) under the entry point's own defaults, which differ from the
# constructors' (the default L is evaluated before the null column is added, and susie_rss
# passes max_iter = NULL). An R error is encoded as oracle-corpus does: output is
# list(message = conditionMessage(e)) carrying the condition's class.
source("oracle/R/golden.R")
suppressPackageStartupMessages(library(susieR))

args <- commandArgs(trailingOnly = TRUE)
mode <- if (length(args)) args[[1]] else "fixtures"
stopifnot(mode %in% c("fixtures", "full"))
slices <- if (length(args) > 1) args[-1] else c("individual", "ss", "rss", "perf")
full <- mode == "full"

# susie_ss() with its last statement, the call into susie_workhorse(), replaced by a return of the
# constructor's output.
susie_ss_init <- local({
  f <- susieR::susie_ss
  b <- body(f)
  at <- which(vapply(as.list(b), function(e) {
    any(grepl("susie_workhorse(", deparse(e), fixed = TRUE))
  }, NA))
  stopifnot(length(at) == 1L)
  b[[at]] <- quote(return(susie_objects))
  body(f) <- b
  f
})

entries <- list(
  individual = list(fn = function(...) susieR::susie(..., init_only = TRUE),
                    formals = names(formals(susieR::susie)),
                    label = "susie", suffix = ", init_only = TRUE"),
  ss = list(fn = susie_ss_init, formals = names(formals(susieR::susie_ss)),
            label = "susie_ss", suffix = ") stopped before susie_workhorse("),
  rss = list(fn = function(...) susieR::susie_rss(..., init_only = TRUE),
             formals = names(formals(susieR::susie_rss)),
             label = "susie_rss", suffix = ", init_only = TRUE")
)

# Messages and warnings in order, and the value or the error as oracle-corpus encodes it.
capture <- function(expr) {
  messages <- list()
  value <- withCallingHandlers(
    tryCatch(expr, error = function(e) e),
    message = function(m) {
      messages[[length(messages) + 1L]] <<- list(class = "message", text = conditionMessage(m))
      invokeRestart("muffleMessage")
    },
    warning = function(w) {
      messages[[length(messages) + 1L]] <<- list(class = "warning", text = conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  if (inherits(value, "error")) {
    value <- structure(list(message = conditionMessage(value)), class = class(value))
  }
  list(value = value, messages = messages)
}

# `data` names the source of the data arguments for the call text; options are deparsed.
write_case <- function(slice, id, data, inputs) {
  entry <- if (slice == "perf") entries$individual else entries[[slice]]
  # Every argument must name a formal exactly: R would match a prefix such as `prior_variance`
  # to `prior_variance_grid` without complaint.
  unknown <- setdiff(names(inputs), entry$formals)
  if (length(unknown)) stop(id, ": not a formal of ", entry$label, ": ", toString(unknown))
  data_args <- names(data)
  opts <- inputs[setdiff(names(inputs), data_args)]
  opt_text <- vapply(names(opts), function(k) {
    paste(k, "=", paste(deparse(opts[[k]], width.cutoff = 500L), collapse = " "))
  }, "")
  data_text <- sprintf("%s = %s", data_args, unlist(data))
  call <- sprintf("%s(%s%s)", entry$label, paste(c(data_text, opt_text), collapse = ", "),
                  entry$suffix)
  res <- capture(do.call(entry$fn, inputs))
  write_golden_case(file.path("out", paste0("ctor-", slice), id), id, call, inputs,
                    res$value, res$messages)
}

# --- data -------------------------------------------------------------------------------------

sim <- function(n, p, seed) {
  set.seed(seed)
  X <- matrix(rnorm(n * p), n, p)
  b <- numeric(p)
  b[seq_len(min(2, p))] <- c(1.5, -1)[seq_len(min(2, p))]
  y <- drop(X %*% b + rnorm(n))
  list(X = X, y = y)
}

data(N2finemapping, N3finemapping, data_small, FinemappingConvergence, SummaryConsistency,
     unmappable_data, package = "susieR")

ind_sets <- list(
  sim = c(sim(30, 12, 1), list(src = c(X = "sim(30, 12, seed = 1)$X", y = "sim(30, 12, seed = 1)$y"))),
  n3small = list(X = N3finemapping$X[1:80, 1:25], y = N3finemapping$Y[1:80, 1],
                 src = c(X = "N3finemapping$X[1:80, 1:25]", y = "N3finemapping$Y[1:80, 1]")),
  dssmall = list(X = data_small$X[, 1:40], y = drop(data_small$y),
                 src = c(X = "data_small$X[, 1:40]", y = "drop(data_small$y)"))
)
if (full) {
  ind_sets <- c(ind_sets, list(
    n2 = list(X = N2finemapping$X, y = N2finemapping$Y[, 1],
              src = c(X = "N2finemapping$X", y = "N2finemapping$Y[, 1]")),
    n3 = list(X = N3finemapping$X, y = N3finemapping$Y[, 1],
              src = c(X = "N3finemapping$X", y = "N3finemapping$Y[, 1]")),
    n3y2 = list(X = N3finemapping$X, y = N3finemapping$Y[, 2],
                src = c(X = "N3finemapping$X", y = "N3finemapping$Y[, 2]")),
    ds = list(X = data_small$X, y = drop(data_small$y),
              src = c(X = "data_small$X", y = "drop(data_small$y)"))
  ))
}

ind_case <- function(id, set, ...) {
  write_case("individual", id, as.list(set$src), c(list(X = set$X, y = set$y), list(...)))
}

gen_individual <- function() {
  # standardize x intercept x null_weight on every data set.
  for (nm in names(ind_sets)) {
    s <- ind_sets[[nm]]
    for (st in c(TRUE, FALSE)) for (ic in c(TRUE, FALSE)) for (nw in c(0, 0.1)) {
      id <- sprintf("ind-%s-std%d-int%d-nw%s", nm, st, ic, if (nw == 0) "0" else "01")
      ind_case(id, s, standardize = st, intercept = ic, null_weight = nw)
    }
  }
  s <- ind_sets$sim
  ind_case("ind-sim-default", s)

  # Names on X and y, NA in y removed with na.rm, and the null column's empty name.
  named <- s
  dimnames(named$X) <- list(sprintf("r%02d", 1:30), sprintf("v%02d", 1:12))
  named$y <- setNames(named$y, sprintf("r%02d", 1:30))
  named$y[c(4, 17)] <- NA
  named$src <- c(X = "sim(30, 12, seed = 1)$X with dimnames", y = "sim(30, 12, seed = 1)$y named, NA at 4 and 17")
  ind_case("ind-named-narm", named, na.rm = TRUE)
  ind_case("ind-named-narm-nw", named, na.rm = TRUE, null_weight = 0.2)
  colonly <- s
  colnames(colonly$X) <- sprintf("v%02d", 1:12)
  colonly$src <- c(X = "sim(30, 12, seed = 1)$X with colnames", y = "sim(30, 12, seed = 1)$y")
  ind_case("ind-colnames-nw", colonly, null_weight = 0.1)
  ind_case("ind-colnames-nostd", colonly, standardize = FALSE, intercept = FALSE)
  nanY <- s
  nanY$y[c(2, 9)] <- c(NaN, NA)
  nanY$src <- c(X = "sim(30, 12, seed = 1)$X", y = "sim(30, 12, seed = 1)$y with NaN at 2, NA at 9")
  ind_case("ind-nan-narm", nanY, na.rm = TRUE)
  ind_case("err-ind-na-y", nanY)

  # data_small ships y as a 47 by 1 matrix: y - mean_y keeps its dim and dimnames, and the y[i]
  # of na.rm drops them.
  ymat <- list(X = data_small$X[, 1:40], y = data_small$y,
               src = c(X = "data_small$X[, 1:40]", y = "data_small$y"))
  ind_case("ind-ymatrix", ymat)
  ind_case("ind-ymatrix-noint", ymat, intercept = FALSE)
  ymat_na <- ymat
  ymat_na$y[c(3, 20)] <- NA
  ymat_na$src[["y"]] <- "data_small$y with NA at 3 and 20"
  ind_case("ind-ymatrix-narm", ymat_na, na.rm = TRUE)

  # The n >= 2p hint and the constant-column warning, with more than ten constant columns.
  tall <- sim(50, 5, 2)
  tall$src <- c(X = "sim(50, 5, seed = 2)$X", y = "sim(50, 5, seed = 2)$y")
  ind_case("ind-tall-hint", tall)
  const <- sim(20, 15, 3)
  const$X[, c(1:6, 8:13)] <- matrix(rep(rep(c(0.5, -2, 3), length.out = 12), each = 20), 20, 12)
  const$src <- c(X = "sim(20, 15, seed = 3)$X with 12 constant columns", y = "sim(20, 15, seed = 3)$y")
  ind_case("ind-constant-cols", const)

  # Overrides and stored options.
  ind_case("ind-prior-weights", s, prior_weights = (1:12) / 7, null_weight = 0.2)
  ind_case("ind-prior-weights-nonw", s, prior_weights = rep(c(2, 0), 6))
  # Named prior weights keep their names; the null column's weight gets "".
  pw_named <- setNames((1:12) / 7, sprintf("v%02d", 1:12))
  ind_case("ind-prior-weights-named", s, prior_weights = pw_named, null_weight = 0.2)
  ind_case("ind-prior-weights-named-nonw", s, prior_weights = pw_named)
  ind_case("ind-no-prior-est", s, estimate_prior_variance = FALSE)
  # track_fit lands in PR3; the port refuses it until then.
  ind_case("ind-options", s, L = 3, scaled_prior_variance = c(0.1, 0.2, 0.3),
           residual_variance = 1.5, residual_variance_lowerbound = 0.01,
           residual_variance_upperbound = 10, estimate_residual_variance = FALSE,
           estimate_residual_method = "MLE", estimate_prior_method = "EM",
           check_null_threshold = 0.1, prior_tol = 1e-8, coverage = 0.9, min_abs_corr = 0.3,
           median_abs_corr = 0.4, max_iter = 50, tol = 1e-3, convergence_method = "pip",
           verbose = TRUE, n_purity = 200, greedy_lbf_cutoff = 0.2)
  ind_case("ind-simple", s, estimate_prior_method = "simple", L = 20)

  # Errors.
  naX <- s
  naX$X[3, 4] <- NA
  naX$src <- c(X = "sim(30, 12, seed = 1)$X with NA at [3, 4]", y = "sim(30, 12, seed = 1)$y")
  ind_case("err-ind-na-x", naX)
  ind_case("err-ind-nw-one", s, null_weight = 1)
  ind_case("err-ind-nw-negative", s, null_weight = -0.1)
  ind_case("err-ind-nw-nan", s, null_weight = NaN)
  ind_case("err-ind-pw-length", s, prior_weights = rep(1, 5))
  ind_case("err-ind-pw-zero", s, prior_weights = rep(0, 12))
  ind_case("err-ind-prior-tol", s, prior_tol = -1)
  ind_case("err-ind-tol", s, tol = -1)
  ind_case("err-ind-upperbound", s, residual_variance_upperbound = 0)
  ind_case("err-ind-spv-negative", s, scaled_prior_variance = -1)
  ind_case("err-ind-spv-length", s, L = 3, scaled_prior_variance = c(0.1, 0.2))
  ind_case("err-ind-greedy-cutoff", s, greedy_lbf_cutoff = Inf)
}

# --- sufficient statistics --------------------------------------------------------------------

ss_from <- function(X, y) {
  st <- compute_suff_stat(X, y)
  st[c("XtX", "Xty", "yty", "n", "X_colmeans", "y_mean")]
}

fc_sub <- local({
  k <- 1:15
  list(XtX = FinemappingConvergence$XtX[k, k], Xty = FinemappingConvergence$Xty[k],
       yty = FinemappingConvergence$yty, n = FinemappingConvergence$n,
       src = c(XtX = "FinemappingConvergence$XtX[1:15, 1:15]", Xty = "FinemappingConvergence$Xty[1:15]",
               yty = "FinemappingConvergence$yty", n = "FinemappingConvergence$n"))
})
sim_ss <- local({
  s <- sim(30, 12, 1)
  st <- ss_from(s$X, s$y)
  st$src <- c(XtX = "compute_suff_stat(sim(30, 12, seed = 1))$XtX",
              Xty = "compute_suff_stat(sim(30, 12, seed = 1))$Xty",
              yty = "compute_suff_stat(sim(30, 12, seed = 1))$yty",
              n = "compute_suff_stat(sim(30, 12, seed = 1))$n")
  st
})

ss_sets <- list(sim = sim_ss, fcsmall = fc_sub)
if (full) {
  n3ss <- ss_from(N3finemapping$X, N3finemapping$Y[, 1])
  n3ss$src <- c(XtX = "compute_suff_stat(N3finemapping$X, N3finemapping$Y[, 1])$XtX",
                Xty = "compute_suff_stat(N3finemapping$X, N3finemapping$Y[, 1])$Xty",
                yty = "compute_suff_stat(N3finemapping$X, N3finemapping$Y[, 1])$yty",
                n = "compute_suff_stat(N3finemapping$X, N3finemapping$Y[, 1])$n")
  ss_sets <- c(ss_sets, list(
    fc = list(XtX = FinemappingConvergence$XtX, Xty = FinemappingConvergence$Xty,
              yty = FinemappingConvergence$yty, n = FinemappingConvergence$n,
              src = c(XtX = "FinemappingConvergence$XtX", Xty = "FinemappingConvergence$Xty",
                      yty = "FinemappingConvergence$yty", n = "FinemappingConvergence$n")),
    n3 = n3ss))
}

ss_case <- function(id, set, ...) {
  write_case("ss", id, as.list(set$src),
             c(list(XtX = set$XtX, Xty = set$Xty, yty = set$yty, n = set$n), list(...)))
}

gen_ss <- function() {
  for (nm in names(ss_sets)) {
    s <- ss_sets[[nm]]
    for (st in c(TRUE, FALSE)) for (nw in c(0, 0.1)) {
      id <- sprintf("ss-%s-std%d-nw%s", nm, st, if (nw == 0) "0" else "01")
      ss_case(id, s, standardize = st, null_weight = nw)
    }
  }
  s <- sim_ss
  ss_case("ss-sim-default", s)
  ss_case("ss-sim-colmeans", s, X_colmeans = s$X_colmeans, y_mean = s$y_mean)
  ss_case("ss-sim-colmeans-nw", s, X_colmeans = s$X_colmeans, y_mean = s$y_mean, null_weight = 0.1)
  ss_case("ss-sim-colmeans-scalar-nw", s, X_colmeans = 0.25, null_weight = 0.1)
  ss_case("ss-sim-colmeans-scalar", s, X_colmeans = 0.25)
  ss_case("ss-sim-double-n", modifyList(s, list(n = 30, src = c(s$src[1:3], n = "30"))))
  ss_case("ss-sim-options", s, check_prior = TRUE, estimate_residual_variance = FALSE,
          residual_variance_lowerbound = 0.1, L = 4, scaled_prior_variance = 0.5,
          estimate_prior_method = "EM", max_iter = 7, n_purity = 50)

  # One-ULP asymmetry: the symmetrize warning, then standardization and the null column on the
  # symmetrized copy.
  asym <- s
  asym$XtX[2, 5] <- asym$XtX[2, 5] * (1 + .Machine$double.eps)
  asym$XtX[7, 1] <- -asym$XtX[1, 7]
  asym$src <- c(XtX = "compute_suff_stat(sim(30, 12, seed = 1))$XtX made asymmetric at [2, 5] and [7, 1]",
                asym$src[2:4])
  ss_case("ss-asym", asym)
  ss_case("ss-asym-nw", asym, null_weight = 0.1)
  ss_case("ss-asym-nostd", asym, standardize = FALSE)
  # Signed zeros on mirrored entries count as symmetric and keep their signs.
  zeros <- s
  zeros$XtX[3, 8] <- 0
  zeros$XtX[8, 3] <- -0
  zeros$src <- c(XtX = "compute_suff_stat(sim(30, 12, seed = 1))$XtX with +0 at [3, 8] and -0 at [8, 3]",
                 zeros$src[2:4])
  ss_case("ss-signed-zero", zeros)
  ss_case("ss-signed-zero-nw", zeros, null_weight = 0.1)

  naxty <- s
  naxty$Xty[c(3, 10)] <- c(NA, NaN)
  naxty$src <- c(naxty$src[1], Xty = "compute_suff_stat(sim(30, 12, seed = 1))$Xty with NA at 3, NaN at 10",
                 naxty$src[3:4])
  ss_case("ss-na-xty", naxty)
  named <- s
  names(named$Xty) <- sprintf("v%02d", 1:12)
  named$src <- c(named$src[1], Xty = "compute_suff_stat(sim(30, 12, seed = 1))$Xty with names",
                 named$src[3:4])
  ss_case("ss-named-xty", named)
  ss_case("ss-named-xty-nw", named, null_weight = 0.1)
  fcnamed <- fc_sub
  names(fcnamed$Xty) <- paste0("x", 1:15)
  fcnamed$src <- c(fc_sub$src[1], Xty = "FinemappingConvergence$Xty[1:15] named x1..x15", fc_sub$src[3:4])
  ss_case("ss-fc-named-xty-nw", fcnamed, null_weight = 0.1)
  mixed <- fc_sub
  dimnames(mixed$XtX)[[2]] <- paste0("c", 1:15)
  mixed$src <- c(XtX = "FinemappingConvergence$XtX[1:15, 1:15] with colnames c1..c15", fc_sub$src[2:4])
  ss_case("ss-fc-mixed-dimnames", mixed)
  ss_case("ss-fc-mixed-dimnames-nw", mixed, null_weight = 0.1)
  zcol <- s
  zcol$XtX[, 6] <- 0
  zcol$XtX[6, ] <- 0
  zcol$src <- c(XtX = "compute_suff_stat(sim(30, 12, seed = 1))$XtX with row and column 6 zeroed",
                zcol$src[2:4])
  ss_case("ss-zero-variance", zcol)

  # compute_suff_stat() on an X with colnames: dimnames on XtX, names on Xty and X_colmeans.
  sn <- sim(30, 12, 1)
  colnames(sn$X) <- sprintf("v%02d", 1:12)
  simn <- ss_from(sn$X, sn$y)
  simn$src <- c(XtX = "compute_suff_stat(sim(30, 12, seed = 1) with colnames)$XtX",
                Xty = "compute_suff_stat(sim(30, 12, seed = 1) with colnames)$Xty",
                yty = "compute_suff_stat(sim(30, 12, seed = 1) with colnames)$yty",
                n = "compute_suff_stat(sim(30, 12, seed = 1) with colnames)$n")
  ss_case("ss-named-suffstat", simn, X_colmeans = simn$X_colmeans, y_mean = simn$y_mean)
  ss_case("ss-named-suffstat-nw", simn, X_colmeans = simn$X_colmeans, y_mean = simn$y_mean,
          null_weight = 0.1)
  ss_case("ss-colmeans-named-scalar", s, X_colmeans = c(m = 0.25))
  ss_case("ss-colmeans-named-scalar-nw", s, X_colmeans = c(m = 0.25), null_weight = 0.1)
  ss_case("ss-prior-weights-named-nw", s,
          prior_weights = setNames(rep(c(2, 1), 6), sprintf("v%02d", 1:12)), null_weight = 0.1)
  # A negative diagonal entry: sqrt() warns "NaNs produced" while standardizing.
  negd <- s
  negd$XtX[6, 6] <- -negd$XtX[6, 6]
  negd$src <- c(XtX = "compute_suff_stat(sim(30, 12, seed = 1))$XtX with XtX[6, 6] negated",
                negd$src[2:4])
  ss_case("ss-negative-diag", negd)
  ss_case("ss-negative-diag-nostd", negd, standardize = FALSE)

  # Errors.
  ss_case("err-ss-n-one", modifyList(s, list(n = 1, src = c(s$src[1:3], n = "1"))))
  ss_case("err-ss-n-nan", modifyList(s, list(n = NaN, src = c(s$src[1:3], n = "NaN"))))
  ss_case("err-ss-dim", modifyList(s, list(Xty = s$Xty[1:11],
                                           src = c(s$src[1], Xty = "Xty[1:11]", s$src[3:4]))))
  naxtx <- s
  naxtx$XtX[4, 9] <- NA
  naxtx$XtX[9, 4] <- NA
  naxtx$src <- c(XtX = "compute_suff_stat(sim(30, 12, seed = 1))$XtX with NA at [4, 9] and [9, 4]",
                 naxtx$src[2:4])
  ss_case("err-ss-na-xtx", naxtx)
  infxty <- s
  infxty$Xty[5] <- Inf
  infxty$src <- c(infxty$src[1], Xty = "Xty with Inf at 5", infxty$src[3:4])
  ss_case("err-ss-inf-xty", infxty)
  ss_case("err-ss-colmeans-length", s, X_colmeans = c(1, 2, 3))
  ss_case("err-ss-colmeans-length-nw", s, X_colmeans = c(1, 2, 3), null_weight = 0.1)
  nonsq <- s
  nonsq$XtX <- cbind(s$XtX, s$XtX[, 1])
  nonsq$Xty <- s$Xty[c(1:12, 1)]
  nonsq$src <- c(XtX = "cbind(XtX, XtX[, 1]), 12 by 13", Xty = "Xty[c(1:12, 1)]", s$src[3:4])
  ss_case("err-ss-nonsquare", nonsq)
  # Tall, with an asymmetric top block: Rfast::is.symmetric reads that block and says FALSE, so R
  # warns and then cannot symmetrize. (A symmetric top block is "symmetric" to Rfast, and R goes on
  # with a non-square XtX; the port refuses that input instead.)
  tallasym <- asym
  tallasym$XtX <- rbind(asym$XtX, asym$XtX[1, ])
  tallasym$src <- c(XtX = "rbind(the [2, 5] and [7, 1] asymmetric XtX, its row 1), 13 by 12",
                    asym$src[2:4])
  ss_case("err-ss-tall-asym", tallasym)
  ss_case("err-ss-pw-length", s, prior_weights = rep(1, 3))
}

# --- summary statistics -----------------------------------------------------------------------

rss_from <- function(X, y) {
  ur <- univariate_regression(X, y)
  list(z = ur$betahat / ur$sebetahat, bhat = ur$betahat, shat = ur$sebetahat, R = cor(X),
       n = nrow(X), var_y = var(y))
}

# The first 20 columns that vary over the first 100 rows, so every z-score is finite.
n3cols <- head(which(apply(N3finemapping$X[1:100, ], 2, var) > 0), 20)
n3r <- rss_from(N3finemapping$X[1:100, n3cols], N3finemapping$Y[1:100, 1])
n3r$label <- "N3finemapping$X[1:100, first 20 varying columns] and $Y[1:100, 1]"
scr <- list(z = SummaryConsistency$z[1:15], R = SummaryConsistency$ldref[1:15, 1:15],
            label = "SummaryConsistency[1:15]")
rss_sets <- list(n3small = n3r)
if (full) {
  n3full <- rss_from(N3finemapping$X, N3finemapping$Y[, 1])
  n3full$label <- "N3finemapping$X and $Y[, 1]"
  rss_sets <- c(rss_sets, list(n3 = n3full))
}

rss_case <- function(id, label, inputs, what) {
  src <- vapply(what, function(k) sprintf("%s from %s", k, label), "")
  names(src) <- what
  write_case("rss", id, as.list(src), inputs)
}

gen_rss <- function() {
  for (nm in names(rss_sets)) {
    s <- rss_sets[[nm]]
    lab <- s$label
    rss_case(sprintf("rss-%s-z-n", nm), lab, list(z = s$z, R = s$R, n = s$n), c("z", "R"))
    rss_case(sprintf("rss-%s-z-non", nm), lab, list(z = s$z, R = s$R), c("z", "R"))
    rss_case(sprintf("rss-%s-bhat-n", nm), lab, list(bhat = s$bhat, shat = s$shat, R = s$R, n = s$n),
             c("bhat", "shat", "R"))
    rss_case(sprintf("rss-%s-bhat-vary", nm), lab,
             list(bhat = s$bhat, shat = s$shat, R = s$R, n = s$n, var_y = s$var_y),
             c("bhat", "shat", "R"))
    rss_case(sprintf("rss-%s-z-score", nm), lab, list(z = s$z, R = s$R, n = s$n, z_method = "score"),
             c("z", "R"))
    rss_case(sprintf("rss-%s-z-n-nw", nm), lab, list(z = s$z, R = s$R, n = s$n, null_weight = 0.1),
             c("z", "R"))
    rss_case(sprintf("rss-%s-z-n-nostd", nm), lab, list(z = s$z, R = s$R, n = s$n, standardize = FALSE),
             c("z", "R"))
    rss_case(sprintf("rss-%s-bhat-vary-nw", nm), lab,
             list(bhat = s$bhat, shat = s$shat, R = s$R, n = s$n, var_y = s$var_y, null_weight = 0.1),
             c("bhat", "shat", "R"))
  }
  s <- n3r
  lab <- s$label
  rss_case("rss-z-vary", lab, list(z = s$z, R = s$R, n = s$n, var_y = s$var_y), c("z", "R"))
  rss_case("rss-z-non-nw", lab, list(z = s$z, R = s$R, null_weight = 0.1), c("z", "R"))
  rss_case("rss-score-bhat", lab, list(bhat = s$bhat, shat = s$shat, R = s$R, n = s$n, z_method = "score"),
           c("bhat", "shat", "R"))
  rss_case("rss-est-resid", lab, list(z = s$z, R = s$R, n = s$n, estimate_residual_variance = TRUE),
           c("z", "R"))
  rss_case("rss-max-iter", lab, list(z = s$z, R = s$R, n = s$n, max_iter = 100), c("z", "R"))
  rss_case("rss-shat-scalar", lab, list(bhat = s$bhat, shat = 0.5, R = s$R, n = s$n), c("bhat", "R"))
  rss_case("rss-control", lab,
           list(z = s$z, R = s$R, n = s$n,
                control = list(mismatch_estimator = "map", qc_eigen_tol_rel = 0.01,
                               qc_eigen_tol_abs = 1e-6, artifact_threshold = 0.5,
                               sensitivity_threshold = 10, r_tol = 1e-6, check_prior = FALSE)),
           c("z", "R"))
  rss_case("rss-options", lab,
           list(z = s$z, R = s$R, n = s$n, L = 4, prior_weights = (1:20) / 20, coverage = 0.8,
                estimate_prior_variance = FALSE, residual_variance = 2),
           c("z", "R"))
  rss_case("rss-non-options", lab,
           list(z = s$z, R = s$R, scaled_prior_variance = 0.4, estimate_prior_method = "EM"),
           c("z", "R"))
  naz <- s$z
  naz[c(2, 11)] <- c(NA, NaN)
  rss_case("rss-na-z", lab, list(z = naz, R = s$R, n = s$n), c("z", "R"))
  rss_case("rss-na-z-non", lab, list(z = naz, R = s$R), c("z", "R"))
  namedz <- setNames(s$z, sprintf("snp%02d", 1:20))
  namedR <- s$R
  dimnames(namedR) <- list(names(namedz), names(namedz))
  rss_case("rss-named", lab, list(z = namedz, R = namedR, n = s$n), c("z", "R"))
  rss_case("rss-named-nw", lab, list(z = namedz, R = namedR, n = s$n, null_weight = 0.1), c("z", "R"))
  namedb <- setNames(s$bhat, sprintf("snp%02d", 1:20))
  rss_case("rss-named-bhat-vary", lab,
           list(bhat = namedb, shat = s$shat, R = namedR, n = s$n, var_y = s$var_y), c("bhat", "shat", "R"))
  asymR <- s$R
  asymR[3, 6] <- asymR[3, 6] * (1 + .Machine$double.eps)
  rss_case("rss-asym", lab, list(z = s$z, R = asymR, n = s$n), c("z", "R"))
  rss_case("rss-asym-nw", lab, list(z = s$z, R = asymR, n = s$n, null_weight = 0.1), c("z", "R"))
  rss_case("rss-sc-z-n", scr$label, list(z = scr$z, R = scr$R, n = 1000), c("z", "R"))
  rss_case("rss-sc-z-non", scr$label, list(z = scr$z, R = scr$R), c("z", "R"))
  rss_case("rss-sc-z-non-nw", scr$label, list(z = scr$z, R = scr$R, null_weight = 0.05), c("z", "R"))
  # rss_from() gives an integer n; the bhat, shat and var_y paths with a double one.
  rss_case("rss-dbl-n-bhat", lab, list(bhat = s$bhat, shat = s$shat, R = s$R, n = 100),
           c("bhat", "shat", "R"))
  rss_case("rss-dbl-n-bhat-vary", lab,
           list(bhat = s$bhat, shat = s$shat, R = s$R, n = 100, var_y = s$var_y),
           c("bhat", "shat", "R"))
  # A named shat of length 1 is repeated with its name, and z takes it when bhat has none.
  rss_case("rss-shat-scalar-named", lab, list(bhat = s$bhat, shat = c(se = 0.5), R = s$R, n = s$n),
           c("bhat", "R"))
  rss_case("rss-shat-scalar-named-vary", lab,
           list(bhat = s$bhat, shat = c(se = 0.5), R = s$R, n = s$n, var_y = s$var_y), c("bhat", "R"))
  rss_case("rss-prior-weights-named-nw", lab,
           list(z = s$z, R = s$R, n = s$n, prior_weights = setNames((1:20) / 20, sprintf("snp%02d", 1:20)),
                null_weight = 0.1),
           c("z", "R"))
  # 1 < n < 2 makes the PVE adjustment negative for small |z|: sqrt() warns "NaNs produced".
  rss_case("rss-z-n-low", lab, list(z = s$z, R = s$R, n = 1.5), c("z", "R"))
  rss_case("rss-bhat-n-low", lab, list(bhat = s$bhat, shat = s$shat, R = s$R, n = 1.5),
           c("bhat", "shat", "R"))

  # Errors.
  rss_case("err-rss-z-and-bhat", lab, list(z = s$z, bhat = s$bhat, shat = s$shat, R = s$R, n = s$n),
           c("z", "bhat", "shat", "R"))
  rss_case("err-rss-no-z", lab, list(bhat = s$bhat, R = s$R, n = s$n), c("bhat", "R"))
  rss_case("err-rss-no-r", lab, list(z = s$z, n = s$n), "z")
  zero_shat <- s$shat
  zero_shat[4] <- 0
  rss_case("err-rss-shat-zero", lab, list(bhat = s$bhat, shat = zero_shat, R = s$R, n = s$n),
           c("bhat", "shat", "R"))
  na_bhat <- s$bhat
  na_bhat[5] <- NA
  rss_case("err-rss-bhat-na", lab, list(bhat = na_bhat, shat = s$shat, R = s$R, n = s$n),
           c("bhat", "shat", "R"))
  rss_case("err-rss-shat-length", lab, list(bhat = s$bhat, shat = s$shat[1:5], R = s$R, n = s$n),
           c("bhat", "shat", "R"))
  rss_case("err-rss-r-dim", lab, list(z = s$z[1:19], R = s$R, n = s$n), c("z", "R"))
  rss_case("err-rss-n-one", lab, list(z = s$z, R = s$R, n = 1), c("z", "R"))
  rss_case("err-rss-mixture-p", lab, list(z = s$z, R = s$R, n = s$n,
                                          control = list(mixture_reference_p = 0)), c("z", "R"))
  rss_case("err-rss-nw-one", lab, list(z = s$z, R = s$R, n = s$n, null_weight = 1), c("z", "R"))
  rss_case("err-rss-tol", lab, list(z = s$z, R = s$R, n = s$n, tol = -1), c("z", "R"))
  naR <- s$R
  naR[2, 7] <- NA
  naR[7, 2] <- NA
  rss_case("err-rss-na-r", lab, list(z = s$z, R = naR, n = s$n), c("z", "R"))
  # The original-scale path's sqrt() warnings, then the symmetrize warning and the NA stop.
  rss_case("err-rss-bhat-vary-n-low", lab,
           list(bhat = s$bhat, shat = s$shat, R = s$R, n = 1.5, var_y = s$var_y),
           c("bhat", "shat", "R"))
  rss_case("err-rss-vary-negative", lab,
           list(bhat = s$bhat, shat = s$shat, R = s$R, n = s$n, var_y = -1), c("bhat", "shat", "R"))
  # R with p rows but not p columns: (XtX + t(XtX)) / 2 on the original-scale path, the XtX
  # dimension check on the others.
  wideR <- cbind(s$R, s$R[, 1])
  tallR <- s$R[, 1:19]
  rss_case("err-rss-wide-r-vary", lab,
           list(bhat = s$bhat, shat = s$shat, R = wideR, n = s$n, var_y = s$var_y),
           c("bhat", "shat", "R"))
  rss_case("err-rss-tall-r-vary", lab,
           list(bhat = s$bhat, shat = s$shat, R = tallR, n = s$n, var_y = s$var_y),
           c("bhat", "shat", "R"))
  rss_case("err-rss-wide-r-n", lab, list(z = s$z, R = wideR, n = s$n), c("z", "R"))
  rss_case("err-rss-tall-r-non", lab, list(z = s$z, R = tallR), c("z", "R"))
}

gen_perf <- function() {
  write_case("perf", "perf-unmappable-default", list(X = "unmappable_data$X", y = "unmappable_data$y"),
             list(X = unmappable_data$X, y = unmappable_data$y))
}

for (sl in slices) {
  if (sl == "perf" && !full) next
  switch(sl, individual = gen_individual(), ss = gen_ss(), rss = gen_rss(), perf = gen_perf(),
         stop("unknown slice ", sl))
}
