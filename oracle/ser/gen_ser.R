# Traces every single_effect_regression() call inside real susie() and susie_rss() fits and writes
# one golden case per fit (format v1, docs/golden-format.md) under out/ser-<entry>/.
#
#   oracle/run.sh oracle/ser/gen_ser.R <fixtures|full>
#
# `fixtures` fits simulate_regression seed 1, committed under tests/fixtures/ser/. `full` fits
# N3finemapping (Y[, 1]) and simulate_regression seeds 1 to 20, for corpus/ser/, which is generated
# and never committed. Every dataset is fitted with susie() and susie_rss() under each prior method.
#
# A case packs its calls as columns. `inputs` holds what single_effect_regression() reads for
# effect l (model$residuals, residual_variance and V[l], plus predictor_weights and pi, which are
# constant over a fit and checked to be), and the guards that select the Gaussian scalar-prior
# path. `output` holds what it writes for effect l and the warnings raised during the call.
source("oracle/R/golden.R")
suppressPackageStartupMessages(library(susieR))

args <- commandArgs(trailingOnly = TRUE)
mode <- if (length(args)) args[[1]] else "fixtures"
stopifnot(mode %in% c("fixtures", "full"))
full <- mode == "full"

# simulate_regression() lives in susieR's test helpers, which the installed package excludes. Only
# that definition is evaluated, not the whole helper file.
local({
  helper <- file.path(Sys.getenv("SUSIE_SUSIER_SRC", "/opt/susieR-src"), "tests/testthat/helper_testthat.R")
  for (e in parse(helper)) {
    if (is.call(e) && identical(e[[1]], as.name("<-")) &&
        identical(e[[2]], as.name("simulate_regression"))) eval(e, globalenv())
  }
})
stopifnot(is.function(simulate_regression))

ser_state <- new.env()

.ser_trace_entry <- function(data, params, model, l) {
  st <- ser_state
  if (l == 1L) st$iter <- st$iter + 1L
  if (is.null(st$pw)) {
    st$pw <- model$predictor_weights
    st$pi <- model$pi
  }
  st$warn_mark <- length(st$warnings)
  st$cur <- list(
    iter = st$iter, l = as.integer(l),
    data_class = class(data)[1],
    method = params$estimate_prior_method,
    use_NIG = isTRUE(params$use_NIG),
    unmappable_effects = params$unmappable_effects,
    shat2_inflated = !is.null(model$shat2_inflation),
    same_predictor_weights = identical(model$predictor_weights, st$pw),
    same_prior_weights = identical(model$pi, st$pi),
    check_null_threshold = params$check_null_threshold,
    residuals = model$residuals,
    residual_variance = model$residual_variance,
    V_init = model$V[l]
  )
}

.ser_trace_exit <- function(model, l) {
  st <- ser_state
  cur <- st$cur
  cur$alpha <- model$alpha[l, ]
  cur$mu <- model$mu[l, ]
  cur$mu2 <- model$mu2[l, ]
  cur$lbf_variable <- model$lbf_variable[l, ]
  cur$lbf_model <- model$lbf[l]
  cur$V <- model$V[l]
  cur$KL <- model$KL[l]
  cur$warnings <- st$warnings[seq_len(length(st$warnings) - st$warn_mark) + st$warn_mark]
  st$calls[[length(st$calls) + 1L]] <- cur
}
assign(".ser_trace_entry", .ser_trace_entry, envir = globalenv())
assign(".ser_trace_exit", .ser_trace_exit, envir = globalenv())

# Evaluates a fit with single_effect_regression() traced, capturing messages and warnings in order.
# Each IBSS iteration updates effects 1 to L in turn, so a complete trace holds L * niter calls in
# that order; the fit is refused otherwise. Returns the fit's niter.
ser_fit <- function(expr) {
  st <- ser_state
  st$iter <- 0L
  st$calls <- list()
  st$warnings <- character()
  st$messages <- list()
  st$pw <- NULL
  st$pi <- NULL
  ns <- asNamespace("susieR")
  suppressMessages(trace("single_effect_regression", where = ns, print = FALSE,
                         tracer = quote(.GlobalEnv$.ser_trace_entry(data, params, model, l)),
                         exit = quote(.GlobalEnv$.ser_trace_exit(returnValue(), l))))
  on.exit(suppressMessages(untrace("single_effect_regression", where = ns)), add = TRUE)
  fit <- withCallingHandlers(
    expr,
    message = function(m) {
      st$messages[[length(st$messages) + 1L]] <- list(class = "message", text = conditionMessage(m))
      invokeRestart("muffleMessage")
    },
    warning = function(w) {
      st$warnings <- c(st$warnings, conditionMessage(w))
      st$messages[[length(st$messages) + 1L]] <- list(class = "warning", text = conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  L <- nrow(fit$alpha)
  niter <- as.integer(fit$niter)
  stopifnot(identical(calls_vector(st$calls, "l", integer(1)), rep(seq_len(L), niter)),
            identical(calls_vector(st$calls, "iter", integer(1)), rep(seq_len(niter), each = L)))
  niter
}

# One p-by-K matrix from a per-call vector field, refusing ragged lengths.
calls_matrix <- function(calls, field, p) {
  cols <- lapply(calls, `[[`, field)
  stopifnot(all(lengths(cols) == p))
  matrix(as.double(unlist(cols)), nrow = p)
}

calls_vector <- function(calls, field, type) {
  vapply(calls, function(r) r[[field]], type)
}

write_ser_case <- function(entry, case_id, call, fit_info, seed) {
  calls <- ser_state$calls
  stopifnot(length(calls) > 0)
  p <- length(ser_state$pw)
  dbl <- function(f) calls_vector(calls, f, numeric(1))
  warn_call <- rep(seq_along(calls), vapply(calls, function(r) length(r$warnings), 0L))
  inputs <- list(
    fit = fit_info,
    predictor_weights = ser_state$pw,
    prior_weights = ser_state$pi,
    iter = calls_vector(calls, "iter", integer(1)),
    l = calls_vector(calls, "l", integer(1)),
    data_class = calls_vector(calls, "data_class", character(1)),
    method = calls_vector(calls, "method", character(1)),
    use_NIG = calls_vector(calls, "use_NIG", logical(1)),
    unmappable_effects = calls_vector(calls, "unmappable_effects", character(1)),
    shat2_inflated = calls_vector(calls, "shat2_inflated", logical(1)),
    same_predictor_weights = calls_vector(calls, "same_predictor_weights", logical(1)),
    same_prior_weights = calls_vector(calls, "same_prior_weights", logical(1)),
    check_null_threshold = dbl("check_null_threshold"),
    residuals = calls_matrix(calls, "residuals", p),
    residual_variance = dbl("residual_variance"),
    V_init = dbl("V_init")
  )
  output <- list(
    alpha = calls_matrix(calls, "alpha", p),
    mu = calls_matrix(calls, "mu", p),
    mu2 = calls_matrix(calls, "mu2", p),
    lbf_variable = calls_matrix(calls, "lbf_variable", p),
    lbf_model = dbl("lbf_model"),
    V = dbl("V"),
    KL = dbl("KL"),
    warn_call = as.integer(warn_call),
    warn_text = as.character(unlist(lapply(calls, `[[`, "warnings")))
  )
  write_golden_case(file.path("out", paste0("ser-", entry), case_id), case_id, call,
                    inputs, output, ser_state$messages, seed = seed)
  cat(case_id, ": ", length(calls), " calls\n", sep = "")
}

# The prior-method sweep. "none" is what susieR's params code sets when estimate_prior_variance is
# FALSE.
methods <- list(
  optim = list(estimate_prior_method = "optim"),
  EM = list(estimate_prior_method = "EM"),
  simple = list(estimate_prior_method = "simple"),
  none = list(estimate_prior_variance = FALSE)
)
method_arg <- function(m) {
  a <- methods[[m]]
  paste(names(a), vapply(a, deparse, ""), sep = " = ", collapse = ", ")
}

fit_dataset <- function(dataset, X, y, seed) {
  n <- nrow(X)
  ss <- univariate_regression(X, y)
  z <- ss$betahat / ss$sebetahat
  R <- cor(X)
  for (m in names(methods)) {
    info <- list(dataset = dataset, method_arg = m, L = 10L, n = n, p = ncol(X))
    set.seed(seed)
    niter <- ser_fit(do.call(susie, c(list(X = X, y = y, L = 10), methods[[m]])))
    write_ser_case("susie", sprintf("ser-susie-%s-%s", dataset, m),
                   sprintf("susie(X, y, L = 10, %s)", method_arg(m)),
                   c(list(entry = "susie", niter = niter), info), seed)
    set.seed(seed)
    niter <- ser_fit(do.call(susie_rss, c(list(z = z, R = R, n = n, L = 10), methods[[m]])))
    write_ser_case("rss", sprintf("ser-rss-%s-%s", dataset, m),
                   sprintf("susie_rss(z, R = cor(X), n = n, L = 10, %s)", method_arg(m)),
                   c(list(entry = "susie_rss", niter = niter), info), seed)
  }
}

# The SER helpers called directly on values no fit produces: NA, NaN, both infinities, signed
# zeros, a subnormal and a negative shat2, plus log posterior odds that exercise max()'s NA and
# NaN rules.
gen_edge <- function() {
  ns <- asNamespace("susieR")
  betahat <- c(1.5, -2, 0, -0, 1e-300, 1e300, NA, NaN, Inf, -Inf, 3, 3, 3, 3, 0.7, 2, 4)
  shat2 <- c(0.5, 1e-20, 1, 2, 0, 3, 1, 1, 1, 1, NA, NaN, Inf, -Inf, -0.5, 5e-324, 1e-300)
  V <- c(0, 1e-10, 0.3, 1, 1e6)
  set.seed(505)
  pi <- runif(length(betahat))
  pi[2] <- 0
  pi <- pi / sum(pi)
  lbf <- sapply(V, function(v) ns$gaussian_ser_lbf(betahat, shat2, v))
  stab <- ns$lbf_stabilization(lbf[, 3], pi, shat2)
  weights <- ns$compute_posterior_weights(stab$lpo)
  moments <- lapply(V, function(v) ns$gaussian_ser_moments(betahat, shat2, v))
  post_mean <- sapply(moments, `[[`, "post_mean")
  post_mean2 <- sapply(moments, `[[`, "post_mean2")
  lpo_cases <- list(nan = c(1, NaN, 2), na = c(1, NA, NaN, 2), nan_na = c(NaN, NA),
                    zeros = c(-0, 0), inf = c(1, Inf), single = -3)
  lpo_weights <- lapply(lpo_cases, ns$compute_posterior_weights)

  # optimize_scalar_prior_variance on closed-form model log Bayes factors, for the paths no fit
  # reached: Brent warnings, a nonzero check_null_threshold, and NaN comparisons, where R stops.
  lbf_models <- list(
    nan_above = function(v) if (v > 10) NaN else -(log(v) - 1)^2,
    quad = function(v) -(v - 2)^2,
    nan = function(v) NaN)
  prior_cases <- list(
    list("nan_above", "optim", 1, 0), list("quad", "optim", 1, 0), list("quad", "optim", 1, 3),
    list("quad", "optim", 1, 5), list("quad", "optim", 0, 0), list("quad", "simple", 1, 5),
    list("quad", "simple", 1, -0.5), list("quad", "none", 1, 5), list("nan", "simple", 1, 0),
    list("nan", "optim", 1, 0))
  prior_runs <- lapply(prior_cases, function(cs) {
    f <- lbf_models[[cs[[1]]]]
    warnings <- character()
    res <- withCallingHandlers(
      tryCatch(list(V = ns$optimize_scalar_prior_variance(
        cs[[3]], cs[[2]], function(x) -f(exp(x)), f, 0, c(-30, 15), "log", cs[[4]]), error = ""),
        error = function(e) list(V = NA_real_, error = conditionMessage(e))),
      warning = function(w) {
        warnings <<- c(warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
      })
    c(res, list(warnings = warnings))
  })
  prior_warn_call <- rep(seq_along(prior_runs), vapply(prior_runs, function(r) length(r$warnings), 0L))

  write_golden_case(file.path("out", "ser-edge", "ser-edge-helpers"), "ser-edge-helpers",
                    "the SER helpers on edge values", list(
    betahat = betahat, shat2 = shat2, V = V, prior_weights = pi, lpo_cases = lpo_cases,
    prior_lbf_model = vapply(prior_cases, `[[`, "", 1),
    prior_method = vapply(prior_cases, `[[`, "", 2),
    prior_V_init = vapply(prior_cases, `[[`, 0, 3),
    prior_threshold = vapply(prior_cases, `[[`, 0, 4)), list(
    prior_V = vapply(prior_runs, `[[`, 0, "V"),
    prior_error = vapply(prior_runs, `[[`, "", "error"),
    prior_warn_call = as.integer(prior_warn_call),
    prior_warn_text = as.character(unlist(lapply(prior_runs, `[[`, "warnings"))),
    lbf = lbf, stab_lbf = stab$lbf, stab_lpo = stab$lpo,
    alpha = weights$alpha, lbf_model = weights$lbf_model,
    post_mean = post_mean, post_mean2 = post_mean2,
    e_loglik = ns$gaussian_ser_posterior_e_loglik(weights$alpha, post_mean[, 3],
                                                  post_mean2[, 3], betahat, shat2),
    lpo_alpha = lapply(lpo_weights, `[[`, "alpha"),
    lpo_lbf_model = vapply(lpo_weights, `[[`, 0, "lbf_model")))
  cat("ser-edge-helpers\n")
}
gen_edge()

if (full) {
  data(N3finemapping)
  fit_dataset("n3", N3finemapping$X, N3finemapping$Y[, 1], 1L)
}
for (seed in if (full) 1:20 else 1L) {
  set.seed(seed)
  sim <- simulate_regression()
  fit_dataset(sprintf("sim%02d", seed), sim$X, sim$y, seed)
}
