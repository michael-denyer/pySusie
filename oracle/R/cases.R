# Datasets and the case runner shared by oracle/gen_corpus.R and oracle/fuzz/gen_fuzz.R.
#
# A case is a list with
#   id       directory name, unique within its slice
#   dataset  list(name = <builder>, <builder parameters>)
#   setup    optional character vector of R lines evaluated after the dataset is built
#   fn       the function to call, as R source ("susie", "susieR:::sufficient_stats_constructor")
#   args     named list of R source strings, evaluated against the dataset, in call order
#   seed     integer passed to set.seed() before setup and again immediately before the call
#   trace    optional, TRUE to record every single_effect_update() (default FALSE)
#   expect   optional, "value" (default), "error", or "any"; generation stops when the outcome
#            does not match, so a case that starts or stops erroring is never recorded silently
#   error    with expect = "error", a substring the error message must contain
#
# Source oracle/R/golden.R and library(susieR) before this file.

susier_src <- oracle_susier_src

cases_helper_env <- local({
  env <- NULL
  function() {
    if (is.null(env)) {
      env <<- new.env(parent = globalenv())
      sys.source(file.path(susier_src, "tests/testthat/helper_testthat.R"), envir = env)
    }
    env
  }
})

load_shipped <- function(name) {
  e <- new.env()
  utils::data(list = name, package = "susieR", envir = e)
  get(name, envir = e)
}

load_datafile <- function(name) {
  e <- new.env()
  load(file.path(susier_src, "inst/datafiles", paste0(name, ".RData")), envir = e)
  get(ls(e), envir = e)
}

# X with an LD structure: "indep" (iid normal columns), "ar1" (corr(X_i, X_j) = rho^|i-j|), or
# "block" (blocks of block_size columns sharing a latent factor with weight sqrt(rho)).
draw_ld_matrix <- function(n, p, ld, rho, block_size) {
  Z <- matrix(rnorm(n * p), n, p)
  if (ld == "indep") return(Z)
  if (ld == "ar1") {
    X <- Z
    for (j in seq_len(p)[-1]) X[, j] <- rho * X[, j - 1] + sqrt(1 - rho^2) * Z[, j]
    return(X)
  }
  if (ld == "block") {
    block <- (seq_len(p) - 1L) %/% block_size + 1L
    F <- matrix(rnorm(n * max(block)), n, max(block))
    return(sqrt(rho) * F[, block, drop = FALSE] + sqrt(1 - rho) * Z)
  }
  stop("unknown ld structure: ", ld)
}

dataset_builders <- list(
  N2finemapping = function(y_col) {
    d <- load_shipped("N2finemapping")
    list(X = d$X, y = d$Y[, y_col], true_coef = d$true_coef[, y_col])
  },
  N3finemapping = function(y_col) {
    d <- load_shipped("N3finemapping")
    list(X = d$X, y = d$Y[, y_col], true_coef = d$true_coef[, y_col])
  },
  # `cols` keeps the first columns only, which drops the scaling attributes of the shipped X.
  unmappable_data = function(cols) {
    d <- load_shipped("unmappable_data")
    list(X = d$X[, seq_len(cols), drop = FALSE], y = d$y)
  },
  # `cols` keeps the first columns only: the shipped X is 47 by 7430, whose XtX takes 421 MiB.
  data_small = function(cols = NULL) {
    d <- load_shipped("data_small")
    X <- if (is.null(cols)) d$X else d$X[, seq_len(cols), drop = FALSE]
    list(X = X, y = d$y)
  },
  FinemappingConvergence = function() {
    d <- load_shipped("FinemappingConvergence")
    d[c("XtX", "Xty", "yty", "n", "z", "true_coef")]
  },
  FinemappingConvergence1k = function() {
    d <- load_datafile("FinemappingConvergence1k")
    d[c("XtX", "Xty", "yty", "n", "z", "true_coef")]
  },
  SummaryConsistency = function() {
    d <- load_shipped("SummaryConsistency")
    list(z = d$z, R = d$ldref, flip_id = d$flip_id, signal_id = d$signal_id)
  },
  SummaryConsistency1k = function() {
    d <- load_datafile("SummaryConsistency1k")
    list(z = d$z, R = d$ldref, flip_id = d$flip_id, signal_id = d$signal_id)
  },
  # susieR's own test simulation, from tests/testthat/helper_testthat.R at the pinned commit.
  simulate_regression = function(sim_seed, n = 100, p = 50, k = 3, signal_sd = 1, noise_sd = 1,
                                 center = TRUE, scale = TRUE) {
    set.seed(sim_seed)
    s <- cases_helper_env()$simulate_regression(n = n, p = p, k = k, signal_sd = signal_sd,
                                                noise_sd = noise_sd, center = center, scale = scale)
    list(X = s$X, y = s$y, beta = s$beta)
  },
  # Correlated designs for credible-set sampling and fuzzing. Effects sit on k distinct columns.
  sim_ld = function(sim_seed, n, p, ld = "indep", rho = 0, block_size = 10, k = 1,
                    effect_sd = 1, noise_sd = 1) {
    set.seed(sim_seed)
    X <- draw_ld_matrix(n, p, ld, rho, block_size)
    beta <- numeric(p)
    if (k > 0) beta[sort(sample.int(p, k))] <- rnorm(k, sd = effect_sd)
    y <- drop(X %*% beta) + rnorm(n, sd = noise_sd)
    list(X = X, y = y, beta = beta)
  },
  # Two causal blocks and a decoy block correlated with both, each of `block` near-duplicate
  # columns, then independent noise columns. The first IBSS pass tends to pick the decoy, so
  # refinement has a candidate to accept, and the credible sets are about one block wide.
  sim_decoy = function(sim_seed, n = 300, block = 12, noise_cols = 40, within = 0.995, mix = 0.65,
                       effect = 0.35) {
    set.seed(sim_seed)
    fB <- rnorm(n)
    fC <- rnorm(n)
    fA <- mix * (fB + fC) + sqrt(1 - 2 * mix^2) * rnorm(n)
    clones <- function(f) sqrt(within) * f + sqrt(1 - within) * matrix(rnorm(n * block), n, block)
    X <- cbind(clones(fA), clones(fB), clones(fC), matrix(rnorm(n * noise_cols), n, noise_cols))
    list(X = X, y = effect * (fB + fC) + rnorm(n))
  },
  # The piecewise-constant mean of susie_trendfilter()'s example, with segments of 10 * n_rep
  # points (n_rep = 5 is the example's 400 points), plus standard normal noise.
  changepoint = function(sim_seed, n_rep = 5) {
    set.seed(sim_seed)
    seg <- 10 * n_rep
    mu <- c(rep(0, seg), rep(1, seg), rep(3, seg), rep(-2, seg), rep(0, 4 * seg))
    list(y = mu + rnorm(length(mu)), mu = mu)
  },
  # One region of the shipped rss_mismatch_cases, as the rss_mismatch vignette uses it. The
  # bindings are the region's own fields: z, R or X, n, and by region B, z_clean, flip_id,
  # causal, z_insample and R_insample.
  rss_mismatch = function(case) {
    d <- load_shipped("rss_mismatch_cases")[[case]]
    if (is.null(d)) stop("rss_mismatch_cases has no region ", case)
    d
  },
  # Everything comes from the case's setup lines.
  none = function() list()
)

# kriging_rss() returns a ggplot object beside its table. The table is the part the port
# reproduces, so the diagnostics cases call this.
kriging_conditional_dist <- function(...) kriging_rss(...)$conditional_dist

# A call that draws random numbers, with the generator's state after it: `.Random.seed` without
# its kind code, which is the position of the Mersenne Twister and its 624 words. A port that
# returns the same values from a different number of draws fails on the state.
with_seed_after <- function(value) list(value = value, seed_after = .Random.seed[-1])
rnorm_draws <- function(...) with_seed_after(rnorm(...))
rbinom_draws <- function(...) with_seed_after(rbinom(...))
rmultinom_draws <- function(...) with_seed_after(rmultinom(...))

# What one row of the R_mismatch trace computes from the squared residuals and their scales
# (compute_R_mismatch_state in R/rss_mismatch.R): the Spearman correlation, the ranks it is the
# Pearson correlation of, and the mean, median, maximum and standard deviation of each vector.
spearman_case <- function(x, y) {
  stats <- function(v) list(mean = mean(v), median = median(v), max = max(v), sd = sd(v), rank = rank(v))
  list(cor = suppressWarnings(cor(x, y, method = "spearman")), x = stats(x), y = stats(y))
}

# The joint mixture fit of multi-panel susie_rss(), which fit_multi_panel_two_stage() runs only
# for its omega and then discards (R/susie_rss_utils.R): susie_rss(..., init_only = TRUE) returns
# the ss_mixture data and params after the single-panel sub-fits, and susie_workhorse() fits them.
panel_stage1_case <- function(...) {
  objects <- susie_rss(..., init_only = TRUE)
  susieR:::susie_workhorse(objects$data, objects$params)
}

# The getter cases fit first and then call the getter, so a case's inputs are data and options
# and never a fitted object. The fit is susie() when the arguments have X and y, susie_ss() when
# they have XtX, and susie_rss() otherwise. Arguments the helper names itself do not reach it.
# Each helper takes `...` first, so R matches its own arguments by their whole names: otherwise
# `X` would match `Xcorr`, and `n` would match `num_samples`.
fit_from <- function(...) {
  args <- list(...)
  fn <- if (all(c("X", "y") %in% names(args))) susie
        else if ("XtX" %in% names(args)) susie_ss
        else susie_rss
  do.call(fn, args)
}
# susie_get_posterior_samples(), with the generator's state after the fit and the draws.
posterior_samples_case <- function(..., num_samples) {
  fit <- fit_from(...)
  with_seed_after(susie_get_posterior_samples(fit, num_samples))
}
cs_attainable_case <- function(..., coverage = 0.95, ethres = NULL, dedup = TRUE) {
  susie_get_cs_attainable(fit_from(...), coverage = coverage, ethres = ethres, dedup = dedup)
}
# get_cs_correlation() from the X of the fit, from `Xcorr` when it is given, or from neither.
cs_correlation_case <- function(..., max = FALSE, Xcorr = NULL, neither = FALSE) {
  fit <- fit_from(...)
  if (neither) return(get_cs_correlation(fit, max = max))
  if (!is.null(Xcorr)) return(get_cs_correlation(fit, Xcorr = Xcorr, max = max))
  get_cs_correlation(fit, X = list(...)$X, max = max)
}
# susie_get_cs() on a fit, from the X of the fit or from `Xcorr`.
get_cs_case <- function(..., cs_extension_corr = NULL, Xcorr = NULL, coverage = 0.95,
                        min_abs_corr = 0.5) {
  fit <- fit_from(...)
  if (!is.null(Xcorr))
    return(susie_get_cs(fit, Xcorr = Xcorr, coverage = coverage, min_abs_corr = min_abs_corr,
                        cs_extension_corr = cs_extension_corr))
  susie_get_cs(fit, X = list(...)$X, coverage = coverage, min_abs_corr = min_abs_corr,
               cs_extension_corr = cs_extension_corr)
}

# The getters that read slot weights, each on the fit of its other arguments. A getter's own
# `prior_tol` is `getter_prior_tol` here, because `prior_tol` is the fit's.
coef_case <- function(...) coef(fit_from(...))
predict_case <- function(..., newx, type = "response") {
  fit <- fit_from(...)
  if (missing(newx)) predict(fit, type = type) else predict(fit, newx, type = type)
}
posterior_mean_case <- function(..., getter_prior_tol = 1e-9) {
  susie_get_posterior_mean(fit_from(...), prior_tol = getter_prior_tol)
}
posterior_sd_case <- function(..., getter_prior_tol = 1e-9) {
  susie_get_posterior_sd(fit_from(...), prior_tol = getter_prior_tol)
}
pip_case <- function(..., prune_by_cs = FALSE, getter_prior_tol = 1e-9) {
  susie_get_pip(fit_from(...), prune_by_cs = prune_by_cs, prior_tol = getter_prior_tol)
}

# Bindings every dataset with X and y gains on first use: n = nrow(X); bhat, shat and z from
# univariate_regression(X, drop(y)) with its defaults; R = cor(X); var_y = var(drop(y)); and
# XtX, Xty, yty, X_colmeans and y_mean from compute_suff_stat(X, drop(y)). drop() matters only for
# data_small, whose shipped y is a 47 by 1 matrix that compute_suff_stat rejects. A binding the
# builder already set is kept.
add_derived <- function(env) {
  if (!all(c("X", "y") %in% names(env))) return(env)
  derive <- function(name, expr) {
    if (!exists(name, envir = env, inherits = FALSE)) {
      do.call(delayedAssign, list(name, expr, env, env))
    }
  }
  derive(".uni", quote(univariate_regression(X, drop(y))))
  derive(".ss", quote(compute_suff_stat(X, drop(y))))
  derive("n", quote(nrow(X)))
  derive("bhat", quote(.uni$betahat))
  derive("shat", quote(.uni$sebetahat))
  derive("z", quote(bhat / shat))
  derive("R", quote(cor(X)))
  derive("var_y", quote(var(drop(y))))
  derive("XtX", quote(.ss$XtX))
  derive("Xty", quote(.ss$Xty))
  derive("yty", quote(.ss$yty))
  derive("X_colmeans", quote(.ss$X_colmeans))
  derive("y_mean", quote(.ss$y_mean))
  env
}

dataset_key <- function(spec) jsonlite::toJSON(spec, auto_unbox = TRUE, digits = NA)

dataset_cache <- new.env()

build_dataset <- function(spec) {
  key <- dataset_key(spec)
  if (!is.null(dataset_cache[[key]])) return(dataset_cache[[key]])
  builder <- dataset_builders[[spec$name]]
  if (is.null(builder)) stop("unknown dataset: ", spec$name)
  env <- list2env(do.call(builder, spec[setdiff(names(spec), "name")]),
                  envir = new.env(parent = globalenv()))
  env <- add_derived(env)
  assign(key, env, envir = dataset_cache)
  env
}

case_call_text <- function(case) {
  args <- unlist(case$args)
  if (!length(args)) return(paste0(case$fn, "()"))
  paste0(case$fn, "(", paste(names(args), "=", args, collapse = ", "), ")")
}

# Case arguments and setup lines are R source by design: they come from the committed case files
# under oracle/cases/ or from gen_fuzz.R, never from outside the repository.
eval_text <- function(text, env) eval(parse(text = text, keep.source = FALSE), envir = env)

# Runs one case and writes it as a golden case under out_dir/<id>/. Returns the outcome.
run_case <- function(case, out_dir, oracle_extra = NULL) {
  expect <- if (is.null(case$expect)) "value" else case$expect
  # An oracle whose R has another outcome on a case names it in oracle_expect_overrides.
  override <- get0("oracle_expect_overrides", ifnotfound = list())[[case$id]]
  if (!is.null(override)) expect <- override
  stopifnot(is.character(case$id), length(case$id) == 1L, grepl("^[A-Za-z0-9._-]+$", case$id),
            is.numeric(case$seed), expect %in% c("value", "error", "any"))
  if (expect == "error" && !(is.character(case$error) && length(case$error) == 1L && nzchar(case$error)))
    stop("case ", case$id, ": expect = \"error\" needs `error`, a substring of the expected message")
  seed <- as.integer(case$seed)
  fail <- function(e) stop("case ", case$id, ": ", conditionMessage(e), call. = FALSE)
  # Each case gets its own frame, so setup lines never leak into another case on the same dataset.
  inputs <- tryCatch({
    env <- new.env(parent = build_dataset(case$dataset))
    set.seed(seed)
    for (line in unlist(case$setup)) eval_text(line, env)
    lapply(case$args, eval_text, env = env)
  }, error = fail)
  call <- case_call_text(case)
  set.seed(seed)
  res <- golden_capture(eval_text(call, env), trace = isTRUE(case$trace), catch_errors = TRUE)
  outcome <- if (inherits(res$value, "error")) "error" else "value"
  if (expect != "any" && outcome != expect) {
    stop("case ", case$id, ": expected ", expect, ", got ", outcome,
         if (outcome == "error") paste0(": ", res$value$message), call. = FALSE)
  }
  if (expect == "error" && !grepl(case$error, res$value$message, fixed = TRUE)) {
    stop("case ", case$id, ": expected an error containing \"", case$error, "\", got: ",
         res$value$message, call. = FALSE)
  }
  tryCatch(write_golden_case(file.path(out_dir, case$id), case$id, call = call, inputs = inputs,
                             output = res$value, messages = res$messages, trace = res$trace,
                             seed = seed, oracle_extra = oracle_extra),
           error = fail)
  outcome
}

read_case_file <- function(path) {
  doc <- jsonlite::read_json(path, simplifyVector = FALSE)
  if (is.null(doc$cases)) stop(path, ": no cases")
  doc
}

# SHA-256 lines for every file under root, as "<sha256>  <path relative to root>", in C-locale order.
hash_tree <- function(root, prefix = "") {
  files <- sort(list.files(root, recursive = TRUE, all.files = TRUE), method = "radix")
  sums <- unname(tools::sha256sum(file.path(root, files)))
  paste0(sums, "  ", prefix, files)
}
