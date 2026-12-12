# R-in-the-loop differential fuzzing: draws random but valid fine-mapping problems across M1, M2a,
# M2b and M3 entry points and options and writes each as a golden case, so the Rust port and Python
# package can be diffed against fresh oracle output.
#
#   oracle/run.sh oracle/fuzz/gen_fuzz.R <seed> <count>
#
# Writes out/fuzz/seed-<seed>/<case-id>/ (golden format v1), out/fuzz/seed-<seed>/cases.json (the
# drawn cases in the oracle/cases format, so any case can be promoted into a corpus slice), and
# out/fuzz/seed-<seed>.lock (SHA-256 of every file). Case i depends only on (seed, i), never on
# count. An R error is recorded as the case's output, as in the rss-errors slice.
#
# Every drawn case targets an entry point exposed by pysusie. On macOS arm64 (Darwin),
# Armadillo-dependent paths (SuSiE-ash and mr.ash / mr.ash.rss) are intentionally refused by
# pysusie, so those draws are skipped on Darwin while keeping Linux x86_64 (seed, i) streams
# unchanged.
suppressPackageStartupMessages(library(susieR))
source("oracle/R/golden.R")
source("oracle/R/identity.R")
source("oracle/R/cases.R")
source("oracle/R/mrash.R")
source("oracle/R/outcome.R")
source("oracle/R/sparse.R")

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L || !all(grepl("^[0-9]+$", args))) stop("usage: oracle/fuzz/gen_fuzz.R <seed> <count>")
seed <- as.numeric(args[[1]])
count <- as.integer(args[[2]])
if (seed > .Machine$integer.max) stop("seed must be below 2^31")
if (is.na(count) || count < 1L) stop("count must be a positive integer")

# macOS arm64 refuses Armadillo-dependent paths (ash, mr.ash, mr.ash.rss); skip them on Darwin.
allow_armadillo <- Sys.info()[["sysname"]] != "Darwin"

# A per-case seed that depends on (seed, i) only.
fuzz_case_seed <- function(seed, i) as.integer((seed * 1000003 + i) %% .Machine$integer.max)

pick <- function(x) x[sample.int(length(x), 1L)]
chance <- function(prob) runif(1L) < prob

draw_ld_dataset <- function(case_seed, n_range = 50:400, p_range = 10:200, max_k = 5L) {
  n <- sample(n_range, 1L)
  # pick, not sample: sample(12L, 1L) draws from 1:12, so a one-value p_range would not hold.
  p <- pick(p_range)
  ld <- pick(c("indep", "ar1", "block"))
  list(
    name = "sim_ld",
    sim_seed = case_seed,
    n = n,
    p = p,
    ld = ld,
    rho = if (ld == "indep") 0 else as.numeric(pick(c("0.3", "0.5", "0.7", "0.9", "0.95"))),
    block_size = sample(2:min(25L, max(2L, p)), 1L),
    k = sample(0:min(max_k, p), 1L),
    effect_sd = as.numeric(pick(c("0.1", "0.25", "0.5", "1", "2"))),
    noise_sd = 1
  )
}

draw_prior_arg <- function(allow_em = TRUE, allow_fixed = TRUE) {
  methods <- if (allow_em) c("optim", "EM", "simple", "none") else c("optim", "simple", "none")
  if (!allow_fixed) methods <- setdiff(methods, "none")
  prior <- pick(methods)
  if (prior == "none") {
    list(estimate_prior_variance = "FALSE")
  } else {
    list(estimate_prior_method = sprintf('"%s"', prior))
  }
}

draw_slot_prior <- function() {
  if (chance(0.5)) {
    pick(c("slot_prior_betabinom()", "slot_prior_betabinom(1, 2)", "slot_prior_betabinom(2, 5)"))
  } else {
    pick(c(
      "slot_prior_poisson(C = 2)",
      "slot_prior_poisson(C = 3, nu = 2)",
      "slot_prior_poisson(C = 2, update_schedule = \"batch\")"
    ))
  }
}

draw_mixture_args <- function() {
  grid <- pick(c("c(0.01, 0.05, 0.2)", "c(0.02, 0.1, 0.4, 0.8)", "c(0.05, 0.25)"))
  out <- list(prior_variance_grid = grid)
  if (chance(0.5)) {
    out$mixture_weights <- if (grid == "c(0.05, 0.25)") {
      "c(0.3, 0.7)"
    } else if (grid == "c(0.01, 0.05, 0.2)") {
      "c(0.5, 0.3, 0.2)"
    } else {
      "c(0.4, 0.3, 0.2, 0.1)"
    }
  }
  out
}

draw_common_opts <- function(p, max_l = 12L, allow_null_weight = TRUE) {
  l_cap <- min(max_l, p)
  opts <- list(
    L = as.character(sample.int(l_cap, 1L)),
    coverage = pick(c("0.5", "0.8", "0.9", "0.95", "0.99")),
    min_abs_corr = pick(c("0", "0.1", "0.3", "0.5", "0.7", "0.9"))
  )
  if (allow_null_weight) {
    opts$null_weight <- pick(c("0", "0", "0.05", "0.1", "0.3"))
  }
  if (chance(0.2)) opts$track_fit <- "TRUE"
  if (chance(0.2)) opts$cs_extension_corr <- pick(c("0.9", "0.95", "0.99"))
  opts
}

# Draws a mode-consistent set of options for susie, susie_ss, or susie_rss.
draw_core_fit <- function(case_seed, family) {
  modes <- if (allow_armadillo) {
    c("plain", "plain", "plain", "nig", "mixture", "slot", "inf", "ash")
  } else {
    c("plain", "plain", "plain", "nig", "mixture", "slot", "inf")
  }
  mode <- pick(modes)
  if (mode == "inf") {
    p <- sample(12:60, 1L)
    dataset <- draw_ld_dataset(case_seed, n_range = (p + 20L):(p + 160L), p_range = p:p, max_k = 4L)
  } else if (mode == "ash") {
    dataset <- draw_ld_dataset(case_seed, n_range = 60:180, p_range = 15:55, max_k = 4L)
  } else {
    dataset <- draw_ld_dataset(case_seed, n_range = 50:300, p_range = 12:150, max_k = 5L)
  }

  has_n <- TRUE
  if (family == "susie") {
    fn <- "susie"
    data_args <- list(X = "X", y = "y")
  } else if (family == "susie_ss") {
    fn <- "susie_ss"
    data_args <- list(XtX = "XtX", Xty = "Xty", yty = "yty", n = "n")
  } else {
    fn <- "susie_rss"
    # inf, ash and NIG require n; allow omitted n only on plain/mixture/slot.
    variant <- if (mode %in% c("inf", "ash", "nig")) {
      pick(c("z_n", "bhat_shat"))
    } else {
      pick(c("z_n", "z_only", "bhat_shat"))
    }
    has_n <- variant != "z_only"
    data_args <- switch(
      variant,
      z_n = list(z = "z", R = "R", n = "n"),
      z_only = list(z = "z", R = "R"),
      bhat_shat = list(bhat = "bhat", shat = "shat", R = "R", n = "n")
    )
  }

  allow_nw <- !(mode %in% c("mixture", "ash", "nig"))
  max_l <- if (mode %in% c("ash", "inf")) 6L else 12L
  opts <- draw_common_opts(dataset$p, max_l = max_l, allow_null_weight = allow_nw)

  extra <- list()
  if (mode == "plain") {
    extra <- draw_prior_arg(allow_em = TRUE)
    if (chance(0.25) && dataset$p <= 80L) {
      opts$L <- as.character(sample.int(min(5L, dataset$p), 1L))
      extra$refine <- "TRUE"
    } else if (chance(0.25) && dataset$p >= 4L) {
      opts$L <- as.character(sample(4:min(12L, dataset$p), 1L))
      extra$L_greedy <- as.character(sample(1:3, 1L))
    }
  } else if (mode == "nig") {
    extra$estimate_residual_method <- '"NIG"'
    if (chance(0.35)) extra$slot_prior <- draw_slot_prior()
  } else if (mode == "mixture") {
    extra <- draw_mixture_args()
    if (chance(0.35)) extra$slot_prior <- draw_slot_prior()
  } else if (mode == "slot") {
    extra <- c(draw_prior_arg(allow_em = TRUE), list(slot_prior = draw_slot_prior()))
  } else if (mode == "inf") {
    extra <- c(draw_prior_arg(allow_em = TRUE), list(unmappable_effects = '"inf"'))
    if (chance(0.3)) extra$slot_prior <- draw_slot_prior()
  } else if (mode == "ash") {
    ash_mode <- pick(c('"ash"', '"ash_filter_archived"'))
    allow_em <- fn != "susie"
    extra <- c(draw_prior_arg(allow_em = allow_em), list(
      unmappable_effects = ash_mode,
      max_iter = "25"
    ))
    if (chance(0.3)) extra$slot_prior <- draw_slot_prior()
  }

  if (!has_n) opts$L <- as.character(min(as.integer(opts$L), 8L))
  list(dataset = dataset, fn = fn, args = c(data_args, extra, opts))
}

draw_rss_mismatch <- function(case_seed) {
  dataset <- draw_ld_dataset(case_seed, n_range = 60:240, p_range = 15:80, max_k = 4L)
  b_ref <- as.character(sample(c(100L, 250L, 500L, 1000L), 1L))
  mode <- pick(c('"none"', '"eb"', '"eb_mix"', '"eb_ser_init"', '"eb_force_init"', '"eb_no_init"'))
  opts <- draw_common_opts(dataset$p, max_l = 8L, allow_null_weight = FALSE)
  args <- c(list(z = "z", R = "R", n = "n", R_finite = b_ref, R_mismatch = mode), opts)
  if (mode == '"none"') {
    args <- c(args, draw_prior_arg(allow_em = TRUE))
  } else if (chance(0.25)) {
    args$estimate_residual_method <- '"NIG"'
  } else {
    args <- c(args, draw_prior_arg(allow_em = TRUE))
  }
  if (chance(0.25)) args$slot_prior <- draw_slot_prior()
  if (chance(0.2) && is.null(args$estimate_residual_method)) {
    args$L <- as.character(min(as.integer(args$L), 4L))
    args$refine <- "TRUE"
  }
  list(dataset = dataset, fn = "susie_rss", args = args)
}

draw_rss_panels <- function(case_seed) {
  p <- sample(15:45, 1L)
  n1 <- p + sample(25:80, 1L)
  n2 <- p + sample(25:80, 1L)
  rho1 <- pick(c("0.3", "0.6", "0.8"))
  rho2 <- pick(c("0.2", "0.5", "0.7"))
  use_x <- chance(0.4)
  setup <- c(
    sprintf("ar <- function(rho, p) rho^abs(outer(1:p, 1:p, \"-\"))"),
    sprintf("draw_p <- function(n, R) matrix(rnorm(n * ncol(R)), n, ncol(R)) %%*%% chol(R)"),
    sprintf("p <- %dL", p),
    sprintf("X1 <- draw_p(%dL, ar(%s, p))", n1, rho1),
    sprintf("X2 <- draw_p(%dL, ar(%s, p))", n2, rho2),
    "b <- rep(0, p)",
    sprintf("b[sample.int(p, %dL)] <- rnorm(%dL, sd = 0.25)", min(3L, p), min(3L, p)),
    "n <- 1000",
    "Rt <- 0.6 * cor(X1) + 0.4 * cor(X2)",
    "z <- drop(sqrt(n) * Rt %*% b + t(chol(Rt + diag(1e-6, p))) %*% rnorm(p))",
    if (use_x) "panels <- list(X1, X2)" else "panels <- list(cor(X1), cor(X2))"
  )
  data_args <- if (use_x) list(z = "z", X = "panels", n = "n") else list(z = "z", R = "panels", n = "n")
  opts <- list(
    L = as.character(sample(2:5, 1L)),
    coverage = pick(c("0.8", "0.9", "0.95")),
    min_abs_corr = pick(c("0", "0.3", "0.5"))
  )
  if (chance(0.4)) {
    opts$R_finite <- if (chance(0.5)) sprintf("c(%d, %d)", n1, n2) else as.character(n1)
  }
  if (chance(0.4)) {
    opts$R_mismatch <- pick(c('"eb"', '"eb_mix"'))
  }
  if (allow_armadillo && !use_x && chance(0.25)) {
    opts$unmappable_effects <- '"ash"'
    opts$max_iter <- "20"
  }
  list(dataset = list(name = "none"), setup = setup, fn = "susie_rss", args = c(data_args, opts))
}

draw_rss_lambda <- function(case_seed) {
  dataset <- draw_ld_dataset(case_seed, n_range = 60:220, p_range = 15:90, max_k = 4L)
  use_x <- chance(0.45)
  data_args <- if (use_x) list(z = "z", X = "X", n = "n") else list(z = "z", R = "R", n = "n")
  lam <- pick(c("0", "0.05", "0.2", '"estimate"'))
  mode <- pick(c("plain", "plain", "nig", "mixture", "slot"))
  opts <- draw_common_opts(dataset$p, max_l = 8L, allow_null_weight = !(mode %in% c("mixture", "nig")))
  extra <- list(lambda = lam)
  if (chance(0.35) && mode != "nig") extra$estimate_residual_variance <- "TRUE"
  if (mode == "plain") {
    extra <- c(extra, draw_prior_arg(allow_em = TRUE))
  } else if (mode == "nig") {
    extra$estimate_residual_method <- '"NIG"'
  } else if (mode == "mixture") {
    extra <- c(extra, draw_mixture_args())
  } else if (mode == "slot") {
    extra <- c(extra, draw_prior_arg(allow_em = TRUE), list(slot_prior = draw_slot_prior()))
  }
  list(dataset = dataset, fn = "susie_rss_lambda", args = c(data_args, extra, opts))
}

draw_auto <- function(case_seed) {
  dataset <- draw_ld_dataset(case_seed, n_range = 60:220, p_range = 20:100, max_k = 5L)
  l_init <- sample(1:4, 1L)
  l_max <- l_init + sample(1:6, 1L)
  args <- c(
    list(
      X = "X",
      y = "y",
      L_init = as.character(l_init),
      L_max = as.character(l_max),
      init_tol = pick(c("0.1", "1")),
      tol = pick(c("1e-3", "1e-4")),
      max_iter = pick(c("20", "50")),
      coverage = pick(c("0.8", "0.9", "0.95")),
      min_abs_corr = pick(c("0", "0.2", "0.5"))
    ),
    # susie_auto passes estimate_prior_variance to susie() itself, so R stops when `...` names it.
    draw_prior_arg(allow_em = TRUE, allow_fixed = FALSE)
  )
  list(dataset = dataset, fn = "susie_auto", args = args)
}

draw_trendfilter <- function(case_seed) {
  n_rep <- sample(1:3, 1L)
  dataset <- list(name = "changepoint", sim_seed = case_seed, n_rep = n_rep)
  order <- sample(0:2, 1L)
  args <- list(
    y = "y",
    order = as.character(order),
    use_mad = pick(c("TRUE", "FALSE")),
    standardize = pick(c("FALSE", "TRUE")),
    L = as.character(sample(2:8, 1L)),
    coverage = pick(c("0.8", "0.9", "0.95")),
    min_abs_corr = pick(c("0", "0.2", "0.5"))
  )
  if (chance(0.25)) args$refine <- "TRUE"
  if (chance(0.25)) args$L_greedy <- as.character(sample(1:3, 1L))
  if (chance(0.25)) args$slot_prior <- draw_slot_prior()
  if (chance(0.2)) args$track_fit <- "TRUE"
  list(dataset = dataset, fn = "susie_trendfilter", args = args)
}

draw_diagnostics <- function(case_seed) {
  dataset <- draw_ld_dataset(case_seed, n_range = 60:220, p_range = 15:90, max_k = 4L)
  if (chance(0.5)) {
    method <- pick(c('"null-mle"', '"null-partialmle"', '"null-pseudomle"'))
    args <- list(z = "z", R = "R", n = "n", method = method)
    list(dataset = dataset, fn = "estimate_s_rss", args = args)
  } else {
    args <- list(z = "z", R = "R", n = "n")
    if (chance(0.5)) args$s <- pick(c("0", "0.05", "0.2"))
    list(dataset = dataset, fn = "kriging_conditional_dist", args = args)
  }
}

draw_sparse <- function(case_seed) {
  n <- sample(80:200, 1L)
  p <- sample(20:70, 1L)
  k <- sample(1:min(4L, p), 1L)
  effects <- sort(sample.int(p, k))
  dataset <- list(
    name = "sparse_sim",
    sim_seed = case_seed,
    n = n,
    p = p,
    prob = as.numeric(pick(c("0.15", "0.25", "0.35"))),
    size = sample(1:2, 1L),
    effects = effects,
    effect = as.numeric(pick(c("0.5", "1", "1.5")))
  )
  x_class <- pick(c('"dgCMatrix"', '"dgRMatrix"', '"lgCMatrix"'))
  base <- list(
    X_i = "Xs@i",
    X_p = "Xs@p",
    X_x = "Xs@x",
    X_dim = "Xs@Dim",
    X_class = x_class,
    y = "y"
  )
  if (chance(0.3)) {
    args <- c(base, list(L_init = "2", L_max = "6", max_iter = "30"))
    list(dataset = dataset, fn = "susie_auto_sparse_case", args = args)
  } else {
    opts <- draw_common_opts(p, max_l = 8L, allow_null_weight = TRUE)
    args <- c(base, draw_prior_arg(allow_em = TRUE), opts)
    if (chance(0.25)) args$slot_prior <- draw_slot_prior()
    list(dataset = dataset, fn = "susie_sparse_case", args = args)
  }
}

draw_mrash <- function(case_seed) {
  dataset <- draw_ld_dataset(case_seed, n_range = 60:180, p_range = 15:60, max_k = 4L)
  if (chance(0.55)) {
    use_random <- chance(0.35)
    args <- list(
      X = "X",
      y = "y",
      standardize = pick(c("TRUE", "FALSE")),
      intercept = pick(c("TRUE", "FALSE")),
      max.iter = "80",
      verbose = "FALSE"
    )
    if (use_random) {
      # Run in a fresh R process so Armadillo's process-global RNG is deterministic across runs.
      args$update.order <- '"random"'
      list(dataset = dataset, fn = "mr_ash_fresh", args = args)
    } else {
      args$update.order <- pick(c("seq_len(ncol(X))", "rev(seq_len(ncol(X)))"))
      list(dataset = dataset, fn = "mr.ash", args = args)
    }
  } else {
    k_grid <- sample(6:14, 1L)
    setup <- c(
      sprintf("K <- %dL", k_grid),
      "s0 <- (2^((0:(K - 1)) / K) - 1)^2"
    )
    args <- list(
      bhat = "bhat",
      shat = "shat",
      R = "R",
      var_y = "var_y",
      n = "n",
      s0 = "s0",
      w0 = "rep(1 / K, K)",
      max_iter = "100",
      tol = "1e-4",
      compute_ELBO = pick(c("TRUE", "FALSE"))
    )
    list(dataset = dataset, setup = setup, fn = "mr.ash.rss", args = args)
  }
}

draw_outcome <- function(case_seed) {
  n <- sample(80:180, 1L)
  p <- sample(20:50, 1L)
  n_traits <- sample(2:3, 1L)
  shared <- sample.int(p, 1L)
  causal <- lapply(seq_len(n_traits), function(...) unique(c(shared, sample.int(p, 1L))))
  ld <- pick(c("indep", "ar1", "block"))
  dataset <- list(
    name = "sim_traits",
    sim_seed = case_seed,
    n = n,
    p = p,
    causal = causal,
    ld = ld,
    rho = if (ld == "indep") 0 else as.numeric(pick(c("0.4", "0.7"))),
    effect = as.numeric(pick(c("0.6", "0.8", "1"))),
    names = chance(0.5)
  )
  l_fit <- sample(2:5, 1L)
  trait_exprs <- vapply(
    seq_len(n_traits),
    function(k) sprintf("t%d = list(X = X, y = Y[, %d], L = %d)", k, k, l_fit),
    ""
  )
  method <- pick(c('"susiex"', '"coloc_pairwise"'))
  args <- list(
    traits = sprintf("list(%s)", paste(trait_exprs, collapse = ", ")),
    method = method
  )
  if (method == '"susiex"') {
    args$by <- pick(c('"fit"', '"outcome"'))
    args$cs_only <- pick(c("TRUE", "FALSE"))
  }
  list(dataset = dataset, fn = "outcome_case", args = args)
}

draw_susie_ser <- function(case_seed) {
  dataset <- draw_ld_dataset(case_seed)
  entry <- pick(c("susie_ser_z_n", "susie_ser_z", "susie_ser_bhat_shat"))
  data_args <- switch(
    entry,
    susie_ser_z_n = list(z = "z", n = "n"),
    susie_ser_z = list(z = "z"),
    susie_ser_bhat_shat = list(bhat = "bhat", shat = "shat", n = "n", var_y = "var_y")
  )
  prior <- pick(c("optim", "simple"))
  opts <- list(
    estimate_prior_method = sprintf('"%s"', prior),
    null_weight = pick(c("0", "0", "0.05", "0.1", "0.3", "0.5")),
    coverage = pick(c("NULL", "0.5", "0.8", "0.9", "0.95", "0.99"))
  )
  list(dataset = dataset, fn = "susie_ser", args = c(data_args, opts))
}

FAMILIES <- c(
  "susie", "susie_ss", "susie_rss", "susie_ser", "rss_mismatch", "rss_panels",
  "rss_lambda", "susie_auto", "susie_trendfilter", "diagnostics",
  "sparse", "mrash", "outcome"
)
WEIGHTS <- c(16, 12, 14, 5, 10, 6, 8, 6, 6, 6, 6, 5, 5)
if (!allow_armadillo) {
  keep <- FAMILIES != "mrash"
  FAMILIES <- FAMILIES[keep]
  WEIGHTS <- WEIGHTS[keep]
}

# Draws one problem. Continuous settings come from fixed grids written as R source, so the
# recorded call text and the values the oracle used are the same numbers.
draw_case <- function(i) {
  case_seed <- fuzz_case_seed(seed, i)
  set.seed(case_seed)
  family <- sample(FAMILIES, 1L, prob = WEIGHTS)
  spec <- switch(
    family,
    susie = draw_core_fit(case_seed, "susie"),
    susie_ss = draw_core_fit(case_seed, "susie_ss"),
    susie_rss = draw_core_fit(case_seed, "susie_rss"),
    susie_ser = draw_susie_ser(case_seed),
    rss_mismatch = draw_rss_mismatch(case_seed),
    rss_panels = draw_rss_panels(case_seed),
    rss_lambda = draw_rss_lambda(case_seed),
    susie_auto = draw_auto(case_seed),
    susie_trendfilter = draw_trendfilter(case_seed),
    diagnostics = draw_diagnostics(case_seed),
    sparse = draw_sparse(case_seed),
    mrash = draw_mrash(case_seed),
    outcome = draw_outcome(case_seed)
  )
  case <- list(
    id = sprintf("f%05d", i),
    dataset = spec$dataset,
    fn = spec$fn,
    args = spec$args,
    seed = case_seed,
    expect = "any"
  )
  if (!is.null(spec$setup)) case$setup <- spec$setup
  case
}

oracle_hash <- oracle_check_lock()
out_dir <- file.path("out/fuzz", sprintf("seed-%.0f", seed))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
cases <- lapply(seq_len(count), draw_case)
started <- proc.time()[["elapsed"]]
outcomes <- vapply(cases, run_case, "", out_dir = out_dir, oracle_extra = list(oracle_hash = oracle_hash))
seconds <- proc.time()[["elapsed"]] - started

jsonlite::write_json(list(slice = sprintf("fuzz-seed-%.0f", seed),
                          description = sprintf("gen_fuzz.R seed %.0f, %d cases", seed, count),
                          cases = cases),
                     file.path(out_dir, "cases.json"), auto_unbox = TRUE, pretty = TRUE, digits = NA)
lock <- c(paste("oracle_hash", oracle_hash), hash_tree(out_dir, prefix = paste0(basename(out_dir), "/")))
writeLines(lock, paste0(out_dir, ".lock"))
message(sprintf("fuzz seed %.0f: %d cases, %d recorded errors, %.1f s, %d files", seed, count,
                sum(outcomes == "error"), seconds, length(lock) - 1L))
