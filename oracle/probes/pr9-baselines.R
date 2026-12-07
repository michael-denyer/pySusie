# Oracle baselines for the PR9 split plan: one probe call per split PR, timed on the pinned
# oracle before any port code exists.
#
#   oracle/run.sh oracle/probes/pr9-baselines.R            every probe, to out/pr9-baselines.tsv
#   Rscript oracle/probes/pr9-baselines.R <probe-name>     one probe, printed as one TSV line
#
# Each probe runs in its own R process, so its peak resident memory is its own. A probe is one
# untimed call, then ROUNDS timed calls; the line gives the median, the fastest and the slowest.
# A probe that stops with an error reports the message instead, so the table shows which calls
# susieR 2.0.0 can make at all. On Apple Silicon the oracle runs under Rosetta: the numbers are
# development baselines, and a verdict needs a native x86_64 host.
suppressPackageStartupMessages(library(susieR))
ROUNDS <- 5L

n3 <- function() {
  data(N3finemapping, package = "susieR", envir = environment())
  X <- N3finemapping$X
  y <- N3finemapping$Y[, 1]
  u <- univariate_regression(X, y)
  list(X = X, y = y, Y = N3finemapping$Y, u = u, z = u$betahat / u$sebetahat, n = nrow(X))
}
unmappable <- function(p) {
  data(unmappable_data, package = "susieR", envir = environment())
  list(X = unmappable_data$X[, seq_len(p)], y = as.vector(unmappable_data$y))
}
mismatch <- function(case) {
  data(rss_mismatch_cases, package = "susieR", envir = environment())
  rss_mismatch_cases[[case]]
}

# Each probe returns list(split, call, setup, run), where setup() builds the inputs once and
# run(d) is the timed call.
probes <- list(
  nig_small = list("PR9a", "susie(data_small$X, data_small$y, L = 1, estimate_residual_method = \"NIG\")",
    function() { data(data_small, package = "susieR", envir = environment()); data_small },
    function(d) susie(d$X, d$y, L = 1, estimate_residual_method = "NIG")),
  nig_n3 = list("PR9a", "susie(X, y, L = 10, estimate_residual_method = \"NIG\") on N3finemapping",
    n3, function(d) susie(d$X, d$y, L = 10, estimate_residual_method = "NIG")),
  nig_rss = list("PR9a", "susie_rss(z, cor(X), n, L = 10, estimate_residual_method = \"NIG\") on N3finemapping",
    function() { d <- n3(); d$R <- cor(d$X); d },
    function(d) susie_rss(z = d$z, R = d$R, n = d$n, L = 10, estimate_residual_method = "NIG")),
  samples = list("PR9b", "susie_get_posterior_samples(fit, 1000) after set.seed(1)",
    function() { d <- n3(); d$fit <- susie(d$X, d$y, L = 10); d },
    function(d) { set.seed(1); susie_get_posterior_samples(d$fit, 1000) }),
  attainable = list("PR9b", "susie_get_cs_attainable(fit, coverage = 0.95), fit with L = 20 and a fixed prior",
    function() {
      d <- n3()
      d$fit <- susie(d$X, d$y, L = 20, estimate_prior_variance = FALSE, scaled_prior_variance = 0.05)
      d
    },
    function(d) susie_get_cs_attainable(d$fit, coverage = 0.95)),
  cs_extension = list("PR9b", "susie(X, y, L = 10, cs_extension_corr = 0.99) on N3finemapping",
    n3, function(d) susie(d$X, d$y, L = 10, cs_extension_corr = 0.99)),
  mixture = list("PR9c", "susie(X, y, L = 10, prior_variance_grid = var(y) * c(0.01, 0.05, 0.2)) on N3finemapping",
    n3, function(d) susie(d$X, d$y, L = 10, prior_variance_grid = var(d$y) * c(0.01, 0.05, 0.2))),
  slot = list("PR9d", "susie(X, y, L = 10, slot_prior = slot_prior_betabinom()) on N3finemapping",
    n3, function(d) susie(d$X, d$y, L = 10, slot_prior = slot_prior_betabinom())),
  mismatch_track = list("PR9e", "susie_rss(z, R, n, R_finite = B, R_mismatch = \"eb_mix\", track_fit = TRUE, control = susie_rss_control(mixture_reference_p = 1e-6)) on ld_mismatch",
    function() mismatch("ld_mismatch"),
    function(d) susie_rss(z = d$z, R = d$R, n = d$n, R_finite = d$B, R_mismatch = "eb_mix",
                          track_fit = TRUE, control = susie_rss_control(mixture_reference_p = 1e-6))),
  outcome = list("PR9f", "susie_post_outcome_configuration(list(t1, t2), method = \"coloc_pairwise\"), two N3finemapping traits",
    function() { d <- n3(); list(fits = list(t1 = susie(d$X, d$Y[, 1]), t2 = susie(d$X, d$Y[, 2]))) },
    function(d) susie_post_outcome_configuration(d$fits, method = "coloc_pairwise")),
  sparse = list("PR9g", "susie(X.sparse, y) at 1000 by 1000 and 99% zeros, as sparse_susie_eval.Rmd",
    function() {
      set.seed(1)
      n <- 1000; p <- 1000
      beta <- rep(0, p); beta[c(1, 300, 400, 1000)] <- 10
      X <- matrix(rbinom(n * p, 1, 0.01), n, p)
      list(X = Matrix::Matrix(X, sparse = TRUE), y = as.vector(X %*% beta + rnorm(n)))
    },
    function(d) susie(d$X, d$y)),
  lambda_x = list("PR9h", "susie_rss_lambda(z, X = X, n = 574, L = 10, lambda = \"estimate\") on N3finemapping",
    n3, function(d) susie_rss_lambda(z = d$z, X = d$X, n = d$n, L = 10, lambda = "estimate")),
  inf_ind = list("PR9i", "susie(X, y, L = 10, unmappable_effects = \"inf\") on N3finemapping",
    n3, function(d) susie(d$X, d$y, L = 10, unmappable_effects = "inf")),
  inf_ss = list("PR9i", "susie_ss(XtX, Xty, yty, n, L = 10, unmappable_effects = \"inf\") on N3finemapping",
    function() { d <- n3(); d$ss <- compute_suff_stat(d$X, d$y); d },
    function(d) susie_ss(d$ss$XtX, d$ss$Xty, d$ss$yty, d$ss$n, L = 10, unmappable_effects = "inf")),
  multi_panel = list("PR9j", "susie_rss(z, R = <two panels>, n) on multi_panel",
    function() mismatch("multi_panel"),
    function(d) susie_rss(z = d$z, R = d$R, n = d$n)),
  mr_ash = list("PR9k", "mr.ash(X, y) on N3finemapping",
    n3, function(d) mr.ash(d$X, d$y, verbose = FALSE)),
  mr_ash_rss = list("PR9k", "mr.ash.rss(bhat, shat, cor(X), var(y), n, s0, w0, tol = 1e-4) on N3finemapping",
    function() { d <- n3(); d$R <- cor(d$X); d },
    function(d) mr.ash.rss(bhat = d$u$betahat, shat = d$u$sebetahat, R = d$R, var_y = var(d$y),
                           n = d$n, s0 = (2^((0:24) / 25) - 1)^2 * d$n / (d$n - 1),
                           w0 = rep(1 / 25, 25), tol = 1e-4, max_iter = 1000)),
  ash = list("PR9l", "susie(X[, 1:300], y, L = 10, unmappable_effects = \"ash\", max_iter = 30) on unmappable_data",
    function() unmappable(300),
    function(d) susie(d$X, d$y, L = 10, unmappable_effects = "ash", max_iter = 30))
)

run_probe <- function(name) {
  p <- probes[[name]]
  quiet <- function(expr) suppressWarnings(suppressMessages(expr))
  result <- tryCatch({
    d <- quiet(p[[3]]())
    fit <- quiet(p[[4]](d))
    secs <- vapply(seq_len(ROUNDS), function(i) system.time(quiet(p[[4]](d)))[["elapsed"]], 0)
    niter <- if (is.list(fit) && is.numeric(fit$niter)) fit$niter else if (is.list(fit) && is.numeric(fit$iter)) fit$iter else NA
    converged <- if (is.list(fit) && is.logical(fit$converged)) fit$converged else NA
    sprintf("%.4f\t%.4f\t%.4f\t%s\t%s\tok", median(secs), min(secs), max(secs), niter, converged)
  }, error = function(e) sprintf("NA\tNA\tNA\tNA\tNA\terror: %s", gsub("[\t\n]", " ", conditionMessage(e))))
  status <- readLines("/proc/self/status")
  peak_mb <- as.numeric(gsub("[^0-9]", "", grep("^VmHWM:", status, value = TRUE))) / 1024
  cat(sprintf("%s\t%s\t%s\t%.0f\t%s\n", p[[1]], name, result, peak_mb, p[[2]]))
}

args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 1) {
  run_probe(args[1])
} else {
  script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  header <- "split\tprobe\tmedian_s\tmin_s\tmax_s\tniter\tconverged\tstatus\tpeak_mb\tcall"
  lines <- vapply(names(probes), function(name) {
    out <- system2("Rscript", c("--vanilla", script, name), stdout = TRUE)
    message(out[length(out)])
    out[length(out)]
  }, "")
  dir.create("out", showWarnings = FALSE)
  writeLines(c(header, lines), "out/pr9-baselines.tsv")
}
