# Datasets and helpers of the PR9f slices: susie_post_outcome_configuration(), its summary and
# what its print writes. Source after oracle/R/cases.R.

# Several traits on one design: X as sim_ld draws it, then one column of Y per element of
# `causal`, the sum of that trait's causal columns times `effect` plus standard normal noise.
# With `names`, the columns of X are named rs1, rs2, ...
dataset_builders$sim_traits <- function(sim_seed, n, p, causal, ld = "indep", rho = 0,
                                        block_size = 10, effect = 0.5, names = FALSE) {
  set.seed(sim_seed)
  X <- draw_ld_matrix(n, p, ld, rho, block_size)
  if (names) colnames(X) <- paste0("rs", seq_len(p))
  Y <- vapply(causal, function(k) {
    k <- as.integer(unlist(k))
    drop(X[, k, drop = FALSE] %*% rep(effect, length(k))) + rnorm(n)
  }, numeric(n))
  list(X = X, Y = Y)
}

# The two traits of the shipped N3finemapping data, on its X.
dataset_builders$N3traits <- function() {
  d <- load_shipped("N3finemapping")
  list(X = d$X, Y = d$Y)
}

# One fit per element of `traits`, each from its own argument list, with the function
# fit_from() picks or the one the list names as `fit_fn`; then the analysis on the list of
# fits, which keeps the list's names. The fits share one random stream.
outcome_case <- function(traits, ...) {
  fits <- lapply(traits, function(args) {
    fn <- args$fit_fn
    args$fit_fn <- NULL
    if (is.null(fn)) do.call(fit_from, args) else do.call(fn, args)
  })
  susie_post_outcome_configuration(fits, ...)
}

# summary() of the analysis with `summary_args`, and the lines its print() writes. print()
# writes with cat(), which golden_capture() does not record, so the lines are part of the value.
outcome_summary_case <- function(input, ..., summary_args = list()) {
  s <- do.call(summary, c(list(susie_post_outcome_configuration(input, ...)), summary_args))
  list(summary = s, print = capture.output(print(s)))
}
