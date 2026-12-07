# PR9l thread step of the Armadillo gate: does a SuSiE-ash fit move with the OpenMP thread count?
# Every sweep calls mr.ash (caisa_cpp) or mr.ash.rss (mr_ash_rss_cpp), whose sums over 320 or more
# elements Armadillo may split across threads. Each set of fits below runs in a fresh R process at
# 1, 2, 4 and 8 threads, and every numeric leaf of each fit is hashed. One line per fit and thread
# count; a fit is independent of the thread count when its hash is the same on all four lines.
#   oracle/run.sh oracle/probes/ash-threads.R
args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 0) {
  for (t in c(1, 2, 4, 8)) {
    out <- system2("Rscript", c("--vanilla", "oracle/probes/ash-threads.R", "child"),
                   env = paste0("OMP_NUM_THREADS=", t), stdout = TRUE, stderr = FALSE)
    cat(sprintf("threads %d %s\n", t, out), sep = "")
  }
  quit(save = "no")
}
suppressPackageStartupMessages(library(susieR))
leaves <- function(x) {
  if (is.list(x)) return(unlist(lapply(x, leaves), use.names = FALSE))
  if (is.numeric(x) || is.logical(x)) return(as.numeric(x))
  numeric()
}
digest <- function(fit) {
  v <- leaves(fit)
  bytes <- as.integer(writeBin(v, raw()))
  sprintf("%d leaves, hash %.0f", length(v), sum(bytes * (seq_along(bytes) %% 9973 + 1)) %% 2147483647)
}
fits <- function(n, p, seed) {
  set.seed(seed)
  F <- matrix(rnorm(n * ceiling(p / 10)), n)
  X <- sqrt(0.8) * F[, (seq_len(p) - 1) %/% 10 + 1] + sqrt(0.2) * matrix(rnorm(n * p), n, p)
  y <- drop(X[, c(5, 33)] %*% c(0.8, -0.6) + X %*% rnorm(p, sd = 0.05) + rnorm(n))
  ss <- compute_suff_stat(X, y)
  uni <- univariate_regression(X, y)
  z <- uni$betahat / uni$sebetahat
  R <- cor(X)
  list(
    susie = susie(X, y, L = 5, unmappable_effects = "ash"),
    archived = susie(X, y, L = 5, unmappable_effects = "ash_filter_archived"),
    ss = susie_ss(ss$XtX, ss$Xty, ss$yty, n = n, L = 5, unmappable_effects = "ash"),
    rss = susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = "ash"),
    rss_finite = susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = "ash", R_finite = 500),
    panels = susie_rss(z = z, R = list(R, cor(X[seq_len(n / 2), ])), n = n, L = 5,
                       unmappable_effects = "ash", estimate_residual_variance = TRUE))
}
for (shape in list(c(200, 60, 1), c(400, 350, 2))) {
  f <- suppressWarnings(suppressMessages(fits(shape[1], shape[2], shape[3])))
  for (nm in names(f)) cat(sprintf("n=%d p=%d %-10s %s\n", shape[1], shape[2], nm, digest(f[[nm]])))
}
