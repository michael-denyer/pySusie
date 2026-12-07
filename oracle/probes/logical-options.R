# What susieR does with a value that is not one double for the options it tests with
# is.numeric(): the six that open validate_and_override_params() (R/susie_utils.R:625-688),
# scaled_prior_variance, alpha0 and beta0 under the NIG method, n_purity (resolve_n_purity()), and
# susie_auto's own init_tol and tol, through each entry point that takes them. One line per call:
# the error, or "no error". python/tests/test_api_boundaries.py checks the port against these
# lines, and results/logical-options.txt holds the standard output.
#   oracle/macos/rref.sh -f oracle/probes/logical-options.R     (macOS arm64)
suppressPackageStartupMessages(library(susieR))
cat(R.version$platform, "susieR", as.character(packageVersion("susieR")), "\n")
# Data without a random draw, which the Python side builds the same way. The second column nearly
# repeats the first, so a credible set holds two variables and get_purity() resolves n_purity.
k <- 0:499
X <- matrix(((k * 37 + 11) %% 101) / 101 - 0.5, 50, 10)
X[, 2] <- X[, 1] + 1e-3 * X[, 3]
y <- X[, 1] + 0.5 * X[, 5] * X[, 6]
n <- nrow(X)
Xc <- scale(X, scale = FALSE)
yc <- y - mean(y)
XtX <- crossprod(Xc)
Xty <- drop(crossprod(Xc, yc))
yty <- sum(yc^2)
R <- cor(X)
z <- drop(cor(X, y)) * sqrt(n)
nig <- list(estimate_residual_method = "NIG")
entries <- list(
  "susie" = function(a) do.call(susie, c(list(X, y, L = 2), a)),
  "susie_ss" = function(a) do.call(susie_ss, c(list(XtX, Xty, yty, n, L = 2), a)),
  "susie_rss" = function(a) do.call(susie_rss, c(list(z = z, R = R, n = n, L = 2), a)),
  "susie_rss, one panel" = function(a) {
    do.call(susie_rss, c(list(z = z, R = list(R), n = n, L = 2), a))
  },
  "susie_rss, two panels" = function(a) {
    do.call(susie_rss, c(list(z = z, R = list(R, R), n = n, L = 2), a))
  },
  "susie_rss_lambda" = function(a) {
    do.call(susie_rss_lambda, c(list(z = z, R = R, n = n, L = 2, lambda = 0.1), a))
  },
  "susie_trendfilter" = function(a) do.call(susie_trendfilter, c(list(y, order = 0, L = 2), a)),
  # susie_auto's own init_tol and tol reach the tol check of its first and its last fit.
  "susie_auto" = function(a) do.call(susie_auto, c(list(X, y), a)),
  "susie, NIG" = function(a) do.call(susie, c(list(X, y, L = 2), nig, a)),
  "susie_ss, NIG" = function(a) do.call(susie_ss, c(list(XtX, Xty, yty, n, L = 2), nig, a)),
  "susie_rss, NIG" = function(a) do.call(susie_rss, c(list(z = z, R = R, n = n, L = 2), nig, a))
)
six <- c("prior_tol", "tol", "cs_extension_corr", "L_greedy", "greedy_lbf_cutoff",
         "residual_variance_upperbound")
plain <- c("susie", "susie_ss", "susie_rss", "susie_rss, one panel", "susie_rss, two panels",
           "susie_rss_lambda", "susie_trendfilter", "susie_auto")
takes <- function(entry, name) {
  if (grepl("NIG", entry)) return(name %in% c("alpha0", "beta0"))
  switch(name,
    init_tol = entry == "susie_auto",
    alpha0 = , beta0 = FALSE,
    # susie_rss_lambda has no residual_variance_upperbound or scaled_prior_variance, and
    # susie_auto sets scaled_prior_variance itself.
    residual_variance_upperbound = entry != "susie_rss_lambda",
    scaled_prior_variance = !entry %in% c("susie_rss_lambda", "susie_auto"),
    TRUE
  )
}
names <- c(six, "init_tol", "scaled_prior_variance", "n_purity", "alpha0", "beta0")
values <- list(TRUE, FALSE, "0.5", c(0.5, 0.5), NULL)
outcome <- function(call) {
  tryCatch(
    suppressMessages(suppressWarnings({
      call()
      "no error"
    })),
    error = function(e) paste("error:", conditionMessage(e))
  )
}
for (entry in names(entries)) {
  cat(sprintf("%s: %s\n", entry, outcome(function() entries[[entry]](list()))))
  for (name in names) {
    if (!takes(entry, name)) next
    for (value in values) {
      a <- setNames(list(value), name)
      cat(sprintf("%s, %s = %s: %s\n", entry, name, deparse(value),
                  outcome(function() entries[[entry]](a))))
    }
  }
}
