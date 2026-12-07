# The R values that python/tests/test_api_boundaries.py holds for each platform: predict() with a
# vector newx, and the posterior draws of a fit from a list of one R panel, which has no
# X_column_scale_factors. One line per value, printed to 17 significant digits. The mr.ash lines
# back python/tests/test_mrash.py, which runs on x86_64 Linux only. results/api-boundaries.txt
# holds the standard output of both runs.
#   oracle/run.sh oracle/probes/api-boundaries.R               (x86_64 Linux)
#   oracle/macos/rref.sh -f oracle/probes/api-boundaries.R     (macOS arm64)
suppressPackageStartupMessages(library(susieR))
cat(R.version$platform, "susieR", as.character(packageVersion("susieR")), "\n")
show <- function(label, x) cat(label, sprintf("%.17g", x), "\n")
fit <- susie_rss(c(4, 2, 0.5), diag(3), n = 100, L = 1)
show("predict(fit, c(1, 2, 3))", suppressMessages(predict(fit, c(1, 2, 3))))
show("predict(fit, 2)", suppressMessages(predict(fit, 2)))
one <- susie_rss(c(4, 2, 0.5), list(diag(3)), n = 100, L = 1)
set.seed(3)
samples <- suppressMessages(susie_get_posterior_samples(one, 2))
show("posterior b[1, ]", samples$b[1, ])
# predict.mr.ash with a vector newx: R's 2 %*% beta is the outer product, and a vector whose length
# is neither 1 nor p stops.
set.seed(1)
X <- matrix(rnorm(80 * 20), 80, 20)
y <- X[, 1] + rnorm(80)
mfit <- suppressWarnings(mr.ash(X, y, verbose = FALSE))
cat("mr.ash predict(fit, 2) is intercept + 2 * beta:",
    identical(predict(mfit, 2), drop(mfit$intercept + 2 * mfit$beta)), "\n")
for (newx in list(numeric(0), c(1, 2))) {
  r <- tryCatch({predict(mfit, newx); "no error"}, error = function(e) conditionMessage(e))
  cat(sprintf("mr.ash predict(fit, length %d vector): %s\n", length(newx), r))
}
