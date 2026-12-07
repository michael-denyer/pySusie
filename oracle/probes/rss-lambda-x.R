# What susieR's susie_rss_lambda() does with a factor matrix X at the edges, before any case
# locks them: a maf filter that keeps no column or one, a single variable, a missing or infinite
# value in X, a list of panels for X or R, one row, a constant column, integer X, and R's own
# order() on the tied eigenvalues eigen_from_X sorts.
#
#   oracle/run.sh oracle/probes/rss-lambda-x.R
#
# Each line prints the call, then "value" with the fit's niter, the first PIPs and its
# warnings, or "error" with R's message.
suppressPackageStartupMessages(library(susieR))

probe <- function(label, expr) {
  warnings <- character()
  out <- withCallingHandlers(
    tryCatch(list(value = expr), error = function(e) list(error = conditionMessage(e))),
    warning = function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    },
    message = function(m) invokeRestart("muffleMessage"))
  if (!is.null(out$error)) {
    cat(sprintf("%-28s error: %s\n", label, out$error))
  } else {
    v <- out$value
    pip <- if (is.list(v) && !is.null(v$pip)) paste(format(head(v$pip, 3), digits = 4), collapse = " ") else ""
    cat(sprintf("%-28s value: niter %s, pip %s, cs %d, warnings: %s\n", label,
                if (is.list(v)) format(v$niter) else "-", pip,
                if (is.list(v)) length(v$sets$cs) else 0L, paste(unique(warnings), collapse = " | ")))
  }
}

data(rss_mismatch_cases, package = "susieR")
for (region in names(rss_mismatch_cases)) {
  r <- rss_mismatch_cases[[region]]
  cat(region, ": ", paste(names(r), collapse = " "),
      if (is.matrix(r$X)) sprintf(", X %d by %d", nrow(r$X), ncol(r$X)), "\n", sep = "")
}
region <- Filter(function(k) is.matrix(rss_mismatch_cases[[k]]$X), names(rss_mismatch_cases))[1]
d <- rss_mismatch_cases[[region]]
X <- d$X
z <- d$z
n <- d$n
cat("probe region", region, "\n")
cat("order of ties:", order(c(0, 5, 0, 0, 5, 2), decreasing = TRUE), "\n")

p <- ncol(X)
probe("baseline", susie_rss_lambda(z, X = X, n = n, lambda = "estimate"))
probe("maf keeps none", susie_rss_lambda(z, X = X, n = n, lambda = 0.1, maf = rep(0.01, p), maf_thresh = 0.1))
probe("maf keeps one", susie_rss_lambda(z, X = X, n = n, lambda = 0.1, maf = c(0.3, rep(0.01, p - 1)), maf_thresh = 0.1))
probe("maf keeps two", susie_rss_lambda(z, X = X, n = n, lambda = 0.1, maf = c(0.3, 0.3, rep(0.01, p - 2)), maf_thresh = 0.1))
probe("one variable", susie_rss_lambda(z[1], X = X[, 1, drop = FALSE], n = n, lambda = 0.1))
probe("one variable estimate", susie_rss_lambda(z[1], X = X[, 1, drop = FALSE], n = n, lambda = "estimate"))
Xna <- X; Xna[3, 4] <- NA
probe("NA in X", susie_rss_lambda(z, X = Xna, n = n, lambda = 0.1))
Xinf <- X; Xinf[3, 4] <- Inf
probe("Inf in X", susie_rss_lambda(z, X = Xinf, n = n, lambda = 0.1))
probe("list of X", susie_rss_lambda(z, X = list(X, X), n = n, lambda = 0.1))
probe("list of R", susie_rss_lambda(z, R = list(cor(X), cor(X)), n = n, lambda = 0.1))
probe("list X, MoM", susie_rss_lambda(z, X = list(X, X), n = n, lambda = 0.1, estimate_residual_method = "MoM"))
probe("R and X", susie_rss_lambda(z, R = cor(X), X = X, n = n, lambda = 0.1))
probe("one row", susie_rss_lambda(z, X = X[1, , drop = FALSE], n = n, lambda = "estimate"))
probe("two rows", susie_rss_lambda(z, X = X[1:2, ], n = n, lambda = "estimate"))
Xc <- X; Xc[, 5] <- 3
probe("constant column", susie_rss_lambda(z, X = Xc, n = n, lambda = "estimate"))
Xi <- round(X * 10); storage.mode(Xi) <- "integer"
probe("integer X", susie_rss_lambda(z, X = Xi, n = n, lambda = "estimate"))
probe("null weight", susie_rss_lambda(z, X = X, n = n, lambda = 0.1, null_weight = 0.2))
probe("check_R FALSE", susie_rss_lambda(z, X = X, n = n, lambda = 0.1, check_R = FALSE))
probe("check_z TRUE", susie_rss_lambda(z, X = X, n = n, lambda = 0.1, check_z = TRUE))
probe("z wrong length", susie_rss_lambda(z[-1], X = X, n = n, lambda = 0.1))
probe("z NULL", susie_rss_lambda(NULL, X = X, n = n, lambda = 0.1))
probe("refine", susie_rss_lambda(z, X = X, n = n, lambda = 0.1, refine = TRUE))
probe("L_greedy", susie_rss_lambda(z, X = X, n = n, lambda = 0.1, L_greedy = 2))
probe("data frame X", susie_rss_lambda(z, X = as.data.frame(X), n = n, lambda = 0.1))
