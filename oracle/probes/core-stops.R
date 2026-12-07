# What susieR does where the port keeps each R stop once, on inputs no corpus case covers: the
# X and Xcorr stop of susie_get_cs and get_cs_correlation (A), the opening of predict for a
# susie and an mr.ash fit (B), and susie_rss_lambda's lambda and residual-method stops (C). One
# line per input, with R's error or a short value. python/tests/test_api.py and
# python/tests/test_api_boundaries.py pin the texts, which do not depend on the platform, under
# these labels. results/core-stops.txt holds the standard output of the macOS arm64 run.
#   oracle/macos/rref.sh -f oracle/probes/core-stops.R     (macOS arm64)
#   oracle/run.sh oracle/probes/core-stops.R               (x86_64 Linux)
suppressPackageStartupMessages(library(susieR))
cat(R.version$platform, "susieR", as.character(packageVersion("susieR")), "\n")
show <- function(label, expr) {
  warnings <- character()
  r <- tryCatch(
    withCallingHandlers(list(kind = "value", v = expr),
      warning = function(w) {
        warnings <<- c(warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
      }),
    error = function(e) list(kind = "error", v = conditionMessage(e)))
  text <- if (r$kind == "error") paste("ERROR:", r$v)
          else if (is.null(r$v)) "VALUE: NULL"
          else if (is.list(r$v) && !is.null(r$v$cs)) paste("VALUE: sets", length(r$v$cs))
          else if (is.list(r$v)) paste("VALUE: list", paste(names(r$v), collapse = ","))
          else paste("VALUE:", paste(format(head(as.vector(r$v), 3), digits = 6), collapse = " "))
  cat(label, "|", text, if (length(warnings)) paste("| WARN:", paste(warnings, collapse = "; ")), "\n")
}
set.seed(1)
n <- 100; p <- 20
X <- matrix(rnorm(n * p), n, p)
y <- 2 * X[, 1] - 1.5 * X[, 5] + 1.2 * X[, 12] + rnorm(n)
Xcorr <- cor(X)
fit <- suppressMessages(susie(X, y, L = 5))
cat("susie sets:", length(fit$sets$cs), "\n")
show("A1 susie_get_cs X and Xcorr", susie_get_cs(fit, X = X, Xcorr = Xcorr))
show("A2 susie_get_cs X a string, Xcorr", susie_get_cs(fit, X = "a", Xcorr = Xcorr))
show("A3 susie_get_cs X, Xcorr a string", susie_get_cs(fit, X = X, Xcorr = "a"))
show("A4 susie_get_cs both, min_abs_corr 2", susie_get_cs(fit, X = X, Xcorr = Xcorr, min_abs_corr = 2))
show("A4b susie_get_cs X, min_abs_corr 2", susie_get_cs(fit, X = X, min_abs_corr = 2))
show("A5 get_cs_correlation both", get_cs_correlation(fit, X = X, Xcorr = Xcorr))
show("A6 get_cs_correlation neither", get_cs_correlation(fit))
fit1 <- fit
fit1$sets$cs <- fit$sets$cs[1]
show("A7 get_cs_correlation one set, both", get_cs_correlation(fit1, X = X, Xcorr = Xcorr))
show("A8 get_cs_correlation X a string, Xcorr", get_cs_correlation(fit, X = "a", Xcorr = Xcorr))

m <- suppressWarnings(mr.ash(X, y, verbose = FALSE))
show("B1 mr.ash type NULL", predict(m, type = NULL))
show("B2 mr.ash coefficients, newx NULL", predict(m, newx = NULL, type = "coefficients"))
show("B3 mr.ash type 1", predict(m, type = 1))
show("B4 mr.ash type coef", predict(m, type = "coef"))
show("B5 mr.ash type bogus", predict(m, type = "bogus"))
show("B6 mr.ash type bogus, newx a string", predict(m, newx = "a", type = "bogus"))
show("B7 mr.ash coefficients, newx a string", predict(m, newx = "a", type = "coefficients"))
show("B8 mr.ash response, newx X[1:2,]", predict(m, newx = X[1:2, ]))
show("B9 mr.ash response, no newx", predict(m))
show("B10 mr.ash type c(response, coefficients)", predict(m, type = c("response", "coefficients")))
show("B11 susie type NULL", predict(fit, type = NULL))
show("B12 susie type bogus, newx a string", predict(fit, newx = "a", type = "bogus"))
show("B13 susie type 1", predict(fit, type = 1))
show("B14 susie coefficients, newx NULL", predict(fit, newx = NULL, type = "coefficients"))
show("B17 susie coefficients, newx a string", predict(fit, newx = "a", type = "coefficients"))
bad <- fit
bad$intercept <- "x"
show("B18 susie type bogus, a bad intercept", predict(bad, type = "bogus"))
show("B19 susie newx NULL", predict(fit, newx = NULL))
show("B20 susie type character(0)", predict(fit, type = character(0)))

ss <- univariate_regression(X, y)
z <- ss$betahat / ss$sebetahat
show("C1 rss_lambda no lambda, convergence_method bogus",
     susie_rss_lambda(z, Xcorr, n = n, convergence_method = "bogus"))
show("C2 rss_lambda no lambda, prior_variance a string",
     susie_rss_lambda(z, Xcorr, n = n, prior_variance = "a"))
show("C3 rss_lambda no lambda", susie_rss_lambda(z, Xcorr, n = n))
show("C14 rss_lambda no lambda, init_only TRUE", susie_rss_lambda(z, Xcorr, n = n, init_only = TRUE))
show("C15 rss_lambda no lambda, R a string", susie_rss_lambda(z, "a", n = n))
show("C16 rss_lambda lambda NULL", susie_rss_lambda(z, Xcorr, n = n, lambda = NULL))
show("C4 rss_lambda MoM", susie_rss_lambda(z, Xcorr, n = n, lambda = 0.1, estimate_residual_method = "MoM"))
show("C5 rss_lambda ML", susie_rss_lambda(z, Xcorr, n = n, lambda = 0.1, estimate_residual_method = "ML"))
show("C6 rss_lambda method 5", susie_rss_lambda(z, Xcorr, n = n, lambda = 0.1, estimate_residual_method = 5))
show("C7 rss_lambda MoM, convergence_method bogus",
     susie_rss_lambda(z, Xcorr, n = n, lambda = 0.1, estimate_residual_method = "MoM",
                      convergence_method = "bogus"))
show("C8 rss_lambda fit", susie_rss_lambda(z, Xcorr, n = n, lambda = 0.1)$pip)
show("C13 rss_lambda one-string MLE vector",
     susie_rss_lambda(z, Xcorr, n = n, lambda = 0.1, estimate_residual_method = c("MLE"))$pip)
show("C17 rss_lambda MLE as a matrix",
     susie_rss_lambda(z, Xcorr, n = n, lambda = 0.1, estimate_residual_method = matrix("MLE")))
