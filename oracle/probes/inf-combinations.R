# PR9i probe: what susieR does with unmappable_effects = "inf" and each option the port has, on
# susie, susie_ss and susie_rss. One line per call: the result (a fit with its iteration count,
# tau2 and sigma2, or the error) and the R warnings it raised. The cases lock what a fit returns;
# this probe is the record behind the refusals and the stops that no case can hold.
#   oracle/run.sh oracle/probes/inf-combinations.R
suppressPackageStartupMessages(library(susieR))
set.seed(1)
n <- 120; p <- 60
X <- matrix(rnorm(n * p), n, p)
beta <- rep(0, p); beta[c(5, 30)] <- c(1, -0.8)
y <- drop(X %*% beta + rnorm(n, sd = 0.3) + X %*% rnorm(p, sd = 0.05))
ss <- compute_suff_stat(X, y, standardize = FALSE)
R <- cor(X)
z <- (crossprod(scale(X), y - mean(y)) / sqrt(n - 1))[, 1] / sd(y)
Xw <- X[1:40, ]                          # n + 1 < p: pivoted Cholesky on the ss path
ssw <- compute_suff_stat(Xw, y[1:40], standardize = FALSE)

run <- function(tag, expr) {
  w <- character()
  m <- character()
  v <- withCallingHandlers(
    tryCatch(expr, error = function(e) structure(conditionMessage(e), class = "probe_error")),
    warning = function(cnd) { w <<- c(w, conditionMessage(cnd)); invokeRestart("muffleWarning") },
    message = function(cnd) { m <<- c(m, sub("\n$", "", conditionMessage(cnd))); invokeRestart("muffleMessage") })
  res <- if (inherits(v, "probe_error")) paste("ERROR:", unclass(v))
         else if (is.list(v) && !is.null(v$niter))
           sprintf("fit niter=%d converged=%s tau2=%s sigma2=%.6g theta=%s omega_var=%s XtOmegay=%s",
                   v$niter, v$converged, format(v$tau2), v$sigma2,
                   !is.null(v$theta), !is.null(v$omega_var), !is.null(v$XtOmegay))
         else paste("value of class", paste(class(v), collapse = "/"))
  cat(sprintf("%-34s %s\n", tag, res))
  if (length(w)) cat(sprintf("%-34s   warnings: %s\n", "", paste(unique(w), collapse = " | ")))
  hints <- grep("^(WARNING|HINT)", m, value = TRUE)
  if (length(hints)) cat(sprintf("%-34s   messages: %s\n", "", paste(unique(substr(hints, 1, 90)), collapse = " | ")))
  invisible(v)
}
inf <- "inf"

cat("== susie\n")
f0 <- run("default", susie(X, y, L = 5, unmappable_effects = inf))
run("EM", susie(X, y, L = 5, unmappable_effects = inf, estimate_prior_method = "EM"))
run("simple", susie(X, y, L = 5, unmappable_effects = inf, estimate_prior_method = "simple"))
run("no prior estimation", susie(X, y, L = 5, unmappable_effects = inf, estimate_prior_variance = FALSE))
run("MLE", susie(X, y, L = 5, unmappable_effects = inf, estimate_residual_method = "MLE"))
run("NIG", susie(X, y, L = 5, unmappable_effects = inf, estimate_residual_method = "NIG"))
run("refine", susie(X, y, L = 5, unmappable_effects = inf, refine = TRUE))
run("L_greedy", susie(X, y, L = 6, unmappable_effects = inf, L_greedy = 2))
run("model_init inf fit", susie(X, y, L = 5, unmappable_effects = inf, model_init = f0))
run("model_init plain fit", susie(X, y, L = 5, unmappable_effects = inf, model_init = susie(X, y, L = 5)))
run("track_fit", susie(X, y, L = 5, unmappable_effects = inf, track_fit = TRUE))
run("slot betabinom", susie(X, y, L = 5, unmappable_effects = inf, slot_prior = slot_prior_betabinom(1, 4)))
run("slot poisson", susie(X, y, L = 5, unmappable_effects = inf, slot_prior = slot_prior_poisson(C = 2, nu = 5)))
run("prior_variance_grid", susie(X, y, L = 5, unmappable_effects = inf, prior_variance_grid = c(0.01, 0.1, 0.5)))
run("grid + mixture_weights", susie(X, y, L = 5, unmappable_effects = inf, prior_variance_grid = c(0.01, 0.1, 0.5),
                                     mixture_weights = c(0.2, 0.3, 0.5)))
run("null_weight", susie(X, y, L = 5, unmappable_effects = inf, null_weight = 0.1))
run("prior_weights", susie(X, y, L = 5, unmappable_effects = inf, prior_weights = rep(1:2, p / 2) / sum(rep(1:2, p / 2))))
run("intercept FALSE", susie(X, y, L = 5, unmappable_effects = inf, intercept = FALSE))
run("standardize FALSE", susie(X, y, L = 5, unmappable_effects = inf, standardize = FALSE))
run("estimate_residual_variance FALSE", susie(X, y, L = 5, unmappable_effects = inf, estimate_residual_variance = FALSE))
run("residual_variance given", susie(X, y, L = 5, unmappable_effects = inf, residual_variance = 0.5))
run("compute_univariate_zscore", susie(X, y, L = 5, unmappable_effects = inf, compute_univariate_zscore = TRUE))
run("max_iter 1", susie(X, y, L = 5, unmappable_effects = inf, max_iter = 1))
run("convergence elbo", susie(X, y, L = 5, unmappable_effects = inf, convergence_method = "elbo"))
run("cs_extension_corr", susie(X, y, L = 5, unmappable_effects = inf, cs_extension_corr = 0.9))
run("median_abs_corr", susie(X, y, L = 5, unmappable_effects = inf, median_abs_corr = 0.5))
run("n > 2p hint", susie(X[, 1:20], y, L = 3, unmappable_effects = inf))
run("wide n < p", susie(Xw, y[1:40], L = 3, unmappable_effects = inf))
run("constant column", { Xc <- X; Xc[, 7] <- 1; susie(Xc, y, L = 5, unmappable_effects = inf) })
run("L 1", susie(X, y, L = 1, unmappable_effects = inf))
run("check_null_threshold", susie(X, y, L = 5, unmappable_effects = inf, check_null_threshold = 0.1))
run("upperbound", susie(X, y, L = 5, unmappable_effects = inf, residual_variance_upperbound = 0.05))
cat("getters on the default fit\n")
run("coef", list(niter = 0, v = coef(f0)))
cat(sprintf("%-34s coef[1:3] = %s; intercept %.6g; sum(theta) %.6g\n", "", paste(signif(coef(f0)[1:3], 6), collapse = " "),
            f0$intercept, sum(f0$theta)))
cat(sprintf("%-34s predict = fitted: %s\n", "", isTRUE(all.equal(unname(predict(f0)), unname(f0$fitted)))))
cat(sprintf("%-34s names: %s\n", "", paste(names(f0), collapse = " ")))

run("susie_trendfilter", { set.seed(1); susie_trendfilter(c(rep(0, 50), rep(2, 50)) + rnorm(100), order = 0,
                                                          unmappable_effects = inf) })

cat("== susie_ss\n")
g0 <- run("default n+1>=p", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = inf))
run("default n+1<p (dpstrf)", susie_ss(ssw$XtX, ssw$Xty, ssw$yty, n = ssw$n, L = 3, unmappable_effects = inf))
run("NIG", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = inf, estimate_residual_method = "NIG"))
run("MLE", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = inf, estimate_residual_method = "MLE"))
run("refine", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = inf, refine = TRUE))
run("EM", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = inf, estimate_prior_method = "EM"))
run("L_greedy", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 6, unmappable_effects = inf, L_greedy = 2))
run("model_init", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = inf, model_init = g0))
run("track_fit", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = inf, track_fit = TRUE))
run("slot betabinom", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = inf, slot_prior = slot_prior_betabinom(1, 4)))
run("prior_variance_grid", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = inf, prior_variance_grid = c(0.01, 0.1, 0.5)))
run("standardize FALSE", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = inf, standardize = FALSE))
run("null_weight", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = inf, null_weight = 0.1))
run("check_prior", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = inf, check_prior = TRUE))
run("X_colmeans", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = inf, X_colmeans = colMeans(X), y_mean = mean(y)))
run("zero XtX rank 0", susie_ss(matrix(0, 50, 50), rep(0, 50), 1, n = 20, L = 2, unmappable_effects = inf))
run("cs_extension_corr", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = inf, cs_extension_corr = 0.9))
cat(sprintf("%-34s names: %s\n", "", paste(names(g0), collapse = " ")))

cat("== susie_rss\n")
h0 <- run("z R n", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = inf))
run("z R no n", susie_rss(z = z, R = R, L = 5, unmappable_effects = inf))
run("bhat shat var_y", susie_rss(bhat = ss$Xty / diag(ss$XtX), shat = sqrt(1 / diag(ss$XtX)), R = R, n = n, var_y = var(y),
                                 L = 5, unmappable_effects = inf))
run("z R n small (n+1<p)", susie_rss(z = z, R = R, n = 30, L = 5, unmappable_effects = inf))
run("list of panels", susie_rss(z = z, R = list(R, R), n = n, L = 5, unmappable_effects = inf))
run("tall X, which becomes R", susie_rss(z = z, X = scale(X) / sqrt(n - 1), n = n, L = 5, unmappable_effects = inf))
run("low-rank X, 40 rows", susie_rss(z = z, X = X[1:40, ], n = n, L = 5, unmappable_effects = inf))
run("low-rank X, 59 rows, n 1000", susie_rss(z = z, X = X[1:59, ], n = 1000, L = 5, unmappable_effects = inf))
run("R_finite", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = inf, R_finite = 500))
run("R_mismatch", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = inf, R_finite = 500, R_mismatch = "eb"))
run("NIG", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = inf, estimate_residual_method = "NIG"))
run("lambda", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = inf, lambda = 0.1))
run("slot", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = inf, slot_prior = slot_prior_betabinom(1, 4)))
run("L_greedy", susie_rss(z = z, R = R, n = n, L = 6, unmappable_effects = inf, L_greedy = 2))
run("model_init", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = inf, model_init = h0))
run("prior_variance_grid", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = inf, prior_variance_grid = c(0.01, 0.1, 0.5)))
run("refine", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = inf, refine = TRUE))
cat(sprintf("%-34s names: %s\n", "", paste(names(h0), collapse = " ")))

# Where the two failures of susie_rss with n + 1 < p and without n come from: the moment update's
# fallback x[1] / n is negative, the lower bound 0 leaves sigma2 = 0 with tau2 = 0, every
# omega_var is 0 and the next objective is NaN.
ns <- asNamespace("susieR")
trace("mom_unmappable", where = ns, print = FALSE,
      exit = quote(cat(sprintf("%-34s   mom_unmappable: sigma2 %.6g, tau2 %.6g\n", "", returnValue()$sigma2, returnValue()$tau2))))
run("traced: z R n = 30", susie_rss(z = z, R = R, n = 30, L = 5, unmappable_effects = inf, max_iter = 3))
run("traced: z R without n", susie_rss(z = z, R = R, L = 5, unmappable_effects = inf, max_iter = 3))
untrace("mom_unmappable", where = ns)
# After sigma2 = 0, what susieR returns depends on what follows the update: nothing (max_iter = 1),
# EM or simple (a theta of NaN), or no prior estimation (a fit).
nan_of <- function(f) if (is.list(f) && !is.null(f$theta)) sprintf("theta NaN: %s", anyNA(f$theta)) else ""
for (args in list(list(max_iter = 1), list(estimate_prior_method = "EM", max_iter = 5),
                  list(estimate_prior_method = "simple", max_iter = 5),
                  list(estimate_prior_variance = FALSE, max_iter = 5))) {
  tag <- paste("n = 30,", paste(names(args), unlist(args), sep = " = ", collapse = ", "))
  f <- run(substr(tag, 1, 34), do.call(susie_rss, c(list(z = z, R = R, n = 30, L = 5, unmappable_effects = inf), args)))
  if (nzchar(nan_of(f))) cat(sprintf("%-34s   %s\n", "", nan_of(f)))
}
ss1 <- compute_suff_stat(X[, 1, drop = FALSE], y)
run("susie_ss one variable", susie_ss(ss1$XtX, ss1$Xty, ss1$yty, n = ss1$n, L = 1, unmappable_effects = inf))
run("susie one variable", susie(X[, 1, drop = FALSE], y, L = 1, unmappable_effects = inf))
# susie_trendfilter: add_eigen_decomposition standardizes the all-zero placeholder of its X.
trace("add_eigen_decomposition", where = ns, print = FALSE, exit = quote({
  d <- returnValue()
  cat(sprintf("%-34s   trendfilter X: %s %s, max |X| %g, squared singular values above 1e-8: %d of %d\n", "",
              class(d$X)[1], attr(d$X, "matrix.type"), max(abs(as.matrix(d$X))),
              sum(d$eigen_values > 1e-8), length(d$eigen_values)))
}))
run("traced: susie_trendfilter", { set.seed(1); susie_trendfilter(c(rep(0, 50), rep(2, 50)) + rnorm(100), order = 0,
                                                                  unmappable_effects = inf) })
untrace("add_eigen_decomposition", where = ns)
