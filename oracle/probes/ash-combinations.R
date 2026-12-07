# PR9l probe: what susieR does with unmappable_effects = "ash" and "ash_filter_archived" and each
# option the port has, on susie, susie_ss and susie_rss. One line per call: the result (a fit with
# its iteration count, tau2, sigma2 and the ash fields, or the error) and the R warnings it raised.
# The cases lock what a fit returns; this probe is the record behind the refusals and the stops
# that no case can hold.
#   oracle/run.sh oracle/probes/ash-combinations.R
suppressPackageStartupMessages({ library(susieR); library(Matrix) })
set.seed(1)
n <- 200; p <- 60
F <- matrix(rnorm(n * 6), n, 6)
X <- sqrt(0.8) * F[, (seq_len(p) - 1) %/% 10 + 1] + sqrt(0.2) * matrix(rnorm(n * p), n, p)
beta <- rep(0, p); beta[c(5, 33)] <- c(0.8, -0.6)
y <- drop(X %*% beta + X %*% rnorm(p, sd = 0.08) + rnorm(n))
ss <- compute_suff_stat(X, y, standardize = FALSE)
R <- cor(X)
uni <- univariate_regression(X, y)
z <- uni$betahat / uni$sebetahat
Xw <- X[1:40, ]

run <- function(tag, expr) {
  w <- character()
  m <- character()
  v <- withCallingHandlers(
    tryCatch(expr, error = function(e) structure(conditionMessage(e), class = "probe_error")),
    warning = function(cnd) { w <<- c(w, conditionMessage(cnd)); invokeRestart("muffleWarning") },
    message = function(cnd) { m <<- c(m, sub("\n$", "", conditionMessage(cnd))); invokeRestart("muffleMessage") })
  res <- if (inherits(v, "probe_error")) paste("ERROR:", unclass(v))
         else if (is.list(v) && !is.null(v$niter))
           sprintf("fit niter=%d converged=%s tau2=%s sigma2=%.6g K=%d theta[1:2]=%s slot=%s nan=%s",
                   v$niter, v$converged, format(v$tau2), v$sigma2, length(v$ash_pi),
                   paste(signif(v$theta[1:2], 4), collapse = ","), !is.null(v$slot_weights),
                   anyNA(unlist(v[c("alpha", "theta", "pip", "sigma2")])))
         else paste("value of class", paste(class(v), collapse = "/"))
  cat(sprintf("%-34s %s\n", tag, res))
  if (length(w)) cat(sprintf("%-34s   warnings: %s\n", "", paste(unique(w), collapse = " | ")))
  hints <- grep("^(WARNING|HINT)", m, value = TRUE)
  if (length(hints)) cat(sprintf("%-34s   messages: %s\n", "", paste(unique(substr(hints, 1, 90)), collapse = " | ")))
  invisible(v)
}

for (ash in c("ash", "ash_filter_archived")) {
  cat("== susie,", ash, "\n")
  f0 <- run("default", susie(X, y, L = 5, unmappable_effects = ash))
  cat(sprintf("%-34s names: %s\n", "", paste(names(f0), collapse = " ")))
  run("NIG", susie(X, y, L = 5, unmappable_effects = ash, estimate_residual_method = "NIG"))
  run("MLE", susie(X, y, L = 5, unmappable_effects = ash, estimate_residual_method = "MLE"))
  run("refine", susie(X, y, L = 5, unmappable_effects = ash, refine = TRUE))
  run("EM", susie(X, y, L = 5, unmappable_effects = ash, estimate_prior_method = "EM"))
  run("simple", susie(X, y, L = 5, unmappable_effects = ash, estimate_prior_method = "simple"))
  run("estimate_prior_variance FALSE", susie(X, y, L = 5, unmappable_effects = ash, estimate_prior_variance = FALSE))
  run("estimate_residual_variance FALSE", susie(X, y, L = 5, unmappable_effects = ash, estimate_residual_variance = FALSE))
  run("residual_variance given", susie(X, y, L = 5, unmappable_effects = ash, residual_variance = 0.5))
  run("L_greedy", susie(X, y, L = 6, unmappable_effects = ash, L_greedy = 2))
  run("model_init from ash", susie(X, y, L = 5, unmappable_effects = ash, model_init = f0))
  run("model_init plain", susie(X, y, L = 5, unmappable_effects = ash, model_init = susie(X, y, L = 5)))
  run("track_fit", susie(X, y, L = 5, unmappable_effects = ash, track_fit = TRUE))
  run("slot betabinom given", susie(X, y, L = 5, unmappable_effects = ash, slot_prior = slot_prior_betabinom(1, 4)))
  run("slot poisson", susie(X, y, L = 5, unmappable_effects = ash, slot_prior = slot_prior_poisson(C = 2, nu = 5)))
  run("prior_variance_grid", susie(X, y, L = 5, unmappable_effects = ash, prior_variance_grid = c(0.01, 0.1, 0.5)))
  run("null_weight", susie(X, y, L = 5, unmappable_effects = ash, null_weight = 0.1))
  run("prior_weights", susie(X, y, L = 5, unmappable_effects = ash, prior_weights = rep(1:2, p / 2) / sum(rep(1:2, p / 2))))
  run("intercept FALSE", susie(X, y, L = 5, unmappable_effects = ash, intercept = FALSE))
  run("standardize FALSE", susie(X, y, L = 5, unmappable_effects = ash, standardize = FALSE))
  run("compute_univariate_zscore", susie(X, y, L = 5, unmappable_effects = ash, compute_univariate_zscore = TRUE))
  run("max_iter 1", susie(X, y, L = 5, unmappable_effects = ash, max_iter = 1))
  run("max_iter 3", susie(X, y, L = 5, unmappable_effects = ash, max_iter = 3))
  run("convergence elbo", susie(X, y, L = 5, unmappable_effects = ash, convergence_method = "elbo"))
  run("wide n < p", susie(Xw, y[1:40], L = 3, unmappable_effects = ash))
  run("constant column", { Xc <- X; Xc[, 7] <- 1; susie(Xc, y, L = 5, unmappable_effects = ash) })
  run("L 1", susie(X, y, L = 1, unmappable_effects = ash))
  run("one variable", susie(X[, 1, drop = FALSE], y, L = 1, unmappable_effects = ash))
  run("sparse X", susie(as(X, "CsparseMatrix"), y, L = 5, unmappable_effects = ash))
  run("verbose", susie(X, y, L = 5, unmappable_effects = ash, verbose = TRUE))
  run("trendfilter order 0", { set.seed(1); susie_trendfilter(c(rep(0, 50), rep(2, 50)) + rnorm(100), order = 0,
                                                              unmappable_effects = ash) })
  run("susie_auto", susie_auto(X, y, unmappable_effects = ash))

  cat("== susie_ss,", ash, "\n")
  g0 <- run("default", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = ash))
  cat(sprintf("%-34s names: %s\n", "", paste(names(g0), collapse = " ")))
  run("NIG", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = ash, estimate_residual_method = "NIG"))
  run("MLE", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = ash, estimate_residual_method = "MLE"))
  run("EM", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = ash, estimate_prior_method = "EM"))
  run("refine", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = ash, refine = TRUE))
  run("estimate_residual_variance FALSE", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = ash,
                                                   estimate_residual_variance = FALSE))
  run("L_greedy", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 6, unmappable_effects = ash, L_greedy = 2))
  run("model_init", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = ash, model_init = g0))
  run("slot poisson", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = ash,
                               slot_prior = slot_prior_poisson(C = 2, nu = 5)))
  run("prior_variance_grid", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = ash,
                                      prior_variance_grid = c(0.01, 0.1, 0.5)))
  run("standardize FALSE", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = ash, standardize = FALSE))
  run("null_weight", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = ash, null_weight = 0.1))
  run("check_prior", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = ash, check_prior = TRUE))
  run("X_colmeans", susie_ss(ss$XtX, ss$Xty, ss$yty, n = ss$n, L = 5, unmappable_effects = ash,
                             X_colmeans = colMeans(X), y_mean = mean(y)))
  run("one variable", { s1 <- compute_suff_stat(X[, 1, drop = FALSE], y)
                        susie_ss(s1$XtX, s1$Xty, s1$yty, n = s1$n, L = 1, unmappable_effects = ash) })
  run("wide n < p", { s2 <- compute_suff_stat(Xw, y[1:40]); susie_ss(s2$XtX, s2$Xty, s2$yty, n = s2$n, L = 3,
                                                                     unmappable_effects = ash) })
  run("constant column", { Xc <- X; Xc[, 7] <- 1; s3 <- compute_suff_stat(Xc, y)
                           susie_ss(s3$XtX, s3$Xty, s3$yty, n = s3$n, L = 5, unmappable_effects = ash) })
  run("n = 2", susie_ss(ss$XtX, ss$Xty, ss$yty, n = 2, L = 5, unmappable_effects = ash))
  run("n = 3", susie_ss(ss$XtX, ss$Xty, ss$yty, n = 3, L = 5, unmappable_effects = ash))
  # R and z given as XtX and Xty: a small yty leaves mr.ash.rss a negative residual sum.
  for (yty in c(20, 100, 1000))
    run(sprintf("R and z, yty = %g", yty), susie_ss(R, z, yty, n = n, L = 5, unmappable_effects = ash))

  cat("== susie_rss,", ash, "\n")
  h0 <- run("z R n", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = ash))
  cat(sprintf("%-34s names: %s\n", "", paste(names(h0), collapse = " ")))
  run("z R without n", susie_rss(z = z, R = R, L = 5, unmappable_effects = ash))
  run("z R n = 2", susie_rss(z = z, R = R, n = 2, L = 5, unmappable_effects = ash))
  run("z R n = 1.5", susie_rss(z = z, R = R, n = 1.5, L = 5, unmappable_effects = ash))
  run("bhat shat var_y n", susie_rss(bhat = uni$betahat, shat = uni$sebetahat, var_y = var(y), R = R, n = n, L = 5,
                                     unmappable_effects = ash))
  run("NIG", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = ash, estimate_residual_method = "NIG"))
  run("estimate_residual_variance TRUE", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = ash,
                                                   estimate_residual_variance = TRUE))
  run("factor X, n > p", susie_rss(z = z, X = X, n = n, L = 5, unmappable_effects = ash))
  run("R_finite", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = ash, R_finite = 500))
  for (mode in c("eb", "eb_mix", "eb_ser_init", "eb_force_init", "eb_no_init"))
    run(paste("R_mismatch", mode), susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = ash, R_mismatch = mode))
  run("R_finite + R_mismatch eb", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = ash, R_finite = 500,
                                            R_mismatch = "eb"))
  run("low-rank X n < p", susie_rss(z = z, X = Xw, n = n, L = 5, unmappable_effects = ash))
  run("rss NIG with n", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = ash,
                                  estimate_residual_method = "NIG", max_iter = 5))
  run("rss EM", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = ash, estimate_prior_method = "EM"))
  run("rss null_weight", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = ash, null_weight = 0.1))
  run("rss L_greedy", susie_rss(z = z, R = R, n = n, L = 6, unmappable_effects = ash, L_greedy = 2))
  run("rss track_fit R_finite", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = ash, R_finite = 500,
                                          track_fit = TRUE))
  run("panels", susie_rss(z = z, R = list(R, cor(X[1:100, ])), n = n, L = 5, unmappable_effects = ash))
  run("lambda", susie_rss(z = z, R = R, n = n, L = 5, unmappable_effects = ash, lambda = 0.1))
  run("rss_lambda", susie_rss_lambda(z = z, R = R, n = n, L = 5, unmappable_effects = ash))
}
