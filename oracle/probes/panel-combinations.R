# PR9j probe: what susieR does with a list of R panels or X panels in susie_rss, with each option
# the port has. One line per call: the result (a fit with its iteration count, omega, sigma2 and
# the sub-fits, or the error) and the R warnings and hints it raised. The cases lock what a fit
# returns; this probe is the record behind the refusals and the stops that no case can hold.
#   oracle/run.sh oracle/probes/panel-combinations.R
suppressPackageStartupMessages(library(susieR))
set.seed(1)
p <- 60
ar <- function(rho) rho^abs(outer(1:p, 1:p, "-"))
draw <- function(n, R) matrix(rnorm(n * p), n, p) %*% chol(R)
R1 <- ar(0.8); R2 <- ar(0.3)
X1 <- draw(400, R1); X2 <- draw(250, R2)
b <- rep(0, p); b[c(12, 40)] <- c(0.12, -0.1)
n <- 2000
Rt <- 0.65 * cor(X1) + 0.35 * cor(X2)
z <- drop(sqrt(n) * Rt %*% b + t(chol(Rt + diag(1e-8, p))) %*% rnorm(p))
Rl <- list(cor(X1), cor(X2))
Xl <- list(X1, X2)
Xs <- list(X1[1:25, ], X2[1:20, ])           # 45 rows below p: the omega cache and chol
X3 <- draw(150, ar(0.55))

run <- function(tag, expr) {
  w <- character()
  m <- character()
  v <- withCallingHandlers(
    tryCatch(expr, error = function(e) structure(conditionMessage(e), class = "probe_error")),
    warning = function(cnd) { w <<- c(w, conditionMessage(cnd)); invokeRestart("muffleWarning") },
    message = function(cnd) { m <<- c(m, sub("\n$", "", conditionMessage(cnd))); invokeRestart("muffleMessage") })
  res <- if (inherits(v, "probe_error")) paste("ERROR:", unclass(v))
         else if (is.list(v) && !is.null(v$niter))
           sprintf("fit niter=%d converged=%s L=%d omega=%s sigma2=%.6g sub-fits=%s cs=%d",
                   v$niter, v$converged, nrow(v$alpha),
                   if (is.null(v$omega_weights)) "NULL" else paste(signif(v$omega_weights, 6), collapse = ","),
                   v$sigma2,
                   if (is.null(v$single_panel_fits)) "NULL"
                   else paste(vapply(v$single_panel_fits, function(f) if (is.null(f)) "NULL" else
                     as.character(f$niter), ""), collapse = ","),
                   length(v$sets$cs))
         else paste("value of class", paste(class(v), collapse = "/"))
  cat(sprintf("%-34s %s\n", tag, res))
  if (length(w)) cat(sprintf("%-34s   warnings: %s\n", "", paste(unique(w), collapse = " | ")))
  hints <- grep("^(WARNING|HINT)", m, value = TRUE)
  if (length(hints)) cat(sprintf("%-34s   messages: %s\n", "", paste(unique(substr(hints, 1, 110)), collapse = " | ")))
  invisible(v)
}
rss <- function(...) susie_rss(z = z, n = n, ...)

for (kind in c("R", "X")) {
  cat(sprintf("== %s list\n", kind))
  pl <- if (kind == "R") list(R = Rl) else list(X = Xl)
  go <- function(tag, ...) run(tag, do.call(rss, c(pl, list(...))))
  f0 <- go("default")
  go("L 5", L = 5)
  go("EM", estimate_prior_method = "EM")
  go("simple", estimate_prior_method = "simple")
  go("no prior estimation", estimate_prior_variance = FALSE)
  go("estimate_residual_variance", estimate_residual_variance = TRUE)
  go("MLE", estimate_residual_variance = TRUE, estimate_residual_method = "MLE")
  go("NIG", estimate_residual_method = "NIG")
  go("NIG with residual estimation", estimate_residual_variance = TRUE, estimate_residual_method = "NIG")
  go("residual_variance given", residual_variance = 0.9)
  go("inf", unmappable_effects = "inf")
  go("ash", unmappable_effects = "ash")
  go("refine", refine = TRUE)
  go("L_greedy", L = 6, L_greedy = 2)
  go("model_init", model_init = f0)
  go("s_init", s_init = f0)
  go("track_fit", track_fit = TRUE)
  go("slot betabinom", slot_prior = slot_prior_betabinom(1, 4))
  go("slot poisson", slot_prior = slot_prior_poisson(C = 2, nu = 5))
  go("prior_variance_grid", prior_variance_grid = c(0.01, 0.1, 0.5))
  go("grid + mixture_weights", prior_variance_grid = c(0.01, 0.1, 0.5), mixture_weights = c(0.2, 0.3, 0.5))
  go("null_weight", null_weight = 0.1)
  go("prior_weights", prior_weights = rep(1:2, p / 2) / sum(rep(1:2, p / 2)))
  go("z_method score", z_method = "score")
  go("maf filter", maf = seq(0.01, 0.5, length.out = p), maf_thresh = 0.05)
  go("convergence pip", convergence_method = "pip")
  go("max_iter 1", max_iter = 1)
  go("max_iter 3", max_iter = 3)
  go("check_null_threshold", check_null_threshold = 0.1)
  go("upperbound", estimate_residual_variance = TRUE, residual_variance_upperbound = 0.5)
  go("cs_extension_corr", cs_extension_corr = 0.9)
  go("median_abs_corr", median_abs_corr = 0.5)
  go("coverage 0.5", coverage = 0.5)
  go("standardize FALSE", standardize = FALSE)
  go("R_finite 500", R_finite = 500)
  go("R_finite c(400, 250)", R_finite = c(400, 250))
  go("R_finite TRUE", R_finite = TRUE)
  go("R_finite FALSE", R_finite = FALSE)
  go("R_mismatch eb", R_finite = c(400, 250), R_mismatch = "eb")
  go("R_mismatch eb_mix", R_finite = c(400, 250), R_mismatch = "eb_mix")
  go("R_mismatch eb without R_finite", R_mismatch = "eb")
  go("eb + estimate residual", R_finite = c(400, 250), R_mismatch = "eb", estimate_residual_variance = TRUE)
  go("alpha0 beta0", R_finite = c(400, 250), alpha0 = 1, beta0 = 1)
  go("verbose", verbose = TRUE)
  one <- function(panels, ...) setNames(c(list(panels), list(...)), c(kind, names(list(...))))
  run("named panels", do.call(rss, one(setNames(pl[[kind]], c("A", "B")), verbose = TRUE)))
  go("bhat shat", bhat = z, shat = rep(1, p))
  go("var_y", var_y = 1)
  run("no n", do.call(susie_rss, c(list(z = z), pl)))
  o <- do.call(rss, c(pl, list(init_only = TRUE)))
  cat(sprintf("%-34s init_only: class %s, K %s, init_panel %d, cache %s\n", "init_only",
              paste(class(o$data), collapse = "/"), o$data$K, which.max(o$data$omega_init),
              !is.null(o$data$omega_cache)))
  cat(sprintf("%-34s   data fields: %s\n", "", paste(sort(names(o$data)), collapse = " ")))
  run("one panel", do.call(rss, one(pl[[kind]][1])))
  run("three panels", do.call(rss, one(c(pl[[kind]], list(if (kind == "R") cor(X3) else X3)))))
}
cat("== X list below joint rank (45 rows, p = 60)\n")
f <- run("default", rss(X = Xs))
run("L 5", rss(X = Xs, L = 5))
run("R_finite TRUE", rss(X = Xs, R_finite = TRUE))
run("R_mismatch eb", rss(X = Xs, R_finite = TRUE, R_mismatch = "eb"))
run("inf", rss(X = Xs, unmappable_effects = "inf"))
cat("== malformed lists\n")
run("R panels of different p", rss(R = list(Rl[[1]], Rl[[2]][1:50, 1:50])))
run("R panel not square", rss(R = list(Rl[[1]], Rl[[2]][, 1:50])))
run("R panel not numeric", rss(R = list(Rl[[1]], "a")))
run("X panels of different p", rss(X = list(X1, X2[, 1:50])))
run("X panel not numeric", rss(X = list(X1, "a")))
run("z of the wrong length", susie_rss(z = z[1:50], R = Rl, n = n))
run("empty R list", rss(R = list()))
run("NA in an R panel", { Rn <- Rl; Rn[[2]][3, 5] <- Rn[[2]][5, 3] <- NA; rss(R = Rn) })
run("non-PSD R panel", { Rn <- Rl; Rn[[2]][1, 2] <- Rn[[2]][2, 1] <- 1.5; rss(R = Rn) })
run("both R and X lists", rss(R = Rl, X = Xl))
run("susie_rss_lambda R list", susie_rss_lambda(z = z, R = Rl))
cat("== X list below joint rank with the options the cache comes before\n")
run("maf filter", rss(X = Xs, maf = seq(0.01, 0.5, length.out = p), maf_thresh = 0.05))
run("null_weight", rss(X = Xs, null_weight = 0.1))
run("NA in z", { zn <- z; zn[7] <- NA; susie_rss(z = zn, X = Xs, n = n) })
run("NA in z, R list", { zn <- z; zn[7] <- NA; susie_rss(z = zn, R = Rl, n = n) })
cat("== one panel\n")
for (kind in c("R", "X", "Xs")) {
  one <- switch(kind, R = list(R = Rl[1]), X = list(X = Xl[1]), Xs = list(X = Xs[1]))
  go <- function(tag, ...) run(paste(kind, tag), do.call(rss, c(one, list(...))))
  go("default")
  go("R_finite 400", R_finite = 400)
  go("eb", R_finite = 400, R_mismatch = "eb")
  go("eb_mix", R_finite = 400, R_mismatch = "eb_mix")
  go("slot betabinom", slot_prior = slot_prior_betabinom(1, 4))
  go("null_weight", null_weight = 0.1)
  go("estimate_residual_variance", estimate_residual_variance = TRUE)
  go("track_fit", track_fit = TRUE)
  go("refine", refine = TRUE)
}
cat("== small n_purity\n")
run("R list n_purity 3", rss(R = Rl, n_purity = 3, coverage = 0.99, min_abs_corr = 0))
cat("== review checks\n")
run("one short X, eb, null_weight", rss(X = Xs[1], R_finite = TRUE, R_mismatch = "eb", null_weight = 0.1))
run("one short X, eb, maf keeps 50", rss(X = Xs[1], R_finite = TRUE, R_mismatch = "eb",
                                         maf = c(rep(0.3, 50), rep(0.01, 10)), maf_thresh = 0.05))
run("one short X, eb, maf keeps 20", rss(X = Xs[1], R_finite = TRUE, R_mismatch = "eb",
                                         maf = c(rep(0.3, 20), rep(0.01, 40)), maf_thresh = 0.05))
run("one R panel, verbose", rss(R = Rl[1], verbose = TRUE))
run("two R panels, NIG, maf of wrong length", rss(R = Rl, estimate_residual_method = "NIG", maf = rep(0.3, p - 1)))
run("two R panels, inf, z too short", susie_rss(z = z[1:50], R = Rl, n = n, unmappable_effects = "inf"))
run("short X, maf of wrong length", rss(X = Xs, maf = rep(0.3, p - 1)))
nm <- paste0("v", 1:p)
f <- run("second R panel named", rss(R = list(Rl[[1]], { r <- Rl[[2]]; dimnames(r) <- list(nm, nm); r }), R_finite = c(400, 250)))
cat(sprintf("%-34s   colnames(alpha)[1:2] %s; names(Rhat_diag_deviation)[1:2] %s\n", "",
            paste(colnames(f$alpha)[1:2], collapse = " "),
            paste(names(f$R_finite_diagnostics$Rhat_diag_deviation)[1:2], collapse = " ")))
f <- run("X panels with colnames", rss(X = lapply(Xl, function(x) { colnames(x) <- nm; x }), R_finite = TRUE))
cat(sprintf("%-34s   colnames(alpha)[1:2] %s; names(Rhat_diag_deviation)[1:2] %s\n", "",
            paste(colnames(f$alpha)[1:2], collapse = " "),
            paste(names(f$R_finite_diagnostics$Rhat_diag_deviation)[1:2], collapse = " ")))
f <- run("one X panel with colnames, R_finite", rss(X = list({ x <- Xl[[1]]; colnames(x) <- nm; x }), R_finite = TRUE))
cat(sprintf("%-34s   colnames(alpha)[1:2] %s; names(Rhat_diag_deviation)[1:2] %s\n", "",
            paste(colnames(f$alpha)[1:2], collapse = " "),
            paste(names(f$R_finite_diagnostics$Rhat_diag_deviation)[1:2], collapse = " ")))
run("X panels, constant column and wrong ncol", rss(X = list({ x <- X1; x[, 3] <- 1; x }, X2[, 1:50])))
run("one R panel, R_finite, slot prior", rss(R = Rl[1], R_finite = 400, slot_prior = slot_prior_betabinom(1, 4)))
