# What susieR does with sparse input beyond susie()'s products: which entry points accept it,
# where base R densifies it, and the inputs susie() fails on.
#
#   oracle/run.sh oracle/probes/sparse-gate/entry-points.R
#
# Writes out/sparse-entry-points.txt.
suppressPackageStartupMessages({ library(Matrix); library(susieR) })
out <- file("out/sparse-entry-points.txt", "w")
say <- function(...) cat(..., "\n", sep = "", file = out)
try_say <- function(label, expr) {
  msgs <- character()
  r <- tryCatch(withCallingHandlers(
    { v <- expr; paste0("value of class ", paste(class(v), collapse = "/")) },
    warning = function(w) { msgs <<- c(msgs, paste("warning:", conditionMessage(w))); invokeRestart("muffleWarning") },
    message = function(m) { msgs <<- c(msgs, paste("message:", trimws(conditionMessage(m)))); invokeRestart("muffleMessage") }),
    error = function(e) paste("error:", conditionMessage(e)))
  say("== ", label, ": ", r)
  for (m in unique(msgs)) say("   ", substr(m, 1, 200))
}

set.seed(1)
n <- 200; p <- 60
Xd <- matrix(rbinom(n * p, 2, 0.05), n, p) * 1
y <- drop(Xd[, c(3, 40)] %*% c(1, -1)) + rnorm(n)
X <- as(Xd, "CsparseMatrix")

say("apply() densifies an S4 matrix: ",
    any(grepl("as.matrix(X)", deparse(apply), fixed = TRUE)))
say("scale.default densifies: ", any(grepl("as.matrix(x)", deparse(scale.default), fixed = TRUE)),
    "; Matrix has a scale method: ", existsMethod("scale", "dgCMatrix") || hasMethod("scale", "dgCMatrix"))

f_s <- susie(X, y, L = 5)
f_d <- susie(Xd, y, L = 5)
bits <- function(v) paste(as.character(writeBin(as.double(v), raw(), size = 8)), collapse = "")
say("susie sparse alpha == dense alpha bitwise: ", identical(bits(f_s$alpha), bits(f_d$alpha)),
    "; max |diff| ", max(abs(f_s$alpha - f_d$alpha)))

# Entry points.
ss <- compute_suff_stat(Xd, y)
try_say("compute_suff_stat(sparse X)", compute_suff_stat(X, y))
try_say("susie_ss(sparse XtX)", susie_ss(XtX = as(ss$XtX, "CsparseMatrix"), Xty = ss$Xty, yty = ss$yty, n = n))
R <- cor(Xd)
uni <- univariate_regression(Xd, y)
z <- uni$betahat / uni$sebetahat
try_say("susie_rss(sparse R)", susie_rss(z = z, R = as(R, "CsparseMatrix"), n = n))
try_say("susie_rss_lambda(sparse R)", susie_rss_lambda(z = z, R = as(R, "CsparseMatrix")))
try_say("susie_rss(sparse X factor)", susie_rss(z = z, X = X, n = n))
try_say("susie_rss_lambda(sparse X factor)", susie_rss_lambda(z = z, X = X))
try_say("susie_auto(sparse X)", susie_auto(X, y))
try_say("mr.ash(sparse X)", mr.ash(X, y))
try_say("univariate_regression(sparse X)", univariate_regression(X, y))
try_say("calc_z(sparse X)", calc_z(X, y))
try_say("susie(sparse, unmappable inf)", susie(X, y, L = 5, unmappable_effects = "inf"))
try_say("susie(sparse, unmappable ash)", susie(X, y, L = 5, unmappable_effects = "ash", max_iter = 5))
try_say("susie(sparse, compute_univariate_zscore)", susie(X, y, L = 5, compute_univariate_zscore = TRUE))
try_say("susie(sparse, cs_extension_corr)", susie(X, y, L = 5, cs_extension_corr = 0.9))
try_say("susie(sparse, refine)", susie(X, y, L = 5, refine = TRUE))
try_say("susie(sparse, track_fit)", susie(X, y, L = 5, track_fit = TRUE))
try_say("susie(sparse, NIG)", susie(X, y, L = 5, estimate_residual_method = "NIG"))
try_say("susie(sparse, null_weight)", susie(X, y, L = 5, null_weight = 0.1))
yna <- y; yna[c(2, 9)] <- NA
try_say("susie(sparse, na.rm)", susie(X, yna, L = 5, na.rm = TRUE))
try_say("susie_get_cs(fit, X = sparse)", susie_get_cs(f_d, X = X))
try_say("get_cs_correlation(fit, X = sparse)", get_cs_correlation(f_d, X = X))
try_say("predict(fit, newx = sparse)", predict(f_d, X))

# The triplet form.
for (s in 1:4) {
  set.seed(s)
  Xt <- as(as(matrix(rbinom(n * p, 2, 0.05), n, p) * 1, "CsparseMatrix"), "TsparseMatrix")
  try_say(sprintf("susie(dgTMatrix, seed %d)", s), susie(Xt, y, L = 5))
}
Xt <- as(X, "TsparseMatrix")
r <- tryCatch(susie(Xt, y, L = 5), error = function(e) e)
say("dgT error call: ", deparse(conditionCall(r))[1])
say("colMeans(dgT, na.rm = TRUE) finite: ", all(is.finite(Matrix::colMeans(Xt, na.rm = TRUE))),
    "; first ", Matrix::colMeans(Xt, na.rm = TRUE)[1], "; colMeans(dgC, na.rm = TRUE) first ",
    Matrix::colMeans(X, na.rm = TRUE)[1], "; colMeans(dgT) first ", Matrix::colMeans(Xt)[1])
try_say("compute_colSds(dgT)", susieR:::compute_colSds(Xt))
say("compute_colSds(dgT) has NaN: ", anyNA(susieR:::compute_colSds(Xt)))
try_say("apply_nonzeros(dgT) class", susieR:::apply_nonzeros(Xt, function(u) u^2))

# A constant non-zero column: does the one-pass sd round negative?
for (v in c(0.1, 1 / 3, 0.7, 1e-3, 2.2)) {
  for (m in c(7, 200, 1000, 4999)) {
    Xc <- cbind(rep(v, m), rbinom(m, 1, 0.1) * 1)
    sds <- susieR:::compute_colSds(as(Xc, "CsparseMatrix"))
    d <- colMeans(as(Xc^2, "CsparseMatrix")) - colMeans(as(Xc, "CsparseMatrix"))^2
    say(sprintf("constant column %.17g, n %d: one-pass d %.17g, sd %s", v, m, d[1], format(sds[1], digits = 17)))
  }
}
set.seed(3)
yc <- rnorm(50)
Xc <- as(cbind(rep(0.1, 50), matrix(rbinom(50 * 5, 1, 0.2) * 1, 50, 5)), "CsparseMatrix")
try_say("susie with a constant 0.1 column", susie(Xc, yc, L = 3))
try_say("susie with one row", susie(X[1, , drop = FALSE], y[1], L = 2))
# A constant column whose one-pass sd is NaN: what the fit holds.
set.seed(5)
Xn <- as(cbind(rep(0.1, 200), matrix(rbinom(200 * 8, 1, 0.2) * 1, 200, 8)), "CsparseMatrix")
yn <- drop(as.matrix(Xn[, 3])) + rnorm(200)
say("NaN-sd column: compute_colSds first ", susieR:::compute_colSds(Xn)[1])
any_nan <- function(v) any(is.nan(unlist(v)))
nan_fit <- function(label, ...) {
  fn <- tryCatch(suppressWarnings(susie(Xn, yn, L = 3, ...)), error = function(e) e)
  if (inherits(fn, "error")) {
    say("== NaN-sd column fit, ", label, ": error: ", conditionMessage(fn), " [",
        deparse(conditionCall(fn))[1], "]")
  } else {
    say("== NaN-sd column fit, ", label, ": value; alpha NaN ", any_nan(fn$alpha), "; pip NaN ",
        any_nan(fn$pip), "; elbo NaN ", any_nan(fn$elbo), "; mu NaN ", any_nan(fn$mu), "; V NaN ",
        any_nan(fn$V), "; sigma2 ", fn$sigma2, "; niter ", fn$niter, "; sets ", length(fn$sets$cs))
  }
}
nan_fit("defaults")
nan_fit("standardize = FALSE", standardize = FALSE)
nan_fit("intercept = FALSE", intercept = FALSE)
nan_fit("max_iter = 1", max_iter = 1)
nan_fit("EM", estimate_prior_method = "EM")
nan_fit("simple", estimate_prior_method = "simple")
nan_fit("fixed prior", estimate_prior_variance = FALSE)
nan_fit("fixed residual", estimate_residual_variance = FALSE)
nan_fit("fixed prior and residual, max_iter = 1", estimate_prior_variance = FALSE,
        estimate_residual_variance = FALSE, max_iter = 1)
nan_fit("null_weight = 0.1", null_weight = 0.1)
nan_fit("NIG", estimate_residual_method = "NIG")
# Which stop comes first when an input is also invalid.
nan_fit("null_weight = 1.5", null_weight = 1.5)
nan_fit("prior_weights of the wrong length", prior_weights = rep(1, 3))
try_say("susie(sparse, unmappable inf, null_weight = 1.5)",
        susie(X, y, L = 5, unmappable_effects = "inf", null_weight = 1.5))
try_say("susie(sparse, unmappable inf, prior_weights of the wrong length)",
        susie(X, y, L = 5, unmappable_effects = "inf", prior_weights = rep(1, 3)))
try_say("susie(sparse, unmappable inf, NIG)",
        susie(X, y, L = 5, unmappable_effects = "inf", estimate_residual_method = "NIG"))
try_say("susie_rss_lambda(sparse R, lambda = 0.1)",
        susie_rss_lambda(z = z, R = as(R, "CsparseMatrix"), lambda = 0.1))
try_say("susie_rss_lambda(sparse X factor, lambda = 0.1)", susie_rss_lambda(z = z, X = X, lambda = 0.1))
close(out)
