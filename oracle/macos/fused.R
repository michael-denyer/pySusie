# Golden cases for every fused site of the macOS arm64 profile, in format v1, under
# out/kernels-fused/. crates/susie-core/tests/fused.rs compares them with the Aarch64Darwin
# kernels; tests/fixtures/macos/kernels/kernels-fused holds the committed copy.
#
#   oracle/macos/run.sh oracle/macos/fused.R
#
# Each input is small but chosen so that the fused and the unfused form of its site differ.
suppressPackageStartupMessages(library(Matrix))
source("oracle/R/golden.R")

case <- function(id, call, inputs, expr) {
  res <- golden_capture(expr)
  write_golden_case(file.path("out", "kernels-fused", id), id, call, inputs, res$value, res$messages)
}

set.seed(20261123)

# Brent_fmin's four sites: optim(method = "Brent") on 100 objectives, every evaluation recorded.
params <- cbind(runif(100, -20, 10), runif(100, 0.05, 5), runif(100, 0, 3), runif(100, -25, 12))
tols <- rep(c(sqrt(.Machine$double.eps), .Machine$double.eps^0.25), 50)
runs <- lapply(seq_len(100), function(i) {
  p <- params[i, ]
  xs <- numeric()
  f <- function(x) { xs <<- c(xs, x); p[2] * (x - p[1])^2 + p[3] * abs(x - p[4]) }
  v <- optim(0, f, method = "Brent", lower = -30, upper = 15, control = list(reltol = tols[i]))
  list(xs = xs, par = v$par, value = v$value)
})
case("brent", "optim(0, f, method = 'Brent', lower = -30, upper = 15) per row",
     list(params = params, tol = tols),
     list(n = vapply(runs, function(r) length(r$xs), 0L), xs = unlist(lapply(runs, `[[`, "xs")),
          par = vapply(runs, `[[`, 0, "par"), value = vapply(runs, `[[`, 0, "value")))

# dnorm4's log branch.
x <- seq(-40, 40, length.out = 4001)
case("dnorm-log", "dnorm(x, 0.3, 1.7, log = TRUE)", list(x = x), dnorm(x, 0.3, 1.7, log = TRUE))

# In the far log tail the truncated square can require more than 53 bits.
x <- 0x1.d82c07cc53edfp+38
case("pnorm-log", "pnorm(x, lower.tail = FALSE, log.p = TRUE)", list(x = x),
     pnorm(x, lower.tail = FALSE, log.p = TRUE))

# The reference BLAS update: dgemv T and N, dgemm and dsyrk on finite inputs.
X <- matrix(rnorm(60 * 7), 60, 7); y <- rnorm(60); b <- rnorm(7); Z <- matrix(rnorm(7 * 5), 7, 5)
case("blas", "crossprod(X, y), X %*% b, X %*% Z, crossprod(X)", list(X = X, y = y, b = b, Z = Z),
     list(Xty = crossprod(X, y), Xb = X %*% b, XZ = X %*% Z, XtX = crossprod(X)))

# The simple_* loops: a NaN in column 2 sends the product to them, and column 1 stays finite.
# simple_crossprod runs its first n - n %% 8 updates unfused.
# Values across twelve decades, so that a product's rounding survives the sum.
mixed <- function(n) rnorm(n) * 10^runif(n, -6, 6)
for (n in c(5, 7, 8, 9, 15, 16, 17, 33)) {
  X <- cbind(matrix(mixed(n * 5), n, 5), c(NaN, mixed(n - 1))); Y <- mixed(n)
  case(sprintf("simple-crossprod-%02d", n), "crossprod(X, Y)", list(X = X, Y = Y), crossprod(X, Y))
}
A <- matrix(rnorm(3 * 20), 3, 20); A[2, 5] <- NaN; B <- matrix(rnorm(20 * 2), 20, 2)
case("simple-matprod", "A %*% B and tcrossprod(A, t(B))", list(A = A, B = B),
     list(AB = A %*% B, tAB = tcrossprod(A, t(B))))

# The AArch64 NaN rule: a quiet NaN times a signalling NA gives NA, where SSE gives NaN.
case("nan-rule", "matrix(c(NaN, 1, 2), 1) %*% c(NA, 3, 4)", list(x = c(NaN, 1, 2), y = c(NA, 3, 4)),
     matrix(c(NaN, 1, 2), 1) %*% c(NA, 3, 4))

# cov_complete1's sum: var(x, na.rm = TRUE).
vs <- lapply(c(9, 10, 33, 100, 257), function(n) c(rnorm(n) * 10^runif(n, -3, 5), NA))
case("var-narm", "var(x, na.rm = TRUE) for each x", list(x = unlist(vs), n = lengths(vs)),
     vapply(vs, var, 0, na.rm = TRUE))

# qnorm5 in each branch.
p <- c(seq(0.075, 0.925, length.out = 300), 10^-seq(1.2, 10, length.out = 200),
       10^-seq(11, 300, length.out = 200))
case("qnorm", "qnorm(p, 1.5, 2)", list(p = p), qnorm(p, 1.5, 2))

# The gamma family.
g <- c(seq(0.013, 9.9, length.out = 400), seq(10.3, 170, length.out = 400), -seq(0.37, 9.6, length.out = 60))
a <- c(seq(10.5, 300, length.out = 200), seq(0.3, 9.5, length.out = 100))
bb <- c(seq(11, 900, length.out = 200), seq(12, 500, length.out = 100))
case("gamma-family", "gamma, lgamma, digamma of g; lbeta(a, bb)", list(g = g, a = a, bb = bb),
     list(gamma = gamma(g), lgamma = lgamma(g), digamma = digamma(g), lbeta = lbeta(a, bb)))

# rnorm's mu + sigma * norm_rand().
set.seed(7)
case("rnorm", "set.seed(7); rnorm(200, 3.1, 1.7)", list(), rnorm(200, 3.1, 1.7))
set.seed(20261124)

# LINPACK through .lm.fit: dqrdc2's downdate and the reference BLAS level 1.
X <- matrix(rnorm(40 * 4), 40, 4); y <- rnorm(40)
fit <- .lm.fit(X, y)
case("lm-fit", ".lm.fit(X, y)", list(X = X, y = y),
     list(qr = fit$qr, coefficients = fit$coefficients, residuals = fit$residuals, effects = fit$effects))

# dtrsm through backsolve.
R <- chol(crossprod(matrix(rnorm(80), 10, 8)) + diag(8)); v <- rnorm(8)
case("backsolve", "backsolve(R, v) and backsolve(R, v, transpose = TRUE)", list(R = R, v = v),
     list(upper = backsolve(R, v), transposed = backsolve(R, v, transpose = TRUE)))

# CHOLMOD's sdmult through Matrix.
S <- rsparsematrix(60, 5, density = 0.5); bs <- rnorm(5); ys <- rnorm(60)
case("sparse", "S %*% b and crossprod(S, y) for a dgCMatrix S",
     list(p = S@p, i = S@i, x = S@x, b = bs, y = ys),
     list(Sb = as.vector(S %*% bs), Sty = as.vector(crossprod(S, ys))))

# cov_na_1's sum, vectorized over blocks of 8: var(x) without na.rm, for every remainder n %% 8.
ve <- lapply(c(2:17, 33, 100, 257), function(n) rnorm(n) * 10^runif(n, -3, 5))
case("var-everything", "var(x) for each x", list(x = unlist(ve), n = lengths(ve)),
     vapply(ve, var, 0))
message("wrote out/kernels-fused")
