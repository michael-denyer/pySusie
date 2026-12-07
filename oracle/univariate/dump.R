# Writes PR4's univariate fixtures in golden format v1 (docs/golden-format.md):
#
#   Rscript --vanilla oracle/univariate/dump.R <out-dir>
#
# <out-dir>/univariate-kernels/<id>/ holds the intermediates of the routines the univariate
# functions reach, one small input each: `.lm.fit` (LINPACK dqrdc2, dqrsl and dqrls over the
# reference BLAS ddot, daxpy, dscal and dnrm2), `chol`, `chol2inv`, `backsolve` and
# `forwardsolve` (LAPACK dpotrf, dpotri and BLAS dtrsm), `calc_stderr` and `Rfast::colVars`.
# Each `call` names what the output holds; the Rust kernels are tested against them, so a
# mismatch in a whole-function case can be traced to the first kernel that differs.
#
# <out-dir>/univariate-extra/<id>/ holds whole-function cases (oracle/univariate/cases/extra.json)
# for the branches the locked corpus never reaches: the `summary(lm())` fallback, the zero-variance
# warnings, NA and NaN handling, covariates without centering, and matrix responses.
source("oracle/R/golden.R")
suppressPackageStartupMessages(library(susieR))
source("oracle/R/cases.R")

args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args)) args[[1]] else "out"
kdir <- file.path(out, "univariate-kernels")

# The error text of expr, or its value.
value_or_error <- function(expr) tryCatch(expr, error = function(e) conditionMessage(e))

kernel_case <- function(id, call, inputs, output) {
  write_golden_case(file.path(kdir, id), id, call, inputs, output)
}

# .lm.fit(x, y) with every field, and the calc_stderr chain on x when x has two columns.
lmfit_case <- function(id, x, y) {
  fit <- .lm.fit(x, y)
  out <- list(fit = fit)
  if (ncol(x) == 2L) {
    xtx <- crossprod(x)
    r <- value_or_error(chol(xtx))
    out$crossprod <- xtx
    out$chol <- r
    out$chol2inv <- if (is.character(r)) r else chol2inv(r)
    out$calc_stderr <- value_or_error(susieR:::calc_stderr(x, fit$residuals))
  }
  kernel_case(id, ".lm.fit(x, y), then crossprod(x), chol, chol2inv and calc_stderr(x, fit$residuals)",
              list(x = x, y = y), out)
}

set.seed(4401)
n <- 20
lmfit_case("lmfit-n20", cbind(1, rnorm(n)), rnorm(n))
v <- rnorm(30)
lmfit_case("lmfit-centered", cbind(1, v - mean(v)), rnorm(30))
# Column 2 is collinear with the intercept: dqrdc2 moves it to the right edge, rank 1.
lmfit_case("lmfit-p3-pivot", cbind(1, rep(2.5, 15), rnorm(15)), rnorm(15))
v <- rnorm(12)
lmfit_case("lmfit-p3-dup", cbind(1, v, v), rnorm(12))
lmfit_case("lmfit-p4", cbind(1, matrix(rnorm(25 * 3), 25, 3)), rnorm(25))
# Nearly collinear with the intercept: the norm downdate falls below 1e-6 and dnrm2 recomputes it.
lmfit_case("lmfit-near-collinear", cbind(1, 1 + 1e-4 * rnorm(18)), rnorm(18))
lmfit_case("lmfit-zero-col", cbind(1, rep(0, 10)), rnorm(10))
lmfit_case("lmfit-n1", cbind(1, 0.7), 1.3)
lmfit_case("lmfit-n2", cbind(1, c(0.3, -1.1)), c(2.0, 0.5))
lmfit_case("lmfit-n3", cbind(1, c(0.3, -1.1, 0.8)), c(2.0, 0.5, -0.25))
# dnrm2's scaled accumulators: values above 2^486 (abig), below 2^-511 (asml), and mixed with
# mid-range values (the abig-and-amed and asml-and-amed combinations).
lmfit_case("lmfit-big", cbind(1, 1e200 * rnorm(9)), rnorm(9))
lmfit_case("lmfit-big-mixed", cbind(1, c(1e200, rnorm(8))), rnorm(9))
lmfit_case("lmfit-tiny", cbind(1, 1e-160 * rnorm(9)), rnorm(9))
lmfit_case("lmfit-tiny-mixed", cbind(1, c(1e-170, rnorm(8))), rnorm(9))
lmfit_case("lmfit-tiny-only", cbind(c(1e-170, 2e-171, -3e-170), c(1, 2, 4)), c(1, 0, 2))
# Covariates without an intercept column, and two responses.
z <- scale(matrix(rnorm(40), 20, 2))
attributes(z) <- list(dim = c(20L, 2L))
lmfit_case("lmfit-z", z, rnorm(20))
lmfit_case("lmfit-ny2", cbind(1, rnorm(16)), matrix(rnorm(32), 16, 2))
# Signed zeros and exact zeros in y, which daxpy's early return keeps.
lmfit_case("lmfit-zero-y", cbind(1, c(1, 2, 3, 4)), c(0, -0, 0, -0))

# The Cholesky chain at several sizes, and backsolve and forwardsolve as the sumstats path calls them.
for (k in c(2L, 3L, 5L)) {
  m <- matrix(rnorm((k + 3) * k), k + 3, k)
  a <- crossprod(m)
  r <- chol(a)
  b <- rnorm(k)
  kernel_case(sprintf("chol-n%d", k),
              "chol(a), chol2inv(chol(a)), forwardsolve(t(r), b) and backsolve(r, forwardsolve(t(r), b))",
              list(a = a, b = b),
              list(chol = r, chol2inv = chol2inv(r), forward = forwardsolve(t(r), b),
                   back = backsolve(r, forwardsolve(t(r), b))))
}
kernel_case("chol-errors", "chol and chol2inv errors",
            list(notpd = matrix(c(1, 2, 2, 1), 2), zero = matrix(c(0, 0, 0, 1), 2),
                 nan = matrix(c(4, 1, 1, NaN), 2), singular_r = matrix(c(2, 0, 1, 0), 2)),
            list(notpd = value_or_error(chol(matrix(c(1, 2, 2, 1), 2))),
                 zero = value_or_error(chol(matrix(c(0, 0, 0, 1), 2))),
                 nan = value_or_error(chol(matrix(c(4, 1, 1, NaN), 2))),
                 singular_r = value_or_error(chol2inv(matrix(c(2, 0, 1, 0), 2)))))

# Rfast::colVars: one pass, two binary64 accumulators.
for (s in list(c(5L, 3L), c(100L, 50L), c(1L, 2L), c(2L, 2L))) {
  m <- matrix(rnorm(s[1] * s[2], 0.5, 3), s[1], s[2])
  m[, 1] <- 1.25
  kernel_case(sprintf("colvars-%dx%d", s[1], s[2]), "Rfast::colVars(m)", list(m = m),
              list(colVars = Rfast::colVars(m)))
}

# Whole-function cases outside the locked corpus.
doc <- read_case_file("oracle/univariate/cases/extra.json")
for (case in doc$cases) run_case(case, file.path(out, "univariate-extra"))
