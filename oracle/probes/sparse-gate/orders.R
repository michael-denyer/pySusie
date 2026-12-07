# The sparse gate's order probe: Matrix's products and column sums on a dgCMatrix, against loop
# models of the summation order written in plain R doubles, compared bit for bit.
#
#   oracle/run.sh oracle/probes/sparse-gate/orders.R
#
# Models (all in double; R's scalar arithmetic does not use long double):
#   Xb    y = 0; for j in columns, for k in column j: y[i_k] = y[i_k] + x_k * b[j]
#   Xty   for j in columns: s = 0; for k in column j: s = s + x_k * y[i_k]; out[j] = s
#   colSums  for j: s = 0; s = s + x_k; colMeans = colSums / n
# Controls: the same quantities through base sum(), which accumulates in long double; the
# dense product of as.matrix(X), which adds the zeros; and Xb with the columns taken in reverse.
# Writes out/sparse-gate-orders.txt, one line per matrix and quantity, and a summary.
suppressPackageStartupMessages({ library(Matrix); library(susieR) })
out <- file("out/sparse-gate-orders.txt", "w")
say <- function(...) cat(..., "\n", sep = "", file = out)
bits <- function(v) paste(as.character(writeBin(as.double(v), raw(), size = 8)), collapse = "")
same <- function(a, b) identical(bits(as.vector(a)), bits(as.vector(b)))

model_xb <- function(X, b) {
  y <- numeric(nrow(X))
  for (j in seq_len(ncol(X))) {
    if (X@p[j + 1] > X@p[j]) for (k in (X@p[j] + 1):X@p[j + 1]) {
      i <- X@i[k] + 1
      y[i] <- y[i] + X@x[k] * b[j]
    }
  }
  y
}
model_xty <- function(X, y) {
  vapply(seq_len(ncol(X)), function(j) {
    s <- 0
    if (X@p[j + 1] > X@p[j]) for (k in (X@p[j] + 1):X@p[j + 1]) s <- s + X@x[k] * y[X@i[k] + 1]
    s
  }, 0)
}
model_colsums <- function(X) {
  vapply(seq_len(ncol(X)), function(j) {
    s <- 0
    if (X@p[j + 1] > X@p[j]) for (k in (X@p[j] + 1):X@p[j + 1]) s <- s + X@x[k]
    s
  }, 0)
}
model_xb_reversed <- function(X, b) {
  y <- numeric(nrow(X))
  for (j in rev(seq_len(ncol(X)))) {
    if (X@p[j + 1] > X@p[j]) for (k in (X@p[j] + 1):X@p[j + 1]) {
      i <- X@i[k] + 1
      y[i] <- y[i] + X@x[k] * b[j]
    }
  }
  y
}
ld_colsums <- function(X) vapply(seq_len(ncol(X)), function(j)
  sum(X@x[seq_len(X@p[j + 1] - X@p[j]) + X@p[j]]), 0)
ld_xty <- function(X, y) vapply(seq_len(ncol(X)), function(j) {
  k <- seq_len(X@p[j + 1] - X@p[j]) + X@p[j]
  sum(X@x[k] * y[X@i[k] + 1])
}, 0)

# The suite: shapes, zero fractions, and value families chosen so that a different order or a
# wider accumulator changes the bits.
values <- function(m, family) switch(family,
  normal = rnorm(m),
  genotype = sample(c(1, 2), m, replace = TRUE, prob = c(0.8, 0.2)),
  cancel = sample(c(1e16, -1e16, 1, -1, 3.5, 1e-3), m, replace = TRUE),
  wide = rnorm(m) * 10^sample(-200:200, m, replace = TRUE),
  tiny = rnorm(m) * 1e-310,
  signed_zero = sample(c(-0, 0, 1e-300, -1e-300), m, replace = TRUE))
suite <- list()
set.seed(20261121)
for (shape in list(c(40, 7), c(200, 50), c(1000, 300), c(37, 1001))) {
  for (zeros in c(0.5, 0.9, 0.99, 0.999)) {
    for (family in c("normal", "genotype", "cancel", "wide", "tiny", "signed_zero")) {
      n <- shape[1]; p <- shape[2]
      keep <- runif(n * p) > zeros
      d <- numeric(n * p); d[keep] <- values(sum(keep), family)
      X <- as(matrix(d, n, p), "CsparseMatrix")
      # Explicit zeros in one matrix of three, and -0 stored values where the family has them.
      if (length(X@x) > 3 && runif(1) < 1 / 3) X@x[sample(length(X@x), 2)] <- c(0, -0)
      if (family == "signed_zero" && length(X@x)) X@x[seq(1, length(X@x), by = 3)] <- -0
      suite[[sprintf("%dx%d-z%g-%s", n, p, zeros, family)]] <- X
    }
  }
}
# Empty columns, an all-zero matrix, a column with one entry, a single row.
suite[["empty-cols"]] <- as(cbind(matrix(0, 20, 3), matrix(rnorm(60), 20, 3)), "CsparseMatrix")
suite[["all-zero"]] <- as(matrix(0, 15, 4), "CsparseMatrix")
suite[["one-row"]] <- as(matrix(c(1e16, 0, 1, -1e16), 1, 4), "CsparseMatrix")

counts <- c(xb = 0, xty = 0, mxt = 0, colsums = 0, colmeans = 0, ld_colsums_differs = 0,
            ld_xty_differs = 0, dense_xb_differs = 0, reversed_xb_differs = 0,
            reversed_mxt_differs = 0, dgR = 0, lgC = 0)
for (nm in names(suite)) {
  X <- suite[[nm]]
  n <- nrow(X); p <- ncol(X)
  b <- values(p, if (grepl("cancel", nm)) "cancel" else "normal")
  y <- values(n, if (grepl("wide", nm)) "wide" else "normal")
  M <- matrix(rnorm(p * 6), p, 6)
  r_xb <- as.vector(tcrossprod(X, t(b)))
  r_xty <- as.vector(crossprod(y, X))
  r_mxt <- as.matrix(X %*% M)
  r_cs <- colSums(X); r_cm <- colMeans(X)
  ok <- c(
    xb = same(r_xb, model_xb(X, b)),
    xty = same(r_xty, model_xty(X, y)),
    mxt = all(vapply(1:6, function(k) same(r_mxt[, k], model_xb(X, M[, k])), TRUE)),
    colsums = same(r_cs, model_colsums(X)),
    colmeans = same(r_cm, model_colsums(X) / n),
    ld_colsums_differs = !same(r_cs, ld_colsums(X)),
    ld_xty_differs = !same(r_xty, ld_xty(X, y)),
    dense_xb_differs = !same(r_xb, as.vector(as.matrix(X) %*% b)),
    reversed_xb_differs = !same(r_xb, model_xb_reversed(X, b)),
    reversed_mxt_differs = !all(vapply(1:6, function(k) same(r_mxt[, k], model_xb_reversed(X, M[, k])), TRUE)),
    dgR = { R <- as(X, "RsparseMatrix")
            same(as.vector(tcrossprod(R, t(b))), r_xb) && same(as.vector(crossprod(y, R)), r_xty) &&
              same(colSums(R), r_cs) && same(colMeans(R), r_cm) },
    lgC = { L <- X != 0
            same(as.vector(crossprod(y, L)), model_xty(as(L, "dMatrix"), y)) &&
              same(colMeans(L), model_colsums(as(L, "dMatrix")) / n) })
  counts <- counts + ok
  say(nm, " nnz ", length(X@x), " ", paste(names(ok), ifelse(ok, "1", "0"), sep = "=", collapse = " "))
}
say("== ", length(suite), " matrices")
for (k in names(counts)) say(k, " ", counts[[k]], " of ", length(suite))
close(out)
