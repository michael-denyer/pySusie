# Datasets and helpers of the PR9g slices: sparse X in susie(). Source after oracle/R/cases.R.
# Matrix is loaded but not attached, so its generics are named Matrix::.
#
# The golden format records base R vectors only, so a case passes a sparse matrix as the slots of
# its compressed sparse column form, X_i (0-based row indices), X_p (column pointers), X_x
# (values) and X_dim, and the helpers below rebuild it. X_class names the class the call sees:
# "dgCMatrix" as built, or the form as() converts it to ("dgRMatrix", "dgTMatrix", "lgCMatrix").

# The sparse gate's matrices: n by p with a fraction `zeros` of zeros, values of one family, and
# with `explicit` two stored entries set to 0 and -0. Also a vector b of length p, a vector yv of
# length n and an L by p matrix M for the products.
sparse_gate_values <- function(m, family) switch(family,
  normal = rnorm(m),
  genotype = sample(c(1, 2), m, replace = TRUE, prob = c(0.8, 0.2)),
  cancel = sample(c(1e16, -1e16, 1, -1, 3.5, 1e-3), m, replace = TRUE),
  wide = rnorm(m) * 10^sample(-200:200, m, replace = TRUE),
  tiny = rnorm(m) * 1e-310,
  signed_zero = sample(c(-0, 0, 1e-300, -1e-300), m, replace = TRUE),
  stop("unknown family ", family))

dataset_builders$sparse_gate <- function(sim_seed, n, p, zeros, family, explicit = FALSE, L = 6) {
  set.seed(sim_seed)
  keep <- runif(n * p) > zeros
  d <- numeric(n * p)
  d[keep] <- sparse_gate_values(sum(keep), family)
  Xs <- as(matrix(d, n, p), "CsparseMatrix")
  if (explicit && length(Xs@x) >= 2) Xs@x[sample(length(Xs@x), 2)] <- c(0, -0)
  if (family == "signed_zero" && length(Xs@x)) Xs@x[seq(1, length(Xs@x), by = 3)] <- -0
  list(Xs = Xs,
       b = sparse_gate_values(p, if (family == "cancel") "cancel" else "normal"),
       yv = sparse_gate_values(n, if (family == "wide") "wide" else "normal"),
       M = matrix(rnorm(L * p), L, p))
}

# A genotype-like sparse design: entries drawn as rbinom(size, prob), the columns in `effects`
# times `effect` plus standard normal noise. sparse_vignette is the design of susieR's
# sparse_susie_eval.Rmd, which the PR9 baseline probe times.
dataset_builders$sparse_sim <- function(sim_seed, n, p, prob = 0.05, size = 2, effects = c(3, 7),
                                        effect = 1, names = FALSE) {
  set.seed(sim_seed)
  X <- matrix(rbinom(n * p, size, prob), n, p) * 1
  effects <- as.integer(unlist(effects))
  y <- drop(X[, effects, drop = FALSE] %*% rep(effect, length(effects))) + rnorm(n)
  if (names) colnames(X) <- paste0("v", seq_len(p))
  list(Xs = as(X, "CsparseMatrix"), Xd = X, y = y)
}
dataset_builders$sparse_vignette <- function() {
  set.seed(1)
  n <- 1000; p <- 1000
  beta <- rep(0, p); beta[c(1, 300, 400, 1000)] <- 10
  X <- matrix(rbinom(n * p, 1, 0.01), n, p)
  list(Xs = Matrix::Matrix(X, sparse = TRUE), y = as.vector(X %*% beta + rnorm(n)))
}

# The matrix a case's slots describe, as the class X_class.
sparse_x <- function(X_i, X_p, X_x, X_dim, X_class = "dgCMatrix", X_rownames = NULL,
                     X_colnames = NULL) {
  X <- new("dgCMatrix", i = as.integer(X_i), p = as.integer(X_p), x = as.double(X_x),
           Dim = as.integer(X_dim), Dimnames = list(X_rownames, X_colnames))
  switch(X_class,
    dgCMatrix = X,
    dgRMatrix = as(X, "RsparseMatrix"),
    dgTMatrix = as(X, "TsparseMatrix"),
    lgCMatrix = { L <- new("lgCMatrix", i = X@i, p = X@p, x = X@x != 0, Dim = X@Dim,
                           Dimnames = X@Dimnames); L },
    stop("unknown class ", X_class))
}

# The kernels of the gate, on the matrix the slots describe: Matrix's colSums and colMeans,
# susieR's compute_colSds and compute_colstats, and compute_Xb, compute_Xty and compute_MXt on
# X with the attributes compute_colstats gives.
sparse_kernels_case <- function(X_i, X_p, X_x, X_dim, X_class = "dgCMatrix", b, y, M,
                                center = TRUE, scale = TRUE) {
  X <- sparse_x(X_i, X_p, X_x, X_dim, X_class)
  st <- susieR:::compute_colstats(X, center = center, scale = scale)
  attr(X, "scaled:center") <- st$cm
  attr(X, "scaled:scale") <- st$csd
  list(colSums = Matrix::colSums(X), colMeans = Matrix::colMeans(X), colSds = susieR:::compute_colSds(X),
       cm = st$cm, csd = st$csd, d = st$d,
       Xb = susieR:::compute_Xb(X, b), Xty = susieR:::compute_Xty(X, y),
       MXt = susieR:::compute_MXt(M, X))
}

# susie() and susie_auto() on the matrix the slots describe; the other arguments pass on.
susie_sparse_case <- function(X_i, X_p, X_x, X_dim, X_class = "dgCMatrix", X_rownames = NULL,
                              X_colnames = NULL, ...) {
  susie(sparse_x(X_i, X_p, X_x, X_dim, X_class, X_rownames, X_colnames), ...)
}
susie_auto_sparse_case <- function(X_i, X_p, X_x, X_dim, X_class = "dgCMatrix", ...) {
  susie_auto(sparse_x(X_i, X_p, X_x, X_dim, X_class), ...)
}

sparse_suff_stat_case <- function(X_i, X_p, X_x, X_dim, X_class = "dgCMatrix", ...) {
  stats <- compute_suff_stat(sparse_x(X_i, X_p, X_x, X_dim, X_class), ...)
  # Matrix's product returns a dgeMatrix. The Python result exposes its values as a vector.
  stats$Xty <- as.vector(stats$Xty)
  stats
}
