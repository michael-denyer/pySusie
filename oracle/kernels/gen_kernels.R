# Writes kernel golden cases in format v1 (docs/golden-format.md) under out/kernels-<slice>/.
#
#   oracle/run.sh oracle/kernels/gen_kernels.R <fixtures|full> [slice ...]
#
# `fixtures` writes the small cases committed under tests/fixtures/kernels/. `full` writes every
# case, including n or p of 1000 and the 1000-seed RNG sweeps, for corpus/kernels/, which is
# generated and never committed. Slices: reduce, blas, dnorm, brent, rng.
source("oracle/R/golden.R")

args <- commandArgs(trailingOnly = TRUE)
mode <- if (length(args)) args[[1]] else "fixtures"
stopifnot(mode %in% c("fixtures", "full"))
slices <- if (length(args) > 1) args[-1] else c("reduce", "blas", "dnorm", "brent", "rng")
full <- mode == "full"

write_case <- function(slice, id, call, inputs, expr, seed = NULL) {
  res <- golden_capture(expr)
  write_golden_case(file.path("out", paste0("kernels-", slice), id), id, call, inputs,
                    res$value, res$messages, seed = seed)
}

# Values that separate an 80-bit accumulator from a double one: normal draws scaled across twelve
# decades, so partial sums cancel and round differently in the two precisions.
mixed <- function(n) rnorm(n) * 10^runif(n, -6, 6)

# The same draws with NA, NaN, both infinities, signed zeros and subnormals planted at random
# positions, NA before NaN in one place and NaN before NA in another.
special <- function(n) {
  x <- mixed(n)
  edge <- c(NA, NaN, Inf, -Inf, -0, 0, 5e-324, -5e-324, 2.2250738585072e-308, 1e-310)
  k <- min(n, length(edge))
  x[sample.int(n, k)] <- edge[seq_len(k)]
  x
}

# Pairs whose sum overflows although each value is finite: R's NaN scan for %*% fires on them and
# mean() takes its overflow branch.
huge <- function(n) runif(n, 0.6, 1) * 1.7e308 * sample(c(-1, 1), n, replace = TRUE, prob = c(1, 3))

signed_zeros <- function(n) sample(c(-0, 0, 5e-324, -5e-324), n, replace = TRUE)

value_kinds <- list(mixed = mixed, special = special, huge = huge, zeros = signed_zeros)

# Shapes with n or p in {1, 2, 3, 7, 64, 1000}.
fixture_shapes <- list(c(1, 1), c(1, 7), c(2, 2), c(2, 3), c(3, 7), c(7, 3), c(7, 64), c(64, 7),
                       c(1000, 1), c(1, 1000))
full_shapes <- c(fixture_shapes, list(c(64, 64), c(1000, 3), c(3, 1000), c(1000, 64),
                                      c(64, 1000), c(1000, 1000), c(2, 1000), c(1000, 2),
                                      c(1000, 7)))
shapes <- if (full) full_shapes else fixture_shapes
shape_id <- function(s) sprintf("%dx%d", s[1], s[2])

strip_scale <- function(s) {
  center <- attr(s, "scaled:center")
  scale <- attr(s, "scaled:scale")
  attr(s, "scaled:center") <- NULL
  attr(s, "scaled:scale") <- NULL
  list(x = s, center = center, scale = scale)
}

gen_reduce <- function() {
  set.seed(101)
  for (s in shapes) for (kind in names(value_kinds)) {
    n <- s[1]; p <- s[2]
    X <- matrix(value_kinds[[kind]](n * p), n, p)
    x <- as.vector(X)
    pv <- runif(length(x), 0.5, 1.5)
    id <- paste("reduce", shape_id(s), kind, sep = "-")
    write_case("reduce", id, "reductions of X, x = as.vector(X) and pv", list(X = X, pv = pv), list(
      sum = sum(x), sum_narm = sum(x, na.rm = TRUE),
      mean = mean(x), mean_narm = mean(x, na.rm = TRUE),
      prod = prod(x), prod_pv = prod(pv), prod_narm = prod(x, na.rm = TRUE),
      cumsum = cumsum(x), cumsum_pv = cumsum(pv),
      colSums = colSums(X), colSums_narm = colSums(X, na.rm = TRUE),
      colMeans = colMeans(X), colMeans_narm = colMeans(X, na.rm = TRUE),
      rowSums = rowSums(X), rowSums_narm = rowSums(X, na.rm = TRUE),
      rowMeans = rowMeans(X), rowMeans_narm = rowMeans(X, na.rm = TRUE),
      var = var(x), var_narm = var(x, na.rm = TRUE),
      sd = sd(x), sd_narm = sd(x, na.rm = TRUE),
      scale_tt = strip_scale(scale(X, center = TRUE, scale = TRUE)),
      scale_tf = strip_scale(scale(X, center = TRUE, scale = FALSE)),
      scale_ft = strip_scale(scale(X, center = FALSE, scale = TRUE)),
      colSds = matrixStats::colSds(X), colSds_narm = matrixStats::colSds(X, na.rm = TRUE)
    ))
  }
}

# Every product shape R dispatches to a different routine. The symmetric products are left out
# of the committed fixtures when their result would exceed 64 by 64.
gen_blas <- function() {
  set.seed(202)
  q <- 3
  for (s in shapes) for (kind in names(value_kinds)) {
    n <- s[1]; p <- s[2]
    draw <- value_kinds[[kind]]
    X <- matrix(draw(n * p), n, p)
    y <- draw(n); b <- draw(p)
    Z <- matrix(draw(p * q), p, q); Yq <- matrix(draw(n * q), n, q); W <- matrix(draw(q * p), q, p)
    out <- list(
      Xb = X %*% b,               # dgemv N
      yX = y %*% X,               # x as a row vector: dgemv T on X
      XZ = X %*% Z,               # dgemm NN
      yy = y %*% y,               # two vectors: inner product through dgemv N
      Xty = crossprod(X, y),      # dgemv T
      ytX = crossprod(y, X),      # x a column vector: dgemv T on X
      XtYq = crossprod(X, Yq),    # dgemm TN
      XtX2 = if (full || p <= 64) crossprod(X, X),  # y supplied: dgemm TN, not dsyrk
      XWt = tcrossprod(X, W),     # dgemm NT
      ycross = crossprod(y)       # symmetric with a vector: dsyrk T, 1 by 1
    )
    if (full || p <= 64) out$XtX <- crossprod(X)       # dsyrk T, mirrored
    if (full || n <= 64) out$XXt <- tcrossprod(X)      # dsyrk N, mirrored
    id <- paste("blas", shape_id(s), kind, sep = "-")
    write_case("blas", id, "products of X, y, b, Z, Yq and W", list(X = X, y = y, b = b, Z = Z, Yq = Yq, W = W), out)
  }
  # NA and NaN meeting in a product and in a running sum, in both operand orders: the class R
  # returns is the first operand's, as x86-64 SSE propagates NaNs.
  X <- matrix(c(NA, NaN, NA, NaN, 1, NaN, NA, 1, -2, 3, NA, NaN), 4, 3)
  y <- c(NaN, NA, NA, NaN); b <- c(NaN, NA, 1)
  Z <- matrix(c(NA, NaN, 2, NaN, NA, NA), 3, 2); Yq <- matrix(c(NaN, NA, 1, 2, NA, NaN, NaN, NA), 4, 2)
  W <- matrix(c(NaN, NA, NA, NaN, 1, NA), 2, 3)
  write_case("blas", "blas-na-nan-order", "products where NA and NaN meet", list(X = X, y = y, b = b, Z = Z, Yq = Yq, W = W),
             list(Xb = X %*% b, yX = y %*% X, XZ = X %*% Z, yy = y %*% y, Xty = crossprod(X, y),
                  ytX = crossprod(y, X), XtYq = crossprod(X, Yq), XtX2 = crossprod(X, X),
                  XWt = tcrossprod(X, W), ycross = crossprod(y), XtX = crossprod(X), XXt = tcrossprod(X)))
}

# dnorm over both branches and its boundaries (x = 5, the underflow cut near 38.567, the
# 2 * sqrt(DBL_MAX) cut), each (mean, sd) pair in its own case, plus the libm functions the
# kernels call on the same grid.
gen_dnorm <- function() {
  set.seed(303)
  step <- if (full) 0.001 else 0.05
  edge <- c(NA, NaN, Inf, -Inf, 0, -0, 5e-324, -5e-324, 1e-300, -1e-300, 1e300, -1e300,
            5 - 1e-14, 5, 5 + 1e-14, 38.56, 38.567, 38.5675, 38.57, 38.6, 1e154, 2e154, 3e154)
  grid <- c(edge, -edge, seq(-45, 45, by = step), mixed(if (full) 20000 else 400),
            # Values that land exactly on a multiple of 2^-17, the tie for nearbyint(x * 2^16).
            (round(runif(50, 5, 38) * 2^16) + 0.5) / 2^16)
  pairs <- list(c(0, 1), c(1.5, 0.3), c(-2, 2.5), c(0, 1e-300), c(0, 1e300), c(3, 0), c(0, -1),
                c(0, Inf), c(Inf, 1), c(NaN, 1), c(NA, 1), c(0, NaN), c(0, NA), c(1e308, 1e-10))
  for (k in seq_along(pairs)) {
    mu <- pairs[[k]][1]; s <- pairs[[k]][2]
    id <- sprintf("dnorm-pair%02d", k)
    write_case("dnorm", id, "dnorm(x, mean, sd) and dnorm(x, mean, sd, log = TRUE)",
               list(x = grid, mean = mu, sd = s), list(
      density = dnorm(grid, mu, s), log = dnorm(grid, mu, s, log = TRUE)))
  }
  write_case("dnorm", "dnorm-recycled", "dnorm(x, mean, sd) with mean and sd recycled",
             list(x = grid, mean = c(0, 1, -1), sd = c(1, 2, -1, 0.5)),
             dnorm(grid, c(0, 1, -1), c(1, 2, -1, 0.5)))
  pos <- abs(grid[!is.na(grid)])
  write_case("dnorm", "libm", "exp, log, log1p, log2 and sqrt on the grid", list(x = grid, pos = pos), list(
    exp = exp(grid), log = suppressWarnings(log(grid)), log1p = suppressWarnings(log1p(grid)),
    log2 = suppressWarnings(log2(grid)), sqrt = suppressWarnings(sqrt(grid)),
    log_pos = log(pos), log2_int = log2(c(1:4096, 2^(13:52), 2^(13:52) + 1, 2^(13:52) - 1))))
}

# Objective families, each a closed form the Rust test evaluates with the same operations.
brent_objective <- function(family, p) switch(family,
  quartic = function(x) { d <- x - p[1]; e <- x - p[4]; d * d * p[2] + e * e * e * e * p[3] * 1e-3 },
  flat = function(x) p[1],
  linear = function(x) p[1] * x,
  nan_above = function(x) if (x > p[1]) NaN else (x - p[2]) * (x - p[2]),
  na_above = function(x) if (x > p[1]) NA_real_ else (x - p[2]) * (x - p[2]),
  inf_above = function(x) if (x > p[1]) Inf else (x - p[2]) * (x - p[2]),
  neginf_below = function(x) if (x < p[1]) -Inf else (x - p[2]) * (x - p[2]),
  softplus = function(x) log1p(exp(x - p[1])) * p[2] - p[3] * x,
  step = function(x) if (x < p[1]) 1 else 0,
  stop("unknown family ", family))

# Runs one optimizer call and records every evaluation point, the result and the warnings.
brent_run <- function(family, p, method, lower, upper, tol, maximum = FALSE) {
  xs <- numeric()
  f0 <- brent_objective(family, p)
  f <- function(x) { xs <<- c(xs, x); f0(x) }
  res <- golden_capture(if (method == "optim") {
    optim(par = 0, fn = f, method = "Brent", lower = lower, upper = upper, control = list(reltol = tol))
  } else {
    optimize(f, lower = lower, upper = upper, maximum = maximum, tol = tol)
  })
  v <- res$value
  list(xs = xs, argmin = if (method == "optim") v$par else if (maximum) v$maximum else v$minimum,
       objective = if (method == "optim") v$value else v$objective, messages = res$messages)
}

gen_brent <- function() {
  set.seed(404)
  # 400 random quartics (4000 under `full`), packed into one case: evaluation
  # sequences concatenated, with their lengths.
  k <- if (full) 4000 else 400
  params <- t(vapply(seq_len(k), function(i) {
    c(runif(1, -28, 13), runif(1, 0.05, 5), runif(1, 0, 3), runif(1, -20, 10),
      if (i %% 2) sqrt(.Machine$double.eps) else .Machine$double.eps^0.25)
  }, numeric(5)))
  runs <- lapply(seq_len(k), function(i) brent_run("quartic", params[i, ], "optim", -30, 15, params[i, 5]))
  write_golden_case(file.path("out", "kernels-brent", "brent-quartic"), "brent-quartic",
                    "optim(0, f, method = 'Brent', lower = -30, upper = 15, control = list(reltol = tol)) per row",
                    list(params = params), list(
    n = vapply(runs, function(r) length(r$xs), 0L), xs = unlist(lapply(runs, `[[`, "xs")),
    argmin = vapply(runs, `[[`, 0, "argmin"), objective = vapply(runs, `[[`, 0, "objective")))

  eps4 <- .Machine$double.eps^0.25
  cases <- list(
    list("flat", 3, "optimize", -5, 5, eps4, FALSE),
    list("flat", -0, "optim", -30, 15, sqrt(.Machine$double.eps), FALSE),
    list("linear", 2, "optimize", -3, 7, eps4, FALSE),         # minimum at the lower bound
    list("linear", -2, "optimize", -3, 7, eps4, FALSE),        # minimum at the upper bound
    list("linear", 2, "optimize", -3, 7, eps4, TRUE),          # maximum at the upper bound
    list("linear", -0.5, "optim", -30, 15, 1e-10, FALSE),
    list("quartic", c(20, 1, 0, 0), "optimize", -10, 15, 1e-8, FALSE),   # beyond the upper bound
    list("quartic", c(-40, 1, 0, 0), "optimize", -10, 15, 1e-8, FALSE),  # beyond the lower bound
    list("quartic", c(1, 2, 0.5, -3), "optimize", -10, 15, eps4, TRUE),
    list("nan_above", c(0.5, 2), "optimize", -3, 7, eps4, FALSE),
    list("na_above", c(0.5, 2), "optim", -3, 7, sqrt(.Machine$double.eps), FALSE),
    list("inf_above", c(1, -1), "optimize", -3, 7, 1e-6, FALSE),
    list("neginf_below", c(4, 2), "optimize", -3, 7, eps4, FALSE),
    list("nan_above", c(-10, 2), "optimize", -3, 7, eps4, FALSE),      # NaN everywhere
    list("softplus", c(1.5, 2, 0.7), "optimize", -30, 15, eps4, FALSE),
    list("softplus", c(-4, 3, 1.2), "optim", -30, 15, sqrt(.Machine$double.eps), FALSE),
    list("step", 0.3, "optimize", -2, 2, eps4, FALSE),
    list("quartic", c(1e-3, 1, 0, 0), "optimize", 0, 1e-2, 1e-12, FALSE)
  )
  for (i in seq_along(cases)) {
    cs <- cases[[i]]
    r <- brent_run(cs[[1]], cs[[2]], cs[[3]], cs[[4]], cs[[5]], cs[[6]], cs[[7]])
    id <- sprintf("brent-%02d-%s-%s", i, cs[[1]], cs[[3]])
    write_golden_case(file.path("out", "kernels-brent", id), id, paste(cs[[3]], "of the", cs[[1]], "family"),
                      list(family = cs[[1]], params = cs[[2]], method = cs[[3]], lower = cs[[4]],
                           upper = cs[[5]], tol = cs[[6]], maximum = cs[[7]]),
                      list(xs = r$xs, argmin = r$argmin, objective = r$objective), r$messages)
  }
}

# set.seed, unif_rand and sample.int without replacement. Each (n, size) pair is one case whose
# output holds one column of sampled indices per seed, plus .Random.seed after the first three.
gen_rng <- function() {
  seeds <- 1:1000
  write_golden_case(file.path("out", "kernels-rng", "rng-runif"), "rng-runif",
                    "set.seed(seed); runif(10) per seed", list(seeds = seeds),
                    sapply(seeds, function(s) { set.seed(s); runif(10) }), seed = NULL)
  pops <- c(2, 3, 7, 16, 17, 100, 1000, 65536, 65537, 100000, 2e7)
  for (n in pops) for (size in c(1, 2, 500, 4096)) {
    if (size > n) next
    few <- size > 2 && !full
    use <- if (few) seeds[1:20] else seeds
    draws <- sapply(use, function(s) { set.seed(s); sample.int(n, size) })
    states <- sapply(use[1:3], function(s) { set.seed(s); sample.int(n, size); .Random.seed })
    id <- sprintf("rng-sample-n%s-size%d", format(n, scientific = FALSE), size)
    write_golden_case(file.path("out", "kernels-rng", id), id, "set.seed(seed); sample.int(n, size) per seed",
                      list(n = n, size = as.integer(size), seeds = use),
                      list(draws = matrix(as.integer(draws), nrow = size), states = states))
  }
  # sample(x, size) on a double vector, a fractional n, n past INT_MAX, and the error cases.
  set.seed(77)
  x <- mixed(50)
  err <- function(expr) tryCatch({ expr; NULL }, error = conditionMessage)
  write_golden_case(file.path("out", "kernels-rng", "rng-misc"), "rng-misc", "sample() edge cases",
                    list(x = x), list(
    sample_x = { set.seed(5); sample(x, 20) },
    fractional = { set.seed(6); sample.int(7.9, 3) },
    single = { set.seed(7); sample.int(1, 1) },
    empty = { set.seed(8); sample.int(5, 0) },
    beyond_int = { set.seed(9); sample.int(3e9, 5) },
    err_larger = err(sample.int(3, 5)),
    err_first = err(sample.int(-1, 1)),
    err_zero = err(sample.int(0, 1))))
}

for (slice in slices) {
  get(paste0("gen_", slice))()
  cat("kernels-", slice, ": ", length(list.dirs(file.path("out", paste0("kernels-", slice)),
                                                 recursive = FALSE)), " cases\n", sep = "")
}
