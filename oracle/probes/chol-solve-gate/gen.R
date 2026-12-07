# PR9i kernel gates, oracle side. Builds the inputs of the three kernels SuSiE-inf calls beyond
# svd and eigen, and dumps each with the bits R returns:
#   chol(x, pivot = TRUE, tol)  La_chol, which calls LAPACK's dpstrf;
#   solve(a, b, tol)            La_solve, which calls dgesv, then dlange and dgecon;
#   matrixStats::logSumExp(lx)  C code of matrixStats 1.5.0.
# run-gate.sh runs it inside the oracle container.
#
# Output under <out>/:
#   chol.tsv   id, n, tol, rank, warned (R's rank-deficiency warning), source, md5;
#              m/chol/<id>.A.f64 (n by n input), m/chol/<id>.R.ch.f64 (n by n result),
#              m/chol/<id>.R.piv.i32.
#   solve.tsv  id, n, p (columns of b, 0 for a vector), tol, status (0 solved, 1 exactly
#              singular, 2 computationally singular), message, has_rcond, source, md5;
#              m/solve/<id>.A.f64, m/solve/<id>.B.f64, m/solve/<id>.R.x.f64 (status 0),
#              m/solve/<id>.R.rcond.f64 (rcond(A), when R computes one without a warning).
#   lse.tsv    id, length, source, md5; m/lse/<id>.x.f64, m/lse/<id>.R.v.f64.
#   gen.log    counts, the traced sources and the test files run.
# Files are raw little-endian, f64 or i32, column-major, dimensions from the manifest.
suppressPackageStartupMessages(library(susieR))
out <- commandArgs(trailingOnly = TRUE)[1]
if (is.na(out)) out <- "out/chol-solve-gate"
mdir <- file.path(out, "m")
for (k in c("chol", "solve", "lse")) dir.create(file.path(mdir, k), recursive = TRUE, showWarnings = FALSE)
t_start <- proc.time()[["elapsed"]]

wb <- function(x, path) writeBin(as.double(x), path, size = 8, endian = "little")
wi <- function(x, path) writeBin(as.integer(x), path, size = 4, endian = "little")
md5_of <- function(...) {
  f <- tempfile()
  con <- file(f, "wb")
  for (x in list(...)) writeBin(as.double(c(length(x), x)), con, size = 8, endian = "little")
  close(con)
  h <- unname(tools::md5sum(f))
  unlink(f)
  h
}
one_line <- function(s) gsub("[\t\n]", " ", s)

# ---- registries; every input goes to disk as it is registered, with R's answer.
chol_reg <- new.env(); chol_reg$rows <- list(); chol_reg$md5 <- character()
solve_reg <- new.env(); solve_reg$rows <- list(); solve_reg$md5 <- character()
lse_reg <- new.env(); lse_reg$rows <- list(); lse_reg$md5 <- character()

add_chol <- function(id, A, source, tol = -1) {
  A <- unname(as.matrix(A))
  storage.mode(A) <- "double"
  if (nrow(A) != ncol(A) || nrow(A) < 1) stop(id, ": not square")
  h <- md5_of(dim(A), A, tol)
  if (h %in% chol_reg$md5) return(invisible(FALSE))
  # Registered first: the traced call below would otherwise register the same input again.
  chol_reg$md5 <- c(chol_reg$md5, h)
  warned <- FALSE
  ch <- withCallingHandlers(chol(A, pivot = TRUE, tol = tol), warning = function(w) {
    stopifnot(identical(conditionMessage(w), "the matrix is either rank-deficient or not positive definite"))
    warned <<- TRUE
    invokeRestart("muffleWarning")
  })
  wb(A, file.path(mdir, "chol", paste0(id, ".A.f64")))
  wb(ch, file.path(mdir, "chol", paste0(id, ".R.ch.f64")))
  wi(attr(ch, "pivot"), file.path(mdir, "chol", paste0(id, ".R.piv.i32")))
  chol_reg$rows[[length(chol_reg$rows) + 1L]] <- data.frame(
    id = id, n = nrow(A), tol = sprintf("%.17g", tol), rank = attr(ch, "rank"), warned = as.integer(warned),
    source = one_line(source), md5 = h)
  invisible(TRUE)
}

add_solve <- function(id, A, b, source, tol = .Machine$double.eps) {
  A <- unname(as.matrix(A))
  storage.mode(A) <- "double"
  bm <- is.matrix(b)
  b <- unname(b)
  storage.mode(b) <- "double"
  h <- md5_of(dim(A), A, if (bm) dim(b) else 0, b, tol)
  if (h %in% solve_reg$md5) return(invisible(FALSE))
  # Registered first: the traced call below would otherwise register the same input again.
  solve_reg$md5 <- c(solve_reg$md5, h)
  x <- tryCatch(solve(A, b, tol = tol), error = function(e) e)
  status <- 0L; message <- ""
  if (inherits(x, "error")) {
    message <- conditionMessage(x)
    status <- if (grepl("exactly singular", message)) 1L
              else if (grepl("computationally singular", message)) 2L
              else stop(id, ": ", message)
  }
  # rcond(A) takes La_solve's route (dgetrf, dlange on A, dgecon), so its bits are the ones
  # La_solve compares with tol. Where U has an exact zero it returns 0 without calling dgecon,
  # and La_solve has stopped before dgecon, so the probe compares it only on the other systems.
  rc <- if (all(is.finite(A))) rcond(A) else NULL
  wb(A, file.path(mdir, "solve", paste0(id, ".A.f64")))
  wb(b, file.path(mdir, "solve", paste0(id, ".B.f64")))
  if (status == 0L) wb(x, file.path(mdir, "solve", paste0(id, ".R.x.f64")))
  if (!is.null(rc)) wb(rc, file.path(mdir, "solve", paste0(id, ".R.rcond.f64")))
  solve_reg$rows[[length(solve_reg$rows) + 1L]] <- data.frame(
    id = id, n = nrow(A), p = if (bm) ncol(b) else 0L, tol = sprintf("%.17g", tol), status = status,
    message = one_line(message), has_rcond = as.integer(!is.null(rc)), source = one_line(source), md5 = h)
  invisible(TRUE)
}

add_lse <- function(id, x, source) {
  x <- as.double(x)
  h <- md5_of(x)
  if (h %in% lse_reg$md5) return(invisible(FALSE))
  # Registered first: the traced call below would otherwise register the same input again.
  lse_reg$md5 <- c(lse_reg$md5, h)
  v <- matrixStats::logSumExp(x)
  wb(x, file.path(mdir, "lse", paste0(id, ".x.f64")))
  wb(v, file.path(mdir, "lse", paste0(id, ".R.v.f64")))
  lse_reg$rows[[length(lse_reg$rows) + 1L]] <- data.frame(id = id, length = length(x), source = one_line(source), md5 = h)
  invisible(TRUE)
}

set.seed(20261121)
data(N3finemapping, package = "susieR")
X3 <- N3finemapping$X

# ---- 1. chol(pivot = TRUE): rank-deficient X'X with n + 1 < p, the case of
# compute_eigen_decomposition's branch (b), on both sides of dpstrf's block size (ilaenv gives 64
# for DPOTRF, and orders of 64 or less take the unblocked dpstf2), with the rank cutoff inside a
# block and on its boundary.
for (np in list(c(3, 10), c(10, 30), c(20, 63), c(20, 64), c(20, 65), c(40, 128), c(40, 129),
                c(63, 100), c(64, 100), c(65, 100), c(63, 200), c(64, 200), c(65, 200), c(127, 200),
                c(128, 200), c(129, 200), c(100, 300), c(300, 600), c(500, 1001))) {
  n <- np[1]; p <- np[2]
  Z <- matrix(rnorm(n * p), n, p)
  add_chol(sprintf("xtx_raw_%dx%d", n, p), crossprod(Z), sprintf("crossprod of a %d by %d normal matrix", n, p))
  add_chol(sprintf("xtx_std_%dx%d", n, p), crossprod(scale(Z)), sprintf("crossprod(scale(Z)), Z %d by %d", n, p))
}
add_chol("n3_xtx", crossprod(X3), "crossprod(N3finemapping$X), 1001 by 1001, rank 574")
add_chol("n3_xtx_std", crossprod(scale(X3)), "crossprod(scale(N3finemapping$X)), rank 573")
add_chol("n3_cor", cor(X3), "cor(N3finemapping$X), rank 573")
add_chol("n3_cor_w200", cor(X3[1:150, 1:200]), "cor of the first 150 rows, 200 columns")
# Full rank, where dpstrf finishes and R does not warn.
for (p in c(1, 2, 5, 64, 65, 130, 300)) {
  Z <- matrix(rnorm(2 * p * p), 2 * p, p)
  add_chol(sprintf("pd_%d", p), crossprod(Z), sprintf("crossprod of a %d by %d normal matrix, full rank", 2 * p, p))
}
# Structure: zeros (rank 0, where compute_eigen_decomposition falls through to eigen), ones,
# ties on the diagonal, duplicate and near-duplicate columns, scale, and inputs that are not
# positive semi-definite or not finite. La_chol checks neither symmetry nor finiteness.
add_chol("zero_1", matrix(0, 1, 1), "1 by 1 zero")
add_chol("one_1", matrix(2.5, 1, 1), "2.5")
add_chol("neg_1", matrix(-1, 1, 1), "-1")
add_chol("zero_5", matrix(0, 5, 5), "5 by 5 zeros")
add_chol("zero_100", matrix(0, 100, 100), "100 by 100 zeros")
add_chol("identity_70", diag(70), "identity of order 70")
add_chol("ones_10", matrix(1, 10, 10), "all ones, rank 1")
add_chol("ones_90", matrix(1, 90, 90), "all ones, rank 1, blocked")
add_chol("ties_diag", diag(c(2, 3, 3, 1, 3, 2)), "diagonal with tied maxima")
add_chol("ties_dense", crossprod(matrix(c(1, 1, 0, 0, 1, 1, 1, 0, 1), 3)), "small integer X'X with tied diagonal")
Z <- matrix(rnorm(30 * 80), 30, 80); Z[, 41:80] <- Z[, 1:40]
add_chol("dup_cols", crossprod(Z), "X'X of 40 columns repeated twice")
Z[, 41:80] <- Z[, 1:40] + 1e-9 * rnorm(30 * 40)
add_chol("neardup_cols", crossprod(Z), "X'X of 40 columns and near-duplicates")
Z <- matrix(rnorm(20 * 50), 20, 50)
add_chol("scaled_tiny", crossprod(Z) * 1e-300, "X'X times 1e-300")
add_chol("scaled_huge", crossprod(Z) * 1e200, "X'X times 1e200")
add_chol("neg_diag", diag(c(1, -2, 3)), "a negative diagonal entry")
add_chol("indefinite", matrix(c(1, 2, 2, 1), 2), "indefinite 2 by 2")
add_chol("negdef", -crossprod(matrix(rnorm(12), 4)), "negative definite")
A <- crossprod(matrix(rnorm(40), 8)); A[3, 3] <- NaN
add_chol("nan_diag", A, "NaN on the diagonal")
A <- crossprod(matrix(rnorm(40), 8)); A[1, 4] <- NaN
add_chol("nan_upper", A, "NaN above the diagonal")
A <- crossprod(matrix(rnorm(40), 8)); A[4, 1] <- NaN
add_chol("nan_lower", A, "NaN below the diagonal, which La_chol zeroes")
A <- crossprod(matrix(rnorm(40), 8)); A[2, 2] <- Inf
add_chol("inf_diag", A, "Inf on the diagonal")
A <- crossprod(matrix(rnorm(40), 8)); A[2, 5] <- -Inf
add_chol("inf_upper", A, "-Inf above the diagonal")
add_chol("nonsym", matrix(rnorm(36), 6) + diag(10, 6), "not symmetric")
Z <- matrix(rnorm(20 * 50), 20, 50)
add_chol("tol_0", crossprod(Z), "tol = 0", tol = 0)
add_chol("tol_1e-8", crossprod(Z), "tol = 1e-8", tol = 1e-8)
add_chol("tol_big", crossprod(Z), "tol = 10", tol = 10)

# ---- 2. solve(a, b): mom_unmappable's 2 by 2 system, singular and near-singular matrices on
# both sides of tol = .Machine$double.eps, values that are not finite, and larger orders that
# take dgetrf's blocked and recursive branches.
for (i in 1:40) add_solve(sprintf("rand2_%02d", i), matrix(rnorm(4), 2), rnorm(2), "2 by 2 normal, vector b")
for (i in 1:10) {
  ev <- rexp(50)
  add_solve(sprintf("mom_%02d", i), matrix(c(500, sum(ev), sum(ev), sum(ev^2)), 2), rnorm(2, 100, 10),
            "the moment matrix of mom_unmappable: (n, sum(d), sum(d), sum(d^2))")
}
add_solve("singular_exact", matrix(c(1, 2, 2, 4), 2), c(1, 1), "exactly singular, U[2,2] = 0")
add_solve("singular_zero", matrix(0, 2, 2), c(1, 1), "zero, U[1,1] = 0")
add_solve("singular_col", matrix(c(0, 0, 1, 2), 2), c(1, 1), "zero first column")
for (k in c(40, 48, 50, 51, 52, 53, 54, 56, 60)) {
  d <- 2^-k
  add_solve(sprintf("near_singular_2m%d", k), matrix(c(1, 1, 1, 1 + d), 2), c(1, 2),
            sprintf("(1, 1; 1, 1 + 2^-%d), rcond about 2^-%d / 4", k, k))
}
for (k in c(10, 20, 30, 40, 45, 48, 50, 52)) {
  add_solve(sprintf("illcond_1e%d", k), matrix(c(1, 0, 0, 10^-k), 2), c(1, 1), sprintf("diag(1, 1e-%d)", k))
}
add_solve("nan_a", matrix(c(1, NaN, 2, 3), 2), c(1, 1), "NaN in a")
add_solve("inf_a", matrix(c(1, Inf, 2, 3), 2), c(1, 1), "Inf in a")
add_solve("nan_b", matrix(c(2, 1, 1, 3), 2), c(NaN, 1), "NaN in b")
add_solve("inf_b", matrix(c(2, 1, 1, 3), 2), c(Inf, 1), "Inf in b")
add_solve("tol_0_singular", matrix(c(1, 1, 1, 1 + 2^-52), 2), c(1, 2), "tol = 0 skips the condition check", tol = 0)
add_solve("tol_big", matrix(c(2, 1, 1, 3), 2), c(1, 2), "tol = 0.5 stops a well-conditioned system", tol = 0.5)
add_solve("order_1", matrix(3, 1, 1), 2, "1 by 1")
for (n in c(3, 10, 64, 65, 129, 200)) {
  add_solve(sprintf("order_%d", n), matrix(rnorm(n * n), n), rnorm(n), sprintf("%d by %d normal, vector b", n, n))
  add_solve(sprintf("order_%d_mat3", n), matrix(rnorm(n * n), n), matrix(rnorm(3 * n), n), sprintf("%d by %d normal, 3 right-hand sides", n, n))
}
add_solve("mat_b_2", matrix(c(4, 1, 2, 3), 2), matrix(rnorm(4), 2), "2 by 2 with a matrix b")

# ---- 3. matrixStats::logSumExp: the edges of its C code and long vectors with many terms near
# the maximum, where the precision of the accumulator shows in the last bit.
add_lse("len0", numeric(0), "empty")
add_lse("len1", 3.5, "one value")
add_lse("len1_nan", NaN, "one NaN, returned as it is")
add_lse("len1_na", NA_real_, "one NA")
add_lse("len1_inf", Inf, "one Inf")
add_lse("len1_neginf", -Inf, "one -Inf")
add_lse("len2", c(1, 2), "two values")
add_lse("len2_eq", c(2, 2), "tied maximum: the second adds exp(0)")
add_lse("len3_ties", c(5, 1, 5), "maximum twice")
add_lse("nan_first", c(NaN, 1, 2), "NaN first")
add_lse("nan_mid", c(1, NaN, 2), "NaN in the middle")
add_lse("nan_last", c(1, 2, NaN), "NaN last")
add_lse("na_mid", c(1, NA, 2), "NA in the middle")
add_lse("nan_na", c(NaN, NA), "NaN then NA")
add_lse("inf_first", c(Inf, 1, 2), "Inf first")
add_lse("inf_mid", c(1, Inf, 2), "Inf in the middle")
add_lse("inf_nan", c(Inf, NaN), "Inf then NaN")
add_lse("nan_inf", c(1, NaN, Inf), "NaN before Inf")
add_lse("neginf_all", c(-Inf, -Inf, -Inf), "all -Inf")
add_lse("neginf_some", c(-Inf, 0, -Inf, 1), "some -Inf")
add_lse("inf_neginf", c(-Inf, Inf), "-Inf and Inf")
add_lse("huge_neg", c(-1e308, -1e308, -1e300), "large negative values")
add_lse("denormal", c(-745, -744, -740), "differences near exp's underflow")
add_lse("wide", c(0, -800, -1000, 700), "a spread past exp's range")
for (len in c(10, 100, 1001, 5000, 100000)) {
  add_lse(sprintf("near_max_%d", len), 5 + rnorm(len, sd = 1e-3), sprintf("%d values within about 1e-3 of each other", len))
  add_lse(sprintf("normal_%d", len), rnorm(len, sd = 10), sprintf("%d normal values, sd 10", len))
  add_lse(sprintf("equal_%d", len), rep(-2.25, len), sprintf("%d equal values", len))
}
for (i in 1:20) add_lse(sprintf("p1001_%02d", i), -0.5 * log1p(runif(1001)) + rnorm(1001, sd = 0.3) + log(1 / 1001),
                        "1001 values shaped like the SuSiE-inf objective")
n_fixed <- c(chol = length(chol_reg$rows), solve = length(solve_reg$rows), lse = length(lse_reg$rows))

# ---- 4. Traced: every chol(pivot = TRUE) and solve, and the first 200 logSumExp vectors of each
# source, while susieR fits with unmappable_effects = "inf" and while its test files run.
tr <- new.env(); tr$where <- ""; tr$lse_n <- list(); tr$seen <- list()
trace("chol.default", where = baseenv(), print = FALSE, exit = quote(if (isTRUE(pivot)) {
  .GlobalEnv$.tr$k <- .GlobalEnv$.tr$k + 1L
  .GlobalEnv$add_chol(sprintf("tr_%s_%03d", .GlobalEnv$.tr$tag(), .GlobalEnv$.tr$k), x, paste("traced in", .GlobalEnv$.tr$where), tol = tol)
}))
trace("solve.default", where = baseenv(), print = FALSE, exit = quote(if (!missing(b)) {
  .GlobalEnv$.tr$k <- .GlobalEnv$.tr$k + 1L
  .GlobalEnv$add_solve(sprintf("tr_%s_%04d", .GlobalEnv$.tr$tag(), .GlobalEnv$.tr$k), a, b, paste("traced in", .GlobalEnv$.tr$where), tol = tol)
}))
trace("logSumExp", where = asNamespace("matrixStats"), print = FALSE, exit = quote({
  w <- .GlobalEnv$.tr$where
  m <- .GlobalEnv$.tr$lse_n[[w]]; if (is.null(m)) m <- 0L
  if (m < 200L) {
    .GlobalEnv$.tr$lse_n[[w]] <- m + 1L
    .GlobalEnv$add_lse(sprintf("tr_%s_%03d", .GlobalEnv$.tr$tag(), m + 1L), lx, paste("traced in", w))
  }
}))
tr$k <- 0L
tr$tag <- function() gsub("[^A-Za-z0-9]+", "_", tr$where)
assign(".tr", tr, envir = .GlobalEnv)

quiet <- function(expr) suppressWarnings(suppressMessages(tryCatch(expr, error = function(e) conditionMessage(e))))
y3 <- N3finemapping$Y[, 1]
ss3 <- compute_suff_stat(X3, y3, standardize = FALSE)
R3 <- cor(X3)
z3 <- (crossprod(scale(X3), y3 - mean(y3)) / sqrt(nrow(X3) - 1))[, 1]
fits <- list(
  susie_n3 = quote(susie(X3, y3, L = 10, unmappable_effects = "inf")),
  ss_n3 = quote(susie_ss(ss3$XtX, ss3$Xty, ss3$yty, n = ss3$n, L = 10, unmappable_effects = "inf")),
  ss_n3_w300 = quote(susie_ss(ss3$XtX[1:300, 1:300], ss3$Xty[1:300], ss3$yty, n = ss3$n, L = 5, unmappable_effects = "inf")),
  rss_n3 = quote(susie_rss(z = z3, R = R3, n = nrow(X3), L = 10, unmappable_effects = "inf")),
  rss_n3_small_n = quote(susie_rss(z = z3[1:200], R = R3[1:200, 1:200], n = 100, L = 5, unmappable_effects = "inf"))
)
fit_log <- character()
for (nm in names(fits)) {
  tr$where <- nm; tr$k <- 0L
  r <- quiet(eval(fits[[nm]]))
  fit_log <- c(fit_log, sprintf("%s\t%s", nm, if (is.character(r)) paste("error:", r) else paste("niter", r$niter)))
}

shim <- new.env(parent = asNamespace("susieR"))
local(envir = shim, {
  skip <- function(...) stop(structure(class = c("skip", "error", "condition"), list(message = "skip", call = NULL)))
  skip_if <- function(condition, ...) if (isTRUE(condition)) skip()
  skip_if_not <- function(condition, ...) if (!isTRUE(condition)) skip()
  skip_if_not_installed <- function(pkg, ...) if (!requireNamespace(pkg, quietly = TRUE)) skip()
  skip_on_cran <- skip_on_ci <- skip_on_os <- local_edition <- context <- function(...) invisible()
  test_path <- function(...) file.path("/opt/susieR-src/tests/testthat", ...)
  test_that <- function(desc, code) tryCatch(suppressWarnings(suppressMessages(force(code))), error = function(e) NULL)
  forcing <- function(object, ...) {
    tryCatch(suppressWarnings(suppressMessages(list(object, ...))), error = function(e) NULL)
    invisible(TRUE)
  }
  for (nm in c("equal", "identical", "equivalent", "true", "false", "error", "warning", "message",
               "no_error", "no_warning", "no_message", "silent", "length", "type", "s3_class", "s4_class",
               "named", "lt", "gt", "lte", "gte", "null", "match", "setequal", "output", "vector", "is",
               "contains", "in", "all_equal", "condition", "no_condition", "snapshot", "mapequal",
               "true_or_false", "invisible", "visible", "shape", "failure", "success", "reference"))
    assign(paste0("expect_", nm), forcing)
})
tdir <- "/opt/susieR-src/tests/testthat"
for (h in list.files(tdir, "^helper.*\\.R$", full.names = TRUE)) tryCatch(sys.source(h, envir = shim), error = function(e) NULL)
test_files <- c("test_susie_utils.R", "test_individual_data_methods.R", "test_sufficient_stats_methods.R",
                "test_coef_predict.R", "test_susie.R")
test_log <- character()
for (tf in test_files) {
  tr$where <- sub("\\.R$", "", tf); tr$k <- 0L
  before <- c(length(chol_reg$rows), length(solve_reg$rows), length(lse_reg$rows))
  r <- tryCatch({ sys.source(file.path(tdir, tf), envir = new.env(parent = shim)); "ok" },
                error = function(e) paste("error:", conditionMessage(e)))
  test_log <- c(test_log, sprintf("%s\t%s\tnew chol %d, solve %d, logSumExp %d", tf, r,
                                  length(chol_reg$rows) - before[1], length(solve_reg$rows) - before[2],
                                  length(lse_reg$rows) - before[3]))
}
untrace("chol.default", where = baseenv())
untrace("solve.default", where = baseenv())
untrace("logSumExp", where = asNamespace("matrixStats"))

bind <- function(rows) do.call(rbind, rows)
write.table(bind(chol_reg$rows), file.path(out, "chol.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(bind(solve_reg$rows), file.path(out, "solve.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(bind(lse_reg$rows), file.path(out, "lse.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cs <- bind(chol_reg$rows); ss <- bind(solve_reg$rows); ls <- bind(lse_reg$rows)
writeLines(c(
  sprintf("chol(pivot = TRUE): %d matrices (%d fixed, %d traced), orders %d to %d, %d with R's warning",
          nrow(cs), n_fixed[["chol"]], nrow(cs) - n_fixed[["chol"]], min(cs$n), max(cs$n), sum(cs$warned)),
  sprintf("solve: %d systems (%d fixed, %d traced), orders %d to %d, %d exactly singular, %d computationally singular",
          nrow(ss), n_fixed[["solve"]], nrow(ss) - n_fixed[["solve"]], min(ss$n), max(ss$n), sum(ss$status == 1), sum(ss$status == 2)),
  sprintf("logSumExp: %d vectors (%d fixed, %d traced), lengths %d to %d",
          nrow(ls), n_fixed[["lse"]], nrow(ls) - n_fixed[["lse"]], min(ls$length), max(ls$length)),
  sprintf("matrixStats %s, La_library %s, La_version %s, wall %.0f s", packageVersion("matrixStats"),
          La_library(), La_version(), proc.time()[["elapsed"]] - t_start),
  "--- fits", fit_log, "--- test files", test_log),
  file.path(out, "gen.log"))
writeLines(readLines(file.path(out, "gen.log")))
