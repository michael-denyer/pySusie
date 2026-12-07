# PR9j kernel gates, oracle side. Builds the inputs of the kernels multi-panel susie_rss calls
# beyond svd and eigen, and dumps each with the bits R returns:
#   chol(x)                       La_chol, which calls LAPACK's dpotrf, blocked above order 64;
#   chol2inv(x)                   La_chol2inv, which calls dpotri (dtrtri and dlauum);
#   backsolve(r, x, k, upper.tri, transpose)
#                                 do_backsolve, which calls BLAS dtrsm;
#   cov2cor(V)                    stats' R code;
#   safe_cov2cor(V)               susieR's R code.
# run-gate.sh runs it inside the oracle container.
#
# Output under <out>/:
#   chol.tsv       id, n, status (0 or 1 for R's stop), message, source, md5;
#                  m/chol/<id>.A.f64 (n by n input), m/chol/<id>.R.f64 (n by n result, status 0).
#   chol2inv.tsv   the same columns; m/chol2inv/<id>.A.f64, m/chol2inv/<id>.R.f64.
#   backsolve.tsv  id, nrr, k, nrx, ncx, upper, trans, status, message, source, md5;
#                  m/backsolve/<id>.r.f64 (nrr by k), .x.f64 (nrx by ncx), .R.f64 (k by ncx).
#   cov2cor.tsv    id, p, kind (base or safe), warnings (joined by " | "), source, md5;
#                  m/cov2cor/<id>.V.f64, m/cov2cor/<id>.R.f64.
#   gen.log        counts, the traced sources and the test files run.
# Files are raw little-endian f64, column-major, dimensions from the manifest.
suppressPackageStartupMessages(library(susieR))
out <- commandArgs(trailingOnly = TRUE)[1]
if (is.na(out)) out <- "out/potrf-gate"
mdir <- file.path(out, "m")
kinds <- c("chol", "chol2inv", "backsolve", "cov2cor")
for (k in kinds) dir.create(file.path(mdir, k), recursive = TRUE, showWarnings = FALSE)
t_start <- proc.time()[["elapsed"]]
set.seed(9010)

wb <- function(x, path) writeBin(as.double(x), path, size = 8, endian = "little")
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
# The traced kernels call the add_* functions, which call the kernels again; .tr$busy stops the
# inner calls from being counted.
.tr <- new.env()
reg <- new.env()
for (k in kinds) { reg[[k]] <- list(rows = list(), md5 = character()) }
seen <- function(kind, h) {
  if (h %in% reg[[kind]]$md5) return(TRUE)
  # Registered first: a traced call below would otherwise register the same input again.
  reg[[kind]]$md5 <- c(reg[[kind]]$md5, h)
  FALSE
}
add_row <- function(kind, row) reg[[kind]]$rows[[length(reg[[kind]]$rows) + 1L]] <- row
dbl <- function(A) { A <- unname(as.matrix(A)); storage.mode(A) <- "double"; A }
run <- function(expr) tryCatch(list(value = expr, message = ""), error = function(e) list(value = NULL, message = conditionMessage(e)))

add_chol <- function(id, A, source) {
  .tr$busy <- TRUE; on.exit(.tr$busy <- FALSE)
  A <- dbl(A)
  if (nrow(A) != ncol(A) || nrow(A) < 1) stop(id, ": not square")
  if (seen("chol", md5_of(dim(A), A))) return(invisible(FALSE))
  r <- run(chol(A))
  wb(A, file.path(mdir, "chol", paste0(id, ".A.f64")))
  if (is.null(r$value) && !grepl("not positive", r$message)) stop(id, ": ", r$message)
  if (!is.null(r$value)) wb(r$value, file.path(mdir, "chol", paste0(id, ".R.f64")))
  add_row("chol", data.frame(id = id, n = nrow(A), status = as.integer(is.null(r$value)),
                             message = one_line(r$message), source = one_line(source), md5 = tail(reg$chol$md5, 1)))
  invisible(TRUE)
}

add_chol2inv <- function(id, A, source) {
  .tr$busy <- TRUE; on.exit(.tr$busy <- FALSE)
  A <- dbl(A)
  if (nrow(A) != ncol(A) || nrow(A) < 1) stop(id, ": not square")
  if (seen("chol2inv", md5_of(dim(A), A))) return(invisible(FALSE))
  r <- run(chol2inv(A))
  wb(A, file.path(mdir, "chol2inv", paste0(id, ".A.f64")))
  if (is.null(r$value) && !grepl("is zero", r$message)) stop(id, ": ", r$message)
  if (!is.null(r$value)) wb(r$value, file.path(mdir, "chol2inv", paste0(id, ".R.f64")))
  add_row("chol2inv", data.frame(id = id, n = nrow(A), status = as.integer(is.null(r$value)),
                                 message = one_line(r$message), source = one_line(source), md5 = tail(reg$chol2inv$md5, 1)))
  invisible(TRUE)
}

add_backsolve <- function(id, r, x, upper, trans, source) {
  .tr$busy <- TRUE; on.exit(.tr$busy <- FALSE)
  r <- dbl(r)
  xm <- dbl(x)
  if (seen("backsolve", md5_of(dim(r), r, dim(xm), xm, upper, trans))) return(invisible(FALSE))
  z <- run(backsolve(r, x, upper.tri = upper, transpose = trans))
  if (is.null(z$value) && !grepl("singular matrix", z$message)) stop(id, ": ", z$message)
  wb(r, file.path(mdir, "backsolve", paste0(id, ".r.f64")))
  wb(xm, file.path(mdir, "backsolve", paste0(id, ".x.f64")))
  if (!is.null(z$value)) wb(z$value, file.path(mdir, "backsolve", paste0(id, ".R.f64")))
  add_row("backsolve", data.frame(id = id, nrr = nrow(r), k = ncol(r), nrx = nrow(xm), ncx = ncol(xm),
                                  upper = as.integer(upper), trans = as.integer(trans),
                                  status = as.integer(is.null(z$value)), message = one_line(z$message),
                                  source = one_line(source), md5 = tail(reg$backsolve$md5, 1)))
  invisible(TRUE)
}

add_cov2cor <- function(id, V, kind, source) {
  .tr$busy <- TRUE; on.exit(.tr$busy <- FALSE)
  V <- dbl(V)
  if (seen("cov2cor", md5_of(dim(V), V, kind == "safe"))) return(invisible(FALSE))
  warns <- character()
  f <- if (kind == "safe") susieR:::safe_cov2cor else stats::cov2cor
  R <- withCallingHandlers(f(V), warning = function(w) {
    warns <<- c(warns, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  wb(V, file.path(mdir, "cov2cor", paste0(id, ".V.f64")))
  wb(R, file.path(mdir, "cov2cor", paste0(id, ".R.f64")))
  add_row("cov2cor", data.frame(id = id, p = nrow(V), kind = kind, warnings = one_line(paste(warns, collapse = " | ")),
                                source = one_line(source), md5 = tail(reg$cov2cor$md5, 1)))
  invisible(TRUE)
}

# ---- 1. Fixed inputs on both sides of every block boundary. ILAENV gives 64 for DPOTRF, DTRTRI
# and DLAUUM, so orders of 64 or less take dpotrf2, dtrti2 and dlauu2 and every larger order the
# blocked loops, whose last block is partial except at multiples of 64.
orders <- c(1, 2, 3, 5, 10, 31, 32, 33, 63, 64, 65, as.vector(outer(c(-1, 0, 1), 64 * (2:16), "+")))
std_cross <- function(Z) crossprod(susieR:::standardize_X(Z))
for (n in orders) {
  Z <- matrix(rnorm((n + 10) * n), n + 10, n)
  A <- crossprod(Z)
  add_chol(sprintf("pd_%d", n), A, sprintf("crossprod of a %d by %d normal matrix", n + 10, n))
  C <- cov2cor(A)
  add_chol(sprintf("cor_%d", n), C, sprintf("cov2cor of the pd_%d matrix", n))
  # safe_pd_decomp's S_r = sigma2 * A(omega) + lambda * I, with lambda = 1 / (n - 1).
  S <- 0.7 * C + diag(1 / 999, n)
  add_chol(sprintf("ridge_%d", n), S, sprintf("0.7 times cor_%d plus I / 999", n))
  U <- chol(A)
  add_chol2inv(sprintf("pd_%d", n), U, sprintf("chol of pd_%d", n))
  add_chol2inv(sprintf("ridge_%d", n), chol(S), sprintf("chol of ridge_%d", n))
  # La_chol2inv reads the upper triangle only.
  W <- U; W[lower.tri(W)] <- rnorm(sum(lower.tri(W)))
  add_chol2inv(sprintf("lowerjunk_%d", n), W, sprintf("chol of pd_%d with a filled lower triangle", n))
  # safe_pd_decomp's solve: backsolve(L, backsolve(L, v, transpose = TRUE)), on a vector and on
  # matrices of right-hand sides.
  v <- rnorm(n)
  add_backsolve(sprintf("t_vec_%d", n), U, v, TRUE, TRUE, sprintf("chol of pd_%d, transpose", n))
  add_backsolve(sprintf("n_vec_%d", n), U, v, TRUE, FALSE, sprintf("chol of pd_%d", n))
  B <- matrix(rnorm(n * 7), n, 7)
  add_backsolve(sprintf("t_mat_%d", n), U, B, TRUE, TRUE, sprintf("chol of pd_%d, 7 columns, transpose", n))
  add_backsolve(sprintf("n_mat_%d", n), U, B, TRUE, FALSE, sprintf("chol of pd_%d, 7 columns", n))
  add_backsolve(sprintf("lo_vec_%d", n), t(U), v, FALSE, FALSE, sprintf("forwardsolve on t(chol of pd_%d)", n))
  add_backsolve(sprintf("lo_t_mat_%d", n), t(U), B, FALSE, TRUE, sprintf("t(chol of pd_%d), lower, transpose", n))
  # Multi-panel X input: cov2cor(crossprod(standardize_X(X_k))) on a short and a tall panel.
  add_cov2cor(sprintf("std_short_%d", n), std_cross(matrix(rnorm(max(2, n %/% 2) * n), max(2, n %/% 2), n)),
              "base", sprintf("crossprod of a standardized %d by %d panel", max(2, n %/% 2), n))
  add_cov2cor(sprintf("cov_%d", n), A / (n + 9), "base", sprintf("pd_%d over its degrees of freedom", n))
  add_cov2cor(sprintf("safe_cov_%d", n), A / (n + 9), "safe", sprintf("pd_%d over its degrees of freedom", n))
}

# Failures. dpotrf stops at the first diagonal entry of a block that is not positive; the minors
# are placed in the first block, on block boundaries and inside later blocks.
fail_at <- function(n, m, value = -1) {
  Z <- matrix(rnorm((n + 10) * n), n + 10, n)
  A <- cov2cor(crossprod(Z))
  A[m, ] <- A[, m] <- 0
  A[m, m] <- value
  A
}
for (nm in list(c(1, 1), c(10, 1), c(10, 7), c(64, 64), c(65, 65), c(100, 64), c(100, 65), c(100, 66),
                c(200, 128), c(200, 129), c(200, 150), c(300, 192), c(300, 193), c(1025, 1000), c(1025, 1025))) {
  add_chol(sprintf("fail_%d_at_%d", nm[1], nm[2]), fail_at(nm[1], nm[2]), sprintf("order %d, minor %d negative", nm[1], nm[2]))
}
add_chol("fail_zero_200_at_130", fail_at(200, 130, 0), "order 200, zero at 130")
add_chol("fail_nan_200_at_140", fail_at(200, 140, NaN), "order 200, NaN at 140")
add_chol("fail_inf_200_at_140", fail_at(200, 140, Inf), "order 200, Inf at 140")
Z <- matrix(rnorm(200 * 300), 200, 300)
add_chol("rank200_300", crossprod(Z), "crossprod of 200 by 300: rank 200, singular")
add_chol("rank200_300_cor", cor(Z), "cor of a 200 by 300 matrix")
add_chol("zero_100", matrix(0, 100, 100), "100 by 100 zeros")
add_chol("identity_130", diag(130), "identity of order 130")
add_chol("nonsym_150", crossprod(matrix(rnorm(160 * 150), 160)) + matrix(rnorm(150 * 150), 150), "not symmetric; La_chol reads the upper triangle")
for (nm in list(c(10, 3), c(100, 70), c(200, 129), c(1025, 1001))) {
  U <- chol(crossprod(matrix(rnorm((nm[1] + 10) * nm[1]), nm[1] + 10)))
  U[nm[2], nm[2]] <- 0
  add_chol2inv(sprintf("zero_%d_at_%d", nm[1], nm[2]), U, sprintf("factor of order %d with a zero at %d", nm[1], nm[2]))
  add_backsolve(sprintf("zero_%d_at_%d", nm[1], nm[2]), U, rnorm(nm[1]), TRUE, TRUE, sprintf("factor with a zero at %d", nm[2]))
}
# Structure: a constant column in a panel (cov2cor warns and its row is NaN), a zero, negative,
# NaN and infinite variance, and safe_cov2cor on the same.
Xc <- matrix(rnorm(30 * 20), 30, 20); Xc[, 5] <- 1
add_cov2cor("const_col", std_cross(Xc), "base", "standardized panel with a constant column")
add_cov2cor("safe_const_col", std_cross(Xc), "safe", "standardized panel with a constant column")
for (v in list(list("zero", 0), list("neg", -2), list("nan", NaN), list("inf", Inf), list("na", NA_real_))) {
  V <- crossprod(matrix(rnorm(12 * 6), 12)); V[3, 3] <- v[[2]]
  add_cov2cor(paste0("diag_", v[[1]]), V, "base", paste("a", v[[1]], "variance"))
  add_cov2cor(paste0("safe_diag_", v[[1]]), V, "safe", paste("a", v[[1]], "variance"))
}
add_cov2cor("one_1", matrix(4, 1, 1), "base", "1 by 1")
add_cov2cor("nonsym_8", matrix(rnorm(64), 8) + diag(5, 8), "base", "not symmetric")
add_cov2cor("safe_nonsym_8", matrix(rnorm(64), 8) + diag(5, 8), "safe", "not symmetric")
n_fixed <- vapply(kinds, function(k) length(reg[[k]]$rows), integer(1))

# ---- 2. Traced: the first 150 calls of each kernel per source, while susieR fits with a list of
# panels and while its multi-panel test files run.
tr <- .tr; tr$where <- ""; tr$n <- list()
take <- function(kind) {
  if (isTRUE(tr$busy)) return(NULL)
  key <- paste(kind, tr$where)
  m <- tr$n[[key]]; if (is.null(m)) m <- 0L
  if (m >= 150L) return(NULL)
  tr$n[[key]] <- m + 1L
  sprintf("tr_%s_%03d", gsub("[^A-Za-z0-9]+", "_", tr$where), m + 1L)
}
tr$take <- take
trace("chol.default", where = baseenv(), print = FALSE, exit = quote(if (!isTRUE(pivot)) {
  id <- .GlobalEnv$.tr$take("chol")
  if (!is.null(id)) .GlobalEnv$add_chol(id, x, paste("traced in", .GlobalEnv$.tr$where))
}))
trace("chol2inv", where = baseenv(), print = FALSE, exit = quote({
  id <- .GlobalEnv$.tr$take("chol2inv")
  if (!is.null(id)) .GlobalEnv$add_chol2inv(id, x, paste("traced in", .GlobalEnv$.tr$where))
}))
trace("backsolve", where = baseenv(), print = FALSE, exit = quote(if (k == ncol(r)) {
  id <- .GlobalEnv$.tr$take("backsolve")
  if (!is.null(id)) .GlobalEnv$add_backsolve(id, r, x, upper.tri, transpose, paste("traced in", .GlobalEnv$.tr$where))
}))
trace("cov2cor", where = asNamespace("stats"), print = FALSE, exit = quote({
  id <- .GlobalEnv$.tr$take("cov2cor")
  if (!is.null(id)) .GlobalEnv$add_cov2cor(id, V, "base", paste("traced in", .GlobalEnv$.tr$where))
}))
trace("safe_cov2cor", where = asNamespace("susieR"), print = FALSE, exit = quote({
  id <- .GlobalEnv$.tr$take("safe_cov2cor")
  if (!is.null(id)) .GlobalEnv$add_cov2cor(paste0("safe_", id), V, "safe", paste("traced in", .GlobalEnv$.tr$where))
}))

quiet <- function(expr) suppressWarnings(suppressMessages(tryCatch(expr, error = function(e) conditionMessage(e))))
data("rss_mismatch_cases", package = "susieR", envir = environment())
mp <- rss_mismatch_cases$multi_panel
X1 <- matrix(rnorm(300 * 120), 300, 120); X2 <- matrix(rnorm(150 * 120), 150, 120)
zx <- rnorm(120); zx[c(10, 70)] <- c(6, -5)
fits <- list(
  vignette_mp = quote(susie_rss(z = mp$z, R = mp$R, n = mp$n)),
  vignette_mp_mismatch = quote(susie_rss(z = mp$z, R = mp$R, n = mp$n, R_finite = 400, R_mismatch = "eb")),
  x_panels_short = quote(susie_rss(z = zx, X = list(X1[1:40, ], X2[1:30, ]), n = 5000, L = 5)),
  x_panels_tall = quote(susie_rss(z = zx, X = list(X1, X2), n = 5000, L = 5)),
  r_panels_three = quote(susie_rss(z = zx, R = list(cor(X1), cor(X2), cor(rbind(X1, X2))), n = 5000, L = 5))
)
fit_log <- character()
for (nm in names(fits)) {
  tr$where <- nm
  r <- quiet(eval(fits[[nm]]))
  fit_log <- c(fit_log, sprintf("%s\t%s", nm, if (is.character(r)) paste("error:", r) else
    paste("niter", r$niter, "omega", paste(signif(r$omega_weights, 4), collapse = ","))))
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
    invisible(NULL)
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
test_files <- c("test_susie_rss_multi_panel.R", "test_ss_mixture_methods.R", "test_rss_utils.R")
test_log <- character()
for (tf in test_files) {
  tr$where <- sub("\\.R$", "", tf)
  before <- vapply(kinds, function(k) length(reg[[k]]$rows), integer(1))
  r <- tryCatch({ sys.source(file.path(tdir, tf), envir = new.env(parent = shim)); "ok" },
                error = function(e) paste("error:", conditionMessage(e)))
  after <- vapply(kinds, function(k) length(reg[[k]]$rows), integer(1))
  test_log <- c(test_log, sprintf("%s\t%s\tnew %s", tf, r, paste(kinds, after - before, collapse = ", ")))
}
untrace("chol.default", where = baseenv())
untrace("chol2inv", where = baseenv())
untrace("backsolve", where = baseenv())
untrace("cov2cor", where = asNamespace("stats"))
untrace("safe_cov2cor", where = asNamespace("susieR"))

summary_lines <- character()
for (k in kinds) {
  tab <- do.call(rbind, reg[[k]]$rows)
  write.table(tab, file.path(out, paste0(k, ".tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
  size <- if (k == "backsolve") tab$k else if (k == "cov2cor") tab$p else tab$n
  stops <- if (k == "cov2cor") sum(nzchar(tab$warnings)) else sum(tab$status)
  summary_lines <- c(summary_lines, sprintf("%s: %d inputs (%d fixed, %d traced), orders %d to %d, %d %s",
    k, nrow(tab), n_fixed[[k]], nrow(tab) - n_fixed[[k]], min(size), max(size), stops,
    if (k == "cov2cor") "with a warning" else "with R's stop"))
}
writeLines(c(summary_lines,
  sprintf("La_library %s, La_version %s, BLAS %s, wall %.0f s", La_library(), La_version(),
          extSoftVersion()[["BLAS"]], proc.time()[["elapsed"]] - t_start),
  "--- fits", fit_log, "--- test files", test_log),
  file.path(out, "gen.log"))
writeLines(readLines(file.path(out, "gen.log")))
