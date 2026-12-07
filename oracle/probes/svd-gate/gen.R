# PR9 svd gate, oracle side. Builds the matrix set and dumps each matrix with the bits of R's
# La.svd(x), which is what svd(x), svd(x, nu = 0) and svd(x, nv = 0) all compute before they drop
# a factor. run-gate.sh runs it inside the oracle container.
#
# Output under <out>/: manifest.tsv (id, n, p, R's dgesdd error code or 0, source, md5 of the
# matrix bits) and, per matrix,
# m/<id>.A.f64 (input, n by p), m/<id>.R.d.f64 (min(n, p) singular values), m/<id>.R.u.f64
# (n by min(n, p)) and m/<id>.R.vt.f64 (min(n, p) by p). All files are raw little-endian f64 in
# column-major order with the dimensions taken from the manifest.
suppressPackageStartupMessages(library(susieR))
out <- commandArgs(trailingOnly = TRUE)[1]
if (is.na(out)) out <- "out/svd-gate"
mdir <- file.path(out, "m")
dir.create(mdir, recursive = TRUE, showWarnings = FALSE)

wb <- function(x, path) writeBin(as.double(x), path, size = 8, endian = "little")
md5_bits <- function(A) {
  f <- tempfile()
  wb(c(dim(A), A), f)
  h <- unname(tools::md5sum(f))
  unlink(f)
  h
}

# Matrices go to disk as they are registered, so the traced ones do not accumulate in memory.
reg <- new.env()
reg$id <- character(); reg$src <- character(); reg$md5 <- character()
reg$n <- integer(); reg$p <- integer()
add <- function(id, A, source) {
  A <- unname(as.matrix(A))
  storage.mode(A) <- "double"
  if (nrow(A) < 1 || ncol(A) < 1 || !all(is.finite(A))) return(invisible(FALSE))
  h <- md5_bits(A)
  if (h %in% reg$md5) return(invisible(FALSE))
  reg$id <- c(reg$id, id); reg$src <- c(reg$src, source); reg$md5 <- c(reg$md5, h)
  reg$n <- c(reg$n, nrow(A)); reg$p <- c(reg$p, ncol(A))
  wb(A, file.path(mdir, paste0(id, ".A.f64")))
  invisible(TRUE)
}
add_both <- function(id, A, source) {
  add(id, A, source)
  add(paste0(id, "_t"), t(A), paste0("t() of ", source))
}

# 1. N3finemapping, the matrices susieR itself decomposes: the standardized X of
# add_eigen_decomposition (wide, 574 x 1001), the raw X, and windows on both sides of dgesdd's
# crossover at max(n, p) >= 11/6 min(n, p), where it takes a QR or LQ factorization first.
data(N3finemapping, package = "susieR")
X3 <- N3finemapping$X
add("n3_X", X3, "N3finemapping$X, 574 x 1001")
add("n3_X_std", scale(X3), "scale(N3finemapping$X)")
add("n3_X_std_factor", scale(X3) / sqrt(nrow(X3) - 1), "scale(X) / sqrt(n - 1), the low-rank factor of cor(X)")
add_both("n3_w200", scale(X3[, 1:200]), "scale(N3finemapping$X[, 1:200]), 574 x 200")
add_both("n3_w400", scale(X3[, 1:400]), "scale(N3finemapping$X[, 1:400]), 574 x 400")
add_both("n3_r300_w200", scale(X3[1:300, 1:200]), "scale(N3finemapping$X[1:300, 1:200])")

# 2. Every X in rss_mismatch_cases, as given and standardized.
data(rss_mismatch_cases, package = "susieR")
for (cs in names(rss_mismatch_cases)) {
  d <- rss_mismatch_cases[[cs]]
  if (!is.null(d$X) && is.matrix(d$X)) {
    add(sprintf("case_%s_X", cs), d$X, sprintf("rss_mismatch_cases$%s$X", cs))
    add(sprintf("case_%s_X_std", cs), scale(d$X), sprintf("scale(rss_mismatch_cases$%s$X)", cs))
  }
}

# 3. Seeded random matrices over the shapes that pick dgesdd's branches: trivial orders, the
# small-order bidiagonal path (min(n, p) <= 25), both sides of the 11/6 crossover (110 x 60),
# square, tall, wide, and orders near and above 1000.
set.seed(20261118)
shapes <- rbind(c(1, 1), c(1, 7), c(7, 1), c(2, 2), c(3, 5), c(5, 3), c(25, 25), c(26, 26), c(30, 20),
                c(47, 25), c(50, 50), c(100, 60), c(109, 60), c(110, 60), c(111, 60), c(200, 100),
                c(257, 129), c(300, 300), c(500, 1001), c(1001, 1001), c(2000, 1001))
for (i in seq_len(nrow(shapes))) {
  n <- shapes[i, 1]; p <- shapes[i, 2]
  add_both(sprintf("rand_%dx%d", n, p), matrix(rnorm(n * p), n, p), sprintf("N(0,1), %d x %d", n, p))
}

# 4. Structured matrices: exact rank deficiency, repeated and clustered singular values, a wide
# spectrum, the scaling branch (norm far from 1), and the factor that
# compute_eigen_decomposition builds from a pivoted Cholesky of a rank-deficient X'X.
add("zero_5x3", matrix(0, 5, 3), "zero matrix, 5 x 3")
add("identity_100", diag(100), "identity, 100")
add_both("ones_200x50", matrix(1, 200, 50), "all ones, rank 1, 200 x 50")
add_both("diag_rect_40x30", rbind(diag(seq(30, 1)), matrix(0, 10, 30)), "diagonal 30..1 over zero rows")
lowrank <- function(n, p, r) matrix(rnorm(n * r), n, r) %*% matrix(rnorm(r * p), r, p)
add_both("lowrank_300x200_r40", lowrank(300, 200, 40), "product of 300 x 40 and 40 x 200, rank 40")
add_both("lowrank_1000x600_r50", lowrank(1000, 600, 50), "product of 1000 x 50 and 50 x 600, rank 50")
dup <- matrix(rnorm(400 * 150), 400, 150); dup[, 150] <- dup[, 1]; dup[, 149] <- dup[, 2] + 1e-9 * rnorm(400)
add_both("dupcol_400x150", dup, "N(0,1) with one duplicate and one near-duplicate column")
for (np in list(c(64, 64), c(500, 300), c(1000, 1000))) {
  n <- np[1]; p <- np[2]
  U <- qr.Q(qr(matrix(rnorm(n * p), n, p))); V <- qr.Q(qr(matrix(rnorm(p * p), p, p)))
  add_both(sprintf("cond1e16_%dx%d", n, p), U %*% (10^seq(0, -16, length.out = p) * t(V)),
           sprintf("U diag(1 .. 1e-16) V', %d x %d", n, p))
  add_both(sprintf("cluster_%dx%d", n, p), U %*% (rep(c(1, 1 + 1e-10, 2, 2 + 1e-14), length.out = p) * t(V)),
           sprintf("four clusters of near-equal singular values, %d x %d", n, p))
  add_both(sprintf("equal_%dx%d", n, p), U %*% t(V), sprintf("all singular values 1, %d x %d", n, p))
}
G <- matrix(rnorm(300 * 120), 300, 120)
add_both("scale_1e-200_300x120", G * 1e-200, "N(0,1) scaled by 1e-200 (below dgesdd's smlnum)")
add_both("scale_1e200_300x120", G * 1e200, "N(0,1) scaled by 1e200 (above dgesdd's bignum)")
add("scale_1e-300_3x3", matrix(c(2, 1, 0, 1, 2, 1, 0, 1, 2), 3, 3) * 1e-300, "3 x 3 scaled by 1e-300")
bidiag <- diag(seq(1, 2, length.out = 80)); bidiag[cbind(1:79, 2:80)] <- 0.5
add_both("bidiag_80", bidiag, "upper bidiagonal, 80")
for (np in list(c(100, 300), c(300, 1001))) {
  Xr <- scale(matrix(rnorm(np[1] * np[2]), np[1], np[2]))
  ch <- suppressWarnings(chol(crossprod(Xr), pivot = TRUE, tol = -1))
  r <- attr(ch, "rank"); L <- t(ch[seq_len(r), order(attr(ch, "pivot")), drop = FALSE])
  add(sprintf("pivchol_L_p%d_r%d", np[2], r), L,
      sprintf("t(chol(X'X, pivot = TRUE)[1:r, order(pivot)]), X %d x %d, as compute_eigen_decomposition (b)", np[1], np[2]))
}
n_fixed <- length(reg$id)

# 5. Every matrix susieR hands to svd() while the unmappable-effects vignette and the test files
# that reach it run. base::La.svd is traced, so internal matrices are captured too.
.sg <- new.env()
.sg$tag <- "selfcheck"; .sg$k <- 0L; .sg$calls <- 0L; .sg$jobs <- character()
.sg_record <- function(x, nu, nv) {
  .sg$calls <- .sg$calls + 1L
  if (is.complex(x) || !is.numeric(x) || !is.matrix(x)) return(invisible())
  np <- min(dim(x))
  .sg$jobs <- c(.sg$jobs, if (!nu && !nv) "N" else if (nu <= np && nv <= np) "S" else "A")
  calls <- sys.calls()
  at <- which(vapply(calls, function(cl) identical(cl[[1]], quote(svd)), NA))
  fn <- if (length(at) && max(at) > 1) calls[[max(at) - 1]][[1]] else quote(top)
  caller <- if (is.name(fn) || (is.call(fn) && identical(fn[[1]], quote(`:::`)))) deparse(fn)[1] else "anonymous"
  caller <- gsub("[^A-Za-z0-9]+", "_", caller)
  .sg$k <- .sg$k + 1L
  add(sprintf("%s_%s_%d", .sg$tag, caller, .sg$k), x, sprintf("%s, svd() called from %s", .sg$tag, caller))
}
trace("La.svd", where = baseenv(), print = FALSE, tracer = quote(.sg_record(x, nu, nv)))
stopifnot(.sg$calls == 0L)
invisible(susieR:::compute_eigen_decomposition(NULL, 5, X = matrix(c(1, 2, 3, 4, 5, 7), 3, 2)))
stopifnot("trace on base::La.svd is not reached" = .sg$calls >= 1L)

run_rmd <- function(path) {
  rmd <- readLines(path)
  starts <- grep("^```\\{r", rmd); ends <- grep("^```\\s*$", rmd)
  vig <- new.env(parent = globalenv())
  vig$kable <- function(x, ...) x
  log <- character()
  for (s in starts) {
    e <- min(ends[ends > s])
    chunk_head <- rmd[s]; code <- gsub("knitr::kable(", "kable(", rmd[(s + 1):(e - 1)], fixed = TRUE)
    if (grepl("eval\\s*=\\s*FALSE|\\{r setup", chunk_head)) next
    r <- tryCatch({ suppressWarnings(suppressMessages(eval(parse(text = code), envir = vig))); "ok" },
                  error = function(err) paste("error:", conditionMessage(err)))
    log <- c(log, paste(basename(path), chunk_head, r, sep = "\t"))
  }
  graphics.off()
  log
}
.sg$tag <- "vig"
chunk_log <- run_rmd("/opt/susieR-src/vignettes/susie_unmappable_effects.Rmd")

# Test files, under a stand-in for testthat (not in the image). Every expectation forces its
# arguments, so svd() calls inside expect_*() still run; failures and skips are only counted.
shim <- new.env(parent = asNamespace("susieR"))
local(envir = shim, {
  skip <- function(...) stop(structure(class = c("skip", "error", "condition"), list(message = "skip", call = NULL)))
  skip_if <- function(condition, ...) if (isTRUE(condition)) skip()
  skip_if_not <- function(condition, ...) if (!isTRUE(condition)) skip()
  skip_if_not_installed <- function(pkg, ...) if (!requireNamespace(pkg, quietly = TRUE)) skip()
  skip_on_cran <- skip_on_ci <- skip_on_os <- local_edition <- context <- function(...) invisible()
  test_path <- function(...) file.path("/opt/susieR-src/tests/testthat", ...)
  test_that <- function(desc, code) {
    r <- tryCatch({ suppressWarnings(suppressMessages(force(code))); "ok" },
                  skip = function(e) "skip", error = function(e) "error")
    .sg$test_status <- c(.sg$test_status, r)
  }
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
.sg$test_status <- character()
tdir <- "/opt/susieR-src/tests/testthat"
for (h in list.files(tdir, "^helper.*\\.R$", full.names = TRUE)) tryCatch(sys.source(h, envir = shim), error = function(e) NULL)
test_files <- c("test_susie_utils.R", "test_individual_data_methods.R", "test_sufficient_stats_methods.R",
                "test_model_methods.R", "test_rss_lambda_methods.R", "test_susie_rss_multi_panel.R",
                "test_susie_constructors.R", "test_susie_ash_ss_equivalence.R", "test_generic_methods.R")
test_log <- character()
for (tf in test_files) {
  before <- length(reg$id); calls_before <- .sg$calls; st_before <- length(.sg$test_status)
  .sg$tag <- paste0("test_", sub("^test_(.*)\\.R$", "\\1", tf))
  t0 <- proc.time()[["elapsed"]]
  fenv <- new.env(parent = shim)
  r <- tryCatch({ sys.source(file.path(tdir, tf), envir = fenv); "ok" }, error = function(e) paste("error:", conditionMessage(e)))
  st <- table(factor(.sg$test_status[seq_along(.sg$test_status) > st_before], c("ok", "skip", "error")))
  test_log <- c(test_log, sprintf("%s\t%s\ttests ok %d skip %d error %d\tsvd calls %d\tnew matrices %d\t%.0f s", tf, r,
                                  st[["ok"]], st[["skip"]], st[["error"]], .sg$calls - calls_before, length(reg$id) - before,
                                  proc.time()[["elapsed"]] - t0))
}
untrace("La.svd", where = baseenv())

# R's result for every matrix. Each traced call asked for jobu = "S" (the tally is in gen.log),
# which is what La.svd(x) with its default nu and nv asks for.
rb <- function(path, count) readBin(path, "double", n = count, size = 8, endian = "little")
r_info <- integer(length(reg$id))
for (i in seq_along(reg$id)) {
  id <- reg$id[i]
  A <- matrix(rb(file.path(mdir, paste0(id, ".A.f64")), reg$n[i] * reg$p[i]), reg$n[i], reg$p[i])
  # dgesdd can fail to converge, and R then stops. Such a matrix stays in the set with R's error
  # code, and the probe must get the same code.
  s <- tryCatch(La.svd(A), error = function(e) conditionMessage(e))
  if (is.character(s)) {
    code <- sub("^error code ([0-9]+) from Lapack routine 'dgesdd'$", "\\1", s)
    if (identical(code, s)) stop(id, ": ", s)
    r_info[i] <- as.integer(code)
    next
  }
  stopifnot(length(s$d) == min(dim(A)), nrow(s$u) == nrow(A), ncol(s$vt) == ncol(A))
  wb(s$d, file.path(mdir, paste0(id, ".R.d.f64")))
  wb(s$u, file.path(mdir, paste0(id, ".R.u.f64")))
  wb(s$vt, file.path(mdir, paste0(id, ".R.vt.f64")))
}
write.table(data.frame(id = reg$id, n = reg$n, p = reg$p, r_info = r_info, source = reg$src, md5 = reg$md5),
            file.path(out, "manifest.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
jobs <- table(factor(.sg$jobs, c("N", "S", "A")))
writeLines(c(sprintf("fixed matrices: %d, traced: %d, total: %d, wall %.0f s", n_fixed, length(reg$id) - n_fixed,
                     length(reg$id), proc.time()[["elapsed"]]),
             sprintf("matrices on which R's La.svd stops with a dgesdd error code: %d", sum(r_info != 0)),
             sprintf("traced La.svd calls by jobu: N %d, S %d, A %d", jobs[["N"]], jobs[["S"]], jobs[["A"]]),
             sprintf("La_library: %s, La_version: %s", La_library(), La_version()),
             "--- vignette chunks", chunk_log, "--- test files", test_log),
           file.path(out, "gen.log"))
writeLines(readLines(file.path(out, "gen.log")))
