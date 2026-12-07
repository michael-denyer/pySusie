# PR8 eigen gate, oracle side. Builds the matrix set and dumps each matrix with the bits of R's
# eigen(symmetric = TRUE). run-gate.sh runs it inside the oracle container.
#
# Output under out/eigen-gate/: manifest.tsv (id, n, source, md5 of the matrix bits) and, per
# matrix, m/<id>.A.f64 (input), m/<id>.R.values.f64 and m/<id>.R.vectors.f64 (R's result). All
# files are raw little-endian f64 in column-major order with n taken from the manifest.
suppressPackageStartupMessages(library(susieR))
out <- commandArgs(trailingOnly = TRUE)[1]
if (is.na(out)) out <- "out/eigen-gate"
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

reg <- new.env()
reg$id <- character(); reg$src <- character(); reg$md5 <- character(); reg$mats <- list()
add <- function(id, A, source) {
  A <- unname(as.matrix(A))
  storage.mode(A) <- "double"
  if (nrow(A) < 1 || nrow(A) != ncol(A) || !all(is.finite(A))) return(invisible(FALSE))
  h <- md5_bits(A)
  if (h %in% reg$md5) return(invisible(FALSE))
  reg$id <- c(reg$id, id); reg$src <- c(reg$src, source); reg$md5 <- c(reg$md5, h)
  reg$mats[[id]] <- A
  invisible(TRUE)
}

# 1. N3finemapping LD, the full panel and one 200-column window.
data(N3finemapping, package = "susieR")
X3 <- N3finemapping$X
add("n3_cor_p1001", cor(X3), "cor(N3finemapping$X), 574 x 1001")
add("n3_cor_w200", cor(X3[, 1:200]), "cor(N3finemapping$X[, 1:200])")

# 2. Every LD matrix in rss_mismatch_cases, plus cor(X) of the sketch case as the vignette builds it.
data(rss_mismatch_cases, package = "susieR")
for (cs in names(rss_mismatch_cases)) {
  d <- rss_mismatch_cases[[cs]]
  for (f in intersect(c("R", "R_insample"), names(d))) {
    if (is.list(d[[f]])) {
      for (part in names(d[[f]])) add(sprintf("case_%s_%s_%s", cs, f, part), d[[f]][[part]], sprintf("rss_mismatch_cases$%s$%s$%s", cs, f, part))
    } else {
      add(sprintf("case_%s_%s", cs, f), d[[f]], sprintf("rss_mismatch_cases$%s$%s", cs, f))
    }
  }
  if (!is.null(d$X)) add(sprintf("case_%s_corX", cs), cor(d$X), sprintf("cor(rss_mismatch_cases$%s$X)", cs))
}

# 3. Seeded random matrices: well-conditioned SPD, rank-deficient correlation (n < p), and a
# near-singular correlation with one near-duplicate column.
set.seed(20261116)
for (p in c(50L, 200L, 1001L)) {
  G <- matrix(rnorm(2 * p * p), 2 * p, p)
  add(sprintf("rand_spd_p%d", p), crossprod(G) / (2 * p), sprintf("crossprod(G)/(2p), G %d x %d N(0,1)", 2 * p, p))
  nr <- p %/% 2
  add(sprintf("rand_rankdef_p%d", p), cor(matrix(rnorm(nr * p), nr, p)), sprintf("cor(X), X %d x %d N(0,1), rank %d", nr, p, nr - 1))
  Xn <- matrix(rnorm(2 * p * p), 2 * p, p)
  Xn[, p] <- Xn[, 1] + 1e-7 * rnorm(2 * p)
  add(sprintf("rand_nearsing_p%d", p), cor(Xn), sprintf("cor(X), X %d x %d N(0,1), X[,p] = X[,1] + 1e-7 noise", 2 * p, p))
}

# 3b. Structured matrices that steer dsyevr down its other branches: trivial orders, exact
# multiplicities, clustered spectra, the scaling branch (norm far from 1), a tridiagonal input,
# an exactly singular block structure, and banded LD at p = 1000.
add("tiny_1x1", matrix(2.5, 1, 1), "1 x 1")
add("tiny_2x2", matrix(c(2, -1, -1, 3), 2, 2), "2 x 2")
add("zero_p5", matrix(0, 5, 5), "zero matrix, p = 5")
add("identity_p100", diag(100), "identity, p = 100")
add("diag_p300", diag(seq(-3, 7, length.out = 300)), "diagonal, mixed sign, p = 300")
ar1 <- function(p, rho) rho^abs(outer(seq_len(p), seq_len(p), "-"))
for (rho in c(0.5, 0.99, 0.9999)) add(sprintf("ar1_p1000_rho%g", rho), ar1(1000L, rho), sprintf("AR(1) correlation, p = 1000, rho = %g", rho))
for (p in c(30L, 400L, 1000L)) {
  add(sprintf("equicor_p%d", p), matrix(0.7, p, p) + diag(0.3, p), sprintf("equicorrelation 0.7, p = %d (p - 1 equal eigenvalues)", p))
  add(sprintf("ones_p%d", p), matrix(1, p, p), sprintf("all ones, rank 1, p = %d", p))
}
blk <- function(sizes, rho) {
  p <- sum(sizes); A <- matrix(0, p, p); at <- 0L
  for (s in sizes) { A[at + seq_len(s), at + seq_len(s)] <- rho; at <- at + s }
  diag(A) <- 1
  A
}
add("block_p1000_perfect", blk(rep(c(1L, 4L, 20L, 75L), 10), 1), "block diagonal with perfectly correlated blocks, p = 1000, rank 40")
add("block_p600_rho095", blk(rep(c(5L, 25L, 90L), 5), 0.95), "block diagonal, within-block 0.95, p = 600")
wilk <- function(m) { p <- 2L * m + 1L; A <- diag(abs(seq(-m, m))); A[cbind(1:(p - 1), 2:p)] <- 1; A[cbind(2:p, 1:(p - 1))] <- 1; A }
add("wilkinson_p21", wilk(10L), "Wilkinson W21+, tridiagonal with close eigenvalue pairs")
add("wilkinson_p401", wilk(200L), "Wilkinson tridiagonal, p = 401")
for (p in c(64L, 500L, 1000L)) {
  Q <- qr.Q(qr(matrix(rnorm(p * p), p, p)))
  add(sprintf("cond1e16_p%d", p), { A <- Q %*% (10^seq(0, -16, length.out = p) * t(Q)); (A + t(A)) / 2 },
      sprintf("Q diag(1 .. 1e-16) Q', p = %d", p))
  add(sprintf("cluster_p%d", p), { d <- rep(c(1, 1 + 1e-10, 2, 2 + 1e-14), length.out = p); A <- Q %*% (d * t(Q)); (A + t(A)) / 2 },
      sprintf("four clusters of near-equal eigenvalues, p = %d", p))
  add(sprintf("indef_p%d", p), { A <- Q %*% (seq(-1, 1, length.out = p) * t(Q)); (A + t(A)) / 2 }, sprintf("indefinite, p = %d", p))
}
S200 <- crossprod(matrix(rnorm(400 * 200), 400, 200)) / 400
add("scale_1e-200_p200", S200 * 1e-200, "SPD scaled by 1e-200 (below dsyevr's rmin)")
add("scale_1e200_p200", S200 * 1e200, "SPD scaled by 1e200 (above dsyevr's rmax)")
add("scale_1e-300_p3", matrix(c(2, 1, 0, 1, 2, 1, 0, 1, 2), 3, 3) * 1e-300, "3 x 3 scaled by 1e-300")
for (p in c(2L, 3L, 5L, 17L, 33L, 65L, 129L, 257L)) {
  add(sprintf("rand_sym_p%d", p), { A <- matrix(rnorm(p * p), p, p); (A + t(A)) / 2 }, sprintf("(A + A')/2, A N(0,1), p = %d", p))
}
n_fixed <- length(reg$id)

# 4. Symmetric inputs that susieR itself hands to eigen() while the rss_mismatch vignette and the
# eigen-related test files run. base::eigen is traced, so the internal R_mix, R_omega and
# A_omega matrices are captured as well as the user-facing ones.
.eg <- new.env()
.eg$tag <- "selfcheck"; .eg$k <- 0L; .eg$calls <- 0L
.eg_record <- function(x, symmetric) {
  .eg$calls <- .eg$calls + 1L
  x <- unname(as.matrix(x))
  if (is.complex(x) || !is.numeric(x)) return(invisible())
  sym <- if (is.na(symmetric)) isSymmetric.matrix(x) else isTRUE(symmetric)
  if (!sym) return(invisible())
  calls <- sys.calls()
  at <- which(vapply(calls, function(cl) identical(cl[[1]], quote(eigen)), NA))
  fn <- if (length(at) && max(at) > 1) calls[[max(at) - 1]][[1]] else quote(top)
  caller <- if (is.name(fn) || (is.call(fn) && identical(fn[[1]], quote(`:::`)))) deparse(fn)[1] else "anonymous"
  caller <- gsub("[^A-Za-z0-9]+", "_", caller)
  .eg$k <- .eg$k + 1L
  add(sprintf("%s_%s_%d", .eg$tag, caller, .eg$k), x, sprintf("%s, eigen() called from %s", .eg$tag, caller))
}
trace("eigen", where = baseenv(), print = FALSE,
      tracer = quote(.eg_record(x, if (missing(symmetric)) NA else symmetric)))
stopifnot(.eg$calls == 0L)
invisible(susieR:::get_R_mismatch_eigen(structure(list(), class = "ss"), list(eigen_R = eigen(diag(2), symmetric = TRUE))))
stopifnot("trace on base::eigen is not reached" = .eg$calls >= 1L)

# Vignette chunks, minus the knitr setup chunk. knitr is not in the image, so its table printer
# becomes kable(), which returns its first argument.
rmd <- readLines("/opt/susieR-src/vignettes/rss_mismatch.Rmd")
starts <- grep("^```\\{r", rmd); ends <- grep("^```\\s*$", rmd)
vig <- new.env(parent = globalenv())
vig$kable <- function(x, ...) x
.eg$tag <- "vig"
chunk_log <- character()
for (s in starts) {
  e <- min(ends[ends > s])
  chunk_head <- rmd[s]; code <- gsub("knitr::kable(", "kable(", rmd[(s + 1):(e - 1)], fixed = TRUE)
  if (grepl("eval\\s*=\\s*FALSE|\\{r setup", chunk_head)) next
  r <- tryCatch({ suppressWarnings(eval(parse(text = code), envir = vig)); "ok" },
                error = function(err) paste("error:", conditionMessage(err)))
  chunk_log <- c(chunk_log, paste(chunk_head, r, sep = "\t"))
}
graphics.off()

# Test files, under a stand-in for testthat (not in the image). Every expectation forces its
# arguments, so eigen() calls inside expect_*() still run; failures and skips are only counted.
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
    .eg$test_status <- c(.eg$test_status, r)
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
.eg$test_status <- character()
tdir <- "/opt/susieR-src/tests/testthat"
for (h in list.files(tdir, "^helper.*\\.R$", full.names = TRUE)) tryCatch(sys.source(h, envir = shim), error = function(e) NULL)
test_files <- c("test_rss_mismatch.R", "test_rss_lambda_methods.R", "test_rss_utils.R", "test_susie_constructors.R",
                "test_susie_utils.R", "test_susie_rss_multi_panel.R", "test_sparse_multiplication.R")
test_log <- character()
for (tf in test_files) {
  before <- length(reg$id); calls_before <- .eg$calls; st_before <- length(.eg$test_status)
  .eg$tag <- paste0("test_", sub("^test_(.*)\\.R$", "\\1", tf))
  t0 <- proc.time()[["elapsed"]]
  fenv <- new.env(parent = shim)
  r <- tryCatch({ sys.source(file.path(tdir, tf), envir = fenv); "ok" }, error = function(e) paste("error:", conditionMessage(e)))
  st <- table(factor(.eg$test_status[seq_along(.eg$test_status) > st_before], c("ok", "skip", "error")))
  test_log <- c(test_log, sprintf("%s\t%s\ttests ok %d skip %d error %d\teigen calls %d\tnew matrices %d\t%.0f s", tf, r,
                                  st[["ok"]], st[["skip"]], st[["error"]], .eg$calls - calls_before, length(reg$id) - before,
                                  proc.time()[["elapsed"]] - t0))
}
untrace("eigen", where = baseenv())

# Dump every matrix with R's result.
ns <- integer()
for (i in seq_along(reg$id)) {
  id <- reg$id[i]; A <- reg$mats[[id]]
  e <- eigen(A, symmetric = TRUE)
  wb(A, file.path(mdir, paste0(id, ".A.f64")))
  wb(e$values, file.path(mdir, paste0(id, ".R.values.f64")))
  wb(e$vectors, file.path(mdir, paste0(id, ".R.vectors.f64")))
  ns[i] <- nrow(A)
}
write.table(data.frame(id = reg$id, n = ns, source = reg$src, md5 = reg$md5), file.path(out, "manifest.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
writeLines(c(sprintf("fixed matrices: %d, traced: %d, total: %d, wall %.0f s", n_fixed, length(reg$id) - n_fixed,
                     length(reg$id), proc.time()[["elapsed"]]),
             "--- vignette chunks", chunk_log, "--- test files", test_log),
           file.path(out, "gen.log"))
writeLines(readLines(file.path(out, "gen.log")))
