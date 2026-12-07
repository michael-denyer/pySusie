# Checks whether three speedups to susie_rss keep the oracle's bits, on N3finemapping:
#   1. reuse the R b_l product from effect l's fitted-value update in its next residual,
#   2. take the ELBO's rows of B %*% XtX from those cached products,
#   3. run the low-rank X input without any eigen, svd or chol call.
# It also counts set computations and sample() calls under refine = TRUE.
# Run: oracle/run.sh oracle/probes/efficiency.R   (writes out/efficiency.txt)

suppressPackageStartupMessages(library(susieR))
ns <- asNamespace("susieR")
out <- file("/work/out/efficiency.txt", "w")
say <- function(...) { line <- paste0(...); writeLines(line, out); message(line) }

rec <- new.env()
reset <- function() { rec$rv <- list(); rec$br <- list(); rec$sym <- NA; rec$n <- list() }
reset()

caller <- function() {
  nm <- vapply(sys.calls(), function(c) paste(deparse(c[[1]]), collapse = ""), "")
  if (any(grepl("compute_residuals", nm))) "resid"
  else if (any(grepl("update_fitted_values", nm))) "fitted"
  else "other"
}
assign(".eff_rv", function(v, res, data, Rv_matrix) {
  if (is.na(rec$sym) && !is.null(data$XtX)) rec$sym <- identical(data$XtX, t(data$XtX))
  rec$rv[[length(rec$rv) + 1]] <- list(ctx = caller(), v = as.vector(v), res = as.vector(res),
                                        rvm = !is.null(Rv_matrix))
}, envir = .GlobalEnv)
assign(".eff_br", function(B, res) {
  rec$br[[length(rec$br) + 1]] <- list(B = B, res = res, at = length(rec$rv))
}, envir = .GlobalEnv)
assign(".eff_count", function(name) {
  rec$n[[name]] <- (if (is.null(rec$n[[name]])) 0L else rec$n[[name]]) + 1L
}, envir = .GlobalEnv)

suppressMessages({
  trace("compute_Rv", where = ns, print = FALSE,
        exit = quote(.GlobalEnv$.eff_rv(v, returnValue(), data, Rv_matrix)))
  trace("compute_BR", where = ns, print = FALSE,
        exit = quote(.GlobalEnv$.eff_br(B_mat, returnValue())))
  for (f in c("eigen", "svd", "chol.default", "sample"))
    trace(f, where = baseenv(), print = FALSE,
          tracer = substitute(.GlobalEnv$.eff_count(F), list(F = f)))
  trace("susie_get_cs", where = ns, print = FALSE,
        tracer = quote(.GlobalEnv$.eff_count("susie_get_cs")))
})

# Item 1: each residual product against the most recent earlier product of identical v.
check_cache <- function() {
  hits <- 0L; miss <- 0L; same <- 0L
  for (i in seq_along(rec$rv)) {
    r <- rec$rv[[i]]
    if (r$ctx != "resid") next
    j <- Position(function(p) identical(p$v, r$v), rec$rv[seq_len(i - 1)], right = TRUE)
    if (is.na(j)) { miss <- miss + 1L; next }
    hits <- hits + 1L
    if (identical(rec$rv[[j]]$res, r$res)) same <- same + 1L
  }
  sprintf("residual products: %d reuse an earlier identical v (%d bit-identical results), %d need a fresh product",
          hits, same, miss)
}

# Item 2: each row of each compute_BR result against the cached R b_l for that row's b_l.
check_er2 <- function() {
  rows <- 0L; found <- 0L; same <- 0L
  for (b in rec$br) {
    for (l in seq_len(nrow(b$B))) {
      rows <- rows + 1L
      prior <- rec$rv[seq_len(b$at)]
      j <- Position(function(p) identical(p$v, b$B[l, ]), prior, right = TRUE)
      if (is.na(j)) next
      found <- found + 1L
      if (identical(prior[[j]]$res, as.vector(b$res[l, ]))) same <- same + 1L
    }
  }
  sprintf("ELBO rows: %d in %d compute_BR calls, %d have a cached R b_l, %d bit-identical",
          rows, length(rec$br), found, same)
}

counts <- function() {
  keys <- c("eigen", "svd", "chol.default", "sample", "susie_get_cs")
  paste(sprintf("%s=%d", keys, vapply(keys, function(k) if (is.null(rec$n[[k]])) 0L else rec$n[[k]], 0L)),
        collapse = " ")
}

data(N3finemapping)
X <- N3finemapping$X
y <- N3finemapping$Y[, 1]
ss <- univariate_regression(X, y)
z <- ss$betahat / ss$sebetahat
R <- cor(X)
n <- length(y)
say("oracle BLAS: ", extSoftVersion()[["BLAS"]], "; susieR ", as.character(packageVersion("susieR")),
    "; X ", nrow(X), " by ", ncol(X))

run <- function(label, expr) {
  reset()
  fit <- force(expr)
  say("[", label, "] niter=", fit$niter, " converged=", fit$converged,
      " XtX bitwise symmetric=", rec$sym, " products=", length(rec$rv),
      " (Rv_matrix used: ", sum(vapply(rec$rv, `[[`, NA, "rvm")), ")")
  say("  ", check_cache())
  say("  ", check_er2())
  say("  calls: ", counts())
}

run("susie_rss z R n L=10", susie_rss(z, R, n = n, L = 10))
run("susie_rss z R n L=1", susie_rss(z, R, n = n, L = 1))
run("susie_rss z X n L=10 (low-rank X, 574 < 1001)", susie_rss(z, X = X, n = n, L = 10))
run("susie_rss z R n L=10 refine=TRUE", susie_rss(z, R, n = n, L = 10, refine = TRUE))
close(out)
