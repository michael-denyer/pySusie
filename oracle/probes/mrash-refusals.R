# Shows what susieR does with the mr.ash and mr.ash.rss inputs the port refuses and no corpus
# case can lock, because susieR fails on them by accident or returns a fit of NaN. Each line
# gives the call and either susieR's error or a summary of the result. The last lines show that
# mr.ash.rss writes its fitted weights into the caller's w0, which the port does not.
# Run: oracle/run.sh oracle/probes/mrash-refusals.R   (writes out/mrash-refusals.txt)

suppressPackageStartupMessages(library(susieR))
out <- file("/work/out/mrash-refusals.txt", "w")
say <- function(...) { line <- paste0(...); writeLines(line, out); message(line) }

summarise <- function(fit) {
  if (!is.null(fit$sigma2_e)) {
    return(paste0("fit: iter ", fit$iter, ", any NaN in beta ", anyNA(fit$beta),
                  ", any NaN in ELBO ", anyNA(fit$ELBO)))
  }
  if (is.list(fit)) {
    return(paste0("fit: iter ", fit$iter, ", any NaN in beta ", anyNA(fit$beta),
                  ", any NaN in pi ", anyNA(fit$pi), ", sigma2 ", format(fit$sigma2, digits = 17)))
  }
  paste0("value: ", paste(format(fit), collapse = " "))
}

probe <- function(label, expr) {
  warned <- character()
  fit <- withCallingHandlers(
    tryCatch(expr, error = function(e) structure(conditionMessage(e), class = "probe_error")),
    warning = function(w) {
      warned <<- c(warned, conditionMessage(w))
      invokeRestart("muffleWarning")
    })
  result <- if (inherits(fit, "probe_error")) paste0("error: ", unclass(fit)) else summarise(fit)
  say(label, " => ", result)
  if (length(warned)) say("  warnings: ", paste(unique(warned), collapse = " | "))
}

set.seed(1001)
n <- 100
p <- 30
X <- matrix(rnorm(n * p), n, p)
beta <- numeric(p)
beta[c(3, 11, 20)] <- rnorm(3)
y <- drop(X %*% beta) + rnorm(n)

probe("mr.ash, update.order = \"cyclic\"", mr.ash(X, y, update.order = "cyclic", verbose = FALSE))
probe("mr.ash, update.order with a 0", mr.ash(X, y, update.order = c(0, 1:29), verbose = FALSE))
probe("mr.ash, update.order with p + 1", mr.ash(X, y, update.order = 2:31, verbose = FALSE))
probe("mr.ash, update.order with -1", mr.ash(X, y, update.order = c(-1, 1:29), verbose = FALSE))
probe("mr.ash, max.iter = 0", mr.ash(X, y, max.iter = 0, verbose = FALSE))
probe("mr.ash, max.iter = -1", mr.ash(X, y, max.iter = -1, verbose = FALSE))
probe("mr.ash, pi of length 2", mr.ash(X, y, pi = c(0.5, 0.5), verbose = FALSE))
probe("mr.ash, sa2 with NA", mr.ash(X, y, sa2 = c(0, NA, 1), verbose = FALSE))
Xna <- X
Xna[3, 2] <- NA
probe("mr.ash, NA in X", mr.ash(Xna, y, verbose = FALSE))
yna <- y
yna[3] <- NA
probe("mr.ash, NA in y", mr.ash(X, yna, verbose = FALSE))
y0 <- numeric(n)
probe("mr.ash, constant y", mr.ash(X, y0, verbose = FALSE))
probe("mr.ash, constant y, update.pi = FALSE", mr.ash(X, y0, update.pi = FALSE, verbose = FALSE))
probe("mr.ash, sigma2 = 0", mr.ash(X, y, sigma2 = 0, verbose = FALSE))
Xc <- X
Xc[, 1:16] <- 1
probe("mr.ash, most columns constant", mr.ash(Xc, y, verbose = FALSE))
probe("mr.ash, beta.init of length 2 and standardize",
      mr.ash(X, y, beta.init = c(1, 2), standardize = TRUE, verbose = FALSE))
probe("mr.ash, y one short without an intercept",
      mr.ash(X, y[-1], intercept = FALSE, verbose = FALSE))
probe("mr.ash, y one long without an intercept",
      mr.ash(X, c(y, 0), intercept = FALSE, verbose = FALSE))
probe("mr.ash, beta.init of length 2p and standardize",
      mr.ash(X, y, beta.init = rep(1, 2 * p), standardize = TRUE, verbose = FALSE))
probe("mr.ash, NA in X and beta.init of length 2",
      mr.ash(Xna, y, beta.init = c(1, 2), verbose = FALSE))
probe("mr.ash, max.iter = NaN", mr.ash(X, y, max.iter = NaN, verbose = FALSE))
probe("mr.ash, max.iter = -0.5", mr.ash(X, y, max.iter = -0.5, verbose = FALSE))
probe("mr.ash, max.iter = -1, update.order listed",
      mr.ash(X, y, max.iter = -1, update.order = 1:p, verbose = FALSE))
probe("mr.ash, min.iter = NaN", mr.ash(X, y, min.iter = NaN, verbose = FALSE))
X1 <- X
X1[, 1] <- 2
probe("mr.ash, a constant column, standardize, update.pi = FALSE",
      mr.ash(X1, y, standardize = TRUE, update.pi = FALSE, verbose = FALSE))
probe("mr.ash, a constant column, beta.init, update.pi = FALSE",
      mr.ash(X1, y, beta.init = rep(0.1, p), update.pi = FALSE, verbose = FALSE))

# Armadillo's generator after a refused call, each in a fresh R process. The first value of
# random_order(5, 1) after the call is compared with a fresh process that burns the draws the
# port assumes R made: p * max.iter for a call that reaches random_order, none for one that
# stops before it, and none for random_order(p, numiter) whose int product wraps negative.
source("/work/oracle/R/mrash.R")
after <- function(label, call, burn) {
  got <- in_fresh_r(paste0("function(X, y) { e <- try(", call, ", silent = TRUE); ",
                           "list(error = if (inherits(e, 'try-error')) conditionMessage(attr(e, 'condition')) else 'none', ",
                           "next_order = susieR:::random_order(5L, 1L)) }"), list(X = X, y = y))
  want <- random_order_fresh(5, 1, burn)
  say(label, " => stops with: ", got$error, "; the next order is the port's: ",
      identical(got$next_order, want), "; it is a fresh stream's: ",
      identical(got$next_order, random_order_fresh(5, 1, list())))
}
random <- "update.order = 'random', max.iter = 7, verbose = FALSE"
after("mr.ash random, pi of length 2",
      sprintf("mr.ash(X, y, pi = c(0.5, 0.5), %s)", random), list(c(p, 7)))
after("mr.ash random, NA in y", sprintf("{ y[3] <- NA; mr.ash(X, y, %s) }", random), list(c(p, 7)))
after("mr.ash random, y one long without an intercept",
      sprintf("mr.ash(X, c(y, 0), intercept = FALSE, %s)", random), list())
after("mr.ash random, beta.init of length 2",
      sprintf("mr.ash(X, y, beta.init = c(1, 2), %s)", random), list())
after("mr.ash random, min.iter = 1.5",
      sprintf("mr.ash(X, y, min.iter = 1.5, %s)", random), list(c(p, 7)))
after("mr.ash random, max.iter = 2.5",
      "mr.ash(X, y, update.order = 'random', max.iter = 2.5, verbose = FALSE)", list())
after("random_order(65536, 32769), whose int product wraps negative",
      "susieR:::random_order(65536L, 32769L)", list())
probe("random_order(65536, 32769)", susieR:::random_order(65536L, 32769L))

bp <- matrix(0, 9, 6)
probe("path.order, no variable enters", path.order(list(coefficients = bp)))
bp[3, 1] <- 1
probe("path.order, one penalty", path.order(list(coefficients = bp[, 1, drop = FALSE])))
probe("path.order, one variable", path.order(list(coefficients = bp[1:2, ])))

u <- univariate_regression(X, y)
R <- cor(X)
K <- 12L
s0 <- (2^((0:(K - 1)) / K) - 1)^2
rss <- function(...) {
  args <- modifyList(list(bhat = u$betahat, shat = u$sebetahat, R = R, var_y = var(y), n = n,
                          s0 = s0, w0 = rep(1 / K, K), max_iter = 50), list(...))
  do.call(mr.ash.rss, args)
}
probe("mr.ash.rss, max_iter = 0", rss(max_iter = 0))
probe("mr.ash.rss, R of order 5", rss(R = R[1:5, 1:5]))
probe("mr.ash.rss, w0 of length 2", rss(w0 = c(0.5, 0.5)))
probe("mr.ash.rss, mu1_init of length 2", rss(mu1_init = c(1, 2)))
bna <- u$betahat
bna[2] <- NA
probe("mr.ash.rss, NA in bhat", rss(bhat = bna))
Rna <- R
Rna[2, 3] <- NA
probe("mr.ash.rss, NA in R", rss(R = Rna))

# The ELBO with 320 or more components depends on the OpenMP thread count; run-gate.sh in
# oracle/probes/armadillo-gate measures it. Here, the in-place write to w0.
w <- rep(1 / K, K)
fit <- rss(w0 = w)
say("mr.ash.rss leaves the caller's w0 unchanged: ", identical(w, rep(1 / K, K)),
    "; it now equals the fitted weights: ", identical(w, fit$pi))
close(out)
