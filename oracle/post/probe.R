# Probes on the oracle that decide how PR5 ports the credible-set helpers. Writes
# out/post-probe.txt.
#
#   oracle/run.sh oracle/post/probe.R
#
# Each line is one claim and whether it held on this oracle: the double-only replicas of
# Rfast::colmeans, rowsums, cora, med, upper_tri and is.symmetric; which susie_get_cs arguments
# exist; whether fit$sets is reproducible from the data object the fit used; and the exact bytes
# of a susieR WARNING message.
suppressPackageStartupMessages(library(susieR))

out <- file("out/post-probe.txt", "w")
say <- function(...) cat(..., "\n", sep = "", file = out)
bits <- function(a, b) sum(!mapply(identical, as.vector(a), as.vector(b)))

say("susie_get_cs formals: ", paste(names(formals(susie_get_cs)), collapse = ", "))
say("resolve_n_purity('all'): ",
    tryCatch(susieR:::resolve_n_purity("all", 100, 10), error = conditionMessage))
say("resolve_n_purity(-1, 100, 10): ", susieR:::resolve_n_purity(-1, 100, 10))

# Double-precision replicas. R scalar arithmetic is binary64, so these loops add in double.
arma_colmeans <- function(v) {
  n <- length(v); a1 <- 0; a2 <- 0; j <- 1
  while (j < n) { a1 <- a1 + v[j]; a2 <- a2 + v[j + 1]; j <- j + 2 }
  if (j <= n) a1 <- a1 + v[j]
  (a1 + a2) / n
}
seq_sum <- function(v) { s <- 0; for (x in v) s <- s + x; s }
cora_replica <- function(x) {
  mat <- t(x) - apply(x, 2, arma_colmeans)
  mat <- mat / sqrt(apply(mat^2, 1, seq_sum))
  tcrossprod(mat)
}
set.seed(11)
shapes <- list(c(2, 2), c(3, 3), c(2, 3), c(3, 2), c(5, 4), c(7, 5), c(37, 5), c(36, 6),
               c(574, 7), c(100, 50), c(47, 30), c(1000, 20))
for (s in shapes) {
  n <- s[1]; p <- s[2]
  x <- matrix(rnorm(n * p, 0.3, 2) * 10^runif(n * p, -3, 3), n, p)
  m2 <- (t(x) - Rfast::colmeans(x))^2
  say(sprintf("%dx%d colmeans vs arma2=%d vs colMeans=%d | rowsums vs seq double=%d vs rowSums=%d | cora vs replica=%d",
              n, p, bits(Rfast::colmeans(x), apply(x, 2, arma_colmeans)),
              bits(Rfast::colmeans(x), colMeans(x)),
              bits(Rfast::rowsums(m2), apply(m2, 1, seq_sum)), bits(Rfast::rowsums(m2), rowSums(m2)),
              bits(Rfast::cora(x), cora_replica(x))))
}

# colmeans when the two-accumulator sum overflows: Armadillo falls back to a running mean.
arma_robust <- function(v) {
  n <- length(v); r <- 0; i <- 1
  while (i + 1 <= n) { r <- r + (v[i] - r) / i; r <- r + (v[i + 1] - r) / (i + 1); i <- i + 2 }
  if (i <= n) r <- r + (v[i] - r) / i
  r
}
big <- matrix(c(1.7e308, 1.7e308, 1.0, -3, 1.6e308, 1.5e308, 2, 1, Inf, 1, 2, 3, NaN, 1, 2, 3), 4, 4)
say("colmeans overflow columns: Rfast=", paste(sprintf("%a", Rfast::colmeans(big)), collapse = " "),
    " arma2=", paste(sprintf("%a", apply(big, 2, arma_colmeans)), collapse = " "),
    " robust=", paste(sprintf("%a", apply(big, 2, arma_robust)), collapse = " "))

# med against (a + b) / 2 in double and against median().
set.seed(12)
mism_half <- 0; mism_median <- 0; tried <- 0
for (k in 1:20000) {
  len <- sample(2:12, 1)
  v <- abs(rnorm(len)) * 10^runif(len, -18, 0)
  sv <- sort(v)
  half <- if (len %% 2) sv[(len + 1) / 2] else (sv[len / 2] + sv[len / 2 + 1]) / 2
  tried <- tried + 1
  mism_half <- mism_half + !identical(Rfast::med(v), half)
  mism_median <- mism_median + !identical(Rfast::med(v), median(v))
}
say("med over ", tried, " vectors: vs (a+b)/2 in double=", mism_half, " vs median()=", mism_median)

M <- matrix(rnorm(25), 5, 5)
say("upper_tri(non-symmetric) == M[upper.tri(M)]: ", identical(Rfast::upper_tri(M), M[upper.tri(M)]))
S <- crossprod(M); A <- S; A[2, 4] <- A[2, 4] + 1e-16 * A[2, 4]; N <- S; N[1, 3] <- N[3, 1] <- NaN
Z <- S; Z[1, 2] <- 0; Z[2, 1] <- -0
say("is.symmetric: symmetric=", Rfast::is.symmetric(S), " one-ulp asymmetric=", Rfast::is.symmetric(A),
    " NaN pair=", Rfast::is.symmetric(N), " 0 against -0=", Rfast::is.symmetric(Z),
    " diagonal NaN=", { D <- S; D[2, 2] <- NaN; Rfast::is.symmetric(D) })

# Which X and Xcorr reproduce fit$sets. Record the arguments get_cs passes to susie_get_cs.
source("/opt/susieR-src/tests/testthat/helper_testthat.R")
seen <- new.env()
trace("susie_get_cs", where = asNamespace("susieR"), print = FALSE,
      tracer = quote({ assign("X", X, envir = .GlobalEnv$seen); assign("Xcorr", Xcorr, envir = .GlobalEnv$seen) }))
set.seed(1)
sim <- simulate_regression(n = 100, p = 50, k = 3)
set.seed(1)
fit <- susie(sim$X, sim$y)
say("susie: data X identical to input X: ", identical(unname(as.matrix(seen$X)), unname(sim$X)),
    "; attributes of data X: ", paste(names(attributes(seen$X)), collapse = ","))
untrace("susie_get_cs", where = asNamespace("susieR"))
say("susie: susie_get_cs(fit, X = sim$X) identical to fit$sets: ",
    identical(susie_get_cs(fit, X = sim$X), fit$sets))
R <- cor(sim$X)
z <- with(univariate_regression(sim$X, sim$y), betahat / sebetahat)
trace("susie_get_cs", where = asNamespace("susieR"), print = FALSE,
      tracer = quote({ assign("X", X, envir = .GlobalEnv$seen); assign("Xcorr", Xcorr, envir = .GlobalEnv$seen) }))
fit_rss <- susie_rss(z, R, n = 100)
say("susie_rss with n: Xcorr class ", paste(class(seen$Xcorr), collapse = ","),
    "; diag of XtX: ", paste(sprintf("%a", head(diag(seen$Xcorr$XtX), 3)), collapse = " "))
xtx <- seen$Xcorr$XtX
fit_rss0 <- susie_rss(z, R)
say("susie_rss without n: Xcorr class ", paste(class(seen$Xcorr), collapse = ","),
    "; identical to R: ", identical(unname(seen$Xcorr), unname(R)))
untrace("susie_get_cs", where = asNamespace("susieR"))
say("susie_rss: sets from scaled_XtX identical: ",
    identical(susie_get_cs(fit_rss, Xcorr = structure(list(XtX = xtx), class = "scaled_XtX"),
                           check_symmetric = FALSE), fit_rss$sets))
say("susie_rss: sets from safe_cov2cor(XtX) identical: ",
    identical(susie_get_cs(fit_rss, Xcorr = susieR:::safe_cov2cor(xtx), check_symmetric = FALSE), fit_rss$sets))
say("fit fields: ", paste(names(fit), collapse = ","))
say("rss fit fields: ", paste(names(fit_rss), collapse = ","))
say("null_index ", fit$null_index, " class(V) ", class(fit$V), " length(V) ", length(fit$V),
    " intercept ", fit$intercept, " rss intercept ", fit_rss$intercept,
    " rss scale factors ", paste(head(fit_rss$X_column_scale_factors, 3), collapse = " "))

# Message bytes.
msgs <- list()
withCallingHandlers(susie_get_cs(fit), message = function(m) {
  msgs[[length(msgs) + 1]] <<- conditionMessage(m); invokeRestart("muffleMessage") })
say("WARNING message bytes: ", paste(as.character(charToRaw(msgs[[1]])), collapse = " "))
say("WARNING message text: ", encodeString(msgs[[1]]))
close(out)
