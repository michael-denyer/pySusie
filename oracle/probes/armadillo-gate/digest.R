# Calls susieR's compiled caisa_cpp, mr_ash_rss_cpp and random_order on fixed inputs and writes
# one line per output: "<call> <output> <md5 of the output's bits>".
#
#   Rscript --vanilla digest.R <out.tsv> [<library holding another build of susieR>]
#
# The inputs come from set.seed(1) alone, so two runs differ only in the susieR build they
# load and in the environment (OMP_NUM_THREADS) they run under.
args <- commandArgs(trailingOnly = TRUE)
out_file <- args[1]
if (length(args) > 1) {
  suppressPackageStartupMessages(library(susieR, lib.loc = args[2]))
} else {
  suppressPackageStartupMessages(library(susieR))
}

bits <- function(x) {
  con <- rawConnection(raw(), "wb")
  on.exit(close(con))
  writeBin(as.double(x), con, size = 8L, endian = "little")
  f <- tempfile()
  writeBin(rawConnectionValue(con), f)
  d <- unname(tools::md5sum(f))
  unlink(f)
  d
}

sim <- function(n, p) {
  X <- matrix(rnorm(n * p), n, p)
  b <- numeric(p)
  b[seq_len(min(p, 3))] <- c(1, -1, 0.5)[seq_len(min(p, 3))]
  list(X = X, y = drop(X %*% b) + rnorm(n))
}
grid <- function(K) (2^((0:(K - 1)) / K) - 1)^2

run_caisa <- function(n, p, K, method_q = "sigma_dep_q") {
  d <- sim(n, p)
  w <- colSums(d$X^2)
  o <- susieR:::caisa_cpp(d$X, w, grid(K), rep(1 / K, K), numeric(p), d$y, mean(d$y^2),
                          rep(0:(p - 1), 40L), 40L, 1L, 1e-8, 1e-12, method_q, TRUE, TRUE, FALSE)
  o[c("beta", "sigma2", "pi", "iter", "varobj")]
}

# The C++ code writes "Max number of iterations reached" to standard error when it stops at
# max_iter, which these short runs do.
run_rss <- function(n, p, K, compute_ELBO = TRUE, standardize = FALSE) {
  d <- sim(n, p)
  u <- univariate_regression(d$X, d$y)
  o <- susieR:::mr_ash_rss_cpp(u$betahat, u$sebetahat, u$betahat / u$sebetahat, cor(d$X),
                               var(d$y), as.integer(n), var(d$y), grid(K), rep(1 / K, K),
                               numeric(0), 1e-8, 30L, TRUE, TRUE, compute_ELBO, standardize)
  o[c("mu1", "sigma2_1", "w1", "w0", "sigma2_e", "iter", "ELBO", "varobj")]
}

lines <- character()
record <- function(call, outputs) {
  for (name in names(outputs))
    lines <<- c(lines, paste(call, name, bits(outputs[[name]]), sep = "\t"))
}

set.seed(1)
for (cfg in list(c(60, 20, 25), c(20, 30, 10), c(60, 20, 319), c(60, 20, 320), c(60, 20, 700),
                 c(500, 400, 25)))
  record(sprintf("caisa n=%d p=%d K=%d", cfg[1], cfg[2], cfg[3]),
         run_caisa(cfg[1], cfg[2], cfg[3]))
record("caisa n=60 p=20 K=25 indep_q", run_caisa(60, 20, 25, "sigma_indep_q"))
for (cfg in list(c(60, 20, 25), c(60, 3, 9), c(60, 20, 319), c(60, 20, 320), c(60, 20, 700),
                 c(500, 400, 25), c(700, 330, 5)))
  record(sprintf("rss n=%d p=%d K=%d", cfg[1], cfg[2], cfg[3]), run_rss(cfg[1], cfg[2], cfg[3]))
record("rss n=60 p=20 K=320 no-elbo", run_rss(60, 20, 320, compute_ELBO = FALSE))
record("rss n=60 p=20 K=700 no-elbo", run_rss(60, 20, 700, compute_ELBO = FALSE))
record("rss n=60 p=20 K=25 standardize", run_rss(60, 20, 25, standardize = TRUE))
record("random_order", list(first = susieR:::random_order(1000L, 20L),
                            second = susieR:::random_order(17L, 5L)))
writeLines(lines, out_file)
