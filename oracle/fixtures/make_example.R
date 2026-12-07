# Writes tests/fixtures/golden/example-rss, the committed fixture that the Rust golden reader and
# the corpus generator both test against. Run with:
#   SUSIE_ORACLE_OUT="$(git rev-parse --show-toplevel)/tests/fixtures" oracle/run.sh oracle/fixtures/make_example.R
source("oracle/R/golden.R")
suppressPackageStartupMessages(library(susieR))
data(N3finemapping)
causal <- which(N3finemapping$true_coef[, 1] != 0)[1]
cols <- seq(max(1L, causal - 24L), length.out = 50L)
X <- N3finemapping$X[, cols]
colnames(X) <- sprintf("v%04d", cols)
y <- N3finemapping$Y[, 1]
ss <- univariate_regression(X, y)
z <- setNames(ss$betahat / ss$sebetahat, colnames(X))
R <- cor(X)
n <- length(y)
res <- golden_capture(susie_rss(z = z, R = R, n = n, L = 5), trace = TRUE)
write_golden_case(
  "out/golden/example-rss", "example-rss",
  call = "susie_rss(z = z, R = R, n = n, L = 5)",
  inputs = list(z = z, R = R, n = n, var_y = NULL),
  output = res$value, messages = res$messages, trace = res$trace
)
cat("example-rss:", length(res$trace), "trace records,", length(res$messages), "messages\n")
