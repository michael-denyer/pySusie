# What susieR does with a negative max_iter on the plain and the SuSiE-inf path of susie(). One
# line per call: the error, or "no error". The port refuses a max_iter in (-2, 0) with an Invalid
# error before the fit (see docs/susier-divergences.md), and stops with rep()'s error
# at or below -2; this probe records R's own stop. results/negative-max-iter.txt holds the
# standard output of the macOS run.
#   oracle/run.sh oracle/probes/negative-max-iter.R                   (x86_64 Linux)
#   oracle/macos/rref.sh -f oracle/probes/negative-max-iter.R         (macOS arm64)
suppressPackageStartupMessages(library(susieR))
cat("susieR", as.character(packageVersion("susieR")), "\n")
set.seed(1)
X <- matrix(rnorm(50 * 10), 50, 10)
y <- X[, 1] + rnorm(50)
for (max_iter in c(-0.5, -1, -1.0000001, -1.5, -1.9, -2, -2.5)) {
  for (u in c("none", "inf")) {
    res <- tryCatch(
      suppressMessages(suppressWarnings({
        susie(X, y, L = 2, unmappable_effects = u, max_iter = max_iter)
        "no error"
      })),
      error = function(e) paste("error:", conditionMessage(e))
    )
    cat(sprintf("max_iter = %s, unmappable_effects = %s: %s\n", max_iter, u, res))
  }
}
