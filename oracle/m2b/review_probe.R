# What susieR does on the inputs PR8's review raised: a z of another length than R, and a
# standardized difference that overflows. The Python tests of those inputs assert these messages.
#
#   Rscript --vanilla oracle/m2b/review_probe.R
suppressPackageStartupMessages(library(susieR))
show <- function(label, expr) {
  out <- tryCatch({
    force(expr)
    "no error"
  }, error = function(e) conditionMessage(e))
  cat(sprintf("%-34s %s\n", label, out))
}
set.seed(1)
X <- matrix(rnorm(200 * 5), 200, 5)
R <- cor(X)
z <- rnorm(5)
show("estimate_s_rss, short z", estimate_s_rss(z[1:3], R, n = 200))
show("estimate_s_rss pseudomle, short z", estimate_s_rss(z[1:3], R, n = 200, method = "null-pseudomle"))
show("estimate_s_rss partialmle, short z", estimate_s_rss(z[1:3], R, n = 200, method = "null-partialmle"))
show("kriging_rss, short z", kriging_rss(z[1:3], R, n = 200))
show("kriging_rss, short z, s given", kriging_rss(z[1:3], R, n = 200, s = 0.1))
show("kriging_rss, z of 1e200", kriging_rss(c(1e200, 0, 0), diag(3)))
show("kriging_rss, z of 1e200, s given", kriging_rss(c(1e200, 0, 0), diag(3), s = 0.1))
show("kriging_rss, infinite z", kriging_rss(c(Inf, 0, 0), diag(3), s = 0.1))
