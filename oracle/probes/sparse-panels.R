# PR9j probe: what susieR does with a dgCMatrix panel in a list of R or X panels in susie_rss.
# One line per call, with the error or "a fit". No corpus case holds a sparse panel, so this is
# the record behind the port's stop, test_susie_rss_stops_on_a_sparse_panel in python/tests.
#   oracle/run.sh oracle/probes/sparse-panels.R
suppressPackageStartupMessages({
  library(susieR)
  library(Matrix)
})
set.seed(1)
n <- 60
p <- 6
X <- matrix(rnorm(n * p), n, p)
R <- cor(X)
z <- rnorm(p)
sparse <- function(m) Matrix(m, sparse = TRUE)
show <- function(label, expr) {
  result <- suppressMessages(tryCatch({
    force(expr)
    "a fit"
  }, error = function(e) paste("error:", conditionMessage(e))))
  cat(sprintf("%-24s %s\n", label, result))
}
cat("susieR", as.character(packageVersion("susieR")), "Matrix", as.character(packageVersion("Matrix")), "\n")
cat("is.matrix(dgCMatrix)", is.matrix(sparse(R)), "\n")
show("R list, sparse second", susie_rss(z, R = list(R, sparse(R)), n = n))
show("R list, sparse first", susie_rss(z, R = list(sparse(R), R), n = n))
show("R list of one, sparse", susie_rss(z, R = list(sparse(R)), n = n))
show("X list, sparse second", susie_rss(z, X = list(X, sparse(X)), n = n))
show("X list, sparse first", susie_rss(z, X = list(sparse(X), X), n = n))
show("X list of one, sparse", susie_rss(z, X = list(sparse(X)), n = n))
