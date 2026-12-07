# One round of PR2's perf probe on the oracle side: susie(X, y, init_only = TRUE) on
# unmappable_data (1000 by 5000), after one untimed call so the byte compiler has run.
#
#   Rscript oracle/constructors/perf.R
suppressPackageStartupMessages(library(susieR))
data(unmappable_data, package = "susieR")
X <- unmappable_data$X
y <- unmappable_data$y
invisible(susie(X, y, init_only = TRUE))
elapsed <- system.time(invisible(susie(X, y, init_only = TRUE)))[["elapsed"]]
cat(sprintf("oracle_seconds %.4f\n", elapsed))
