# One round of PR9f's perf probe on the oracle side, on N3finemapping: fit both traits with
# susie(X, Y[, k], L = 10), call susie_post_outcome_configuration(list(t1, t2),
# method = "coloc_pairwise") once untimed, then time `reps` calls in a row. Prints the seconds per
# call, the sum of the PP.H4 column (so the caller can check both sides computed the same table)
# and the process's peak resident memory.
#
#   Rscript oracle/m3/perf-outcome.R round <reps>   one round
#   Rscript oracle/m3/perf-outcome.R dump <dir>     write the inputs for the Python side
suppressPackageStartupMessages(library(susieR))
args <- commandArgs(trailingOnly = TRUE)
data(N3finemapping, package = "susieR")
X <- N3finemapping$X
Y <- N3finemapping$Y

if (args[1] == "dump") {
  dir.create(args[2], recursive = TRUE, showWarnings = FALSE)
  put <- function(name, v) writeBin(as.double(v), file.path(args[2], name), size = 8L, endian = "little")
  put("X.f64", X)
  put("Y.f64", Y)
  writeLines(as.character(nrow(X)), file.path(args[2], "n.txt"))
  quit(save = "no")
}

reps <- as.integer(args[2])
set.seed(1)
t1 <- susie(X, Y[, 1], L = 10)
t2 <- susie(X, Y[, 2], L = 10)
call_once <- function() susie_post_outcome_configuration(list(t1, t2), method = "coloc_pairwise")
invisible(call_once())
elapsed <- system.time(for (i in seq_len(reps)) out <- call_once())[["elapsed"]]
status <- readLines("/proc/self/status")
peak_kb <- as.numeric(gsub("[^0-9]", "", grep("^VmHWM:", status, value = TRUE)))
cat(sprintf("oracle_seconds %.6f\n", elapsed / reps))
cat(sprintf("oracle_rows %d\n", nrow(out$coloc_pairwise)))
cat(sprintf("oracle_h4 %.17g\n", sum(out$coloc_pairwise$PP.H4)))
cat(sprintf("oracle_peak_kb %.0f\n", peak_kb))
