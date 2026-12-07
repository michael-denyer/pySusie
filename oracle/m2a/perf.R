# One round of PR7's perf probe on the oracle side: susie_ss(XtX, Xty, yty, n, refine = TRUE) on
# FinemappingConvergence1k (p = 1001), the largest locked refine case, timed after one untimed
# fit so the byte compiler has run. Prints the wall time, the iteration count and final ELBO (so
# the caller can check both sides did the same work) and the process's peak resident memory.
#
#   Rscript oracle/m2a/perf.R               one round
#   Rscript oracle/m2a/perf.R <dump-dir>    write XtX, Xty, yty and n for the Rust bench and the
#                                           Python probe instead
suppressPackageStartupMessages(library(susieR))
args <- commandArgs(trailingOnly = TRUE)
e <- new.env()
load("/opt/susieR-src/inst/datafiles/FinemappingConvergence1k.RData", envir = e)
d <- get(ls(e), envir = e)

if (length(args)) {
  dir.create(args[1], recursive = TRUE, showWarnings = FALSE)
  con <- file(file.path(args[1], "XtX.f64"), "wb")
  for (j in seq_len(ncol(d$XtX))) writeBin(d$XtX[, j], con, size = 8L, endian = "little")
  close(con)
  writeBin(as.vector(d$Xty), file.path(args[1], "Xty.f64"), size = 8L, endian = "little")
  writeLines(sprintf("%.17g", d$yty), file.path(args[1], "yty.txt"))
  writeLines(sprintf("%.17g", d$n), file.path(args[1], "n.txt"))
  quit(save = "no")
}

fit_once <- function() suppressMessages(susie_ss(XtX = d$XtX, Xty = d$Xty, yty = d$yty, n = d$n, refine = TRUE))
invisible(fit_once())
elapsed <- system.time(fit <- fit_once())[["elapsed"]]
status <- readLines("/proc/self/status")
peak_kb <- as.numeric(gsub("[^0-9]", "", grep("^VmHWM:", status, value = TRUE)))
cat(sprintf("oracle_seconds %.4f\n", elapsed))
cat(sprintf("oracle_niter %d\n", fit$niter))
cat(sprintf("oracle_elbo %.17g\n", fit$elbo[length(fit$elbo)]))
cat(sprintf("oracle_peak_kb %.0f\n", peak_kb))
