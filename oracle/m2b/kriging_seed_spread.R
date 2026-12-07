# How much kriging_rss()'s logLR moves in R itself when only the random seed changes.
#
#   oracle/run.sh oracle/m2b/kriging_seed_spread.R [seeds, default 8]
#
# mixsqp, which fits the mixture weights, replaces the likelihood matrix with a truncated SVD
# that irlba computes from a random start, so the weights and logLR depend on R's random stream.
# For every kriging case of the diagnostics slice that returns a value, this reruns the call
# under seeds 1 to n and writes, per case, the largest difference between any two seeds in
# logLR and in each other column. The port's tier C bound on logLR is set from this spread.
# Output: out/kriging-seed-spread.tsv.
suppressPackageStartupMessages(library(susieR))
source("oracle/R/golden.R")
source("oracle/R/identity.R")
source("oracle/R/cases.R")

n_seeds <- as.integer(commandArgs(trailingOnly = TRUE)[1])
if (is.na(n_seeds)) n_seeds <- 8L
cases <- read_case_file("oracle/cases/m2b/diagnostics.json")$cases
cases <- Filter(function(k) k$fn == "kriging_conditional_dist" && is.null(k$expect), cases)

spread <- function(case) {
  env <- new.env(parent = build_dataset(case$dataset))
  set.seed(as.integer(case$seed))
  for (line in unlist(case$setup)) eval_text(line, env)
  call <- case_call_text(case)
  runs <- lapply(seq_len(n_seeds), function(seed) {
    set.seed(seed)
    suppressMessages(eval_text(call, env))
  })
  cols <- names(runs[[1]])
  vapply(cols, function(col) {
    m <- vapply(runs, function(r) r[[col]], numeric(nrow(runs[[1]])))
    max(apply(m, 1, max) - apply(m, 1, min))
  }, 0)
}

rows <- lapply(cases, function(k) data.frame(case = k$id, t(spread(k))))
table <- do.call(rbind, rows)
dir.create("out", showWarnings = FALSE)
write.table(table, "out/kriging-seed-spread.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
print(table[order(-table$logLR), ], digits = 3)
message(sprintf("largest logLR spread over %d seeds: %.3e (%s)", n_seeds, max(table$logLR),
                table$case[which.max(table$logLR)]))
