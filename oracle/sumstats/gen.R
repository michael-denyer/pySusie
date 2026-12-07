# Generates PR4's own golden cases from oracle/sumstats/cases/<slice>.json, in the case-file format of
# docs/corpus.md. They cover what no locked milestone 1 case does: maf, track_fit = TRUE on
# sufficient statistics, a factor matrix X small enough to commit, tall or named, and traced fits. The locked corpus and
# oracle/corpus.lock are not touched.
#
#   oracle/run.sh oracle/sumstats/gen.R        writes out/sumstats/<slice>/<case-id>/
suppressPackageStartupMessages(library(susieR))
source("oracle/R/golden.R")
source("oracle/R/identity.R")
source("oracle/R/cases.R")

oracle_hash <- oracle_check_lock()
files <- sort(list.files("oracle/sumstats/cases", pattern = "\\.json$", full.names = TRUE), method = "radix")
if (!length(files)) stop("no case files under oracle/sumstats/cases")
for (f in files) {
  doc <- read_case_file(f)
  outcomes <- vapply(doc$cases, run_case, "", out_dir = file.path("out/sumstats", doc$slice),
                     oracle_extra = list(oracle_hash = oracle_hash))
  message(sprintf("%-16s %4d cases %3d errors", doc$slice, length(doc$cases), sum(outcomes == "error")))
}
