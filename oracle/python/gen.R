# Generates PR6's golden cases from oracle/python/cases/<slice>.json, in the case-file format of
# docs/corpus.md: package calls from the two susieR vignettes and sparse statistics cases.
# The locked corpus and oracle/corpus.lock are not touched.
#
#   oracle/run.sh oracle/python/gen.R        writes out/python/<slice>/<case-id>/
suppressPackageStartupMessages(library(susieR))
source("oracle/R/golden.R")
source("oracle/R/identity.R")
source("oracle/R/cases.R")
source("oracle/R/sparse.R")

oracle_hash <- oracle_check_lock()
files <- sort(list.files("oracle/python/cases", pattern = "\\.json$", full.names = TRUE), method = "radix")
if (!length(files)) stop("no case files under oracle/python/cases")
for (f in files) {
  doc <- read_case_file(f)
  outcomes <- vapply(doc$cases, run_case, "", out_dir = file.path("out/python", doc$slice),
                     oracle_extra = list(oracle_hash = oracle_hash))
  message(sprintf("%-22s %4d cases %3d errors", doc$slice, length(doc$cases), sum(outcomes == "error")))
}
