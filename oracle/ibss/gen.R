# Generates PR3's own golden cases from oracle/ibss/cases/<slice>.json, in the case-file format of
# docs/corpus.md. They cover what no locked milestone 1 case does: track_fit = TRUE, named inputs,
# the convergence messages, and L and max_iter values R rejects. The locked corpus and
# oracle/corpus.lock are not touched.
#
#   oracle/run.sh oracle/ibss/gen.R        writes out/ibss/<slice>/<case-id>/
suppressPackageStartupMessages(library(susieR))
source("oracle/R/golden.R")
source("oracle/R/identity.R")
source("oracle/R/cases.R")

oracle_hash <- oracle_check_lock()
files <- sort(list.files("oracle/ibss/cases", pattern = "\\.json$", full.names = TRUE), method = "radix")
if (!length(files)) stop("no case files under oracle/ibss/cases")
for (f in files) {
  doc <- read_case_file(f)
  outcomes <- vapply(doc$cases, run_case, "", out_dir = file.path("out/ibss", doc$slice),
                     oracle_extra = list(oracle_hash = oracle_hash))
  message(sprintf("%-16s %4d cases %3d errors", doc$slice, length(doc$cases), sum(outcomes == "error")))
}
