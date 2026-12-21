# Generates golden corpus slices from the case files under oracle/cases/<slice>/*.json,
# oracle/cases/m2a/<slice>.json, oracle/cases/m2b/<slice>.json and oracle/cases/m3/<slice>.json.
#
#   oracle/run.sh oracle/gen_corpus.R m1               every milestone 1 slice
#   oracle/run.sh oracle/gen_corpus.R m2a              refine, wrappers and trendfilter
#   oracle/run.sh oracle/gen_corpus.R m2b              eigen-gate, rss-lambda, diagnostics, mismatch
#   oracle/run.sh oracle/gen_corpus.R m3               gamma-kernels, nig, rng-kernels, getters2,
#                                                      mixture, slot, slot-sumstats, spearman,
#                                                      mismatch2, mismatch2-cycle,
#                                                      mismatch2-track, mismatch2-track-options,
#                                                      mismatch2-nig, mismatch2-refine,
#                                                      mismatch2-warm, svd, lambda-x,
#                                                      chol-pivot, solve, logsumexp, inf,
#                                                      inf-ss, inf-getters, inf-mismatch, inf-gaps,
#                                                      sparse-kernels, sparse, sparse-options,
#                                                      sparse-gaps, potrf, cov2cor, panels,
#                                                      panels-options, panels-x,
#                                                      panels-mismatch, panels-one,
#                                                      panels-stage1, panels-errors,
#                                                      panels-gaps
#   oracle/run.sh oracle/gen_corpus.R <slice> [...]    the named slices only
#   oracle/run.sh oracle/gen_corpus.R --jobs 4 m3      the same files, four slices at a time
#
# Writes out/corpus/<slice>/<case-id>/ in golden format v1 (docs/golden-format.md), the SHA-256 of
# every generated file to out/corpus-lock/<slice>.lock, out/corpus.lock with the oracle hash and
# each slice's case count, file count and lock hash, and out/corpus-timing.tsv. The per-slice files
# keep each committed lock under the repository's 1 MiB file limit. Stops before generating
# anything when the container drifts from oracle/oracle.lock. docs/corpus.md describes the slices.
suppressPackageStartupMessages(library(susieR))
source("oracle/R/golden.R")
source("oracle/R/identity.R")
source("oracle/R/cases.R")
source("oracle/R/mrash.R")
source("oracle/R/outcome.R")
source("oracle/R/sparse.R")

m1_slices <- c(
  "ctor-individual", "ctor-ss", "ctor-rss",
  "ind-datasets", "ind-priors", "ind-options", "ind-trace", "ind-edge",
  "ss-datasets", "ss-options",
  "rss-datasets", "rss-inputs", "rss-options", "rss-errors", "rss-lowrank",
  "univariate", "ser",
  "cs-matrix", "cs-sampled", "getters"
)

# Milestone 2a's slices share one directory, oracle/cases/m2a/<slice>.json.
m2a_slices <- c("refine", "wrappers", "trendfilter")
# So do milestone 2b's, in oracle/cases/m2b/<slice>.json.
m2b_slices <- c("eigen-gate", "rss-lambda", "diagnostics", "mismatch")
# Milestone 3's, one or two per split PR of PR9, in oracle/cases/m3/<slice>.json.
m3_slices <- c("gamma-kernels", "nig", "rng-kernels", "getters2", "mixture", "slot", "slot-sumstats",
               "spearman", "mismatch2", "mismatch2-cycle", "mismatch2-track",
               "mismatch2-track-options", "mismatch2-nig", "mismatch2-refine", "mismatch2-warm",
               "mrash-kernels", "mrash", "mrash-rss",
               "svd", "lambda-x", "outcome", "outcome-coloc", "outcome-summary",
               "chol-pivot", "solve", "logsumexp", "inf", "inf-ss", "inf-getters", "inf-mismatch", "inf-gaps",
               "sparse-kernels", "sparse", "sparse-options", "sparse-gaps",
               "potrf", "cov2cor", "panels", "panels-options", "panels-x", "panels-mismatch",
               "panels-one", "panels-stage1", "panels-errors", "panels-gaps",
               "ash", "ash-archived", "ash-ss", "ash-mismatch", "ash-getters", "ash-panels",
               "ash-gaps")
groups <- list(m1 = m1_slices, m2a = m2a_slices, m2b = m2b_slices, m3 = m3_slices)

args <- commandArgs(trailingOnly = TRUE)
jobs <- 1L
if (length(args) >= 2L && args[[1]] == "--jobs") {
  jobs <- strtoi(args[[2]], base = 10L)
  if (is.na(jobs) || jobs < 1L) stop("--jobs needs a positive integer, got ", args[[2]])
  args <- args[-(1:2)]
}
if (!length(args)) stop("usage: oracle/gen_corpus.R [--jobs N] m1 | m2a | m2b | m3 | <slice> [<slice> ...]")
slices <- unique(unlist(lapply(args, function(a) if (a %in% names(groups)) groups[[a]] else a)))

oracle_hash <- oracle_check_lock()
corpus_dir <- "out/corpus"
dir.create(corpus_dir, recursive = TRUE, showWarnings = FALSE)

slice_cases <- function(slice) {
  files <- if (slice %in% m2a_slices) {
    file.path("oracle/cases/m2a", paste0(slice, ".json"))
  } else if (slice %in% m2b_slices) {
    file.path("oracle/cases/m2b", paste0(slice, ".json"))
  } else if (slice %in% m3_slices) {
    file.path("oracle/cases/m3", paste0(slice, ".json"))
  } else {
    sort(list.files(file.path("oracle/cases", slice), pattern = "\\.json$", full.names = TRUE),
         method = "radix")
  }
  if (!length(files) || !all(file.exists(files))) stop("no case files for slice ", slice)
  cases <- unlist(lapply(files, function(f) {
    doc <- read_case_file(f)
    if (!identical(doc$slice, slice)) stop(f, ": slice is ", doc$slice, ", expected ", slice)
    doc$cases
  }), recursive = FALSE)
  ids <- vapply(cases, function(k) k$id, "")
  if (anyDuplicated(ids)) stop("slice ", slice, ": duplicate case ids ", toString(unique(ids[duplicated(ids)])))
  cases
}

run_slice <- function(slice) {
  cases <- slice_cases(slice)
  started <- proc.time()[["elapsed"]]
  outcomes <- tryCatch(
    vapply(cases, run_case, "", out_dir = file.path(corpus_dir, slice),
           oracle_extra = list(oracle_hash = oracle_hash)),
    error = function(e) stop("slice ", slice, ", ", conditionMessage(e), call. = FALSE))
  seconds <- proc.time()[["elapsed"]] - started
  errors <- sum(outcomes == "error")
  message(sprintf("%-16s %4d cases %3d errors %8.1f s", slice, length(cases), errors, seconds))
  slice_lock <- file.path("out/corpus-lock", paste0(slice, ".lock"))
  hashes <- hash_tree(file.path(corpus_dir, slice), prefix = paste0(slice, "/"))
  writeLines(hashes, slice_lock)
  list(cases = length(cases), errors = errors, seconds = round(seconds, 1), files = length(hashes),
       sha256 = unname(tools::sha256sum(slice_lock)))
}

# With --jobs N, up to N slices run at once, each in a forked R process. A slice's files do not
# depend on the slices before it: every case seeds R's generator, and cases that need a fresh
# Armadillo generator start a fresh R process (oracle/R/mrash.R). The parallel namespace loads
# after oracle_check_lock(), so its shared library never reaches the oracle lock's checked lines.
dir.create("out/corpus-lock", showWarnings = FALSE)
runs <- parallel::mclapply(slices, run_slice, mc.cores = jobs, mc.preschedule = FALSE,
                           mc.set.seed = FALSE)
failed <- !vapply(runs, is.list, NA)
if (any(failed)) {
  for (i in which(failed)) {
    message("slice ", slices[[i]], ": ",
            if (is.null(runs[[i]])) "its forked R process died" else trimws(runs[[i]]))
  }
  stop(sum(failed), " of ", length(slices), " slices failed")
}
field <- function(name, type) vapply(runs, `[[`, type, name)
timing <- data.frame(slice = slices, cases = field("cases", 0L), errors = field("errors", 0L),
                     seconds = field("seconds", 0))
slice_lines <- sprintf("slice %s cases %d files %d sha256 %s", slices, field("cases", 0L),
                       field("files", 0L), field("sha256", ""))

lock <- c(
  "# pySusie corpus lock. Regenerate with: oracle/run.sh oracle/gen_corpus.R m1 m2a m2b m3, then copy",
  "# out/corpus.lock and out/corpus-lock/ over oracle/corpus.lock and oracle/corpus-lock/.",
  "# Lines starting with '#' are provenance and are not checked.",
  paste("# image_id", Sys.getenv("SUSIE_ORACLE_IMAGE_ID", "unknown (not passed by oracle/run.sh)")),
  paste("# cpu_flags", oracle_cpu_flags()),
  paste("oracle_hash", oracle_hash),
  "format_version 1",
  slice_lines
)
writeLines(lock, "out/corpus.lock")
utils::write.table(timing, "out/corpus-timing.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
message(sprintf("wrote %d files for %d slices to %s, hashes in out/corpus.lock and out/corpus-lock/",
                length(hash_tree(corpus_dir)), length(slices), corpus_dir))
