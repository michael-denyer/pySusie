# Runs kriging_rss() on one kriging case, for the capture scripts beside this file.
#
# A case is either a directory under tests/fixtures/m2b/diagnostics holding z (f64), R (f64) and
# n (i32) as v0001.f64, v0002.f64 and v0003.i32, run under the seed its manifest names, or the id
# of a kriging_conditional_dist case in oracle/cases/m2b/diagnostics.json, built and seeded as
# oracle/R/cases.R's run_case() does: set.seed, the setup lines, set.seed again, the call.
# run_kriging_case() returns the case's seed and the conditional_dist table.
source("oracle/R/golden.R")
source("oracle/R/identity.R")
source("oracle/R/cases.R")

kriging_fixtures <- "tests/fixtures/m2b/diagnostics"

# The cases the captures cover: every kriging fixture, then every diagnostics case that returns a
# value except k-sc-eigen-attr, which hands mixsqp the same matrix as k-sc-flip.
kriging_case_ids <- c("fuzz-20261211-f00086", "k-fr", "k-fr-quiet", "k-mm-allele-clean",
                      "k-mm-allele-flip", "k-mm-ld-mismatch", "k-mm-ser-fallback", "k-mm-sketch",
                      "k-rd", "k-sc-clean", "k-sc-flip", "k-sc-no-n", "k-sc-s-above-1",
                      "k-sc-s-given", "k-sc-s-zero", "k-sc-z-na", "k-sc1k-flip")

run_kriging_case <- function(name) {
  src <- file.path(kriging_fixtures, name)
  if (dir.exists(src)) {
    rd <- function(file, n, int = FALSE) {
      readBin(file.path(src, file), what = if (int) "integer" else "double", n = n,
              size = if (int) 4L else 8L, endian = "little")
    }
    manifest <- readLines(file.path(src, "manifest.json"))
    seed <- as.integer(sub('.*"seed": *([0-9-]+).*', "\\1",
                           grep('"seed":', manifest, value = TRUE)[1]))
    p <- as.integer(file.size(file.path(src, "v0001.f64")) / 8)
    z <- rd("v0001.f64", p)
    R <- matrix(rd("v0002.f64", p * p), p, p)
    n <- rd("v0003.i32", 1L, int = TRUE)
    set.seed(seed)
    return(list(seed = seed, dist = kriging_rss(z = z, R = R, n = n)$conditional_dist))
  }
  cases <- read_case_file("oracle/cases/m2b/diagnostics.json")$cases
  case <- Filter(function(k) identical(k$id, name), cases)
  if (length(case) != 1L) stop("no case ", name, " in ", kriging_fixtures, " or diagnostics.json")
  case <- case[[1]]
  stopifnot(case$fn == "kriging_conditional_dist", is.null(case$expect))
  seed <- as.integer(case$seed)
  env <- new.env(parent = build_dataset(case$dataset))
  set.seed(seed)
  for (line in unlist(case$setup)) eval_text(line, env)
  set.seed(seed)
  list(seed = seed, dist = eval_text(case_call_text(case), env))
}
