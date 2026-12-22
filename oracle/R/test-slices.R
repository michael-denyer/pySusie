# Tests oracle/R/slices.R against scratch layouts and the committed one. Needs base R only:
#
#   Rscript --vanilla oracle/R/test-slices.R         from the repository root
#   oracle/run.sh oracle/R/test-slices.R             in the oracle image, as tools/reproduce.sh does
source("oracle/R/slices.R")

layout <- function(m1 = character(), m2a = character(), m2b = character(), m3 = character()) {
  root <- tempfile("cases")
  for (slice in m1) dir.create(file.path(root, slice), recursive = TRUE)
  for (group in corpus_nested_groups) {
    dir.create(file.path(root, group), recursive = TRUE)
    for (slice in get(group)) writeLines("{}", file.path(root, group, paste0(slice, ".json")))
  }
  root
}

expect_error_naming <- function(expr, text) {
  message <- tryCatch({
    expr
    NULL
  }, error = conditionMessage)
  if (is.null(message)) stop("no error; expected one naming ", text)
  if (!grepl(text, message, fixed = TRUE)) stop("error \"", message, "\" does not name ", text)
}

full <- list(m1 = c("ss-b", "ind-a", "Zed"), m2a = "refine", m2b = "mismatch", m3 = c("nig", "ash"))
got <- corpus_groups(do.call(layout, full))
stopifnot(identical(names(got), c("m1", "m2a", "m2b", "m3")))
stopifnot(identical(got$m1, c("Zed", "ind-a", "ss-b")))
stopifnot(identical(got$m3, c("ash", "nig")))

twice <- full
twice$m3 <- c(twice$m3, "ind-a")
expect_error_naming(corpus_groups(do.call(layout, twice)), "two groups under")
expect_error_naming(corpus_groups(do.call(layout, twice)), "ind-a")

empty <- full
empty$m2b <- character()
expect_error_naming(corpus_groups(do.call(layout, empty)), "no m2b slices under")

lock <- read.table("oracle/corpus.lock", comment.char = "#", fill = TRUE)
locked <- lock[lock[[1]] == "slice", 2]
laid_out <- unlist(corpus_groups(), use.names = FALSE)
if (!identical(laid_out, locked)) {
  stop("oracle/cases and oracle/corpus.lock disagree in slices or order; regenerate the lock")
}
cat("oracle/R/slices.R: ok,", length(laid_out), "slices\n")
