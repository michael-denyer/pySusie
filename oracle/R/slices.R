# The corpus slices of each group, read from the case layout: oracle/cases/<slice>/ for an m1
# slice, oracle/cases/<group>/<slice>.json for an m2a, m2b or m3 slice. oracle/gen_corpus.R
# generates them; oracle/R/test-slices.R tests this file.

corpus_nested_groups <- c("m2a", "m2b", "m3")

# A named list of each group's slices, sorted bytewise as the lock lists them. Stops when a group
# has no slice or a slice has case files in two groups, since the lock could not tell them apart.
corpus_groups <- function(cases = "oracle/cases") {
  group_slices <- function(group) {
    names <- if (group == "m1") {
      setdiff(basename(list.dirs(cases, recursive = FALSE)), corpus_nested_groups)
    } else {
      sub("\\.json$", "", list.files(file.path(cases, group), pattern = "\\.json$"))
    }
    if (!length(names)) stop("no ", group, " slices under ", cases)
    sort(names, method = "radix")
  }
  groups <- sapply(c("m1", corpus_nested_groups), group_slices, simplify = FALSE)
  all_slices <- unlist(groups, use.names = FALSE)
  if (anyDuplicated(all_slices)) {
    stop("slices with case files in two groups under ", cases, ": ",
         toString(unique(all_slices[duplicated(all_slices)])))
  }
  groups
}
