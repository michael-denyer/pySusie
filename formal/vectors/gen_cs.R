# Writes out/cs.json: credible-set and PIP vectors for formal/lean/Model/{CredibleSet,CsDedup,Pip}.lean
# and for crates/susie-core/tests/formal_cs_vectors.rs, which replays it through the Rust port's
# post::cs and post::pip. Run through formal/vectors/regen.sh.
#
# Every output comes from susieR's own code: susie_get_cs (R/susie_get_functions.R:298-446),
# in_CS_x and n_in_CS_x (R/susie_utils.R:2568-2581), get_purity (R/susie_utils.R:2621-2649),
# susie_get_pip (R/susie_get_functions.R:634-682), and base R's sort, order, cumsum and sum.
source("oracle/R/golden.R")
suppressPackageStartupMessages(library(susieR))
options(warn = 0)

ns <- asNamespace("susieR")

f64_bits <- function(x) {
  if (length(x) == 0L) return(I(character(0)))
  r <- writeBin(as.double(x), raw(), size = 8L, endian = "big")
  I(apply(matrix(as.character(r), nrow = 8L), 2L, paste, collapse = ""))
}
f64_1 <- function(x) { stopifnot(length(x) == 1L); as.character(unclass(f64_bits(x))) }
f64_rows <- function(m) lapply(seq_len(nrow(m)), function(i) f64_bits(m[i, ]))
null_or <- function(x, f = identity) if (is.null(x)) NULL else f(x)

encode_sets <- function(s) {
  if (is.null(s$cs)) return(list(cs = NULL, coverage = NULL, cs_index = NULL, purity = NULL,
                                 requested_coverage = f64_1(s$requested_coverage)))
  list(
    cs = lapply(seq_along(s$cs), function(i) list(name = names(s$cs)[i],
                                                  members = I(as.integer(s$cs[[i]])))),
    coverage = f64_bits(s$coverage),
    cs_index = null_or(s$cs_index, function(v) I(as.integer(v))),
    purity = null_or(s$purity, function(p) list(
      columns = I(colnames(p)), rows = I(rownames(p)),
      values = lapply(seq_len(nrow(p)), function(i) f64_bits(unlist(p[i, ]))))),
    requested_coverage = f64_1(s$requested_coverage))
}

run_case <- function(id, tags, description, alpha, coverage = 0.95, V = rep(1, nrow(alpha)),
                     null_index = 0L, X = NULL, Xcorr = NULL, min_abs_corr = 0.5,
                     median_abs_corr = NULL, dedup = TRUE, squared = FALSE, n_purity = "auto",
                     pip_exact = FALSE) {
  res <- list(alpha = alpha, V = V, null_index = null_index)
  got <- tryCatch(
    golden_capture(susie_get_cs(res, X = X, Xcorr = Xcorr, coverage = coverage,
                                min_abs_corr = min_abs_corr, median_abs_corr = median_abs_corr,
                                dedup = dedup, squared = squared, n_purity = n_purity)),
    error = function(e) stop("case ", id, ": ", conditionMessage(e), call. = FALSE))

  # Per effect: the pieces in_CS_x computes, and the purity of its set before any filtering.
  effects <- lapply(seq_len(nrow(alpha)), function(l) {
    x <- alpha[l, ]
    sorted <- sort(x, decreasing = TRUE)
    members <- which(ns$in_CS_x(x, coverage) != 0)
    list(
      sorted = f64_bits(sorted), cumsum = f64_bits(cumsum(sorted)),
      n = as.integer(ns$n_in_CS_x(x, coverage)), order = I(as.integer(order(x, decreasing = TRUE))),
      members = I(as.integer(members)), claimed_coverage = f64_1(sum(x[members])),
      purity = if (is.null(X) && is.null(Xcorr)) NULL
               else f64_bits(ns$get_purity(members, X, Xcorr, squared, n_purity)))
  })

  pip_model <- structure(res, class = "susie")
  pip <- susie_get_pip(pip_model, prior_tol = 1e-9)

  list(
    id = id, tags = I(tags), description = description,
    inputs = list(
      alpha = f64_rows(alpha), V = null_or(V, f64_bits), null_index = as.integer(null_index),
      coverage = f64_1(coverage), X = null_or(X, f64_rows), Xcorr = null_or(Xcorr, f64_rows),
      min_abs_corr = null_or(min_abs_corr, f64_1), median_abs_corr = null_or(median_abs_corr, f64_1),
      dedup = dedup, squared = squared, n_purity = n_purity, pip_prior_tol = f64_1(1e-9)),
    effects = effects,
    expected = list(sets = encode_sets(got$value), messages = got$messages, pip = f64_bits(pip)),
    pip_exact = pip_exact
  )
}

# --- Inputs -----------------------------------------------------------------------------------

# Block correlation: variables in block b correlate at within[b], across blocks at `across`.
block_corr <- function(blocks, within, across = 0.1) {
  p <- length(blocks)
  R <- matrix(across, p, p)
  for (i in seq_len(p)) for (j in seq_len(p)) if (blocks[i] == blocks[j]) R[i, j] <- within[blocks[i]]
  diag(R) <- 1
  R
}
# One effect per row; each puts weight w on its own variables.
rows_on <- function(p, ...) {
  sets <- list(...)
  do.call(rbind, lapply(sets, function(s) { r <- rep(0, p); r[s$at] <- s$w; r }))
}

u54 <- 2^-54
b95 <- 0.95 - 0.5                     # exact: 0.95 - 0.5 needs no rounding
e55 <- 2^-55

cases <- list(
  run_case("basic-no-purity", c("shape", "no-purity"),
           "three effects, no X or Xcorr: no purity, no cs_index, a warning",
           rbind(c(0.7, 0.2, 0.05, 0.05, 0), c(0, 0.05, 0.9, 0.05, 0), c(0.2, 0.2, 0.2, 0.2, 0.2)),
           min_abs_corr = 0.5),
  run_case("tie-at-cutoff", c("tie"),
           "x = (0.3, 0.4, 0.3): n = 2 and the tie between variables 1 and 3 goes to 1",
           rbind(c(0.3, 0.4, 0.3, 0, 0)), coverage = 0.65,
           Xcorr = block_corr(c(1, 1, 1, 2, 2), c(0.9, 0.9))),
  run_case("all-tied", c("tie"),
           "four equal weights, coverage 0.5: the two lowest indices",
           rbind(c(0.25, 0.25, 0.25, 0.25)), coverage = 0.5,
           Xcorr = block_corr(c(1, 1, 1, 1), c(0.9))),
  run_case("tie-order-descending", c("tie"),
           "ties at several levels: order() keeps ascending index within each tie",
           rbind(c(0.1, 0.2, 0.1, 0.2, 0.1, 0.2, 0.1)), coverage = 0.5,
           Xcorr = block_corr(rep(1, 7), c(0.9))),
  run_case("row-sum-below-coverage", c("coverage", "boundary"),
           "0.3 + 0.3 + 0.3 < 0.95, so n = p + 1 and o[1:n] ends in NA: every variable is in",
           rbind(c(0.3, 0.3, 0.3)), Xcorr = block_corr(c(1, 1, 1), c(0.9))),
  run_case("coverage-half-ulp", c("coverage", "boundary", "fp"),
           paste("0.5 + (0.45 - 2^-54) is half an ulp below 0.95 exactly, and rounds to 0.95:",
                 "R stops at 2 variables where exact arithmetic needs 3"),
           rbind(c(0.5, b95 - u54, 1 - 0.95 + u54)), Xcorr = block_corr(c(1, 1, 1), c(0.9))),
  run_case("coverage-long-double", c("coverage", "boundary", "fp"),
           paste("0.5, 0.45 - 2^-53, then four 2^-55 and one 2^-56: R's cumsum accumulates in long",
                 "double, and its fourth partial sum, half an ulp below 0.95, rounds to 0.95, so",
                 "n = 4; exact arithmetic needs 6 terms; double accumulation never reaches 0.95"),
           rbind(c(0.5, b95 - 2 * u54, e55, e55, e55, e55, 2^-56)),
           Xcorr = block_corr(rep(1, 7), c(0.9))),
  run_case("coverage-levels-0.5", c("coverage"), "coverage 0.5 on a spread row",
           rbind(c(0.05, 0.4, 0.3, 0.15, 0.1)), coverage = 0.5,
           Xcorr = block_corr(rep(1, 5), c(0.9))),
  run_case("coverage-levels-0.9", c("coverage"), "coverage 0.9 on the same row",
           rbind(c(0.05, 0.4, 0.3, 0.15, 0.1)), coverage = 0.9,
           Xcorr = block_corr(rep(1, 5), c(0.9))),
  run_case("coverage-levels-0.99", c("coverage"), "coverage 0.99 on the same row",
           rbind(c(0.05, 0.4, 0.3, 0.15, 0.1)), coverage = 0.99,
           Xcorr = block_corr(rep(1, 5), c(0.9))),
  run_case("singleton", c("coverage"), "one variable carries 0.97: a set of one with purity 1",
           rbind(c(0.01, 0.97, 0.01, 0.01)), Xcorr = block_corr(rep(1, 4), c(0.3))),
  run_case("dedup-equal-sets", c("dedup"),
           "effects 1 and 2 select the same set; dedup keeps effect 1",
           rows_on(6, list(at = 1:2, w = c(0.6, 0.4)), list(at = 1:2, w = c(0.45, 0.55)),
                   list(at = 4:5, w = c(0.5, 0.5))),
           Xcorr = block_corr(c(1, 1, 2, 3, 3, 4), c(0.9, 1, 0.8, 1))),
  run_case("dedup-false", c("dedup"), "as dedup-equal-sets with dedup = FALSE: both are kept",
           rows_on(6, list(at = 1:2, w = c(0.6, 0.4)), list(at = 1:2, w = c(0.45, 0.55)),
                   list(at = 4:5, w = c(0.5, 0.5))),
           Xcorr = block_corr(c(1, 1, 2, 3, 3, 4), c(0.9, 1, 0.8, 1)), dedup = FALSE),
  run_case("dedup-after-filtered", c("dedup", "quirk"),
           paste("effect 1 has V = 0 and is filtered; effect 2 selects the same set and is dropped",
                 "by duplicated() too, so that set vanishes; effect 3 remains"),
           rows_on(6, list(at = 1:2, w = c(0.6, 0.4)), list(at = 1:2, w = c(0.45, 0.55)),
                   list(at = 4:5, w = c(0.5, 0.5))),
           V = c(0, 1, 1), Xcorr = block_corr(c(1, 1, 2, 3, 3, 4), c(0.9, 1, 0.8, 1))),
  run_case("dedup-after-null", c("dedup", "quirk", "null"),
           paste("effect 1's set holds the null column 6 and is excluded; effect 2 repeats it and",
                 "is dropped as a duplicate"),
           rows_on(6, list(at = c(5, 6), w = c(0.5, 0.5)), list(at = c(5, 6), w = c(0.4, 0.6)),
                   list(at = 1:2, w = c(0.5, 0.5))),
           null_index = 6L, Xcorr = block_corr(c(1, 1, 2, 3, 4, 4), c(0.9, 1, 1, 0.9))),
  run_case("dedup-no-purity", c("dedup", "no-purity"),
           "dedup without X or Xcorr: names carry the effect indices",
           rows_on(6, list(at = 1:2, w = c(0.6, 0.4)), list(at = 1:2, w = c(0.45, 0.55)),
                   list(at = 4:5, w = c(0.5, 0.5))), V = c(1, 1, 1e-10)),
  run_case("purity-filter-and-order", c("purity", "order", "tie"),
           paste("sets with min |corr| 0.9, 0.4, 0.95, 0.9: the 0.4 set is dropped and the rest",
                 "ordered 0.95, 0.9 (effect 1), 0.9 (effect 4)"),
           rows_on(8, list(at = 1:2, w = c(0.5, 0.5)), list(at = 3:4, w = c(0.5, 0.5)),
                   list(at = 5:6, w = c(0.5, 0.5)), list(at = 7:8, w = c(0.5, 0.5))),
           Xcorr = block_corr(rep(1:4, each = 2), c(0.9, 0.4, 0.95, 0.9))),
  run_case("purity-median-only", c("purity", "order"),
           "min_abs_corr NULL, median_abs_corr 0.6: filter and order on the median column",
           rows_on(9, list(at = 1:3, w = c(0.4, 0.3, 0.3)), list(at = 4:6, w = c(0.4, 0.3, 0.3)),
                   list(at = 7:9, w = c(0.4, 0.3, 0.3))),
           Xcorr = local({ R <- block_corr(rep(1:3, each = 3), c(0.7, 0.5, 0.8))
                           R[1, 2] <- R[2, 1] <- 0.2; R[7, 8] <- R[8, 7] <- 0.65; R }),
           min_abs_corr = NULL, median_abs_corr = 0.6),
  run_case("purity-min-or-median", c("purity", "message"),
           "both thresholds: a set passes on either (OR), with a hint message",
           rows_on(9, list(at = 1:3, w = c(0.4, 0.3, 0.3)), list(at = 4:6, w = c(0.4, 0.3, 0.3)),
                   list(at = 7:9, w = c(0.4, 0.3, 0.3))),
           Xcorr = local({ R <- block_corr(rep(1:3, each = 3), c(0.7, 0.5, 0.8))
                           R[1, 2] <- R[2, 1] <- 0.2; R[7, 8] <- R[8, 7] <- 0.65; R }),
           min_abs_corr = 0.75, median_abs_corr = 0.6),
  run_case("purity-squared", c("purity"),
           "squared = TRUE: threshold 0.5^2, columns named *.sq.corr",
           rows_on(6, list(at = 1:2, w = c(0.5, 0.5)), list(at = 3:4, w = c(0.5, 0.5)),
                   list(at = 5:6, w = c(0.5, 0.5))),
           Xcorr = block_corr(rep(1:3, each = 2), c(0.6, 0.45, 0.5)), squared = TRUE),
  run_case("purity-threshold-equal", c("purity", "boundary"),
           "min |corr| exactly 0.5 passes: the filter is >=",
           rows_on(4, list(at = 1:2, w = c(0.5, 0.5)), list(at = 3:4, w = c(0.5, 0.5))),
           Xcorr = block_corr(rep(1:2, each = 2), c(0.5, 0.49))),
  run_case("all-impure", c("shape", "purity"),
           "every set fails the purity filter: cs NULL",
           rows_on(4, list(at = 1:2, w = c(0.5, 0.5)), list(at = 3:4, w = c(0.5, 0.5))),
           Xcorr = block_corr(rep(1:2, each = 2), c(0.2, 0.3))),
  run_case("none-included", c("shape"),
           "every V is below 1e-9: the early return with cs NULL",
           rows_on(4, list(at = 1:2, w = c(0.5, 0.5)), list(at = 3:4, w = c(0.5, 0.5))),
           V = c(0, 1e-9), Xcorr = block_corr(rep(1:2, each = 2), c(0.9, 0.9))),
  run_case("v-null", c("shape"),
           "V is NULL: no effect is filtered by V",
           rows_on(4, list(at = 1:2, w = c(0.5, 0.5)), list(at = 3:4, w = c(0.5, 0.5))),
           V = NULL, Xcorr = block_corr(rep(1:2, each = 2), c(0.9, 0.9))),
  run_case("with-X", c("purity", "X"),
           "purity from X through safe_cor rather than Xcorr",
           rows_on(4, list(at = 1:2, w = c(0.5, 0.5)), list(at = 3:4, w = c(0.6, 0.4))),
           X = local({ set.seed(1); z <- matrix(rnorm(40), 10, 4)
                       cbind(z[, 1], z[, 1] + 0.3 * z[, 2], z[, 3], z[, 3] + 2 * z[, 4]) })),
  run_case("pip-dyadic", c("pip"),
           "alpha in multiples of 1/16: every PIP product is exact, so R's PIP equals 1 - prod(1 - alpha)",
           rbind(c(0.5, 0.25, 0.125, 0.125), c(0.0625, 0.5625, 0.25, 0.125),
                 c(0.25, 0.25, 0.25, 0.25)),
           Xcorr = block_corr(rep(1, 4), c(0.9)), pip_exact = TRUE),
  run_case("pip-pruned", c("pip", "prune", "null"),
           "V[2] = 0 drops effect 2 from the PIP and null_index = 4 drops column 4",
           rbind(c(0.5, 0.25, 0.125, 0.125), c(0.0625, 0.5625, 0.25, 0.125),
                 c(0.25, 0.25, 0.25, 0.25)),
           V = c(1, 0, 1), null_index = 4L, Xcorr = block_corr(rep(1, 4), c(0.9)), pip_exact = TRUE)
)

out <- list(
  format = "susie-formal-cs", format_version = 1L,
  generator = "formal/vectors/gen_cs.R",
  f64 = "16 hex digits: the IEEE 754 binary64 bit pattern, most significant byte first",
  indices = "1-based, as in R",
  oracle = golden_oracle_info(),
  cases = cases
)
dir.create("out", showWarnings = FALSE)
jsonlite::write_json(out, "out/cs.json", auto_unbox = TRUE, pretty = TRUE, null = "null",
                     digits = NA)
cat("cs:", length(cases), "cases\n", file = stderr())
