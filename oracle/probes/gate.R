# What the gen.R scripts of the LAPACK gates share: how they write and hash their dumps, and how
# they run susieR's vignettes and test files, so that a traced function sees the inputs susieR
# passes to it. A script sources this file from the root of the checkout.
susier_src <- "/opt/susieR-src"

wb <- function(x, path) writeBin(as.double(x), path, size = 8, endian = "little")
md5_bits <- function(A) {
  f <- tempfile()
  wb(c(dim(A), A), f)
  h <- unname(tools::md5sum(f))
  unlink(f)
  h
}
# Hashes the length before the values of each argument, so its hashes differ from md5_bits'.
md5_of <- function(...) {
  f <- tempfile()
  con <- file(f, "wb")
  for (x in list(...)) writeBin(as.double(c(length(x), x)), con, size = 8, endian = "little")
  close(con)
  h <- unname(tools::md5sum(f))
  unlink(f)
  h
}
one_line <- function(s) gsub("[\t\n]", " ", s)
quiet <- function(expr) suppressWarnings(suppressMessages(tryCatch(expr, error = function(e) conditionMessage(e))))

# Runs a vignette's chunks, minus the knitr setup chunk, and returns a line per chunk with its
# result. knitr is not in the image, so its table printer becomes kable(), which returns its first
# argument.
run_vignette <- function(name) {
  rmd <- readLines(file.path(susier_src, "vignettes", name))
  starts <- grep("^```\\{r", rmd); ends <- grep("^```\\s*$", rmd)
  vig <- new.env(parent = globalenv())
  vig$kable <- function(x, ...) x
  log <- character()
  for (s in starts) {
    e <- min(ends[ends > s])
    chunk_head <- rmd[s]; code <- gsub("knitr::kable(", "kable(", rmd[(s + 1):(e - 1)], fixed = TRUE)
    if (grepl("eval\\s*=\\s*FALSE|\\{r setup", chunk_head)) next
    r <- tryCatch({ suppressWarnings(suppressMessages(eval(parse(text = code), envir = vig))); "ok" },
                  error = function(err) paste("error:", conditionMessage(err)))
    log <- c(log, paste(chunk_head, r, sep = "\t"))
  }
  graphics.off()
  log
}

# A stand-in for testthat, which is not in the image. Every expectation forces its arguments, so
# the calls inside expect_*() still run; failures and skips are only counted, in .status.
shim <- new.env(parent = asNamespace("susieR"))
local(envir = shim, {
  .status <- character()
  skip <- function(...) stop(structure(class = c("skip", "error", "condition"), list(message = "skip", call = NULL)))
  skip_if <- function(condition, ...) if (isTRUE(condition)) skip()
  skip_if_not <- function(condition, ...) if (!isTRUE(condition)) skip()
  skip_if_not_installed <- function(pkg, ...) if (!requireNamespace(pkg, quietly = TRUE)) skip()
  skip_on_cran <- skip_on_ci <- skip_on_os <- local_edition <- context <- function(...) invisible()
  test_path <- function(...) file.path("/opt/susieR-src/tests/testthat", ...)
  # The eigen and svd manifests name the caller of a traced function, which is force() here.
  test_that <- function(desc, code) {
    r <- tryCatch({ suppressWarnings(suppressMessages(force(code))); "ok" },
                  skip = function(e) "skip", error = function(e) "error")
    .status <<- c(.status, r)
  }
  forcing <- function(object, ...) {
    tryCatch(suppressWarnings(suppressMessages(list(object, ...))), error = function(e) NULL)
    invisible(TRUE)
  }
  for (nm in c("equal", "identical", "equivalent", "true", "false", "error", "warning", "message",
               "no_error", "no_warning", "no_message", "silent", "length", "type", "s3_class", "s4_class",
               "named", "lt", "gt", "lte", "gte", "null", "match", "setequal", "output", "vector", "is",
               "contains", "in", "all_equal", "condition", "no_condition", "snapshot", "mapequal",
               "true_or_false", "invisible", "visible", "shape", "failure", "success", "reference"))
    assign(paste0("expect_", nm), forcing)
})
load_test_helpers <- function() {
  for (h in list.files(file.path(susier_src, "tests/testthat"), "^helper.*\\.R$", full.names = TRUE))
    tryCatch(sys.source(h, envir = shim), error = function(e) NULL)
}

# Runs one of susieR's test files. Returns "ok" or the error that stopped the file, and the number
# of its tests that were ok, were skipped or failed.
run_test_file <- function(name) {
  before <- length(shim$.status)
  result <- tryCatch({
    sys.source(file.path(susier_src, "tests/testthat", name), envir = new.env(parent = shim))
    "ok"
  }, error = function(e) paste("error:", conditionMessage(e)))
  list(result = result, tests = table(factor(tail(shim$.status, length(shim$.status) - before), c("ok", "skip", "error"))))
}
