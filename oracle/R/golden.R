# Writer for golden cases in the format described by docs/golden-format.md (format_version 1).
# Every double, integer and logical goes to its own little-endian binary file. The JSON manifest
# holds the tree structure, shapes, names, attributes, strings, captured messages and traces.

golden_state <- new.env()

# The susieR source tree the oracle installed from: /opt/susieR-src in the Linux image, and the
# tree oracle/macos/setup.sh writes on macOS, which oracle/macos/run.sh names.
oracle_susier_src <- Sys.getenv("SUSIE_SUSIER_SRC", "/opt/susieR-src")

golden_shape <- function(x, dims) {
  I(as.integer(if (is.null(dims)) length(x) else dims))
}

golden_leaf <- function(x, kind, dims, ctx) {
  ctx$n <- ctx$n + 1L
  file <- sprintf("v%04d.%s", ctx$n, kind)
  con <- file(file.path(ctx$dir, file), "wb")
  on.exit(close(con))
  if (kind == "f64") {
    writeBin(as.double(as.vector(x)), con, size = 8L, endian = "little")
  } else {
    writeBin(as.integer(as.vector(x)), con, size = 4L, endian = "little")
  }
  list(kind = kind, shape = golden_shape(x, dims), file = file)
}

golden_encode <- function(x, ctx) {
  attrs <- attributes(x)
  dims <- attrs$dim
  attrs$dim <- NULL
  if (is.null(x)) {
    node <- list(kind = "null")
  } else if (is.list(x)) {
    nms <- names(x)
    attrs$names <- NULL
    node <- list(kind = "list", items = lapply(unname(as.list(x)), golden_encode, ctx = ctx))
    if (!is.null(nms)) node$names <- I(nms)
  } else if (is.double(x)) {
    node <- golden_leaf(x, "f64", dims, ctx)
  } else if (is.integer(x)) {
    node <- golden_leaf(x, "i32", dims, ctx)
  } else if (is.logical(x)) {
    node <- golden_leaf(x, "lgl", dims, ctx)
  } else if (is.character(x)) {
    node <- list(kind = "str", shape = golden_shape(x, dims),
                 values = lapply(as.vector(x), function(s) if (is.na(s)) NULL else s))
  } else {
    stop("golden: unsupported type ", typeof(x))
  }
  if (length(attrs)) {
    node$attrs <- list(kind = "list", names = I(names(attrs)),
                       items = lapply(unname(attrs), golden_encode, ctx = ctx))
  }
  node
}

golden_oracle_info <- function() {
  pkgs <- c("susieR", "Matrix", "matrixStats", "mixsqp", "Rfast", "reshape", "crayon", "cpp11armadillo")
  sha_file <- file.path(oracle_susier_src, "SHA")
  list(
    r_version = R.version.string,
    platform = R.version$platform,
    sizeof_longdouble = .Machine$sizeof.longdouble,
    blas = extSoftVersion()[["BLAS"]],
    lapack = La_library(),
    glibc = if (nzchar(Sys.which("ldd")))
      tryCatch(system("ldd --version", intern = TRUE)[1], error = function(e) NULL),
    susier_sha = if (file.exists(sha_file)) readLines(sha_file, n = 1L) else NULL,
    repos = unname(getOption("repos")[1]),
    rng_kind = I(RNGkind()),
    packages = lapply(setNames(pkgs, pkgs), function(p) as.character(utils::packageVersion(p)))
  )
}

# Records one entry per single_effect_update() call: iteration, effect index and that effect's state.
.susie_golden_trace_hook <- function(model, l) {
  st <- golden_state$trace
  if (l == 1L) st$iter <- st$iter + 1L
  st$records[[length(st$records) + 1L]] <- list(
    iter = st$iter, l = as.integer(l),
    fields = list(alpha = model$alpha[l, ], mu = model$mu[l, ], mu2 = model$mu2[l, ],
                  V = model$V[l], lbf = model$lbf[l], KL = model$KL[l], sigma2 = model$sigma2)
  )
}

# The output node for a call that raised an R error: the condition's message, with its class
# vector (for example c("simpleError", "error", "condition")) as the class attribute. A fit never
# has class "error", so this stays readable as format version 1.
golden_error <- function(e) {
  structure(list(message = conditionMessage(e)), class = class(e))
}

# Evaluates expr, capturing messages and warnings in order and, when trace = TRUE,
# the per-effect state after every single_effect_update() call inside susieR.
# With catch_errors = TRUE an error becomes the value (see golden_error), and the messages
# raised before it are kept.
golden_capture <- function(expr, trace = FALSE, catch_errors = FALSE) {
  messages <- list()
  golden_state$trace <- new.env()
  golden_state$trace$iter <- 0L
  golden_state$trace$records <- list()
  if (trace) {
    ns <- asNamespace("susieR")
    suppressMessages(trace("single_effect_update", where = ns, print = FALSE,
                           exit = quote(.GlobalEnv$.susie_golden_trace_hook(returnValue(), l))))
    on.exit(suppressMessages(untrace("single_effect_update", where = ns)), add = TRUE)
  }
  assign(".susie_golden_trace_hook", .susie_golden_trace_hook, envir = .GlobalEnv)
  value <- withCallingHandlers(
    if (catch_errors) tryCatch(expr, error = golden_error) else expr,
    message = function(m) {
      # susieR's verbose log prints the R process's memory, which depends on what the process
      # ran before the case, so the figure would change a lock between generations.
      text <- gsub("[0-9]+\\.[0-9]+ GB", "<memory> GB", conditionMessage(m))
      messages[[length(messages) + 1L]] <<- list(class = "message", text = text)
      invokeRestart("muffleMessage")
    },
    warning = function(w) {
      messages[[length(messages) + 1L]] <<- list(class = "warning", text = conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  list(value = value, messages = messages, trace = golden_state$trace$records)
}

# oracle_extra adds keys to the manifest's free-form `oracle` object, such as the corpus's
# `oracle_hash`. The committed fixture passes none.
write_golden_case <- function(dir, case_id, call, inputs, output,
                              messages = list(), trace = list(), seed = NULL,
                              oracle_extra = NULL) {
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  ctx <- new.env()
  ctx$dir <- dir
  ctx$n <- 0L
  manifest <- list(
    format = "susie-golden",
    format_version = 1L,
    case_id = case_id,
    call = call,
    seed = seed,
    oracle = c(golden_oracle_info(), oracle_extra),
    inputs = golden_encode(inputs, ctx),
    output = golden_encode(output, ctx),
    messages = messages,
    trace = lapply(trace, function(r) list(iter = r$iter, l = r$l, fields = golden_encode(r$fields, ctx)))
  )
  jsonlite::write_json(manifest, file.path(dir, "manifest.json"),
                       auto_unbox = TRUE, pretty = TRUE, null = "null", digits = NA)
  invisible(dir)
}
