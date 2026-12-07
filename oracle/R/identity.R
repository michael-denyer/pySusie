# The oracle's identity: the lines oracle/oracle.lock pins and the check that refuses drift.
#
# Checked lines describe the running container: R, platform, BLAS and LAPACK, glibc, compiler flags,
# the p3m snapshot, the susieR commit, every package version on susieR's dependency path, and the
# SHA-256 of libR, the BLAS and LAPACK libraries, every package shared library, and every system
# library those load. Lines starting with '#' are provenance (the host-side image ID) and are not
# checked, because a cold rebuild gives a new image ID even when every checked line is unchanged.

oracle_lock_file <- "oracle/oracle.lock"
oracle_named_libs <- c("stats", "susieR", "matrixStats", "Rfast", "Matrix", "mixsqp")

oracle_sha256_text <- function(lines) {
  f <- tempfile()
  on.exit(unlink(f))
  writeLines(lines, f, useBytes = TRUE)
  unname(tools::sha256sum(f))
}

# Rscript --vanilla skips Rprofile.site, where the image pins its p3m snapshot, so read it there.
oracle_repos <- function() {
  old <- options(repos = NULL, download.file.method = NULL, HTTPUserAgent = NULL)
  on.exit(options(old))
  sys.source(file.path(R.home("etc"), "Rprofile.site"), envir = new.env())
  unname(getOption("repos")[["CRAN"]])
}

oracle_config <- function(var) {
  paste(system2(file.path(R.home("bin"), "R"), c("CMD", "config", var), stdout = TRUE), collapse = " ")
}

oracle_os <- function() {
  rel <- readLines("/etc/os-release")
  sub('^PRETTY_NAME="?([^"]*)"?$', "\\1", grep("^PRETTY_NAME=", rel, value = TRUE))
}

# Resolved paths of every shared object ldd reports for `paths`, the dynamic loader included.
oracle_ldd_closure <- function(paths) {
  out <- unlist(lapply(paths, function(p) system2("ldd", p, stdout = TRUE)))
  deps <- sub("^.*=> (/[^ ]+) .*$", "\\1", grep("=> /", out, value = TRUE))
  loader <- sub("^\\s*(/[^ ]+) .*$", "\\1", grep("^\\s*/", out, value = TRUE))
  unique(normalizePath(c(deps, loader)))
}

oracle_packages <- function() {
  db <- utils::installed.packages()
  deps <- tools::package_dependencies("susieR", db = db, recursive = TRUE,
                                      which = c("Depends", "Imports", "LinkingTo"))[[1]]
  sort(unique(c("susieR", "jsonlite", deps)), method = "radix")
}

oracle_identity <- function() {
  pkgs <- oracle_packages()
  for (p in pkgs) loadNamespace(p)
  sha_file <- "/opt/susieR-src/SHA"
  # La_library() loads R's LAPACK module, so these lines come before the DLL list is read; the
  # module is also named explicitly, so the list is the same however often this runs.
  settings <- c(
    paste("r_version", R.version.string),
    paste("platform", R.version$platform),
    paste("os", oracle_os()),
    paste("sizeof_longdouble", .Machine$sizeof.longdouble),
    paste("glibc", system2("ldd", "--version", stdout = TRUE)[1]),
    paste("blas", extSoftVersion()[["BLAS"]]),
    paste("lapack", La_library()),
    paste("lapack_version", La_version()),
    paste("rng_kind", paste(RNGkind(), collapse = " ")),
    paste("cflags", oracle_config("CFLAGS")),
    paste("cxxflags", oracle_config("CXXFLAGS")),
    paste("fflags", oracle_config("FFLAGS")),
    paste("repos", oracle_repos()),
    paste("susier_sha", readLines(sha_file, n = 1L))
  )
  dlls <- getLoadedDLLs()
  dll_paths <- Filter(function(p) startsWith(p, "/"), vapply(dlls, function(d) d[["path"]], ""))
  missing <- setdiff(oracle_named_libs, names(dll_paths))
  if (length(missing)) stop("oracle: expected shared libraries are not loaded: ", toString(missing))
  core <- normalizePath(c(file.path(R.home("lib"), "libR.so"),
                          file.path(R.home("modules"), "lapack.so"),
                          "/usr/lib/x86_64-linux-gnu/libblas.so.3",
                          "/usr/lib/x86_64-linux-gnu/liblapack.so.3"))
  objects <- unique(c(core, normalizePath(unname(dll_paths))))
  objects <- sort(unique(c(objects, oracle_ldd_closure(objects))), method = "radix")
  c(
    settings,
    paste("package", pkgs, vapply(pkgs, function(p) utils::packageDescription(p, fields = "Version"), "")),
    paste("cpp11armadillo_libs", if (dir.exists(system.file("libs", package = "cpp11armadillo")))
      "compiled" else "none (header-only)"),
    paste("sha256", unname(tools::sha256sum(objects)), objects)
  )
}

# CPU features that select glibc libm code paths, recorded as provenance only: the corpus is
# generated on one host and compared on another, and a lock line would fail on every runner type.
oracle_cpu_flags <- function() {
  flags <- grep("^flags", readLines("/proc/cpuinfo"), value = TRUE)
  have <- if (length(flags)) strsplit(sub("^flags\\s*:\\s*", "", flags[1]), " ")[[1]] else character()
  wanted <- c("sse4_1", "sse4_2", "avx", "avx2", "fma", "avx512f")
  paste(c(intersect(wanted, have), paste0("no-", setdiff(wanted, have))), collapse = " ")
}

# The checked lines plus their hash, which corpus case manifests record as `oracle_hash`.
oracle_checked_lines <- function() {
  lines <- oracle_identity()
  c(lines, paste("oracle_hash", oracle_sha256_text(lines)))
}

oracle_lock_text <- function(checked) {
  image_id <- Sys.getenv("SUSIE_ORACLE_IMAGE_ID", "unknown (not passed by oracle/run.sh)")
  c("# susie-rs oracle lock. Regenerate with: oracle/run.sh oracle/manifest.R --write",
    "# Lines starting with '#' are provenance and are not checked.",
    paste("# image_id", image_id),
    paste("# cpu_flags", oracle_cpu_flags()),
    checked)
}

# Stops when the running container differs from oracle/oracle.lock in any checked line.
# Returns the oracle hash.
oracle_check_lock <- function(checked = oracle_checked_lines(), lock = oracle_lock_file) {
  if (!file.exists(lock)) stop("oracle: ", lock, " is missing; run oracle/run.sh oracle/manifest.R --write")
  pinned <- readLines(lock)
  pinned <- pinned[nzchar(pinned) & !startsWith(pinned, "#")]
  if (!identical(pinned, checked)) {
    message("oracle drift against ", lock, ":")
    for (l in setdiff(pinned, checked)) message("- ", l)
    for (l in setdiff(checked, pinned)) message("+ ", l)
    if (!length(setdiff(pinned, checked)) && !length(setdiff(checked, pinned)))
      message("(same lines in a different order)")
    stop("oracle: the running container does not match ", lock)
  }
  sub("^oracle_hash ", "", checked[length(checked)])
}

# The macOS arm64 oracle (PR10) replaces the functions above that read Linux system files.
if (Sys.info()[["sysname"]] == "Darwin") source("oracle/macos/identity.R")
