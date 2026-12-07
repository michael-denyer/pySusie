#!/usr/bin/env bash
# Run the macOS arm64 oracle: stock CRAN R 4.5.2 with its default reference BLAS, never vecLib.
#
#   oracle/macos/rref.sh [R arguments...]       for example: -f script.R --args a b
#
# CRAN's installer ships reference BLAS as lib/libRblas.0.dylib, but lib/libRblas.dylib may point
# at vecLib. Without touching the install, this copies libRblas.0.dylib to
# $SUSIE_MACOS_RBLAS_DIR/libRblas.dylib (default /tmp/rblas-ref) and starts bin/exec/R with
# DYLD_LIBRARY_PATH naming that directory. bin/exec/R is started directly because macOS drops
# DYLD_* variables when it starts a protected binary such as /bin/sh, which bin/R is a script for.
# A child R process must therefore start through this script too (SUSIE_RSCRIPT names it).
#
# $SUSIE_MACOS_RLIB (default /tmp/susie-macos-rlib) is put first on R_LIBS; oracle/macos/setup.sh
# fills it. The script stops unless R is 4.5.2 on aarch64-apple-darwin20, the copy is
# byte-identical to libRblas.0.dylib, and extSoftVersion() reports the copy as R's BLAS.
set -u
set -o pipefail

r_home=${SUSIE_MACOS_R_HOME:-/Library/Frameworks/R.framework/Resources}
blas_dir=${SUSIE_MACOS_RBLAS_DIR:-/tmp/rblas-ref}
rlib=${SUSIE_MACOS_RLIB:-/tmp/susie-macos-rlib}
ref="$r_home/lib/libRblas.0.dylib"
copy="$blas_dir/libRblas.dylib"

[ -f "$ref" ] || { echo "rref.sh: no reference BLAS at $ref" >&2; exit 1; }
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
# Two failed hashes are both empty and would compare equal, so the reference's must succeed.
ref_sha=$(sha "$ref") && [ -n "$ref_sha" ] || { echo "rref.sh: cannot hash $ref" >&2; exit 1; }
# A symlink here could point back into the install, and cp would overwrite what it names.
[ -L "$copy" ] && { echo "rref.sh: $copy is a symlink" >&2; exit 1; }
if [ ! -f "$copy" ] || [ "$(sha "$copy")" != "$ref_sha" ]; then
  mkdir -p "$blas_dir" || exit 1
  cp "$ref" "$copy" || exit 1
fi
[ "$(sha "$copy")" = "$ref_sha" ] || { echo "rref.sh: $copy differs from $ref" >&2; exit 1; }

export R_HOME="$r_home"
export DYLD_LIBRARY_PATH="$blas_dir"
export R_LIBS="$rlib"
export SUSIE_RSCRIPT="${BASH_SOURCE[0]}"
# crayon colours susieR's messages when R's output is a terminal or R_CLI_NUM_COLORS asks, and the
# corpus records them; on Linux docker gives R no terminal. NO_COLOR turns colour off as a pipe
# does and leaves the crayon.enabled option, which summary(color = TRUE) sets, in force.
unset R_CLI_NUM_COLORS
export NO_COLOR=1
r="$r_home/bin/exec/R"

export SUSIE_RREF_BLAS
SUSIE_RREF_BLAS=$(realpath "$copy")
# shellcheck disable=SC2016  # R code, not shell.
"$r" --vanilla --no-echo -e '
  b <- normalizePath(extSoftVersion()[["BLAS"]])
  if (b != Sys.getenv("SUSIE_RREF_BLAS")) stop("oracle refuses BLAS ", b, ", expected ", Sys.getenv("SUSIE_RREF_BLAS"))
  if (R.version.string != "R version 4.5.2 (2025-10-31)") stop("oracle needs R 4.5.2, found ", R.version.string)
  if (R.version$platform != "aarch64-apple-darwin20") stop("oracle needs aarch64-apple-darwin20, found ", R.version$platform)
' >&2 || exit 1
exec "$r" --vanilla --no-echo "$@"
