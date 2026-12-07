#!/usr/bin/env bash
# Build the macOS arm64 oracle's package library without downloading anything.
#
#   oracle/macos/setup.sh <library holding CRAN arm64 binaries> <susieR source tree>
#
# Copies each package oracle/macos/oracle.lock names, susieR aside, that R's own library lacks
# from the first argument into $SUSIE_MACOS_RLIB (default /tmp/susie-macos-rlib), copies the susieR
# source at the commit in oracle/macos/oracle.lock to $SUSIE_SUSIER_SRC (default: susieR-src beside
# the library), and installs susieR from it with the local Apple clang. The source tree must hold a SHA file
# naming the commit, as /opt/susieR-src does in the Linux image. oracle/macos/manifest.R then
# checks the result against oracle/macos/oracle.lock.
set -u
set -o pipefail

if [ $# -ne 2 ]; then
  echo "usage: oracle/macos/setup.sh <library with CRAN binaries> <susieR source tree>" >&2
  exit 2
fi
from=$1
src=$2
root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
r_home=${SUSIE_MACOS_R_HOME:-/Library/Frameworks/R.framework/Resources}
rlib=${SUSIE_MACOS_RLIB:-/tmp/susie-macos-rlib}
dest=${SUSIE_SUSIER_SRC:-$(dirname "$rlib")/susieR-src}
want=$(sed -n 's/^susier_sha //p' "$root/oracle/macos/oracle.lock")

[ -f "$src/SHA" ] || { echo "setup.sh: $src/SHA is missing" >&2; exit 1; }
[ "$(head -n 1 "$src/SHA")" = "$want" ] || { echo "setup.sh: $src is not susieR $want" >&2; exit 1; }
[ -e "$rlib" ] && { echo "setup.sh: $rlib exists; remove it first" >&2; exit 1; }
[ -e "$dest" ] && { echo "setup.sh: $dest exists; remove it first" >&2; exit 1; }

mkdir -p "$rlib" || exit 1
while read -r p; do
  [ "$p" = susieR ] && continue
  if [ -d "$r_home/library/$p" ]; then
    echo "setup.sh: $p is in R's own library" >&2
  else
    [ -f "$from/$p/DESCRIPTION" ] || { echo "setup.sh: no $p in $from" >&2; exit 1; }
    cp -R "$from/$p" "$rlib/$p" || exit 1
  fi
done < <(sed -n 's/^package \([^ ]*\) .*/\1/p' "$root/oracle/macos/oracle.lock")

# The source tree from the Linux image carries that build's objects; build from a clean copy.
mkdir -p "$dest" || exit 1
COPYFILE_DISABLE=1 tar -C "$src" --exclude '*.o' --exclude '*.so' -cf - . | tar -C "$dest" -xf - || exit 1
# Link susieR against the reference BLAS. When lib/libRblas.dylib points at the vecLib variant,
# which re-exports Accelerate, the linker binds susieR.so's ddot_, dgemv_ and dnrm2_ to
# Accelerate itself, and no DYLD_LIBRARY_PATH reaches them at run time. rref.sh makes the copy.
"$root/oracle/macos/rref.sh" -e 'invisible(0)' || exit 1
makevars=$(mktemp "${TMPDIR:-/tmp}/susie-makevars.XXXXXX") || exit 1
# -Wl,-S leaves out the linker's debug map, which names each object by its absolute path and
# mtime, so that susieR.so has the same bytes in any folder and at any time.
printf 'BLAS_LIBS = %s/libRblas.dylib\nLDFLAGS += -Wl,-S\n' \
  "${SUSIE_MACOS_RBLAS_DIR:-/tmp/rblas-ref}" > "$makevars"
R_MAKEVARS_USER="$makevars" R_LIBS="$rlib" "$r_home/bin/R" CMD INSTALL --no-test-load \
  --library="$rlib" "$dest" >&2 || exit 1
if nm -m -u "$rlib/susieR/libs/susieR.so" | grep 'from Accelerate' >&2; then
  echo "setup.sh: susieR.so binds the symbols above to Accelerate, not the reference BLAS" >&2
  exit 1
fi
echo "setup.sh: library $rlib, susieR source $dest" >&2
