#!/usr/bin/env bash
# Build the macOS arm64 oracle's package library without downloading anything.
#
#   oracle/macos/setup.sh <library holding CRAN arm64 binaries> <susieR source tree> <sources>
#
# Copies each package oracle/macos/oracle.lock names, susieR, irlba and mixsqp aside, that R's own
# library lacks from the first argument into $SUSIE_MACOS_RLIB (default /tmp/susie-macos-rlib),
# copies the susieR source at the commit in oracle/macos/oracle.lock to $SUSIE_SUSIER_SRC
# (default: susieR-src beside the library), and installs susieR from it with the local Apple
# clang. The source tree must hold a SHA file naming the commit, as /opt/susieR-src does in the
# Linux image. oracle/macos/manifest.R then checks the result against oracle/macos/oracle.lock.
#
# irlba and mixsqp are built from source to match the Linux oracle: irlba 2.3.7, whose C path
# mixsqp's tsvd takes (CRAN's macOS binary is 2.4.1), and mixsqp against RcppArmadillo
# 15.2.3-1's headers. <sources> holds what each "# source" line of oracle/macos/oracle.lock pins
# by SHA-256: irlba_2.3.7.tar.gz and mixsqp_0.3-54.tar.gz from CRAN, and RcppArmadillo/, the
# DESCRIPTION and include/ of the RcppArmadillo 15.2.3-1 the Linux oracle image installs under
# /usr/local/lib/R/site-library. Both packages take R's flags plus -ffp-contract=off: CRAN's macOS
# binaries come from Apple clang 14, which emits no fused multiply-add, and the local clang fuses
# products in Armadillo's own kernels and in mixsqp's line search unless told not to.
set -u
set -o pipefail

if [ $# -ne 3 ]; then
  echo "usage: oracle/macos/setup.sh <library with CRAN binaries> <susieR source tree> <sources>" >&2
  exit 2
fi
from=$1
src=$2
sources=$3
root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
r_home=${SUSIE_MACOS_R_HOME:-/Library/Frameworks/R.framework/Resources}
rlib=${SUSIE_MACOS_RLIB:-/tmp/susie-macos-rlib}
dest=${SUSIE_SUSIER_SRC:-$(dirname "$rlib")/susieR-src}
blas=${SUSIE_MACOS_RBLAS_DIR:-/tmp/rblas-ref}/libRblas.dylib
lock="$root/oracle/macos/oracle.lock"
want=$(sed -n 's/^susier_sha //p' "$lock")
pins=$(sed -n 's/^# source \([^ ]*\) sha256 \([0-9a-f]\{64\}\)$/\1 \2/p' "$lock")

# The SHA-256 of a file, or of a tree as the list of its files' SHA-256 and paths, sorted by path.
digest() {
  if [ -d "$1" ]; then
    (cd "$1" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256) |
      shasum -a 256 | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

[ -f "$src/SHA" ] || { echo "setup.sh: $src/SHA is missing" >&2; exit 1; }
[ "$(head -n 1 "$src/SHA")" = "$want" ] || { echo "setup.sh: $src is not susieR $want" >&2; exit 1; }
[ "$(printf '%s\n' "$pins" | grep -c .)" -eq 3 ] || { echo "setup.sh: $lock pins no 3 sources" >&2; exit 1; }
while read -r name sha; do
  got=$(digest "$sources/$name") && [ -n "$got" ] || { echo "setup.sh: cannot hash $sources/$name" >&2; exit 1; }
  [ "$got" = "$sha" ] || { echo "setup.sh: $sources/$name has SHA-256 $got, not $sha" >&2; exit 1; }
done <<< "$pins"
[ -e "$rlib" ] && { echo "setup.sh: $rlib exists; remove it first" >&2; exit 1; }
[ -e "$dest" ] && { echo "setup.sh: $dest exists; remove it first" >&2; exit 1; }

mkdir -p "$rlib" || exit 1
while read -r p; do
  case $p in susieR | irlba | mixsqp) continue ;; esac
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
# Link the sources and susieR against the reference BLAS. When lib/libRblas.dylib points at the
# vecLib variant, which re-exports Accelerate, the linker binds susieR.so's ddot_, dgemv_ and
# dnrm2_ to Accelerate itself, and no DYLD_LIBRARY_PATH reaches them at run time. rref.sh makes
# the copy.
"$root/oracle/macos/rref.sh" -e 'invisible(0)' || exit 1
makevars=$(mktemp "${TMPDIR:-/tmp}/susie-makevars.XXXXXX") || exit 1
trap 'rm -rf "$makevars" ${cran_makevars:+"$cran_makevars"} ${headers:+"$headers"}' EXIT
# -Wl,-S leaves out the linker's debug map, which names each object by its absolute path and
# mtime, so that susieR.so has the same bytes in any folder and at any time.
printf 'BLAS_LIBS = %s\nLDFLAGS += -Wl,-S\n' "$blas" > "$makevars"
cran_makevars=$(mktemp "${TMPDIR:-/tmp}/susie-makevars.XXXXXX") || exit 1
printf 'BLAS_LIBS = %s\nLDFLAGS += -Wl,-S\nCFLAGS += -ffp-contract=off\nCXXFLAGS += -ffp-contract=off\n' \
  "$blas" > "$cran_makevars"
# LinkingTo takes the first RcppArmadillo on the library path, so a library holding only the
# 15.2.3-1 headers goes first while the sources build. The oracle's own path never names it.
headers=$(mktemp -d "${TMPDIR:-/tmp}/susie-headers.XXXXXX") || exit 1
cp -R "$sources/RcppArmadillo" "$headers/RcppArmadillo" || exit 1
# The lock pins irlba before mixsqp, which imports it.
while read -r name _; do
  case $name in *.tar.gz) ;; *) continue ;; esac
  R_MAKEVARS_USER="$cran_makevars" R_LIBS="$headers:$rlib" "$r_home/bin/R" CMD INSTALL \
    --no-test-load --library="$rlib" "$sources/$name" >&2 || exit 1
done <<< "$pins"
R_MAKEVARS_USER="$makevars" R_LIBS="$rlib" "$r_home/bin/R" CMD INSTALL --no-test-load \
  --library="$rlib" "$dest" >&2 || exit 1
for p in irlba mixsqp susieR; do
  undefined=$(nm -m -u "$rlib/$p/libs/$p.so") || {
    echo "setup.sh: nm cannot read $p.so" >&2
    exit 1
  }
  if grep 'from Accelerate' <<< "$undefined" >&2; then
    echo "setup.sh: $p.so binds the symbols above to Accelerate, not the reference BLAS" >&2
    exit 1
  fi
done
echo "setup.sh: library $rlib, susieR source $dest" >&2
