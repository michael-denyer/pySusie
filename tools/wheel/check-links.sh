#!/usr/bin/env bash
# Check that a built susie_rs._core extension (or wheel holding it) links against no external
# Fortran runtime, LAPACK or BLAS library and leaves no _gfortran_ or xerbla_ symbol undefined.
#
#   tools/wheel/check-links.sh <path-to-_core.so-or-.whl>
set -euo pipefail

if [ $# -ne 1 ]; then
  echo "usage: tools/wheel/check-links.sh <path-to-_core.so-or-.whl>" >&2
  exit 2
fi

target=$1
[ -f "$target" ] || { echo "check-links.sh: missing $target" >&2; exit 2; }

tmp=$(mktemp -d "${TMPDIR:-/tmp}/susie-links.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

if [[ "$target" == *.whl ]]; then
  python3 -c '
import sys, zipfile
from pathlib import Path
wheel, dest = Path(sys.argv[1]), Path(sys.argv[2])
with zipfile.ZipFile(wheel) as zf:
    sos = [n for n in zf.namelist() if n.startswith("susie_rs/_core") and n.endswith(".so")]
    if len(sos) != 1:
        sys.exit(f"expected one _core extension in {wheel}, found {sos}")
    out = dest / Path(sos[0]).name
    out.write_bytes(zf.read(sos[0]))
    print(out)
' "$target" "$tmp" > "$tmp/so-path.txt"
  so=$(cat "$tmp/so-path.txt")
else
  so=$target
fi

echo "$so"
[ -f "$so" ] || { echo "check-links.sh: expected one extension, got $so" >&2; exit 1; }

if [ "$(uname -s)" = Darwin ]; then
  otool -L "$so" > "$tmp/otool.txt"
  tail -n +2 "$tmp/otool.txt" > "$tmp/libs.txt"
  nm -u "$so" > "$tmp/nm.txt"
  lib_pattern='gfortran|quadmath|lapack|blas|Accelerate|vecLib'
else
  ldd "$so" > "$tmp/libs.txt"
  nm -D --undefined-only "$so" > "$tmp/nm.txt"
  lib_pattern='gfortran|quadmath|lapack|blas'
fi

[ -s "$tmp/libs.txt" ] && [ -s "$tmp/nm.txt" ] || { echo "check-links.sh: empty ldd/otool or nm output" >&2; exit 1; }
cat "$tmp/libs.txt"
echo "undefined symbols: $(wc -l < "$tmp/nm.txt")"
echo "of them _gfortran_ or xerbla_, and libraries naming a Fortran runtime, LAPACK or BLAS:"
if grep -E '_gfortran_|xerbla_' "$tmp/nm.txt"; then
  exit 1
fi
if grep -E "$lib_pattern" "$tmp/libs.txt"; then
  exit 1
fi
echo none
