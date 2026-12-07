#!/usr/bin/env bash
# Regenerates kernel golden cases from the oracle image.
#
#   oracle/kernels/gen.sh fixtures [slice ...]   rewrites tests/fixtures/kernels/kernels-<slice>/
#   oracle/kernels/gen.sh full [slice ...]       rewrites corpus/kernels/kernels-<slice>/
#
# Slices default to all of reduce, blas, dnorm, brent and rng. corpus/ is never committed.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
mode=${1:-fixtures}
[ $# -gt 0 ] && shift
case "$mode" in
  fixtures) dest="$root/tests/fixtures/kernels" ;;
  full) dest="$root/corpus/kernels" ;;
  *) echo "usage: oracle/kernels/gen.sh <fixtures|full> [slice ...]" >&2; exit 2 ;;
esac
slices=("$@")
[ ${#slices[@]} -eq 0 ] && slices=(reduce blas dnorm brent rng)

work=$(mktemp -d "${TMPDIR:-/tmp}/susie-kernels.XXXXXX") || exit 1
SUSIE_ORACLE_OUT="$work" "$root/oracle/run.sh" oracle/kernels/gen_kernels.R "$mode" "${slices[@]}" || exit 1
mkdir -p "$dest" || exit 1
for s in "${slices[@]}"; do
  [ -d "$work/kernels-$s" ] || { echo "no kernels-$s in the oracle output" >&2; exit 1; }
  rm -rf "${dest:?}/kernels-$s"
  mv "$work/kernels-$s" "$dest/" || exit 1
done
echo "wrote ${slices[*]} to $dest" >&2
