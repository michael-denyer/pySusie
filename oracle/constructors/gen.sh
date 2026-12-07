#!/usr/bin/env bash
# Regenerates constructor golden cases from the oracle image.
#
#   oracle/constructors/gen.sh fixtures [slice ...]   rewrites tests/fixtures/constructors/ctor-<slice>/
#   oracle/constructors/gen.sh full [slice ...]       rewrites corpus/constructors/ctor-<slice>/
#
# Slices default to individual, ss, rss and, in full mode, perf. corpus/ is never committed.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
mode=${1:-fixtures}
[ $# -gt 0 ] && shift
case "$mode" in
  fixtures) dest="$root/tests/fixtures/constructors"; default=(individual ss rss) ;;
  full) dest="$root/corpus/constructors"; default=(individual ss rss perf) ;;
  *) echo "usage: oracle/constructors/gen.sh <fixtures|full> [slice ...]" >&2; exit 2 ;;
esac
slices=("$@")
[ ${#slices[@]} -eq 0 ] && slices=("${default[@]}")

work=$(mktemp -d "${TMPDIR:-/tmp}/susie-ctor.XXXXXX") || exit 1
SUSIE_ORACLE_OUT="$work" "$root/oracle/run.sh" oracle/constructors/gen.R "$mode" "${slices[@]}" || exit 1
mkdir -p "$dest" || exit 1
for s in "${slices[@]}"; do
  [ -d "$work/ctor-$s" ] || { echo "no ctor-$s in the oracle output" >&2; exit 1; }
  rm -rf "${dest:?}/ctor-$s"
  mv "$work/ctor-$s" "$dest/" || exit 1
  echo "ctor-$s: $(find "$dest/ctor-$s" -name manifest.json | wc -l | tr -d ' ') cases" >&2
done
rm -rf "${work:?}"
echo "wrote ${slices[*]} to $dest" >&2
