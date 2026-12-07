#!/usr/bin/env bash
# Regenerates the single-effect-regression trace cases from the oracle image.
#
#   oracle/ser/gen.sh fixtures    rewrites tests/fixtures/ser/ (committed)
#   oracle/ser/gen.sh full        rewrites corpus/ser/ (never committed)
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
mode=${1:-fixtures}
case "$mode" in
  fixtures) dest="$root/tests/fixtures/ser" ;;
  full) dest="$root/corpus/ser" ;;
  *) echo "usage: oracle/ser/gen.sh <fixtures|full>" >&2; exit 2 ;;
esac

work=$(mktemp -d "${TMPDIR:-/tmp}/susie-ser.XXXXXX") || exit 1
SUSIE_ORACLE_OUT="$work" "$root/oracle/run.sh" oracle/ser/gen_ser.R "$mode" || exit 1
mkdir -p "$dest" || exit 1
for s in ser-susie ser-rss ser-edge; do
  [ -d "$work/$s" ] || { echo "no $s in the oracle output" >&2; exit 1; }
  rm -rf "${dest:?}/$s"
  mv "$work/$s" "$dest/" || exit 1
done
echo "wrote ser-susie, ser-rss and ser-edge to $dest" >&2
