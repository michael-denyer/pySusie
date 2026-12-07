#!/usr/bin/env bash
# Regenerates PR5's golden cases from the oracle image.
#
#   oracle/post/gen.sh fixtures [slice ...]   rewrites tests/fixtures/post/post-<slice>/
#   oracle/post/gen.sh full [slice ...]       rewrites corpus/post/post-<slice>/
#
# Slices default to all of rfast, pnorm, crafted, fits and sampled. corpus/ is never committed.
# The oracle container runs through oracle/post/run-capped.sh, capped at $SUSIE_ORACLE_MEMORY.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
mode=${1:-fixtures}
[ $# -gt 0 ] && shift
case "$mode" in
  fixtures) dest="$root/tests/fixtures/post" ;;
  full) dest="$root/corpus/post" ;;
  *) echo "usage: oracle/post/gen.sh <fixtures|full> [slice ...]" >&2; exit 2 ;;
esac
slices=("$@")
[ ${#slices[@]} -eq 0 ] && slices=(rfast pnorm crafted fits sampled)

work=$(mktemp -d "${TMPDIR:-/tmp}/susie-post.XXXXXX") || exit 1
SUSIE_ORACLE_OUT="$work" "$root/oracle/post/run-capped.sh" oracle/post/gen_post.R "$mode" "${slices[@]}" || exit 1
mkdir -p "$dest" || exit 1
for s in "${slices[@]}"; do
  [ -d "$work/post-$s" ] || { echo "no post-$s in the oracle output" >&2; exit 1; }
  rm -rf "${dest:?}/post-$s"
  mv "$work/post-$s" "$dest/" || exit 1
done
echo "wrote ${slices[*]} to $dest" >&2
