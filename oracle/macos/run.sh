#!/usr/bin/env bash
# Run an R script from this repository on the macOS arm64 oracle, as oracle/run.sh does on Linux.
#
#   oracle/macos/run.sh <script.R relative to the repo root> [args...]
#
# The repository's oracle/ and tests/fixtures/ trees are copied into a fresh working directory, the
# script runs there through oracle/macos/rref.sh, and whatever it writes under out/ is copied to
# $SUSIE_ORACLE_OUT (default: <repo>/out). SUSIE_SUSIER_SRC names the susieR source tree that the
# case builders read datafiles and tests from (default: $SUSIE_MACOS_RLIB/../susieR-src).
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
out_dir=${SUSIE_ORACLE_OUT:-$root/out}
rlib=${SUSIE_MACOS_RLIB:-/tmp/susie-macos-rlib}
export SUSIE_SUSIER_SRC=${SUSIE_SUSIER_SRC:-$(dirname "$rlib")/susieR-src}

if [ $# -lt 1 ]; then
  echo "usage: oracle/macos/run.sh <script.R> [args...]" >&2
  exit 2
fi
script=$1
shift

work=$(mktemp -d "${TMPDIR:-/tmp}/susie-macos-oracle.XXXXXX") || exit 1
paths=(oracle)
[ -d "$root/tests/fixtures" ] && paths+=(tests/fixtures)
COPYFILE_DISABLE=1 tar -C "$root" -cf - "${paths[@]}" | tar -C "$work" -xf - || exit 1
mkdir -p "$work/out" "$out_dir" || exit 1

(cd "$work" && "$root/oracle/macos/rref.sh" -f "$script" --args "$@") 1>&2
status=$?
tar -C "$work/out" -cf - . | tar -C "$out_dir" -xf - || exit 1
echo "oracle/macos/run.sh: working directory $work" >&2
exit $status
