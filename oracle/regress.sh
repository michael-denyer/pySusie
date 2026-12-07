#!/usr/bin/env bash
# Lane 1 for a PR after PR8: every earlier Rust lane against the locked corpus, one after another
# in the amd64 test container, with one line per lane script at the end.
#
#   oracle/regress.sh <corpus-dir> <report-dir>
#
# <corpus-dir> is what `oracle/run.sh oracle/gen_corpus.R m1 m2a m2b` writes under out/corpus.
# The ctor-* slices come from `oracle/constructors/gen.sh full` (corpus/constructors in the
# checkout, or $SUSIE_CTOR_CORPUS). SUSIE_REGRESS_ROOT names another checkout to test, such as
# a worktree at trunk, whose own lane scripts then run. Each lane's output goes to
# <report-dir>/<lane>.log and its reports to <report-dir>/<lane>/. Exits non-zero when any lane
# fails. On Apple Silicon the container runs under Rosetta: development only, never a verdict.
set -u
set -o pipefail

if [ $# -ne 2 ]; then
  echo "usage: oracle/regress.sh <corpus-dir> <report-dir>" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")/.." && pwd) || exit 1
root=${SUSIE_REGRESS_ROOT:-$here}
corpus=$1
report=$2
export SUSIE_CTOR_CORPUS=${SUSIE_CTOR_CORPUS:-$here/corpus/constructors}
mkdir -p "$report" || exit 1

status=0
: > "$report/summary.txt"
lane() {
  name=$1
  shift
  if "$@" > "$report/$name.log" 2>&1; then
    echo "PASS $name" >> "$report/summary.txt"
  else
    echo "FAIL $name (exit $?)" >> "$report/summary.txt"
    status=1
  fi
}
for name in ibss sumstats univariate m2a m2b; do
  lane "$name" "$root/oracle/$name/lanes.sh" "$corpus" "$report/$name"
done
lane constructors "$root/oracle/constructors/lanes.sh" "$report/constructors"

echo "tree: $(git -C "$root" rev-parse HEAD)" >> "$report/summary.txt"
cat "$report/summary.txt"
exit "$status"
