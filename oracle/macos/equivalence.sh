#!/usr/bin/env bash
# Base-against-head equivalence on macOS arm64, for a change that should alter no output: run
# the corpus at a base worktree, then check a head worktree against it bit for bit, under each
# oracle profile named.
#
#   oracle/macos/equivalence.sh write <base-worktree> <out-dir> <profile>=<corpus-dir> ...
#   oracle/macos/equivalence.sh compare <head-worktree> <out-dir> <profile>=<corpus-dir> ...
#
# <profile> is binary64, for the Linux corpus tools/reproduce.sh makes, or host, for the macOS
# corpus oracle/macos/run.sh oracle/gen_corpus.R makes. Each <corpus-dir> holds one directory
# per slice. For each profile, write runs crates/susie-core/tests/loop_equivalence.rs, which
# dumps every case's inputs, output, messages and any trace to <out-dir>/<profile>/base, and
# crates/susie-core/tests/loop_passes.rs, which writes the pass counts to
# <out-dir>/<profile>/passes-base.txt. compare runs the first against those dumps and the
# second into passes-head.txt, then diffs the pass counts. One write serves any number of
# compares. LOOP_EQ_SLICES, a comma-separated list of slice names, limits the equivalence run.
# Each mode records the worktree's commit, its count of changed files, the corpus and the slices
# in <out-dir>/<profile>/<mode>.txt, and compare prints the base's.
#
# A worktree older than either test gets a frozen driver that works with its original harness.
# The current test reads the refusal records those earlier drivers wrote. Logs go to
# <out-dir>/<profile>/<mode>-<test>.log. The exit status is 1 when a case
# differs, a pass count differs, a dump is missing, or a test fails to build or run.
set -u
set -o pipefail

usage() {
  echo "usage: oracle/macos/equivalence.sh write|compare <worktree> <out-dir>" \
    "<profile>=<corpus-dir> ..." >&2
  exit 2
}
[ $# -ge 4 ] || usage
here=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
mode=$1
wt=$(cd "$2" && pwd) || exit 1
out=$3
shift 3
case $mode in write | compare) ;; *) usage ;; esac
# The tests run in the crate's directory, so every path they read is made absolute.
runs=()
for run in "$@"; do
  case ${run%%=*} in binary64 | host) ;; *) echo "unknown profile in $run" >&2 && exit 2 ;; esac
  corpus=$(cd "${run#*=}" 2> /dev/null && pwd) || { echo "no corpus at ${run#*=}" >&2 && exit 2; }
  runs+=("${run%%=*}=$corpus")
done
set -- "${runs[@]}"
mkdir -p "$out" || exit 1
out=$(cd "$out" && pwd) || exit 1
commit=$(git -C "$wt" rev-parse HEAD) || exit 1
changed=$(git -C "$wt" status --porcelain | wc -l | tr -d ' ')

tests=(loop_equivalence loop_passes)
copied=()
# shellcheck disable=SC2329 # the EXIT trap calls it
cleanup() {
  # bash 3.2 treats an empty array as unset under set -u.
  for t in ${copied[@]+"${copied[@]}"}; do rm -f "$wt/crates/susie-core/tests/$t.rs"; done
}
trap cleanup EXIT
for t in "${tests[@]}"; do
  if [ ! -f "$wt/crates/susie-core/tests/$t.rs" ]; then
    cp "$here/oracle/macos/equivalence-legacy/$t.rs" "$wt/crates/susie-core/tests/$t.rs" || exit 1
    copied+=("$t")
    echo "copied $t.rs into $wt" >&2
  fi
done

# build-env.sh asks rustc for its linker, so it runs in the worktree, under its toolchain pin.
cd "$wt" || exit 1
# shellcheck disable=SC2034 # build-env.sh reads root
root=$wt
# shellcheck disable=SC1091 # build-env.sh is checked on its own
. "$here/oracle/macos/build-env.sh" || exit 1

# Each run must execute its one named test. Cargo accepts a filter matching zero.
cargo_test() {
  python3 "$here/tools/require-tests.py" 1 cargo test -p susie-core --locked --release \
    --test "$1" -- --ignored --exact --nocapture "$1"
}

echo "== $mode at $commit, $changed changed files before any copy" >&2
if [ -n "${LOOP_EQ_SLICES+set}" ]; then
  echo "LOOP_EQ_SLICES=$LOOP_EQ_SLICES limits the equivalence test" >&2
fi
status=0
for run in "$@"; do
  profile=${run%%=*}
  dir=$out/$profile
  mkdir -p "$dir" || exit 1
  export LOOP_EQ_PROFILE=$profile LOOP_EQ_CORPUS=${run#*=}
  if [ "$mode" = write ]; then
    rm -rf "$dir/base" || exit 1
    export LOOP_EQ_OUT=$dir/base LOOP_PASSES_OUT=$dir/passes-base.txt
  else
    if [ ! -d "$dir/base" ] || [ ! -f "$dir/passes-base.txt" ]; then
      echo "$profile: no base dumps in $dir; run write first" >&2
      status=1
      continue
    fi
    export LOOP_EQ_BASE=$dir/base LOOP_PASSES_OUT=$dir/passes-head.txt
    if [ -f "$dir/write.txt" ]; then
      sed "s|^|$profile: base |" "$dir/write.txt" >&2
    else
      echo "$profile: the base records no commit" >&2
    fi
  fi
  printf 'commit %s\nchanged files %s\ncorpus %s\nslices %s\n' "$commit" "$changed" \
    "$LOOP_EQ_CORPUS" "${LOOP_EQ_SLICES-all}" > "$dir/$mode.txt" || exit 1
  cargo_test loop_equivalence > "$dir/$mode-loop_equivalence.log" 2>&1 || status=1
  grep -E '^TOTAL|^  NOT RUN|^  DIFF|^FAIL' "$dir/$mode-loop_equivalence.log" \
    | sed "s|^|$profile: |" >&2
  rm -f "$LOOP_PASSES_OUT" || exit 1
  cargo_test loop_passes > "$dir/$mode-loop_passes.log" 2>&1 || status=1
  grep -E '^TOTAL|^FAIL' "$dir/$mode-loop_passes.log" | sed "s|^|$profile: passes |" >&2
  if [ "$mode" = compare ]; then
    if [ ! -f "$dir/passes-head.txt" ]; then
      echo "$profile: loop_passes wrote no pass counts" >&2
      status=1
    elif ! diff "$dir/passes-base.txt" "$dir/passes-head.txt" > "$dir/passes.diff"; then
      echo "$profile: $(grep -c '^[<>]' "$dir/passes.diff") pass-count lines of base and head" \
        "differ; see $dir/passes.diff" >&2
      status=1
    else
      echo "$profile: pass counts match" >&2
    fi
  fi
  unset LOOP_EQ_OUT LOOP_EQ_BASE
done
echo "== $mode exit $status" >&2
exit "$status"
