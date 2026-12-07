#!/usr/bin/env bash
# Run every Kani harness of one package and check the verified count.
#
#   tools/lint/scripts/run-kani.sh parity
#
# `cargo kani` exits 0 when no harness fails, including when harnesses were deleted. So the script
# reads Kani's summary line and fails unless every harness verified and at least one ran. It also
# fails when a harness leaves a `kani::cover!` unsatisfied. When tools/lint/kani-expected.txt has a
# `<package> <harnesses> <covers>` line, the verified harnesses and the satisfied covers must equal
# it, so removing a proof or a cover is a visible change to that file. A package with no line only
# prints a notice. KANI_EXPECTED names another pin file.
set -u
set -o pipefail

package=${1:-}
[[ $package =~ ^[A-Za-z0-9_-]+$ ]] || {
  echo "usage: run-kani.sh <package name>" >&2
  exit 2
}

here=$(cd "$(dirname "$0")" && pwd) || exit 1
root=${REPO_ROOT:-$(cd "$here/../../.." && pwd)} || exit 1
expected_file=${KANI_EXPECTED:-$here/../kani-expected.txt}
cd "$root" || exit 1

# `cargo kani` rejects --locked, so the lockfile is checked first.
cargo metadata --locked --format-version 1 > /dev/null || exit 1

log=$(mktemp "${TMPDIR:-/tmp}/run-kani.XXXXXX") || exit 1
trap 'rm -f "$log"' EXIT

echo "+ cargo kani --package $package" >&2
cargo kani --package "$package" 2>&1 | tee "$log"
status=${PIPESTATUS[0]}
if ((status != 0)); then
  echo "run-kani: cargo kani exited with status $status" >&2
  exit "$status"
fi

summary='Complete - ([0-9]+) successfully verified harnesses, ([0-9]+) failures, ([0-9]+) total'
if ! [[ $(grep -E "$summary" "$log" | tail -n 1) =~ $summary ]]; then
  echo "run-kani: no harness summary in the output; $package has no Kani proofs to run" >&2
  exit 1
fi
verified=${BASH_REMATCH[1]}
failures=${BASH_REMATCH[2]}
total=${BASH_REMATCH[3]}
if ((failures != 0 || verified != total || verified == 0)); then
  echo "run-kani: $verified of $total harnesses verified, $failures failed" >&2
  exit 1
fi

# Kani verifies a harness whose `kani::cover!` is unsatisfiable or unreachable, so a harness whose
# inputs no longer reach the path a cover marks would pass. Kani prints " ** N of M cover
# properties satisfied" for each harness with covers, and N must equal M. The pinned total of N
# catches a cover deleted, and these lines vanishing.
covers='^ \*\* [0-9]+ of [0-9]+ cover properties satisfied'
unmet=$(grep -E "$covers" "$log" | awk '$2 != $4')
if [[ -n $unmet ]]; then
  echo "run-kani: a harness left a kani::cover! unsatisfied:" >&2
  echo "$unmet" >&2
  exit 1
fi
satisfied=$(grep -E "$covers" "$log" | awk '{ n += $2 } END { print n + 0 }')

pin=$(awk -v p="$package" '
  $1 == p {
    if (++matches > 1 || NF != 3 || $2 !~ /^[0-9]+$/ || $3 !~ /^[0-9]+$/) {
      print "run-kani: invalid or duplicate pin for " p " at " FILENAME ":" FNR > "/dev/stderr"
      exit 1
    }
    print $2, $3
  }
' "$expected_file") || exit 1
if [[ -z $pin ]]; then
  echo "::notice::$package verified $verified harnesses with $satisfied covers; add '$package $verified $satisfied' to tools/lint/kani-expected.txt to pin them."
elif [[ $pin != "$verified $satisfied" ]]; then
  read -r expected expected_covers <<< "$pin"
  echo "run-kani: $package verified $verified harnesses with $satisfied covers, tools/lint/kani-expected.txt expects $expected harnesses with $expected_covers covers." >&2
  echo "run-kani: if a proof or a cover was added or removed on purpose, update that file in the same change." >&2
  exit 1
fi
echo "run-kani: $package verified $verified of $total harnesses, $satisfied covers satisfied" >&2
