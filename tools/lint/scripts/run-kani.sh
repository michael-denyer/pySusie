#!/usr/bin/env bash
# Run the Kani harnesses of one package, or only the ones named, and check what they verified.
#
#   tools/lint/scripts/run-kani.sh parity
#   tools/lint/scripts/run-kani.sh parity node::proofs::classify_matches_r_definitions
#
# `cargo kani` exits 0 when no harness fails, including when harnesses were deleted. So the script
# reads Kani's summary line and fails unless every harness verified and at least one ran. It also
# fails when a harness leaves a `kani::cover!` unsatisfied. It prints a
# `<package> <harness> <covers> <seconds>` line for each harness that ran, and fails when
# tools/lint/kani-expected.txt lists other harnesses or other covers, so removing a proof or a cover
# is a visible change to that file. KANI_EXPECTED names another such file.
#
# CI names each job's harnesses from that file, so one missing from it would never run. With names,
# the script first fails unless the file lists exactly the harnesses that Kani finds in the package.
set -u
set -o pipefail

package=${1:-}
[[ $package =~ ^[A-Za-z0-9_-]+$ ]] || {
  echo "usage: run-kani.sh <package name> [<harness path>...]" >&2
  exit 2
}
shift

here=$(cd "$(dirname "$0")" && pwd) || exit 1
root=${REPO_ROOT:-$(cd "$here/../../.." && pwd)} || exit 1
expected_file=${KANI_EXPECTED:-$here/../kani-expected.txt}
cd "$root" || exit 1

# `cargo kani` rejects --locked, so the lockfile is checked first.
cargo metadata --locked --format-version 1 > /dev/null || exit 1

log=$(mktemp "${TMPDIR:-/tmp}/run-kani.XXXXXX") || exit 1
trap 'rm -f "$log"' EXIT

if (($#)); then
  # Kani lists the package it runs in and writes kani-list.json there. It does not read
  # `stubbing = true` from the package's Cargo.toml.
  echo "+ cargo kani list -Z stubbing --format json, in crates/$package" >&2
  (cd "crates/$package" && cargo kani list -Z stubbing --format json && mv kani-list.json "$log") || exit 1
  found=$(jq -r '(."standard-harnesses", ."contract-harnesses")[][]' "$log" | sort) || exit 1
  pinned=$(awk -v package="$package" '$1 == package { print $2 }' "$expected_file" | sort) || exit 1
  if ! diff <(echo "$pinned") <(echo "$found") >&2; then
    echo "run-kani: tools/lint/kani-expected.txt has the harnesses marked <, and Kani finds the ones marked >." >&2
    exit 1
  fi
fi

kani=(cargo kani --package "$package" ${1:+--exact} "${@/#/--harness=}")
echo "+ ${kani[*]}" >&2
"${kani[@]}" 2>&1 | tee "$log"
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
# properties satisfied" for each harness with covers, and N must equal M. The pinned N catches a
# cover deleted, and these lines vanishing.
unmet=$(grep -E '^ \*\* [0-9]+ of [0-9]+ cover properties satisfied' "$log" | awk '$2 != $4')
if [[ -n $unmet ]]; then
  echo "run-kani: a harness left a kani::cover! unsatisfied:" >&2
  echo "$unmet" >&2
  exit 1
fi

ran=$(awk -v package="$package" '
  /^Checking harness / { harness = substr($3, 1, length($3) - 3); covers = 0 }
  /^ \*\* [0-9]+ of [0-9]+ cover properties satisfied/ { covers = $2 }
  /^Verification Time: / { print package, harness, covers, int($3 + 1) }
' "$log" | sort)
echo "run-kani: $package verified $verified of $total harnesses:" >&2
echo "$ran"

expected=$(awk -v package="$package" -v named=" $* " '
  $1 == package && (named == "  " || index(named, " " $2 " ")) { print $1, $2, $3 }
' "$expected_file" | sort) || exit 1
if ! diff <(echo "$expected") <(cut -d ' ' -f 1-3 <<< "$ran") >&2; then
  echo "run-kani: tools/lint/kani-expected.txt has the lines marked <, and this run gave the ones marked >." >&2
  echo "run-kani: if a proof or a cover was added or removed on purpose, update that file in the same change." >&2
  exit 1
fi
