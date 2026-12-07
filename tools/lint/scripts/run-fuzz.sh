#!/usr/bin/env bash
# Fuzz one cargo-fuzz target for a bounded time. The nightly workflow runs this once per target, and
# you can run it by hand:
#
#   tools/lint/scripts/run-fuzz.sh crates/susie-core parse_case 60
#
# Starts from <crate>/fuzz/seeds/<target> when it exists. Needs cargo-fuzz and the nightly toolchain
# named by FUZZ_TOOLCHAIN. Exit status is non-zero when the fuzzer finds a crash, and the reproducer
# is under <crate>/fuzz/artifacts/<target>/.
set -u
set -o pipefail

crate=${1:-}
target=${2:-}
seconds=${3:-}
toolchain=${FUZZ_TOOLCHAIN:-nightly-2026-08-21}

usage() {
  echo "usage: run-fuzz.sh <crate dir, e.g. crates/susie-core> <target> <seconds>" >&2
  exit 2
}

# The arguments reach a shell in CI, so they are checked against a strict shape first.
[[ $crate =~ ^crates/[A-Za-z0-9_-]+$ ]] || usage
[[ $target =~ ^[A-Za-z0-9_-]+$ ]] || usage
[[ $seconds =~ ^[0-9]{1,4}$ ]] || usage
((10#$seconds >= 1 && 10#$seconds <= 3600)) || usage

root=${REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)} || exit 1
cd "$root/$crate" || exit 1

# The first corpus directory is the one the fuzzer writes to. A committed seed directory,
# fuzz/seeds/<target>, is read-only input that starts every run from known-good cases.
corpus=fuzz/corpus/$target
seeds=fuzz/seeds/$target
mkdir -p "$corpus"
corpora=("$corpus")
[[ -d $seeds ]] && corpora+=("$seeds")

echo "+ cargo +$toolchain fuzz run $target ${corpora[*]} (${seconds}s) in $crate" >&2
cargo "+$toolchain" fuzz run "$target" "${corpora[@]}" -- "-max_total_time=$seconds" -timeout=60 -rss_limit_mb=2048
