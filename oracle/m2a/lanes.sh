#!/usr/bin/env bash
# PR7's Rust lanes against the generated milestone 2a slices: refine, wrappers and trendfilter.
#
#   oracle/m2a/lanes.sh <corpus-dir> <report-dir>
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
[ $# -eq 2 ] || { echo "usage: oracle/m2a/lanes.sh <corpus-dir> <report-dir>" >&2; exit 2; }
# shellcheck source=oracle/lib/slices.sh
. "$root/oracle/lib/slices.sh"
line=$(group_slices m2a)
read -ra slices <<< "$line"
exec "$root/oracle/rust-lane.sh" m2a SUSIE_M2A_CORPUS SUSIE_IBSS_REPORT m2a \
  m2a_corpus_matches_the_oracle "" "" "$1" "$2" "${slices[@]}"
