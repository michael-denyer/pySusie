#!/usr/bin/env bash
# Rust lanes of PR9's split PRs against the generated milestone 3 slices.
#
#   oracle/m3/lanes.sh <corpus-dir> <report-dir> [slice ...]
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
[ $# -ge 2 ] || { echo "usage: oracle/m3/lanes.sh <corpus-dir> <report-dir> [slice ...]" >&2; exit 2; }
corpus=$1 report_dir=$2
shift 2
slices=("$@")
if [ ${#slices[@]} -eq 0 ]; then
  # shellcheck source=oracle/lib/slices.sh
  . "$root/oracle/lib/slices.sh"
  # The *-gaps slices hold only refusals, which the fixture tests check case by case.
  line=$(group_slices m3 drop '*-gaps')
  read -ra slices <<< "$line"
fi
exec "$root/oracle/rust-lane.sh" m3 SUSIE_M3_CORPUS SUSIE_IBSS_REPORT m3 \
  m3_corpus_matches_the_oracle SUSIE_M3_SLICES "" "$corpus" "$report_dir" "${slices[@]}"
