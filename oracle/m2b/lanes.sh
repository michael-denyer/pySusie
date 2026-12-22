#!/usr/bin/env bash
# PR8's Rust lanes against the generated milestone 2b slices: eigen-gate, rss-lambda,
# diagnostics and mismatch.
#
#   oracle/m2b/lanes.sh <corpus-dir> <report-dir> [slice ...]
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
[ $# -ge 2 ] || { echo "usage: oracle/m2b/lanes.sh <corpus-dir> <report-dir> [slice ...]" >&2; exit 2; }
corpus=$1 report_dir=$2
shift 2
slices=("$@")
if [ ${#slices[@]} -eq 0 ]; then
  # shellcheck source=oracle/lib/slices.sh
  . "$root/oracle/lib/slices.sh"
  line=$(group_slices m2b)
  read -ra slices <<< "$line"
fi
exec "$root/oracle/rust-lane.sh" m2b SUSIE_M2B_CORPUS SUSIE_IBSS_REPORT m2b \
  m2b_corpus_matches_the_oracle SUSIE_M2B_SLICES "" "$corpus" "$report_dir" "${slices[@]}"
