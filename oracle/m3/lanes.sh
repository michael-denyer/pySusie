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
[ ${#slices[@]} -gt 0 ] || slices=(gamma-kernels nig rng-kernels getters2 mixture slot slot-sumstats
  spearman mismatch2 mismatch2-cycle mismatch2-track mismatch2-track-options mismatch2-nig
  mismatch2-refine mismatch2-warm mrash-kernels mrash mrash-rss
  svd lambda-x outcome outcome-coloc outcome-summary chol-pivot solve logsumexp inf inf-ss inf-getters
  inf-mismatch sparse-kernels sparse sparse-options potrf cov2cor
  panels panels-options panels-x panels-mismatch panels-one panels-stage1 panels-errors
  ash ash-archived ash-ss ash-mismatch ash-getters ash-panels)
exec "$root/oracle/rust-lane.sh" m3 SUSIE_M3_CORPUS SUSIE_IBSS_REPORT m3 \
  m3_corpus_matches_the_oracle SUSIE_M3_SLICES "" "$corpus" "$report_dir" "${slices[@]}"
