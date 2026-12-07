#!/usr/bin/env bash
# PR4's live lane 6: the locked univariate slice of the milestone 1 corpus.
#
#   oracle/univariate/lanes.sh <corpus-dir> <report-dir>
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
[ $# -eq 2 ] || { echo "usage: oracle/univariate/lanes.sh <corpus-dir> <report-dir>" >&2; exit 2; }
exec "$root/oracle/rust-lane.sh" uni SUSIE_UNI_CORPUS SUSIE_UNI_REPORT univariate \
  univariate_corpus_matches_the_oracle "" univariate "$1" "$2" univariate
