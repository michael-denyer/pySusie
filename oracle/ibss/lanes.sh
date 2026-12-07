#!/usr/bin/env bash
# PR3's live lanes 2 to 6: the five locked ind-* slices of the milestone 1 corpus.
#
#   oracle/ibss/lanes.sh <corpus-dir> <report-dir>
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
[ $# -eq 2 ] || { echo "usage: oracle/ibss/lanes.sh <corpus-dir> <report-dir>" >&2; exit 2; }
exec "$root/oracle/rust-lane.sh" ibss SUSIE_IND_CORPUS SUSIE_IBSS_REPORT ibss \
  ibss_corpus_matches_the_oracle "" "" "$1" "$2" \
  ind-datasets ind-priors ind-options ind-trace ind-edge
