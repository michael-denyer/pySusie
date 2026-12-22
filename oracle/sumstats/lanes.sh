#!/usr/bin/env bash
# PR4's live lanes 2 to 5 and 8: the locked ss-*, rss-* and ser slices of the milestone 1 corpus.
#
#   oracle/sumstats/lanes.sh <corpus-dir> <report-dir>
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
[ $# -eq 2 ] || { echo "usage: oracle/sumstats/lanes.sh <corpus-dir> <report-dir>" >&2; exit 2; }
# shellcheck source=oracle/lib/slices.sh
. "$root/oracle/lib/slices.sh"
line=$(group_slices m1 pick 'ss-* rss-* ser')
read -ra slices <<< "$line"
exec "$root/oracle/rust-lane.sh" sumstats SUSIE_SUMSTATS_CORPUS SUSIE_IBSS_REPORT sumstats \
  sumstats_corpus_matches_the_oracle "" "" "$1" "$2" "${slices[@]}"
