#!/usr/bin/env bash
# PR2's perf probe: constructor wall time on unmappable_data (1000 by 5000), the oracle's
# susie(X, y, init_only = TRUE) and the port's individual_data_constructor interleaved, one round
# each at a time, in the same amd64 container. Writes <report-dir>/perf.json.
#
#   oracle/constructors/perf.sh <report-dir> [rounds]      (rounds default to 7)
#
# Needs corpus/constructors/ctor-perf (`oracle/constructors/gen.sh full perf`). Under Rosetta both
# sides run emulated, x87 included: development numbers, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/constructors/perf.sh <report-dir> [rounds]" "${2:-7}" "$@"
corpus=${SUSIE_CTOR_CORPUS:-$root/corpus/constructors}
[ -d "$corpus/ctor-perf" ] || { echo "missing $corpus/ctor-perf; run oracle/constructors/gen.sh full perf" >&2; exit 1; }

rust_build bench -p susie-core --bench ctor || exit 1
docker exec "$container" sh -c 'rm -rf /perf && mkdir -p /perf' || exit 1
COPYFILE_DISABLE=1 tar -C "$corpus" -cf - ctor-perf | docker exec -i "$container" tar -C /perf -xf - || exit 1

for i in $(seq 1 "$rounds"); do
  o=$(oracle_r oracle/constructors/perf.R) || exit 1
  r=$(docker exec -w /src -e CARGO_TARGET_DIR=/build/target -e SUSIE_CTOR_CORPUS=/perf "$container" \
        cargo bench -p susie-core --bench ctor -- 1) || exit 1
  keep oracle_seconds "$o"
  keep rust_seconds "$r"
  echo "round $i: oracle $(field oracle_seconds <<<"$o")s, rust $(field rust_seconds <<<"$r")s" >&2
done
summarize oracle rust
judge "fail when the Rust median exceeds the oracle median" "$rust_median <= $oracle_median"
perf_write perf "constructor wall time, unmappable_data 1000 by 5000, seconds" \
  "$sides\"oracle_over_rust\": $(ratio 1 "$oracle_median" "$rust_median"),"
