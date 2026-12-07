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
# One container per checkout; see oracle/constructors/lanes.sh.
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
export SUSIE_RS_CONTAINER=$container
corpus=${SUSIE_CTOR_CORPUS:-$root/corpus/constructors}
if [ $# -lt 1 ]; then
  echo "usage: oracle/constructors/perf.sh <report-dir> [rounds]" >&2
  exit 2
fi
report_dir=$1
rounds=${2:-7}
mkdir -p "$report_dir" || exit 1
[ -d "$corpus/ctor-perf" ] || { echo "missing $corpus/ctor-perf; run oracle/constructors/gen.sh full perf" >&2; exit 1; }

"$root/oracle/kernels/test-linux.sh" bench -p susie-core --bench ctor --no-run || exit 1
docker exec "$container" sh -c 'rm -rf /perf && mkdir -p /perf' || exit 1
COPYFILE_DISABLE=1 tar -C "$corpus" -cf - ctor-perf | docker exec -i "$container" tar -C /perf -xf - || exit 1

oracle=()
rust=()
for i in $(seq 1 "$rounds"); do
  o=$(docker exec -w /src "$container" Rscript --vanilla oracle/constructors/perf.R | awk '/^oracle_seconds/ {print $2}')
  r=$(docker exec -w /src -e CARGO_TARGET_DIR=/build/target -e SUSIE_CTOR_CORPUS=/perf "$container" \
        cargo bench -p susie-core --bench ctor -- 1 | awk '/^rust_seconds/ {print $2}')
  [ -n "$o" ] && [ -n "$r" ] || { echo "round $i produced no timing (oracle '$o', rust '$r')" >&2; exit 1; }
  echo "round $i: oracle ${o}s, rust ${r}s" >&2
  oracle+=("$o")
  rust+=("$r")
done

median() { printf '%s\n' "$@" | sort -g | awk '{a[NR] = $1} END {print (NR % 2) ? a[(NR + 1) / 2] : (a[NR / 2] + a[NR / 2 + 1]) / 2}'; }
join() { local IFS=,; echo "$*"; }
om=$(median "${oracle[@]}")
rm_=$(median "${rust[@]}")
verdict=$(awk -v o="$om" -v r="$rm_" 'BEGIN {print (r <= o) ? "pass" : "fail"}')
ratio=$(awk -v o="$om" -v r="$rm_" 'BEGIN {printf "%.1f", o / r}')
cat > "$report_dir/perf.json" <<EOF
{"metric": "constructor wall time, unmappable_data 1000 by 5000, seconds",
 "host": "$(uname -m) host, linux/amd64 container $container",
 "rounds": $rounds,
 "oracle_seconds": [$(join "${oracle[@]}")],
 "rust_seconds": [$(join "${rust[@]}")],
 "oracle_median": $om, "rust_median": $rm_, "oracle_over_rust": $ratio,
 "rule": "fail when the Rust median exceeds the oracle median", "result": "$verdict"}
EOF
cat "$report_dir/perf.json"
[ "$verdict" = pass ]
