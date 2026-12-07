#!/usr/bin/env bash
# PR9l's perf probe: susie(X[, 1:300], y, L = 10, unmappable_effects = "ash", max_iter = 30) on
# unmappable_data, the oracle (oracle/m3/perf-ash.R) and the installed wheel
# (oracle/m3/perf-ash.py) interleaved, each round a fresh process per side. Writes
# <report-dir>/perf-ash.json.
#
#   oracle/m3/perf-ash.sh <report-dir> [rounds]
#
# Rule: fail when the Python median exceeds the oracle median of the same run, or when the
# Python peak exceeds the oracle's. Under Rosetta the numbers are development numbers.
set -u
set -o pipefail
root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
export SUSIE_RS_CONTAINER=$container
if [ $# -lt 1 ]; then
  echo "usage: oracle/m3/perf-ash.sh <report-dir> [rounds]" >&2
  exit 2
fi
report_dir=$1
rounds=${2:-7}
dump=/lanes-py/perf/ash
mkdir -p "$report_dir" || exit 1

docker exec -w /src "$container" Rscript --vanilla oracle/m3/perf-ash.R dump "$dump" || exit 1

# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"

# One accumulator per side, call and quantity, read through ${!name}; macOS's bash 3.2 has no
# associative arrays.
# shellcheck disable=SC2034
o_susie='' p_susie='' ok_susie='' pk_susie=''
# shellcheck disable=SC2034
niter_susie='' elbo_susie=''
add() { printf -v "$1" '%s %s' "${!1}" "$2"; }
for i in $(seq 1 "$rounds"); do
  # shellcheck disable=SC2043  # one call, in the shape of the other perf probes.
  for call in susie; do
    o=$(docker exec -w /src "$container" Rscript --vanilla oracle/m3/perf-ash.R "$call") || exit 1
    p=$(docker exec -w /tmp "$container" /lanes-py/venv/bin/python /src/oracle/m3/perf-ash.py "$call" "$dump") \
      || exit 1
    os=$(field oracle_seconds <<<"$o") ps=$(field python_seconds <<<"$p")
    [ -n "$os" ] && [ -n "$ps" ] || { echo "round $i $call produced no timing ('$os', '$ps')" >&2; exit 1; }
    # Both sides must report a numeric iteration count and objective, and the same ones.
    if ! perf_matches elbo oracle "$o" python "$p"; then
      printf 'round %s %s: the fits differ\n%s\n%s\n' "$i" "$call" "$o" "$p" >&2
      exit 1
    fi
    echo "round $i $call: oracle ${os}s, python ${ps}s" >&2
    add "o_$call" "$os"
    add "p_$call" "$ps"
    add "ok_$call" "$(field oracle_peak_kb <<<"$o")"
    add "pk_$call" "$(field python_peak_kb <<<"$p")"
    printf -v "niter_$call" '%s' "$(field oracle_niter <<<"$o")"
    printf -v "elbo_$call" '%s' "$(field oracle_elbo <<<"$o")"
  done
done

verdict=pass
entries=()
# shellcheck disable=SC2043  # one call, in the shape of the other perf probes.
for call in susie; do
  o="o_$call" p="p_$call" ok="ok_$call" pk="pk_$call" ni="niter_$call" el="elbo_$call"
  # shellcheck disable=SC2086  # the accumulated values are word lists.
  om=$(median ${!o}) pm=$(median ${!p})
  # shellcheck disable=SC2086
  opk=$(largest ${!ok}) ppk=$(largest ${!pk})
  res=$(awk -v o="$om" -v p="$pm" -v a="$opk" -v b="$ppk" 'BEGIN {print (p <= o && b <= a) ? "pass" : "fail"}')
  [ "$res" = pass ] || verdict=fail
  # shellcheck disable=SC2086
  entries+=("\"$call\": {\"niter\": ${!ni}, \"final_objective\": ${!el}, \"oracle_seconds\": [$(join ${!o})], \"python_seconds\": [$(join ${!p})], \"oracle_median\": $om, \"python_median\": $pm, \"oracle_peak_kb\": $opk, \"python_peak_kb\": $ppk, \"result\": \"$res\"}")
done
out=$report_dir/perf-ash.json
{
  echo "{\"metric\": \"susie(X[, 1:300], y, L = 10, unmappable_effects = ash, max_iter = 30) on unmappable_data: wall seconds of one fit after one untimed fit, and peak resident kB of the process\","
  echo " \"host\": \"$(uname -m) host, linux/amd64 container $container\", \"rounds\": $rounds,"
  echo " $(IFS=,; echo "${entries[*]}"),"
  echo " \"rule\": \"fail when a Python median exceeds its oracle median or a Python peak exceeds the oracle peak\", \"result\": \"$verdict\"}"
} > "$out"
cat "$out"
[ "$verdict" = pass ]
