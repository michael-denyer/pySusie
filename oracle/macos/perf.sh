#!/usr/bin/env bash
# PR10's perf lane on macOS arm64: susie_rss(z, R, n, L = 10) on the sim5000 locus (p = 5000),
# the macOS oracle and the installed wheel interleaved, one process per round and side.
#
#   oracle/macos/perf.sh <venv> <report-dir> [rounds]
#
# Each side times one fit after one untimed fit (oracle/sumstats/perf.R, oracle/python/perf.py),
# and /usr/bin/time -l gives each process's peak resident memory. Fails when the Python median
# exceeds the oracle median or the Python peak exceeds the oracle peak, or when the two sides'
# iteration count or final ELBO differ.
set -u
set -o pipefail

if [ $# -lt 2 ]; then
  echo "usage: oracle/macos/perf.sh <venv> <report-dir> [rounds]" >&2
  exit 2
fi
root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
venv=$1
report_dir=$2
rounds=${3:-7}
dump=$report_dir/sim5000
mkdir -p "$report_dir" || exit 1
rref() { (cd "$root" && "$root/oracle/macos/rref.sh" "$@"); }

rref -f oracle/sumstats/perf.R --args sim5000 "$dump" >&2 || exit 1

# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
peak() { awk '/maximum resident set size/ {printf "%.0f", $1 / 1024}' "$1"; }
oracle=() python=() opeak=() ppeak=()
for i in $(seq 1 "$rounds"); do
  o=$( { /usr/bin/time -l "$root/oracle/macos/rref.sh" -f "$root/oracle/sumstats/perf.R" --args sim5000 \
           2> "$report_dir/oracle-time.txt"; } ) || exit 1
  p=$( { (cd /tmp && /usr/bin/time -l "$venv/bin/python" "$root/oracle/python/perf.py" "$dump") \
           2> "$report_dir/python-time.txt"; } ) || exit 1
  os=$(field oracle_seconds <<<"$o") ps=$(field python_seconds <<<"$p")
  [ -n "$os" ] && [ -n "$ps" ] || { echo "round $i produced no timing ('$os', '$ps')" >&2; exit 1; }
  perf_matches elbo oracle "$o" python "$p" || { printf 'round %s: the fits differ\n%s\n%s\n' "$i" "$o" "$p" >&2; exit 1; }
  oracle+=("$os") python+=("$ps")
  opeak+=("$(peak "$report_dir/oracle-time.txt")") ppeak+=("$(peak "$report_dir/python-time.txt")")
  echo "round $i: oracle ${os}s, python ${ps}s" >&2
done

om=$(median "${oracle[@]}") pm=$(median "${python[@]}")
op=$(largest "${opeak[@]}") pp=$(largest "${ppeak[@]}")
verdict=$(awk -v o="$om" -v p="$pm" -v a="$op" -v b="$pp" 'BEGIN {print (p <= o && b <= a) ? "pass" : "fail"}')
cat > "$report_dir/perf-sim5000.json" <<EOF
{"metric": "susie_rss(z, R, n, L = 10) on sim5000 (p = 5000): wall seconds of one fit after one untimed fit, and peak resident kB of the process from /usr/bin/time -l",
 "host": "$(uname -m) $(sw_vers -productVersion), native",
 "rounds": $rounds, "niter": $(field oracle_niter <<<"$o"), "final_elbo": $(field oracle_elbo <<<"$o"),
 "oracle_seconds": [$(join "${oracle[@]}")], "python_seconds": [$(join "${python[@]}")],
 "oracle_median": $om, "python_median": $pm,
 "oracle_peak_kb": [$(join "${opeak[@]}")], "python_peak_kb": [$(join "${ppeak[@]}")],
 "oracle_peak_max_kb": $op, "python_peak_max_kb": $pp,
 "rule": "fail when the Python median exceeds the oracle median or the Python peak exceeds the oracle peak",
 "result": "$verdict"}
EOF
cat "$report_dir/perf-sim5000.json"
[ "$verdict" = pass ]
