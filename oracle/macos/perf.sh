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

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"
perf_args "oracle/macos/perf.sh <venv> <report-dir> [rounds]" "${3:-7}" "${@:2}"
venv=$1
dump=$report_dir/sim5000
host="$(uname -m) $(sw_vers -productVersion), native"
# timed <side> <command>...: the command's output, with the peak that time -l saw in place of the
# NA that both scripts print where there is no /proc.
timed() {
  local log=$report_dir/$1-time.txt output peak
  output=$(/usr/bin/time -l "${@:2}" 2> "$log") || return 1
  peak=$(awk '/maximum resident set size/ {printf "%.0f", $1 / 1024}' "$log")
  echo "${output/$1_peak_kb NA/$1_peak_kb $peak}"
}

(cd "$root" && oracle/macos/rref.sh -f oracle/sumstats/perf.R --args sim5000 "$dump") >&2 || exit 1
oracle_peak_kb='' python_peak_kb=''
for i in $(seq 1 "$rounds"); do
  o=$(timed oracle "$root/oracle/macos/rref.sh" -f "$root/oracle/sumstats/perf.R" --args sim5000) || exit 1
  p=$(cd /tmp && timed python "$venv/bin/python" "$root/oracle/python/perf.py" "$dump") || exit 1
  perf_round "round $i" elbo oracle "$o" python "$p"
done
summarize oracle python
judge_pair
# shellcheck disable=SC2086  # the kept values are words.
perf_write perf-sim5000 \
  "susie_rss(z, R, n, L = 10) on sim5000 (p = 5000): $one_fit from /usr/bin/time -l" \
  "$(work niter=niter final_elbo=elbo)$sides
 \"oracle_round_peaks_kb\": [$(join $oracle_peak_kb)], \"python_round_peaks_kb\": [$(join $python_peak_kb)],"
