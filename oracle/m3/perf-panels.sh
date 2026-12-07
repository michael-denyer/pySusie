#!/usr/bin/env bash
# PR9j's perf probe: the rss_mismatch vignette's multi-panel call susie_rss(z = mp$z, R = mp$R,
# n = mp$n), the oracle (oracle/m3/perf-panels.R) and the installed wheel
# (oracle/m3/perf-panels.py) interleaved, each round a fresh process per side. Writes
# <report-dir>/perf-panels.json.
#
#   oracle/m3/perf-panels.sh <report-dir> [rounds]
#
# Rule: fail when the Python median exceeds the oracle median of the same run, or when the
# Python peak exceeds the oracle's. Under Rosetta the numbers are development numbers.
set -u
set -o pipefail
root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
export SUSIE_RS_CONTAINER=$container
if [ $# -lt 1 ]; then
  echo "usage: oracle/m3/perf-panels.sh <report-dir> [rounds]" >&2
  exit 2
fi
report_dir=$1
rounds=${2:-7}
dump=/lanes-py/perf/panels
mkdir -p "$report_dir" || exit 1
docker exec -w /src "$container" Rscript --vanilla oracle/m3/perf-panels.R dump "$dump" || exit 1

# shellcheck source=oracle/lib/perf-common.sh
. "$root/oracle/lib/perf-common.sh"

os_all=() ps_all=() ok_all=() pk_all=()
niter='' elbo='' omega=''
for i in $(seq 1 "$rounds"); do
  o=$(docker exec -w /src "$container" Rscript --vanilla oracle/m3/perf-panels.R fit) || exit 1
  p=$(docker exec -w /tmp "$container" /lanes-py/venv/bin/python /src/oracle/m3/perf-panels.py "$dump") \
    || exit 1
  os=$(field oracle_seconds <<<"$o") ps=$(field python_seconds <<<"$p")
  [ -n "$os" ] && [ -n "$ps" ] || { echo "round $i produced no timing ('$os', '$ps')" >&2; exit 1; }
  # Both sides must report a numeric iteration count, objective and first weight, and the same.
  if ! perf_matches panels oracle "$o" python "$p"; then
    printf 'round %s: the fits differ\n%s\n%s\n' "$i" "$o" "$p" >&2
    exit 1
  fi
  echo "round $i: oracle ${os}s, python ${ps}s" >&2
  os_all+=("$os") ps_all+=("$ps")
  ok_all+=("$(field oracle_peak_kb <<<"$o")") pk_all+=("$(field python_peak_kb <<<"$p")")
  niter=$(field oracle_niter <<<"$o") elbo=$(field oracle_elbo <<<"$o") omega=$(field oracle_omega <<<"$o")
done

om=$(median "${os_all[@]}") pm=$(median "${ps_all[@]}")
opk=$(largest "${ok_all[@]}") ppk=$(largest "${pk_all[@]}")
verdict=$(awk -v o="$om" -v p="$pm" -v a="$opk" -v b="$ppk" 'BEGIN {print (p <= o && b <= a) ? "pass" : "fail"}')
out=$report_dir/perf-panels.json
{
  echo "{\"metric\": \"susie_rss(z = mp\$z, R = mp\$R, n = mp\$n) on rss_mismatch_cases\$multi_panel: wall seconds of one fit after one untimed fit, and peak resident kB of the process\","
  echo " \"host\": \"$(uname -m) host, linux/amd64 container $container\", \"rounds\": $rounds,"
  echo " \"niter\": $niter, \"final_objective\": $elbo, \"omega_1\": $omega,"
  echo " \"oracle_seconds\": [$(join "${os_all[@]}")], \"python_seconds\": [$(join "${ps_all[@]}")],"
  echo " \"oracle_median\": $om, \"python_median\": $pm, \"oracle_peak_kb\": $opk, \"python_peak_kb\": $ppk,"
  echo " \"rule\": \"fail when the Python median exceeds the oracle median or the Python peak exceeds the oracle peak\", \"result\": \"$verdict\"}"
} > "$out"
cat "$out"
[ "$verdict" = pass ]
