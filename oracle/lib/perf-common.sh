# shellcheck shell=bash
# The steps of the timing drivers oracle/**/perf*.sh. A driver sets `root`, sources this file,
# calls perf_args, and then runs its rounds: a fresh process per side, the sides interleaved.
#
# keep collects a value per round as one string of words in a variable named after the field,
# since the bash 3.2 of macOS has no associative arrays. A driver that times several calls sets
# `store` to a prefix for those names, as in `store=susie_ perf_round ...`.

field() { awk -v k="$1" '$1 == k {print $2}'; }
perf_matches() { python3 "${BASH_SOURCE[0]%/*}/perf-compare.py" "$@"; }
median() { printf '%s\n' "$@" | sort -g | awk '{a[NR] = $1} END {print (NR % 2) ? a[(NR + 1) / 2] : (a[NR / 2] + a[NR / 2 + 1]) / 2}'; }
largest() { printf '%s\n' "$@" | sort -g | tail -1; }
join() { local IFS=,; echo "$*"; }
# ratio <digits> <numerator> <denominator>
ratio() { awk -v d="$1" -v a="$2" -v b="$3" 'BEGIN {printf "%." d "f", a / b}'; }

# summarize fills these.
oracle_median='' oracle_peak='' python_median='' python_peak='' rust_median='' rust_peak=''
# shellcheck disable=SC2034  # for the drivers' metrics.
one_fit='wall seconds of one fit after one untimed fit, and peak resident kB of the process'

# perf_args <usage> <rounds> <report-dir and any other argument of the driver>...
perf_args() {
  if [ $# -lt 3 ]; then
    echo "usage: $1" >&2
    exit 2
  fi
  rounds=$2 report_dir=$3
  case $rounds in
    '' | *[!0-9]* | 0) echo "rounds must be a positive integer, got '$rounds'" >&2; exit 2 ;;
  esac
  export PYSUSIE_CONTAINER=${PYSUSIE_CONTAINER:-pysusie-x86-$(basename "$root")}
  container=$PYSUSIE_CONTAINER
  host="$(uname -m) host, linux/amd64 container $container"
  mkdir -p "$report_dir" || exit 1
}

# What runs in the container. Scripts are named from the root of the checkout.
oracle_r() { docker exec -w /src "$container" Rscript --vanilla "$@"; }
wheel_py() { docker exec -w /tmp "$container" /lanes-py/venv/bin/python "/src/$1" "${@:2}"; }
# rust_build <cargo arguments>...: compiles a bench or a test, so that no round does.
rust_build() { SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" "$@" --no-run >&2; }
# rust_bench <bench> [docker exec options]...
rust_bench() {
  docker exec -w /src -e CARGO_TARGET_DIR=/build/target "${@:2}" "$container" \
    cargo bench -p susie-core --bench "$1"
}

# keep <field> <output>: keeps the number that a round printed under this name.
keep() {
  local name=${store:-}$1 value
  value=$(field "$1" <<<"$2")
  if ! [[ $value =~ ^[0-9.]+(e[-+]?[0-9]+)?$ ]]; then
    printf 'a round printed no number for %s:\n%s\n' "$1" "$2" >&2
    exit 1
  fi
  printf -v "$name" '%s %s' "${!name:-}" "$value"
}

# perf_round <label> <kind> <side> <its output> [<side> <its output>]...
# Stops when perf-compare.py finds that the sides did different work, since their times would not
# compare. Otherwise keeps each side's <side>_seconds and <side>_peak_kb.
perf_round() {
  local label=$1 kind=$2 times=''
  shift 2
  if ! perf_matches "$kind" "$@"; then
    echo "$label: the results differ" >&2
    printf '%s\n' "$@" >&2
    exit 1
  fi
  while [ $# -gt 0 ]; do
    keep "$1_seconds" "$2"
    keep "$1_peak_kb" "$2"
    printf -v "${store:-}$1_last" '%s' "$2"
    times+=", $1 $(field "$1_seconds" <<<"$2")s $(field "$1_peak_kb" <<<"$2") kB"
    shift 2
  done
  echo "$label: ${times#, }" >&2
}

# perf_pair <script> <kind> <dump>: the rounds of a driver whose <script>.R writes its inputs to
# the dump when it is given one and times a fit when it is not, against <script>.py.
perf_pair() {
  local i o p
  oracle_r "$1.R" "$3" >&2 || exit 1
  for i in $(seq 1 "$rounds"); do
    o=$(oracle_r "$1.R") || exit 1
    p=$(wheel_py "$1.py" "$3") || exit 1
    perf_round "round $i" "$2" oracle "$o" python "$p"
  done
}

# work <name in the report>=<name printed>...: the oracle's results in its last round, as JSON
# fields.
work() {
  local pair last=${store:-}oracle_last
  for pair in "$@"; do
    printf '"%s": %s, ' "${pair%%=*}" "$(field "oracle_${pair#*=}" <<<"${!last}")"
  done
}

# summarize <side>...: sets <side>_median, <side>_peak when peaks were kept, and `sides`, the JSON
# fields that report them.
summarize() {
  local side seconds peaks result
  sides=''
  for side in "$@"; do
    seconds=${store:-}${side}_seconds peaks=${store:-}${side}_peak_kb
    # shellcheck disable=SC2086  # the kept values are words.
    result=$(median ${!seconds})
    printf -v "${side}_median" '%s' "$result"
    # shellcheck disable=SC2086
    sides+="\"${side}_seconds\": [$(join ${!seconds})], \"${side}_median\": $result, "
    [ -n "${!peaks:-}" ] || continue
    # shellcheck disable=SC2086
    result=$(largest ${!peaks})
    printf -v "${side}_peak" '%s' "$result"
    sides+="\"${side}_peak_kb\": $result, "
  done
}

# judge <rule> <awk condition> [awk options]...: sets `rule`, and `verdict` to pass or fail.
judge() {
  rule=$1
  verdict=$(awk -v oracle_median="$oracle_median" -v oracle_peak="$oracle_peak" \
    -v python_median="$python_median" -v python_peak="$python_peak" \
    -v rust_median="$rust_median" -v rust_peak="$rust_peak" "${@:3}" \
    "BEGIN {print ($2) ? \"pass\" : \"fail\"}")
}
judge_pair() {
  judge "fail when the Python median exceeds the oracle median or the Python peak exceeds the oracle peak" \
    'python_median <= oracle_median && python_peak <= oracle_peak'
}

# perf_write <name> <metric> <JSON fields, each with its comma>: writes <report-dir>/<name>.json,
# prints it, and has the verdict as its status.
perf_write() {
  local out=$report_dir/$1.json
  cat > "$out" <<JSON
{"metric": "$2",
 "host": "$host",
 "rounds": $rounds,
 $3
 "rule": "$rule", "result": "$verdict"}
JSON
  cat "$out"
  [ "$verdict" = pass ]
}
