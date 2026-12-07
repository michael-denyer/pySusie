#!/usr/bin/env bash
# Shared runner for the Rust corpus lanes (ibss, sumstats, univariate, m2a, m2b, m3).
#
#   oracle/rust-lane.sh <lane-id> <corpus-env> <report-env> <test-target> <test-fn> \
#     <slices-env> <corpus-subpath> <corpus-dir> <report-dir> <slice ...>
#
# Empty <slices-env> omits the slice-filter env var. Empty <corpus-subpath> points <corpus-env>
# at /lanes-<lane-id>/corpus; a non-empty subpath appends /<subpath> (used by univariate).
set -u
set -o pipefail

if [ $# -lt 10 ]; then
  echo "usage: oracle/rust-lane.sh <lane-id> <corpus-env> <report-env> <test-target> <test-fn> <slices-env> <corpus-subpath> <corpus-dir> <report-dir> <slice ...>" >&2
  exit 2
fi

lane_id=$1
corpus_env=$2
report_env=$3
test_target=$4
test_fn=$5
slices_env=$6
corpus_subpath=$7
corpus=$8
report_dir=$9
shift 9
slices=("$@")

root=$(cd "$(dirname "$0")/.." && pwd) || exit 1
# One container per checkout: oracle/kernels/test-linux.sh replaces the container's /src.
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
export SUSIE_RS_CONTAINER=$container

for s in "${slices[@]}"; do
  [ -d "$corpus/$s" ] || { echo "missing $corpus/$s" >&2; exit 2; }
done
mkdir -p "$report_dir" || exit 1

lane_dir=/lanes-$lane_id
corpus_in=$lane_dir/corpus
[ -z "$corpus_subpath" ] || corpus_in=$corpus_in/$corpus_subpath

# Starts the container if it is not running.
SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" --version >&2 || exit 1
COPYFILE_DISABLE=1 tar -C "$corpus" -cf - "${slices[@]}" \
  | docker exec -i "$container" sh -c "rm -rf '$lane_dir' && mkdir -p '$lane_dir/corpus' '$lane_dir/report' && tar -C '$lane_dir/corpus' -xf -" \
  || exit 1

cfg=(
  --config "env.${corpus_env}=\"${corpus_in}\""
  --config "env.${report_env}=\"${lane_dir}/report\""
)
if [ -n "$slices_env" ]; then
  only=$(IFS=,; echo "${slices[*]}")
  cfg+=(--config "env.${slices_env}=\"${only}\"")
fi

SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" \
  "${cfg[@]}" \
  test -p susie-core --release --test "$test_target" -- --include-ignored --nocapture "$test_fn"
status=$?
for s in "${slices[@]}"; do
  docker exec "$container" cat "$lane_dir/report/$s.json" > "$report_dir/$s.json" || status=1
done
exit "$status"
