#!/usr/bin/env bash
# PR5's perf probe: susie_get_cs with X on unmappable_data, seven rounds on each side.
#
#   oracle/post/perf.sh oracle [out-dir]   runs oracle/post/perf.R; out-dir defaults to <repo>/out
#   oracle/post/perf.sh rust [out-dir]     runs the Rust side on out-dir/post-perf/unmappable
#
# The oracle side runs perf.R through oracle/post/run-capped.sh and prints its timings to stderr.
# The Rust side copies the case into the test container ($PYSUSIE_CONTAINER, as
# oracle/kernels/test-linux.sh names it) and runs `post_perf_get_cs`, which prints both medians
# and checks its sets against the oracle's.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
side=${1:-}
out_dir=${2:-$root/out}

case "$side" in
  oracle)
    SUSIE_ORACLE_OUT="$out_dir" exec "$root/oracle/post/run-capped.sh" oracle/post/perf.R
    ;;
  rust)
    container=${PYSUSIE_CONTAINER:-pysusie-x86-$(basename "$root")}
    [ -d "$out_dir/post-perf/unmappable" ] || { echo "no $out_dir/post-perf/unmappable; run the oracle side" >&2; exit 2; }
    # Starts the container if it is not running.
    "$root/oracle/kernels/test-linux.sh" version >/dev/null || exit 1
    COPYFILE_DISABLE=1 tar -C "$out_dir" -cf - post-perf \
      | docker exec -i "$container" sh -c 'rm -rf /perf && mkdir -p /perf && tar -C /perf -xf -' \
      || exit 1
    exec "$root/oracle/kernels/test-linux.sh" --config 'env.SUSIE_POST_PERF="/perf/post-perf/unmappable"' \
      test -p susie-core --release --test post -- --ignored --nocapture post_perf
    ;;
  *)
    echo "usage: oracle/post/perf.sh <oracle|rust> [out-dir]" >&2
    exit 2
    ;;
esac
