#!/usr/bin/env bash
# PR2's live lanes 2 to 4, and the perf case's tier A check: every ctor-* slice of the generated
# corpus through the port in the amd64 container, compared case by case with `parity check`.
#
#   oracle/constructors/lanes.sh <report-dir> [slice ...]
#
# Slices default to individual, ss, rss and perf. Needs corpus/constructors from
# `oracle/constructors/gen.sh full` (or $SUSIE_CTOR_CORPUS). Writes <report-dir>/ctor-<slice>.json
# and .log. On Apple Silicon the container runs under Rosetta: development only, never a verdict.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# One container per checkout: oracle/kernels/test-linux.sh replaces the container's /src, so two
# checkouts sharing one container test each other's code.
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
export SUSIE_RS_CONTAINER=$container
corpus=${SUSIE_CTOR_CORPUS:-$root/corpus/constructors}
if [ $# -lt 1 ]; then
  echo "usage: oracle/constructors/lanes.sh <report-dir> [slice ...]" >&2
  exit 2
fi
report_dir=$1
shift
slices=("$@")
[ ${#slices[@]} -eq 0 ] && slices=(individual ss rss perf)
mkdir -p "$report_dir" || exit 1

"$root/oracle/kernels/test-linux.sh" build --release -p parity -p susie-core --bins --examples || exit 1

docker exec "$container" sh -c 'rm -rf /lanes && mkdir -p /lanes/golden /lanes/out' || exit 1
for s in "${slices[@]}"; do
  [ -d "$corpus/ctor-$s" ] || { echo "missing $corpus/ctor-$s; run oracle/constructors/gen.sh full" >&2; exit 1; }
  COPYFILE_DISABLE=1 tar -C "$corpus" -cf - "ctor-$s" \
    | docker exec -i "$container" tar -C /lanes/golden -xf - || exit 1
done

status=0
for s in "${slices[@]}"; do
  docker exec "$container" bash /src/oracle/constructors/lane-inner.sh "/lanes/golden/ctor-$s" /lanes/out || status=1
  docker exec "$container" cat "/lanes/out/ctor-$s.json" > "$report_dir/ctor-$s.json" || status=1
  docker exec "$container" cat "/lanes/out/ctor-$s.log" > "$report_dir/ctor-$s.log" || status=1
done
exit "$status"
