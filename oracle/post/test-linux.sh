#!/usr/bin/env bash
# Runs PR5's corpus tests in the x86_64 Linux test container.
#
#   oracle/post/test-linux.sh [cargo args...]
#     (default: test -p susie-core --release --test post -- --ignored --nocapture)
#
# oracle/kernels/test-linux.sh streams only tracked files and corpus/kernels, and rebuilds /src on
# every run, so this script first copies corpus/post (written by `oracle/post/gen.sh full`) to
# /corpus/post in the same container, then has cargo set SUSIE_POST_CORPUS to it.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
container=${PYSUSIE_CONTAINER:-pysusie-x86-$(basename "$root")}
[ -d "$root/corpus/post" ] || { echo "no corpus/post; run oracle/post/gen.sh full" >&2; exit 2; }

# Starts the container if it is not running.
"$root/oracle/kernels/test-linux.sh" version >/dev/null || exit 1
COPYFILE_DISABLE=1 tar -C "$root/corpus" -cf - post \
  | docker exec -i "$container" sh -c 'rm -rf /corpus && mkdir -p /corpus && tar -C /corpus -xf -' \
  || exit 1

[ $# -eq 0 ] && set -- test -p susie-core --release --test post -- --ignored --nocapture
exec "$root/oracle/kernels/test-linux.sh" --config 'env.SUSIE_POST_CORPUS="/corpus/post"' "$@"
