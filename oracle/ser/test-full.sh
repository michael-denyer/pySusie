#!/usr/bin/env bash
# Runs the SER parity test over the full generated corpus (oracle/ser/gen.sh full) inside the
# x86_64 Linux test container. oracle/kernels/test-linux.sh streams only tracked and unignored
# files, and corpus/ is ignored, so this syncs the tree through it, adds corpus/ser, then runs the
# ignored corpus test.
#
#   oracle/ser/test-full.sh
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
[ -d "$root/corpus/ser" ] || { echo "no corpus/ser; run oracle/ser/gen.sh full" >&2; exit 2; }

"$root/oracle/kernels/test-linux.sh" --version || exit 1
COPYFILE_DISABLE=1 tar -C "$root" -cf - corpus/ser \
  | docker exec -i "$container" tar -C /src -xf - || exit 1
docker exec -i -e CARGO_TARGET_DIR=/build/target -w /src "$container" \
  cargo test -p susie-core --release --test ser -- --include-ignored --nocapture
