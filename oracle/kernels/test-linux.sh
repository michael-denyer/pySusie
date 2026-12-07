#!/usr/bin/env bash
# Runs cargo inside the x86_64 Linux oracle image with a Rust toolchain added (Dockerfile here),
# so tests share the oracle's glibc 2.39 libm and its x87 unit. On Apple Silicon the container
# runs under Rosetta: useful for development, never a verdict.
#
#   oracle/kernels/test-linux.sh [cargo args...]     (default: test -p susie-core)
#
# The tracked and untracked-but-unignored files, plus corpus/kernels when present, are streamed
# into a long-lived container named $SUSIE_RS_CONTAINER, whose build directory persists between
# runs. The default name carries the checkout's directory name, because each run replaces the
# container's /src and two checkouts sharing one container would test each other's code.
# SUSIE_STREAM_CORPUS=0 leaves the corpus out, for runs that do not read it. Two checkouts may
# share one container, one run at a time, when each names its own SUSIE_RS_SRC (default /src) and
# SUSIE_RS_TARGET (default /build/target).
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
image=${SUSIE_RS_IMAGE:-susie-rs-x86:dev}
container=${SUSIE_RS_CONTAINER:-susie-rs-x86-$(basename "$root")}
src=${SUSIE_RS_SRC:-/src}
target=${SUSIE_RS_TARGET:-/build/target}

if ! docker image inspect "$image" >/dev/null 2>&1; then
  docker build --platform linux/amd64 -t "$image" - < "$root/oracle/kernels/Dockerfile" >&2 || exit 1
fi
if [ "$(docker inspect -f '{{.State.Running}}' "$container" 2>/dev/null)" != true ]; then
  docker rm -f "$container" >/dev/null 2>&1
  docker run -d --platform linux/amd64 --memory "${SUSIE_RS_MEMORY:-1500m}" --name "$container" "$image" sleep infinity >/dev/null || exit 1
fi

{
  git -C "$root" ls-files -co --exclude-standard
  if [ "${SUSIE_STREAM_CORPUS:-1}" = 1 ] && [ -d "$root/corpus/kernels" ]; then (cd "$root" && find corpus/kernels -type f); fi
} | COPYFILE_DISABLE=1 tar -C "$root" -cf - -T - \
  | docker exec -i -e SRC="$src" "$container" sh -c 'rm -rf "$SRC" && mkdir -p "$SRC" && tar -C "$SRC" -xf -' \
  || exit 1

[ $# -eq 0 ] && set -- test -p susie-core
docker exec -i -e CARGO_TARGET_DIR="$target" -w "$src" "$container" cargo "$@"
