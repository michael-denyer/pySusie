#!/usr/bin/env bash
# oracle/run.sh with the container's memory capped, for PR5's generators and probes.
#
#   oracle/post/run-capped.sh <script.R relative to the repo root> [args...]
#
# Streams oracle/ into the pinned oracle image, runs the script with /work as its working
# directory, and copies /work/out/ back to $SUSIE_ORACLE_OUT (default <repo>/out). The container
# gets $SUSIE_ORACLE_MEMORY (default 1500m), because the image shares its VM with other jobs.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
image=${SUSIE_ORACLE_IMAGE:-susie-oracle:dev}
memory=${SUSIE_ORACLE_MEMORY:-1500m}
out_dir=${SUSIE_ORACLE_OUT:-$root/out}
[ $# -ge 1 ] || { echo "usage: oracle/post/run-capped.sh <script.R> [args...]" >&2; exit 2; }
mkdir -p "$out_dir" || exit 1

# shellcheck disable=SC2016  # $0 and $@ expand inside the container shell.
COPYFILE_DISABLE=1 tar -C "$root" -cf - oracle \
  | docker run --rm -i --memory "$memory" --platform linux/amd64 "$image" sh -c '
      set -e
      cd /work && tar -xf - 2>/dev/null
      Rscript --vanilla -e "b <- extSoftVersion()[[\"BLAS\"]]; if (!grepl(\"/blas/libblas\", b)) stop(\"oracle refuses non-reference BLAS: \", b)" 1>&2
      mkdir -p out
      Rscript --vanilla "$0" "$@" 1>&2
      tar -C /work/out -cf - .
    ' "$@" \
  | tar -C "$out_dir" -xf -
