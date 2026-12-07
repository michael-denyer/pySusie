#!/usr/bin/env bash
# Run an R script from this repository inside the pinned oracle image.
#
#   oracle/run.sh <script.R relative to the repo root> [args...]
#
# The repository's oracle/ and tests/fixtures/ trees are streamed into the container on stdin
# (avoiding host bind-mount quirks in VM-backed Docker setups), the script runs with /work as its working
# directory, and whatever it writes under /work/out/ is copied back to $SUSIE_ORACLE_OUT
# (default: <repo>/out). R's own output goes to stderr. The image's ID is passed in as
# SUSIE_ORACLE_IMAGE_ID, which oracle/manifest.R records as provenance.
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/.." && pwd) || exit 1
image=${SUSIE_ORACLE_IMAGE:-susie-oracle:dev}
out_dir=${SUSIE_ORACLE_OUT:-$root/out}

if [ $# -lt 1 ]; then
  echo "usage: oracle/run.sh <script.R> [args...]" >&2
  exit 2
fi

if ! image_id=$(docker image inspect --format '{{.Id}}' "$image" 2>/dev/null); then
  docker pull --platform linux/amd64 "$image" >&2 || exit 1
  image_id=$(docker image inspect --format '{{.Id}}' "$image") || exit 1
fi

mkdir -p "$out_dir"
paths=(oracle)
[ -d "$root/tests/fixtures" ] && paths+=(tests/fixtures)

# shellcheck disable=SC2016  # $0 and $@ expand inside the container shell.
COPYFILE_DISABLE=1 tar -C "$root" -cf - "${paths[@]}" \
  | docker run --rm -i --platform linux/amd64 --memory "${SUSIE_ORACLE_MEMORY:-1500m}" \
      -e SUSIE_ORACLE_IMAGE_ID="$image_id" "$image" sh -c '
      set -e
      cd /work && tar -xf - 2>/dev/null
      Rscript --vanilla -e "b <- extSoftVersion()[[\"BLAS\"]]; if (!grepl(\"/blas/libblas\", b)) stop(\"oracle refuses non-reference BLAS: \", b)" 1>&2
      mkdir -p out
      Rscript --vanilla "$0" "$@" 1>&2
      tar -C /work/out -cf - .
    ' "$@" \
  | tar -C "$out_dir" -xf -
