#!/usr/bin/env bash
# Build the susie-rs sdist and manylinux_2_28 x86_64 wheel in the pinned manylinux image.
#
#   tools/wheel/build.sh
#
# The sources are streamed into the container on stdin and the artifacts come back on stdout,
# avoiding host bind-mount quirks in VM-backed Docker setups. build-in-container.sh installs the toolchain and
# maturin (pinned by hash from uv.lock), builds both artifacts, builds a second wheel from the
# sdist to prove the sdist is complete, and runs check_artifacts.py and auditwheel. Artifacts land
# in $SUSIE_WHEEL_OUT (default: <repo>/out/wheels). Needs Docker and uv.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
image=quay.io/pypa/manylinux_2_28_x86_64@sha256:d086f64cddcace250ef0f0073583c51b8298159303290a730c9f59bd91edfd2c
out_dir=${SUSIE_WHEEL_OUT:-$root/out/wheels}

stage=$(mktemp -d)
trap 'rm -r "$stage"' EXIT
(
  cd "$root"
  git ls-files --cached --others --exclude-standard -- \
    pyproject.toml README.md LICENSE NOTICE licenses rust-toolchain.toml Cargo.toml Cargo.lock crates \
    python/susie_rs \
    tools/wheel/build-in-container.sh tools/wheel/check_artifacts.py tools/wheel/check-links.sh \
    | COPYFILE_DISABLE=1 tar --no-xattrs -cf - -T -
) | tar -xf - -C "$stage"
uv export --directory "$root" --frozen --only-group build --no-emit-project \
  --format requirements.txt --output-file "$stage/build-requirements.txt"

mkdir -p "$out_dir"
rm -f "$out_dir"/*.whl "$out_dir"/*.tar.gz
COPYFILE_DISABLE=1 tar --no-xattrs -cf - -C "$stage" . \
  | docker run --rm -i --platform linux/amd64 --memory 3g "$image" \
    bash -c 'mkdir /src && tar -xf - -C /src && exec bash /src/tools/wheel/build-in-container.sh' \
  | tar -C "$out_dir" -xf -

ls -l "$out_dir"
