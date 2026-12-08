#!/usr/bin/env bash
# Builds the Python wheel inside the amd64 test container (or installs a pre-built wheel passed
# with --wheel <path>) and installs it, with the test tools of uv.lock, into a fresh virtual
# environment at /lanes-py/venv. The lanes and the Python tests then run from that environment, so
# they exercise the installed wheel and share the oracle's glibc 2.39 libm.
#
#   oracle/python/wheel.sh [--wheel <path-to-wheel>]
#
# Without --wheel, the wheel enables the parity-harness feature and is built on Ubuntu 24.04
# (a glibc 2.39 development wheel, not the
# manylinux_2_28 wheel a release ships). With --wheel, the supplied wheel (for example the
# manylinux_2_28 wheel built by tools/wheel/build.sh) is streamed into the container and installed
# into /lanes-py/venv. On Apple Silicon the container runs under Rosetta: development only, never
# a verdict.
set -u
set -o pipefail

wheel_path=""
if [ $# -eq 2 ] && [ "$1" = --wheel ]; then
  wheel_path=$2
  [ -f "$wheel_path" ] || { echo "missing wheel $wheel_path" >&2; exit 2; }
elif [ $# -ne 0 ]; then
  echo "usage: oracle/python/wheel.sh [--wheel <path-to-wheel>]" >&2
  exit 2
fi

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
# One container per checkout: oracle/kernels/test-linux.sh replaces the container's /src.
container=${PYSUSIE_CONTAINER:-pysusie-x86-$(basename "$root")}
export PYSUSIE_CONTAINER=$container

# Starts the container if it is not running and streams the sources into /src.
SUSIE_STREAM_CORPUS=0 "$root/oracle/kernels/test-linux.sh" --version >&2 || exit 1

if [ -n "$wheel_path" ]; then
  wheel_dir=$(cd "$(dirname "$wheel_path")" && pwd) || exit 1
  wheel_name=$(basename "$wheel_path")
  docker exec "$container" sh -c 'rm -rf /lanes-py/dist && mkdir -p /lanes-py/dist' || exit 1
  COPYFILE_DISABLE=1 tar -C "$wheel_dir" -cf - "$wheel_name" \
    | docker exec -i "$container" tar -C /lanes-py/dist -xf - || exit 1
fi

docker exec -i -e CARGO_TARGET_DIR="${PYSUSIE_TARGET:-/build/target}" \
  -e SUSIE_PREBUILT_WHEEL="${wheel_path:+1}" "$container" bash -s <<'EOF'
set -e
set -o pipefail
uv_version=0.13.13
uv_sha256=f5721ccf97321af0b405ca7d615a830a332848e3dfb293bcd93e95c829ab37a9
uv_dir="/opt/uv-$uv_version"
if [ ! -x "$uv_dir/uv" ]; then
  mkdir -p "$uv_dir"
  curl --fail --location --show-error --output /tmp/uv.tar.gz \
    "https://github.com/astral-sh/uv/releases/download/$uv_version/uv-x86_64-unknown-linux-gnu.tar.gz"
  echo "$uv_sha256  /tmp/uv.tar.gz" | sha256sum --check
  tar -xzf /tmp/uv.tar.gz -C "$uv_dir" --strip-components 1
fi
export PATH="$uv_dir:$PATH" UV_LINK_MODE=copy
cd /src
rm -rf /lanes-py/venv
mkdir -p /lanes-py
if [ -z "${SUSIE_PREBUILT_WHEEL:-}" ]; then
  rm -rf /lanes-py/dist
  uv build --wheel -C maturin.build-args=--features=parity-harness --out-dir /lanes-py/dist
else
  # The manylinux wheel has no in-process comparator. Run the same Rust comparator as a tool.
  cargo build --locked --release -p parity
  mkdir -p /lanes-py/bin
  install "$CARGO_TARGET_DIR/release/parity" /lanes-py/bin/parity
fi
uv venv --python "$(cat .python-version)" /lanes-py/venv
uv export --frozen --only-group test --no-emit-project --output-file /lanes-py/test-requirements.txt
uv pip install --python /lanes-py/venv/bin/python \
  --requirement /lanes-py/test-requirements.txt /lanes-py/dist/*.whl
/lanes-py/venv/bin/python -c '
import os
from pysusie import _core
assert hasattr(_core, "parity_compare") == (not os.environ.get("SUSIE_PREBUILT_WHEEL")), "wrong wheel build"
'
ls /lanes-py/dist
EOF
