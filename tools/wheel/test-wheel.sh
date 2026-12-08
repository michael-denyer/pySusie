#!/usr/bin/env bash
# Install the built wheel into a fresh virtual environment for the requested Python version,
# verify its linkage and run python/tests against the installed wheel (never the source tree).
#
#   tools/wheel/test-wheel.sh <python-version> [wheel-dir]
set -euo pipefail

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
  echo "usage: tools/wheel/test-wheel.sh <python-version> [wheel-dir]" >&2
  exit 2
fi

py_version=$1
root=$(cd "$(dirname "$0")/../.." && pwd)
wheel_dir=${2:-${SUSIE_WHEEL_OUT:-$root/out/wheels}}

shopt -s nullglob
wheels=("$wheel_dir"/pysusie_v2-*.whl)
shopt -u nullglob
if [ ${#wheels[@]} -ne 1 ]; then
  echo "test-wheel.sh: expected one wheel in $wheel_dir, found ${#wheels[@]}" >&2
  exit 2
fi
wheel=$(cd "$(dirname "${wheels[0]}")" && pwd)/$(basename "${wheels[0]}")

work=$(mktemp -d "${TMPDIR:-/tmp}/susie-wheel-test.XXXXXX")
trap 'rm -rf "$work"' EXIT

uv export --directory "$root" --frozen --no-emit-project --no-dev --group test \
  --format requirements.txt --output-file "$work/test-requirements.txt"

uv venv --python "$py_version" "$work/venv"
py="$work/venv/bin/python"
uv pip install --python "$py" --require-hashes --only-binary :all: -r "$work/test-requirements.txt"
uv pip install --python "$py" --no-deps "$wheel"

# Run from $work so Python imports the installed wheel and never the checkout's python/pysusie.
so=$(cd "$work" && "$py" -c '
import os, sys, numpy, pysusie._core as core
from importlib.metadata import version
venv = os.path.realpath(sys.prefix)
ext = os.path.realpath(core.__file__)
assert ext.startswith(venv + os.sep), f"loaded extension outside venv: {ext}"
assert core.TIER_A_PLATFORM, "expected TIER_A_PLATFORM on this runner"
assert not any(hasattr(core, name) for name in (
    "_panic_probe", "_max_threads", "_default_options_differ", "parity_compare", "r_kinds",
    "_arma_reset", "_arma_random_order",
)), "a parity-only probe leaked into the release wheel"
print("python", sys.version.split()[0], "numpy", numpy.__version__, "pySusie-v2", version("pySusie-v2"), file=sys.stderr)
print("extension", ext, file=sys.stderr)
print(ext)
')

bash "$root/tools/wheel/check-links.sh" "$so"
# The tests load the production wheel and use the standalone Rust comparator.
if [ -z "${SUSIE_PARITY_BIN:-}" ] || [ ! -x "$SUSIE_PARITY_BIN" ]; then
  (cd "$root" && cargo build --locked --release -p parity --target-dir "$work/target")
  export SUSIE_PARITY_BIN="$work/target/release/parity"
fi
(cd "$work" && "$py" -m pytest -n auto -p no:cacheprovider --rootdir "$root" "$root/python/tests" -rsP)
