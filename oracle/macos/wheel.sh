#!/usr/bin/env bash
# Build the macOS arm64 wheel natively and install it, with the test dependencies, into a fresh
# virtual environment. Nothing is downloaded: uv runs offline from its cache.
#
#   oracle/macos/wheel.sh <dist-dir> <venv-dir> [--parity]
#
# oracle/macos/build-env.sh sets the LAPACK compiler, the oracle's GNU Fortran 14.2.0, and the
# linker workaround for Xcode 27's ld-27106 and later linkers.
set -u
set -o pipefail

if [ $# -ne 2 ] && { [ $# -ne 3 ] || [ "$3" != --parity ]; }; then
  echo "usage: oracle/macos/wheel.sh <dist-dir> <venv-dir> [--parity]" >&2
  exit 2
fi
root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
dist=$1
venv=$2
features=()
if [ $# -eq 3 ]; then
  features=(-C maturin.build-args=--features=parity-harness)
fi
[ -e "$venv" ] && { echo "wheel.sh: $venv exists" >&2; exit 2; }

# shellcheck disable=SC1091 # build-env.sh is checked on its own
. "$root/oracle/macos/build-env.sh" || exit 1

(cd "$root" && uv build --offline --wheel --out-dir "$dist" ${features[@]+"${features[@]}"}) >&2 || exit 1
wheel=$(find "$dist" -name 'pysusie_v2-*-macosx_*_arm64.whl' -newer "$root/pyproject.toml" | sort | tail -n 1)
[ -n "$wheel" ] || { echo "wheel.sh: no macOS arm64 wheel in $dist" >&2; exit 1; }
UV_PROJECT_ENVIRONMENT="$venv" uv sync --project "$root" --offline --frozen \
  --python "$(cat "$root/.python-version")" --no-install-project --no-default-groups \
  --group test >&2 || exit 1
uv pip install --offline --python "$venv/bin/python" --no-deps "$wheel" >&2 || exit 1
"$venv/bin/python" -c '
import sys
from pysusie import _core
assert _core.TIER_A_PLATFORM
assert hasattr(_core, "parity_compare") == (sys.argv[1] == "--parity"), "wrong wheel build"
' "${3:-}" || exit 1
echo "$wheel"
