#!/usr/bin/env bash
# Test the built wheel under compatibility constraints that the main matrix does not cover:
#   - no-extras: runtime dependency only (no matplotlib / PIL); verifies plotting raises ImportError
#     and all non-plot tests pass.
#   - min-numpy: resolves declared lower-bound numpy>=1.23 (NumPy 1.23.x) on Python 3.10 to catch
#     NumPy 1.x vs 2.x regressions.
#
#   tools/wheel/test-wheel-compat.sh <no-extras|min-numpy> <python-version> [wheel-dir]
set -euo pipefail

if [ $# -lt 2 ] || [ $# -gt 3 ]; then
  echo "usage: tools/wheel/test-wheel-compat.sh <no-extras|min-numpy> <python-version> [wheel-dir]" >&2
  exit 2
fi

mode=$1
py_version=$2
root=$(cd "$(dirname "$0")/../.." && pwd)
wheel_dir=${3:-${SUSIE_WHEEL_OUT:-$root/out/wheels}}

shopt -s nullglob
wheels=("$wheel_dir"/pysusie_v2-*.whl)
shopt -u nullglob
if [ ${#wheels[@]} -ne 1 ]; then
  echo "test-wheel-compat.sh: expected one wheel in $wheel_dir, found ${#wheels[@]}" >&2
  exit 2
fi
wheel=$(cd "$(dirname "${wheels[0]}")" && pwd)/$(basename "${wheels[0]}")

work=$(mktemp -d "${TMPDIR:-/tmp}/susie-wheel-compat.XXXXXX")
trap 'rm -rf "$work"' EXIT

uv venv --python "$py_version" "$work/venv"
py="$work/venv/bin/python"

case "$mode" in
  no-extras)
    uv export --directory "$root" --frozen --no-emit-project --no-dev \
      --format requirements.txt --output-file "$work/runtime-requirements.txt"
    uv pip install --python "$py" --require-hashes --only-binary :all: -r "$work/runtime-requirements.txt"
    uv pip install --python "$py" --no-deps "$wheel"
    uv pip install --python "$py" --only-binary :all: --exclude-newer "7 days" \
      "pytest>=8" "pytest-timeout>=2" "hypothesis>=6"
    (cd "$work" && "$py" -c '
import importlib.util, numpy as np, pysusie
assert importlib.util.find_spec("matplotlib") is None, "matplotlib must not be installed"
rng = np.random.default_rng(0)
X = np.asfortranarray(rng.standard_normal((20, 5)))
y = X[:, 0] * 2.0 + rng.standard_normal(20)
fit = pysusie.susie(X, y, L=2, max_iter=5, seed=1)
assert fit.pip.shape == (5,)
try:
    pysusie.susie_plot(fit)
except ImportError as exc:
    assert "plot" in str(exc).lower(), f"unexpected ImportError message: {exc}"
else:
    raise AssertionError("expected ImportError when matplotlib is not installed")
')
    ;;
  min-numpy)
    uv pip install --python "$py" --resolution lowest-direct --only-binary :all: "$wheel"
    numpy_ver=$("$py" -c 'import numpy; print(numpy.__version__)')
    uv pip install --python "$py" --only-binary :all: --exclude-newer "7 days" \
      "numpy==$numpy_ver" "pytest>=8" "pytest-timeout>=2" "hypothesis>=6.100"
    (cd "$work" && "$py" -c '
import sys, numpy as np, pysusie
print("python", sys.version.split()[0], "numpy", np.__version__, file=sys.stderr)
assert np.__version__.startswith("1.23."), f"expected numpy 1.23.x floor, got {np.__version__}"
rng = np.random.default_rng(0)
X = np.asfortranarray(rng.standard_normal((20, 5)))
y = X[:, 0] * 2.0 + rng.standard_normal(20)
fit = pysusie.susie(X, y, L=2, max_iter=5, seed=1)
assert fit.pip.shape == (5,)
')
    ;;
  *)
    echo "test-wheel-compat.sh: unknown mode '$mode' (expected no-extras or min-numpy)" >&2
    exit 2
    ;;
esac

if [ -z "${SUSIE_PARITY_BIN:-}" ] || [ ! -x "$SUSIE_PARITY_BIN" ]; then
  (cd "$root" && cargo build --locked --release -p parity --target-dir "$work/target")
  export SUSIE_PARITY_BIN="$work/target/release/parity"
fi
(cd "$work" && "$py" -m pytest -p no:cacheprovider --rootdir "$root" \
  --ignore="$root/python/tests/test_plot_and_print.py" "$root/python/tests" -rsP)
