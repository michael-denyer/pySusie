#!/usr/bin/env bash
# Regenerates PR4's univariate kernel and edge-case fixtures (oracle/univariate/dump.R) from the
# oracle image into tests/fixtures/univariate-kernels/ and tests/fixtures/univariate-extra/, where
# they are committed beside the cases copied from the locked univariate slice.
#
#   oracle/univariate/gen.sh
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
dest=$root/tests/fixtures
work=$(mktemp -d "${TMPDIR:-/tmp}/susie-univariate.XXXXXX") || exit 1
SUSIE_ORACLE_OUT="$work" "$root/oracle/run.sh" oracle/univariate/dump.R out || exit 1
for s in univariate-kernels univariate-extra; do
  [ -d "$work/$s" ] || { echo "no $s in the oracle output" >&2; exit 1; }
  rm -rf "${dest:?}/$s"
  mv "$work/$s" "$dest/" || exit 1
done
echo "wrote univariate-kernels and univariate-extra to $dest" >&2
