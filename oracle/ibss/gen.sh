#!/usr/bin/env bash
# Regenerates PR3's own golden cases (oracle/ibss/cases/) from the oracle image into
# tests/fixtures/ibss/, where they are committed beside the fixtures copied from the locked corpus.
#
#   oracle/ibss/gen.sh
set -u
set -o pipefail

root=$(cd "$(dirname "$0")/../.." && pwd) || exit 1
dest=$root/tests/fixtures/ibss
work=$(mktemp -d "${TMPDIR:-/tmp}/susie-ibss.XXXXXX") || exit 1
SUSIE_ORACLE_OUT="$work" "$root/oracle/run.sh" oracle/ibss/gen.R || exit 1
mkdir -p "$dest" || exit 1
for s in ibss-track ibss-names ibss-messages ibss-invalid; do
  [ -d "$work/ibss/$s" ] || { echo "no $s in the oracle output" >&2; exit 1; }
  rm -rf "${dest:?}/$s"
  mv "$work/ibss/$s" "$dest/" || exit 1
done
echo "wrote ibss-track, ibss-names, ibss-messages and ibss-invalid to $dest" >&2
