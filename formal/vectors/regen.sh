#!/usr/bin/env bash
# Regenerate the committed vectors from the pinned oracle image.
#
#   formal/vectors/regen.sh [ibss_control|cs ...]     (default: both)
#
# oracle/run.sh streams only oracle/ and tests/fixtures/ into the container, so each generator's
# text travels as a trailing Rscript argument and a one-line -e expression evaluates it (Rscript
# rejects long -e expressions). Its output lands in a temporary directory and is moved into
# formal/vectors/. Needs Docker and the susie-oracle image; formal/check.sh does not call this.
set -u
set -o pipefail

here=$(cd "$(dirname "$0")" && pwd) || exit 1
root=$(cd "$here/../.." && pwd) || exit 1
targets=("$@")
[ ${#targets[@]} -gt 0 ] || targets=(ibss_control cs)

status=0
for t in "${targets[@]}"; do
  gen="$here/gen_$t.R"
  [ -f "$gen" ] || { echo "regen: no generator $gen" >&2; exit 2; }
  out=$(mktemp -d "${TMPDIR:-/tmp}/formal-vectors.XXXXXX") || exit 1
  # The evaluated text is this directory's committed generator, nothing from outside the repo.
  if SUSIE_ORACLE_OUT="$out" "$root/oracle/run.sh" -e 'eval(parse(text = commandArgs(TRUE)[1]))' \
       "$(cat "$gen")" && [ -f "$out/$t.json" ]; then
    mv "$out/$t.json" "$here/$t.json"
    echo "regen: wrote formal/vectors/$t.json"
  else
    echo "regen: gen_$t.R failed; formal/vectors/$t.json left unchanged" >&2
    status=1
  fi
  rm -r "$out"
done
exit $status
