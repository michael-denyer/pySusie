#!/usr/bin/env bash
# Runs inside the amd64 container (oracle/constructors/lanes.sh starts it). Writes the port's
# result for every case of one golden slice, compares each pair with `parity check`, checks that
# a flipped bit fails, and writes <out>/<slice>.json.
#
#   lane-inner.sh <golden-slice-dir> <out-dir>
set -u
set -o pipefail

golden=$1
out=$2
slice=$(basename "$golden")
bin=/build/target/release
actual="$out/actual/$slice"
reports="$out/reports/$slice"
log="$out/$slice.log"
rm -rf "$actual" "$reports"
mkdir -p "$actual" "$reports" || exit 2

"$bin/examples/ctor_actual" "$golden" "$actual" > "$log" 2>&1
writer=$?

cases=0
passed=0
failed=()
for dir in "$golden"/*/; do
  id=$(basename "$dir")
  cases=$((cases + 1))
  if "$bin/parity" check "$dir" "$actual/$id" --report "$reports/$id.json" >> "$log" 2>&1; then
    passed=$((passed + 1))
  else
    failed+=("$id")
  fi
done

# Negative control: in the first case that is not an R error, flip the low bit of the first byte
# of the last f64 leaf, which belongs to the output because leaves are numbered inputs first. The
# check must then exit 1.
first=""
for dir in "$golden"/*/; do
  id=$(basename "$dir")
  case "$id" in err-*) ;; *) first=$id; break ;; esac
done
[ -n "$first" ] || { echo "$slice: no non-error case for the negative control" >&2; exit 2; }
control_dir="$out/control/$slice"
rm -rf "$control_dir"
mkdir -p "$(dirname "$control_dir")"
cp -R "$actual/$first" "$control_dir"
leaves=("$control_dir"/*.f64)
leaf=$(basename "${leaves[${#leaves[@]}-1]}")
byte=$(od -An -tu1 -N1 "$control_dir/$leaf" | tr -d ' ')
# shellcheck disable=SC2059  # the format is the octal escape of one byte.
printf "\\$(printf '%03o' $((byte ^ 1)))" | dd of="$control_dir/$leaf" bs=1 count=1 conv=notrunc 2>> "$log"
"$bin/parity" check "$golden/$first" "$control_dir" >> "$log" 2>&1
control_rc=$?
control=$([ "$control_rc" -eq 1 ] && echo "fails as required (exit 1)" || echo "DID NOT FAIL (exit $control_rc)")

json_list() {
  local sep=""
  for x in "$@"; do printf '%s"%s"' "$sep" "$x"; sep=","; done
}

{
  printf '{"slice": "%s", "cases": %d, "passed": %d, "writer_exit": %d,\n' "$slice" "$cases" "$passed" "$writer"
  printf ' "failed": [%s],\n' "$(json_list "${failed[@]+"${failed[@]}"}")"
  printf ' "negative_control": {"case": "%s", "leaf": "%s", "result": "%s"},\n' "$first" "$leaf" "$control"
  printf ' "reports": ['
  sep=""
  for f in "$reports"/*.json; do printf '%s' "$sep"; cat "$f"; sep=","; done
  printf ']}\n'
} > "$out/$slice.json"

echo "$slice: $passed of $cases cases pass tier A; writer exit $writer; negative control $control"
[ "$writer" -eq 0 ] && [ "$passed" -eq "$cases" ] && [ "$cases" -gt 0 ] && [ "$control_rc" -eq 1 ]
