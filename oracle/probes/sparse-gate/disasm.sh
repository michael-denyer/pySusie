#!/bin/sh
# The sparse gate's instruction check: disassembles the routines of the oracle's Matrix.so that
# susie()'s sparse products and column sums reach, and counts their floating-point instructions.
#
#   oracle/probes/sparse-gate/disasm.sh > oracle/probes/sparse-gate/results/disasm.txt
#
# The oracle image has no objdump, so this runs in the test image, whose Matrix.so is checked
# against the SHA-256 that oracle/oracle.lock pins. x87 instructions (f*) would mean long double
# accumulation, and vfmadd* fused multiply-adds; double-precision SSE is addsd, mulsd and the
# packed addpd and mulpd.
image=${SUSIE_RS_IMAGE:-susie-rs-x86:dev}
root=$(cd "$(dirname "$0")/../../.." && pwd) || exit 1
want=$(grep 'Matrix/libs/Matrix.so' "$root/oracle/oracle.lock" | awk '{print $2}')
docker run --rm -i --platform linux/amd64 --memory 1500m -e WANT="$want" "$image" sh -s <<'EOF'
so=/usr/local/lib/R/library/Matrix/libs/Matrix.so
got=$(sha256sum "$so" | cut -d' ' -f1)
echo "Matrix.so sha256 $got"
[ "$got" = "$WANT" ] || { echo "Matrix.so differs from oracle/oracle.lock ($WANT)"; exit 1; }
objdump -d --no-show-raw-insn "$so" > /tmp/m.s
for f in R_sparse_matmult cholmod_sdmult R_sparse_marginsum sparse_marginsum Csparse_colsum Csparse_rowsum; do
  n=$(grep -n "<$f>:\$" /tmp/m.s | cut -d: -f1)
  awk -v n="$n" 'NR>=n && /^$/ {exit} NR>=n' /tmp/m.s > /tmp/f.s
  echo "== $f: $(wc -l < /tmp/f.s) lines"
  echo "   floating point: $(awk '{print $2}' /tmp/f.s | grep -E '^(f[a-z0-9]+|v?(add|sub|mul|div)(sd|pd|ss|ps)|vfm[a-z0-9]+)$' | sort | uniq -c | awk '{printf "%s %s, ", $2, $1}')"
  echo "   x87: $(awk '{print $2}' /tmp/f.s | grep -cE '^f[a-z0-9]+$'), fused multiply-add: $(awk '{print $2}' /tmp/f.s | grep -cE '^vfn?m(add|sub)')"
  echo "   calls: $(grep -o 'call.*<[^>@]*>' /tmp/f.s | sed 's/.*<//; s/>//' | sort -u | tr '\n' ' ')"
done
EOF
