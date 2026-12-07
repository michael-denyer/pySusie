#!/bin/sh
# The parts of the Armadillo gate that run inside the oracle image. run-gate.sh calls it.
#
#   sh container-gate.sh <directory of this script> <results directory>
#
# 1. What susieR's shared library is: its compiler flags, the BLAS and OpenMP symbols it
#    imports, and whether it holds a fused multiply-add.
# 2. Whether its results change with the OpenMP thread count.
# 3. Whether a rebuild from source reproduces it, and which compiler flags change its bits.
set -u
here=$1
out=$2
mkdir -p "$out" || exit 1
# The C++ code reports a run that stops at max_iter on standard error; digest.log keeps it.
: > "$out/digest.log"
so=/usr/local/lib/R/site-library/susieR/libs/susieR.so
src=/opt/susieR-src

{
  echo "# susieR.so on the oracle"
  echo "sha256 $(sha256sum "$so" | cut -d' ' -f1)"
  echo "compiler $(g++ --version | head -n 1)"
  echo "producer $(readelf --debug-dump=info "$so" 2>/dev/null | grep DW_AT_producer | sed 's/.*: //' | sort -u)"
  echo "fused_multiply_add_instructions $(objdump -d "$so" | grep -c 'vfmadd\|vfmsub\|vfnmadd\|vfnmsub')"
  echo "ymm_instructions $(objdump -d "$so" | grep -c 'ymm')"
  echo "blas_lapack_imports $(nm -D --undefined-only "$so" | awk '$2 ~ /^d[a-z0-9]+_$/ {print $2}' | sort | tr '\n' ' ')"
  echo "libm_imports $(nm -D --undefined-only "$so" | awk '{print $2}' | grep -E '^(exp|log|pow|sqrt|sin|cos|tgamma|lgamma)@' | sort | tr '\n' ' ')"
  echo "openmp_imports $(nm -D --undefined-only "$so" | awk '{print $2}' | grep -E '^(GOMP|omp)_' | sort | tr '\n' ' ')"
  echo "armadillo $(grep -h 'define ARMA_VERSION_M\|define ARMA_VERSION_P' /usr/local/lib/R/site-library/cpp11armadillo/include/armadillo/arma_version.hpp | awk '{print $3}' | tr '\n' '.' | sed 's/\.$//')"
  echo "processors $(nproc)"
  echo "# functions that start an OpenMP region"
  objdump -d -C "$so" | awk '/^[0-9a-f]+ <.*>:$/ {fn=$0} /GOMP_parallel@plt>$/ {print fn}' \
    | sed 's/^[0-9a-f]* <//; s/>:$//' | sort | uniq -c
  echo "# functions that call BLAS"
  objdump -d -C "$so" | awk '/^[0-9a-f]+ <.*>:$/ {fn=$0} /(ddot_|dgemv_|dnrm2_)@plt>$/ {print $NF " " fn}' \
    | sed 's/ [0-9a-f]* </ </' | sort | uniq -c
} > "$out/shared-library.txt" 2>&1

# Thread counts, then ten more runs at four threads to see that a count gives one answer.
for t in 1 2 3 4 8; do
  OMP_NUM_THREADS=$t Rscript --vanilla "$here/digest.R" "$out/threads-$t.tsv" 2>> "$out/digest.log" || exit 1
done
for rep in 1 2 3 4 5 6 7 8 9 10; do
  OMP_NUM_THREADS=4 Rscript --vanilla "$here/digest.R" "$out/repeat.tsv" 2>> "$out/digest.log" || exit 1
  cmp -s "$out/repeat.tsv" "$out/threads-4.tsv" || { echo "run $rep at 4 threads differs from the first" >> "$out/threads-unstable.txt"; }
done
rm -f "$out/repeat.tsv"

# Rebuilds. Each installs susieR from the oracle's own source tree under other compiler flags.
base="-g -O2 -fstack-protector-strong -Wformat -Werror=format-security -Wdate-time -D_FORTIFY_SOURCE=2"
build() {
  name=$1
  flags=$2
  work=/tmp/armadillo-gate/$name
  rm -rf "$work" && mkdir -p "$work/lib" && cp -r "$src" "$work/src" || return 1
  rm -f "$work"/src/src/*.o "$work"/src/src/*.so
  printf 'CXXFLAGS = %s\nCXX17FLAGS = %s\n' "$flags" "$flags" > "$work/Makevars"
  R_MAKEVARS_USER="$work/Makevars" R CMD INSTALL --no-docs --no-test-load --library="$work/lib" "$work/src" \
    > "$out/build-$name.log" 2>&1 || { echo "build $name failed" >&2; return 1; }
  so_built=$work/lib/susieR/libs/susieR.so
  echo "$name $(objdump -d "$so_built" | grep -c 'vfmadd\|vfmsub\|vfnmadd\|vfnmsub') $flags" >> "$out/builds.txt"
  # pow(x, 2) is a multiplication once gcc folds it, and a call to glibc's pow at -O0.
  nm -D --undefined-only "$so_built" | awk '{print $2}' | grep -E '^(exp|log|pow|sqrt)@' \
    | sed 's/@.*//' | sort | tr '\n' ' ' > "$out/build-$name.libm"
  OMP_NUM_THREADS=4 Rscript --vanilla "$here/digest.R" "$out/build-$name.tsv" "$work/lib" 2>> "$out/digest.log"
}
: > "$out/builds.txt"
build same "$base" || exit 1
build O0 "-g -O0" || exit 1
# lint-allow(numeric-flags): the gate checks that wide vectors with contraction off keep the bits
build O3v3 "-g -O3 -march=x86-64-v3 -ffp-contract=off" || exit 1
# lint-allow(numeric-flags): the gate measures how FMA changes susieR's bits
build fma "$base -march=x86-64-v3" || exit 1
rm -rf /tmp/armadillo-gate
