#!/bin/sh
# Inside the oracle container: builds the vendored dsyevr sources of crates/susie-lapack under
# several compiler settings, links probe.c against each build and against the image's own
# liblapack.so.3, and compares every result with R's eigen() dumps.
#
#   container-gate.sh <crates/susie-lapack> <dump dir written by gen.R>
#
# Writes into <dump dir>: result_<tag>.tsv, summary.txt, flags.txt and fma.txt (fused
# multiply-add instructions per probe binary). Exits non-zero unless A, B, Blto and V match on
# every matrix.
set -eu
crate=$(cd "$1" && pwd)
d=$(cd "$2" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
fc=${EIGEN_GATE_FC:-gfortran}
build=${EIGEN_GATE_BUILD:-/tmp/eigen-gate-build}
# The svd gate runs this script with its own probe, which reads its own dumps.
probe=${GATE_PROBE:-$here/probe.c}
rm -rf "$build"
mkdir -p "$build"

# The modules first: dlartg, dlassq and dnrm2 use them.
mods="$crate/fortran/SRC/la_constants.f90 $crate/fortran/SRC/la_xisnan.F90"
files=$(find "$crate/fortran/SRC" "$crate/fortran/BLAS/SRC" "$crate/fortran/INSTALL" -type f \
  ! -name la_constants.f90 ! -name la_xisnan.F90 | LC_ALL=C sort)

# FFLAGS of Ubuntu's liblapack3 3.12.0-3build1.1: `dpkg-buildflags --get FFLAGS` under
# DEB_BUILD_MAINT_OPTIONS=hardening=+all in the unpacked source package on Ubuntu 24.04, plus
# the -fPIC and -frecursive that debian/rules adds. The noopt form is what dlamch.f gets.
# The image has no dpkg-dev, so the strings are recorded here, without the two path-mapping
# options, which change no code.
ubuntu_common="-fPIC -g -fno-omit-frame-pointer -mno-omit-leaf-frame-pointer -flto=auto -ffat-lto-objects -fstack-protector-strong -fstack-clash-protection -fcf-protection -frecursive"
ubuntu="-O2 $ubuntu_common"
ubuntu_noopt="-O0 $ubuntu_common"

: > "$d/flags.txt"
: > "$d/summary.txt"
: > "$d/fma.txt"
echo "FC: $("$fc" --version | head -1)" >> "$d/flags.txt"

# build_variant <tag> <link flags> <flags for dlamch> <flags>
build_variant() {
  tag=$1; link=$2; noopt=$3; flags=$4
  echo "$tag: FFLAGS=$flags | dlamch=$noopt | link=$link" >> "$d/flags.txt"
  mkdir -p "$build/$tag"
  objs=""
  for f in $mods $files; do
    o="$build/$tag/$(basename "$f" | sed 's/\.[fF]9*0*$//').o"
    case "$f" in
      */dlamch.f) use=$noopt ;;
      *) use=$flags ;;
    esac
    # shellcheck disable=SC2086  # the flag strings are word lists.
    (cd "$build/$tag" && "$fc" -c $use -o "$o" "$f")
    objs="$objs $o"
  done
  # The C shim stands in for xerbla.f and libgfortran, so the link names no Fortran runtime.
  # shellcheck disable=SC2086
  gcc $link -o "$build/probe_$tag" "$probe" "$crate/shim/runtime.c" $objs -lm
}

run_probe() {
  tag=$1
  echo "$tag: $(objdump -d "$build/probe_$tag" | grep -c 'vfn\{0,1\}m\(add\|sub\)' || true) fused multiply-add instructions" >> "$d/fma.txt"
  "$build/probe_$tag" "$d" "$tag" >> "$d/summary.txt" 2>&1 || echo "$tag: probe exit $?" >> "$d/summary.txt"
}

# A. The image's own shared libraries, the ones R's lapack.so calls. This checks the harness.
gcc -O2 -o "$build/probe_A" "$probe" -llapack -lblas -lm
echo "A: system liblapack.so.3 and libblas.so.3" >> "$d/flags.txt"
run_probe A

# B. Ubuntu's flags; Blto also links with link-time optimisation, as the shared library was.
build_variant B "-O2" "$ubuntu_noopt" "$ubuntu"
run_probe B
build_variant Blto "-O2 -flto=auto" "$ubuntu_noopt" "$ubuntu"
run_probe Blto
# V. The flags crates/susie-lapack/build.rs compiles with.
build_variant V "-O2" "-O0 -frecursive -fPIC -ffp-contract=off" "-O2 -frecursive -fPIC -ffp-contract=off"
run_probe V
# Sensitivity to the optimiser: none, and aggressive with wide vectors but no contraction.
build_variant O0 "-O0" "-O0 -frecursive" "-O0 -frecursive"
run_probe O0
# lint-allow(numeric-flags): the gate checks that wide vectors with contraction off keep the bits
build_variant O3v3 "-O2" "-O0 -frecursive" "-O3 -march=x86-64-v3 -ffp-contract=off -frecursive"
run_probe O3v3
# Control: contraction allowed on a target with FMA. Expected to differ from R.
# lint-allow(numeric-flags): this control measures what FMA does to the bits
build_variant O2fma "-O2" "-O0 -frecursive" "-O2 -march=x86-64-v3 -frecursive"
run_probe O2fma

cat "$d/flags.txt" "$d/fma.txt" "$d/summary.txt"
for tag in A B Blto V; do
  grep "^$tag: \([1-9][0-9]*\) of \1 matrices" "$d/summary.txt" > /dev/null || { echo "gate: $tag does not match" >&2; exit 1; }
done
