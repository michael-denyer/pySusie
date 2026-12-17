# shellcheck shell=bash
# The build environment for the macOS arm64 scripts, sourced by wheel.sh and lanes.sh with
# $root set to the repository.
#
# The LAPACK compiler is the macOS oracle's: CRAN's GNU Fortran 14.2.0, which
# gfortran-14.2-universal.pkg from mac.r-project.org/tools installs in /opt/gfortran. Another
# version compiles R's dlapack.f routines to other bits (measured with Homebrew's 16.2).
#
# ld-27106 (Xcode 27) and later linkers, ld-27200 included, write some dylibs that dyld refuses
# with "mis-aligned LINKEDIT string pool": the Python extension module, which links with
# -undefined dynamic_lookup, and, depending on their size, proc-macro libraries. Where such a
# linker is installed the builds link with the Rust toolchain's rust-lld against an older SDK
# (SUSIE_MACOS_LINK_SDK, default the Command Line Tools' MacOSX26.5.sdk), with their own target
# directory.

export SUSIE_LAPACK_FC=${SUSIE_LAPACK_FC:-/opt/gfortran/bin/gfortran}
if ! "$SUSIE_LAPACK_FC" --version 2>&1 | head -n 1 | grep 'GNU Fortran .* 14\.2\.0' >&2; then
  echo "$SUSIE_LAPACK_FC is not the macOS oracle's GNU Fortran 14.2.0; install CRAN's" \
    "gfortran-14.2-universal.pkg or name it with SUSIE_LAPACK_FC" >&2
  return 1
fi

export MACOSX_DEPLOYMENT_TARGET=${MACOSX_DEPLOYMENT_TARGET:-11.0}

ld_version=$(ld -v 2>&1 | sed -n "s/.*PROJECT:ld-\([0-9][0-9]*\).*/\1/p" | head -n 1)
if [ -n "$ld_version" ] && [ "$ld_version" -ge 27106 ]; then
  echo "ld-$ld_version" >&2
  sdk=${SUSIE_MACOS_LINK_SDK:-/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk}
  lld="$(rustc --print sysroot)/lib/rustlib/aarch64-apple-darwin/bin/gcc-ld/ld64.lld"
  [ -d "$sdk" ] || { echo "ld-$ld_version needs an older SDK; $sdk is missing" >&2; return 1; }
  [ -x "$lld" ] || { echo "no rust-lld at $lld" >&2; return 1; }
  export SDKROOT="$sdk"
  export RUSTFLAGS="-C link-arg=--ld-path=$lld"
  export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$root/target/macos-lld}
  echo "linking with $lld against $sdk" >&2
fi
