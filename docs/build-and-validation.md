# Building and validating pySusie

Run these commands from the repository root.

## Build from source

Building from source requires Rust (pinned by `rust-toolchain.toml`),
[uv](https://docs.astral.sh/uv/), a C compiler and gfortran. Set
`SUSIE_LAPACK_FC` to use another Fortran compiler, and `CC` to use another C compiler.

On x86_64 Linux, `tools/wheel/build.sh` builds the sdist and the manylinux_2_28 wheel in a pinned
container, so the host needs only Docker and uv. The artifacts land in `out/wheels`:

```bash
tools/wheel/build.sh
```

```bash
uv pip install out/wheels/pysusie_v2-*-manylinux_2_28_x86_64.whl
```

On macOS arm64, `oracle/macos/wheel.sh` builds the wheel with CRAN's GNU Fortran 14.2.0 in
`/opt/gfortran` (see [The oracle](#the-oracle)). It then installs the wheel and the test
dependencies into a new environment:

```bash
oracle/macos/wheel.sh dist .venv-wheel
```

The script installs offline from uv's cache. When the cache lacks numpy, the install step fails
after the wheel is built, and `uv pip install dist/pysusie_v2-*-macosx_11_0_arm64.whl` into any
environment installs it instead.

On hosts with Xcode 27's linker (`ld-27106` or later, `ld-27200` included), `ld` writes an
extension that macOS refuses to load with `mis-aligned LINKEDIT string pool`, so `uv run`,
`uv build`, or `pip install .` outside `wheel.sh` fail on `import pysusie`. `wheel.sh` sources
`oracle/macos/build-env.sh`, which detects `ld-27106` or a later linker and links with `rust-lld`
against an older SDK (default `MacOSX26.5.sdk`, override via `SUSIE_MACOS_LINK_SDK`) instead.

## Run the parity harness

The checkout's `susie_parity` harness runs golden cases through the installed package and
compares them with the oracle. With a wheel built using the `parity-harness` Cargo feature, run
`PYTHONPATH=tools/parity_py python -m susie_parity --corpus <slice-dir>` from the repository root.
`oracle/python/lanes.sh <corpus-dir> <report-dir>` builds that wheel in the x86_64 test container
and runs the Python tests and every parity lane. On macOS, pass `--parity` to
`oracle/macos/wheel.sh <dist> <venv>` before running the Python tests or parity lanes.

## The oracle

The oracle is R 4.5.2 on x86_64 Linux with reference BLAS and LAPACK and susieR at commit
`4134b03`, built by [oracle/Dockerfile](../oracle/Dockerfile). `oracle/run.sh <script.R>` runs an R
script inside it.

The macOS arm64 oracle is CRAN's R 4.5.2 for arm64 with its reference BLAS, pinned by
[oracle/macos/oracle.lock](../oracle/macos/oracle.lock). `oracle/macos/setup.sh` builds its package
library and susieR `4134b03`. It builds irlba 2.3.7 and mixsqp 0.3-54 from source, with mixsqp
compiled against RcppArmadillo 15.2.3-1's headers, so that both match the Linux oracle, and it
checks those sources against their SHA-256 in the lock. `oracle/macos/run.sh <script.R>` runs an R
script against the library, and
`oracle/macos/rref.sh` refuses another R or BLAS. Its LAPACK is 3.12.1, so the macOS build
compiles R's 3.12.1 routines from `crates/susie-lapack/fortran-macos`, with CRAN's GNU Fortran
14.2.0 from `gfortran-14.2-universal.pkg` (mac.r-project.org/tools), which installs in
`/opt/gfortran`. `oracle/macos/wheel.sh <dist> <venv>` builds and installs the wheel,
`oracle/macos/lanes.sh <corpus> <venv> <report>` runs the Rust and Python lanes against a corpus
the macOS oracle generated, and `oracle/macos/perf.sh` times `susie_rss` against it.

## Reproduce the evidence

```bash
tools/reproduce.sh
```

The script rebuilds the oracle image, checks it against `oracle/oracle.lock`, reruns the native
kernel probe (80-bit sums, reference BLAS, Brent), and regenerates the committed fixture and all
four corpus slice groups (`m1`, `m2a`, `m2b`, `m3`), which must match their locks byte for byte. [docs/corpus.md](corpus.md)
describes the corpus. Each oracle container is capped at `SUSIE_ORACLE_MEMORY` (default `1500m`).
It needs Docker. On
Apple Silicon it runs the x86_64 parts under Rosetta, which is fine for development but is not a
verdict. Verdicts run on native x86_64 in CI.
