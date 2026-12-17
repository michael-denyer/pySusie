# AGENTS.md

Instructions for coding agents working in this repository.

## Ownership

You are the owner and long-term maintainer of this codebase, and its design is up to you.

## Goal

The port's output must be bit-identical to the pinned R oracle. [docs/validation.md](docs/validation.md)
explains the gates that protect that, and [docs/susier-divergences.md](docs/susier-divergences.md) records the
intentional divergences from susieR 2.0.0. Ported files name the source they derive from, and
[NOTICE](NOTICE) must name every project those sources come from.

## Commands

Run these from the repository root before you commit. They are the local hooks of
`prek.toml`, which no checkout installs by default:

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked --lib --tests
cargo run --manifest-path tools/lint/Cargo.toml --locked -- all
uv run --frozen --only-group dev ruff check
uv run --frozen --only-group dev ruff format --check python tools oracle crates
uv run --frozen --only-group dev ty check python/pysusie python/tests/typing
```

`tools/lint` reads `git ls-files`, so it must run from the root of a checkout. The ruff format
check names the Python directories because the hook leaves Markdown out: `ruff format` also
rewrites the code blocks in `README.md`.

The Python tests run against an installed wheel. Build it as the
[source-build guide](docs/build-and-validation.md#build-from-source) describes. On macOS arm64:

```bash
oracle/macos/wheel.sh dist .venv-wheel --parity
.venv-wheel/bin/python -m pytest python/tests
```

On x86_64 Linux, `oracle/python/lanes.sh <corpus-dir> <report-dir> build pytest` builds the wheel
and runs the tests in the development container.

## Known issues

- On macOS hosts with Xcode 27's linker (`ld-27106` or later), `uv run` and `uv build` outside
  `oracle/macos/wheel.sh` build an extension that dyld refuses to load (`mis-aligned LINKEDIT string
  pool`). Build with `oracle/macos/wheel.sh`.
- On macOS most fit tests skip, because their fixtures come from the Linux oracle. Verdicts come
  from the Linux lanes and from `oracle/macos/lanes.sh` against a corpus the macOS oracle made.
- Rust tests that need generated dumps or a corpus are `#[ignore]` until those exist. Each ignore
  reason names the script that makes them.
