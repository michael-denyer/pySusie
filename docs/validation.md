# Validation gates

Bit-identity with the pinned R oracle is fragile: one fused multiply-add, one iterator `.sum()` in
place of R's accumulation order, one `libm`-crate call, or one fast-math flag changes output bits
without failing a type check. The gates below make those mistakes fail loudly and early.

Native Linux x86-64 and macOS arm64 each have their own pinned R oracle. Emulated Linux runs
provide development feedback.

The table lists local commands and the CI workflows that run them.
Install the hooks with `prek install` to run the commit checks automatically. To check an
installed Linux development wheel against the output of `tools/reproduce.sh`, set
`SUSIE_REPRODUCE_OUT` to its scratch directory and run the following command from the repository
root. `PYSUSIE_MEMORY` applies only when `oracle/kernels/test-linux.sh` creates the development
container. A container that an earlier lane started keeps its memory limit until it is removed.

```sh
PYSUSIE_MEMORY=5g oracle/python/lanes.sh "$SUSIE_REPRODUCE_OUT/corpus/corpus" \
  "$SUSIE_REPRODUCE_OUT/report/python" build corpus pytest regress control control-m1 control-m2a control-m2b control-m3
```

## The gates

| Gate | What it protects | Run it locally | Runs in |
|---|---|---|---|
| `cargo fmt` | One code style, no formatting noise in diffs | `cargo fmt --all --check` | `prek`, `ci` job `rust` |
| `cargo clippy -D warnings` | Lint-clean code, including the `unexpected_cfgs` check for `kani` and `fuzzing` | `cargo clippy --workspace --all-targets --locked -- -D warnings` | `prek`, `rust` |
| `cargo test` | Tests using committed fixtures; ignored corpus and probe tests require generated inputs | `cargo test --workspace --locked --lib --tests` (hook) or `cargo test --workspace --locked` (CI) | `prek`, `rust`; generated corpus tests in `native-probe` |
| Coverage | Rust line coverage of the default test set stays at or above its floor in `ci.yml` | `cargo llvm-cov --workspace --locked --summary-only` (needs `cargo install cargo-llvm-cov` and `rustup component add llvm-tools-preview`) | `coverage` |
| Benches | Every bench builds, and `matvec` runs on a small matrix. The others need oracle dumps | `cargo bench --workspace --locked --no-run` and `cargo bench --workspace --locked --bench matvec -- 200 1 1` | `rust` |
| Validation runners | Failed producers cannot reuse old reports; the `native-probe` corpus lanes and `oracle/test-generated.sh` must run the expected number of tests; `oracle/macos/rref.sh` starts R with colour off, even from a terminal; the secret scan fails when its `git log` fails or a changed file's name ends in a backslash, and reads binary and renamed files | `python3 -m unittest discover -s tools/tests -v` | `repo-lints` |
| `susie-lint` | The numeric, licence and workflow rules in the next section | `cargo run --manifest-path tools/lint/Cargo.toml --locked -- all` | `prek`, `repo-lints` |
| lint crate checks | The lints themselves: fmt, clippy and the fires-and-passes tests | `cargo test --manifest-path tools/lint/Cargo.toml --locked` | `prek`, `repo-lints` |
| `cargo-deny` | Advisories, yanked crates, licences compatible with GPL-2.0-or-later, the `libm` ban, unknown registries and git sources | `cargo deny --manifest-path Cargo.toml --config deny.toml check`, and the same with `tools/lint/Cargo.toml` | `supply-chain` |
| `osv-scanner` | Known vulnerabilities across `Cargo.lock`, `tools/lint/Cargo.lock`, `crates/parity/fuzz/Cargo.lock`, `crates/susie-core/fuzz/Cargo.lock` and `uv.lock`. [`osv-scanner.toml`](../osv-scanner.toml) lists each ignored advisory with its reason and end date | `osv-scanner scan source --lockfile Cargo.lock --lockfile tools/lint/Cargo.lock --lockfile crates/parity/fuzz/Cargo.lock --lockfile crates/susie-core/fuzz/Cargo.lock --lockfile uv.lock` | `supply-chain` |
| `zizmor` | GitHub Actions and Dependabot security checks (impostor commits, cache poisoning, permissions, cooldowns) | `zizmor --collect=all .github` | `supply-chain` |
| `gitleaks` | Secret scanning over staged changes locally and commit ranges in CI | `prek run gitleaks` | `prek`, `gitleaks` |
| OpenSSF Scorecard | Automated supply-chain security posture checks published as SARIF | — (GitHub Action; manual dispatch targets `main`) | `scorecard`, on `main` and weekly |
| CodeQL | Static analysis of the Actions workflows, C, Python and Rust sources, published to code scanning | — (GitHub Action) | `codeql`, on pull requests, `main` and weekly |
| Dependency review | Blocks PRs introducing vulnerable dependencies across lockfiles and workflows | — (PR-only GitHub Action) | `supply-chain` |
| `typos` | Spelling in code and docs, configured by [`typos.toml`](../typos.toml). It reports and never rewrites | `typos --force-exclude` | `prek`, `hygiene` |
| `shellcheck` | Shell scripts | `shellcheck <script>` | `prek`, `hygiene` |
| `actionlint` | Workflow syntax, expressions and `run:` scripts (through `shellcheck`) | `actionlint` | `prek`, `hygiene` |
| `ruff` | Python lint and format, configured by [`pyproject.toml`](../pyproject.toml). The format check leaves Markdown out | `ruff check` and `ruff format --check python tools oracle crates` | `prek`, `hygiene` |
| `markdownlint` | Markdown structure, configured by [`.markdownlint-cli2.yaml`](../.markdownlint-cli2.yaml), which turns off line length and table alignment. It reports and never rewrites | `prek run markdownlint-cli2 --all-files` | `prek`, `hygiene` |
| `ty` | Static type checks over the package, its stubs and public fit calls | `uv run --frozen --only-group dev ty check python/pysusie python/tests/typing` | `prek`, `python-types` |
| Stub check | `_core.pyi` against the compiled module: each name it declares, each function's and method's parameters with their defaults, and the keys and value types of each outcome dictionary a call returns | `pytest python/tests/test_core_stub.py` | `wheels`, `parity-macos` |
| Property fuzzing | Hypothesis tests over Python/PyO3 memory layouts, sparse formats, and adversarial inputs | `pytest python/tests/test_property_fuzz.py` | `wheels`, `parity-macos` |
| Wheel compatibility | Wheel tests without optional `matplotlib` (`no-extras`), at the declared `numpy>=1.23` floor (`min-numpy`), and on Python 3.10–3.14 | `tools/wheel/test-wheel-compat.sh <no-extras\|min-numpy> <py>` | `wheels` |
| Sanitizers and Miri | Weekly ASan (`parity`, `susie-lapack`, `susie-core`), TSan (`susie-core`), and Miri (in-memory `parity` tests) | `RUSTFLAGS=-Zsanitizer=address cargo test ...` | `sanitizers`, weekly |
| Large files, merge markers, case conflicts, private keys, YAML, TOML and JSON syntax | A corpus or secret never lands in git | `prek run --all-files` | `prek`, `hygiene` |
| Fuzzing | Panics and undefined behaviour in the parsers and kernels | `tools/lint/scripts/run-fuzz.sh <crate> <target> <seconds>` | `fuzz`, nightly |
| Oracle fuzzing | Bit-identical fits on random problems the oracle draws | [`corpus.md`](corpus.md#fuzzing) | `oracle-fuzz`, nightly |
| Kani | Bounded proofs of kernel properties, and a pinned list of the harnesses and their covers | `tools/lint/scripts/run-kani.sh <package>` | `kani`, on changes under `crates/` and weekly |
| Formal models | TLA+ models of the hand-written thread protocols and of susieR's IBSS loop, and Lean proofs of its credible-set and PIP rules, listed in [Formal models](#formal-models) | `FORMAL_VERIFY_DIR=<agent-formal-verify>/skills/formal-verify bash formal/check.sh` | `formal`, on changes under `formal/`, `crates/susie-core/`, `crates/susie-py/` and `python/pysusie/` |

Run every local hook at once. The first run installs the hook environments.

```bash
prek run --all-files --show-diff-on-failure
```

To run the hooks on every commit, run `prek install` once. Git stores the hook in the clone's
shared `.git/hooks`, so every worktree of the clone runs it, and a worktree whose branch lacks
`prek.toml` fails its commits until it has this file.

The hooks look at tracked files, so `git add` new files first. The cargo hooks use the toolchain in
[`rust-toolchain.toml`](../rust-toolchain.toml), the same one CI installs. Skip one hook with
`SKIP=<hook id> git commit`, for example `SKIP=cargo-test`. CI skips the cargo hooks, `susie-lint`
and `gitleaks` in its `hygiene` job because the `rust`, `repo-lints` and `gitleaks` workflows run
them, and any hook added to the config runs in `hygiene` by default.

## The repository lints

`susie-lint` is the crate in [`tools/lint`](../tools/lint). `susie-lint list` prints the lint names
and `susie-lint <name>` runs one. Each lint has tests that build a throwaway tree, show the lint fire
on a bad example and stay silent on a good one. Violations print as `path:line: [lint] message`. A file in scope that a lint cannot
read, because it is over 2 MiB or not UTF-8, is itself a violation, so a large file is not a way around
a lint. Where a lint takes an allow marker, a marker on the line above counts only when that line,
read on its own, holds nothing but comments. A line inside a `/* */` comment that an earlier line
opened reads as code, so a reason there does not count. Put it on a `//` line or in a one-line
`/* */` comment.

### `fused-math`

No `mul_add`, FMA or fast-math intrinsic, and no FMA instruction in `asm!`, in
`crates/susie-core/src` outside `crates/susie-core/src/rmath/`. R's results depend on where its
compilers fused `a*b + c`, and the oracle's profile decides that in `rmath/`. The lint also refuses the
ways to hide a fused call from a token scan: a `#[path]` module or an `include!` that pulls in code from
outside the scanned files, and a `link_name` or `export_name` that binds the symbol `fma`. This lint
has no allow marker.

### `iter-reductions`

No `.sum()`, `.product()`, `.fold()`, `.rfold()`, `.try_fold()`, `.try_rfold()`, `.reduce()` or
`.scan()`, no `Sum` or `Product` trait, and no reducer reached through a path, such as
`Iterator::sum(..)`, `I::sum(..)` or `<_ as Iterator>::sum(..)`, in `crates/susie-core/src` outside
`rmath/`. A path that runs through `rmath` or `reduce`, such as `rmath::reduce::sum(x)`, is the kernel
and passes. Every reduction goes through the R-order kernels. Three things pass:

- `.sum::<usize>()` and the other integer turbofish types.
- `.fold(0, ..)` with an integer-literal start, which cannot be `f64`.
- `// lint-allow(iter-reductions): <reason>` on the same line, or on a comment-only line
  above. The reason is required. A marker without one does not count. A marker on a line that
  also holds code covers only that line.

Why tokens and not a syn visitor or a grep: the lint walks the token stream from the same lexer
rustc gives proc macros. Comments and strings never reach it, so `// do not .sum()` is silent, and
macro bodies are ordinary tokens, so `assert!(v.iter().sum::<f64>() > 0.0)` fires. A syn visitor
does not descend into macro bodies, and a grep fires on comments. The scan has no types, so it bans
the methods and carves out only what the tokens prove is an integer. A hand-written `for` loop that
accumulates an `f64` is invisible to it. Review and the parity corpus cover that case. A method
named `sum` on your own type is flagged as well, so call kernels as free functions.

### `numeric-flags`

Checks every manifest, lockfile, script, workflow, `Dockerfile` or `Containerfile`, `Makefile`,
`GNUmakefile`, `Makefile.in` or `Makefile.am`, `configure.ac`, an R package's `configure` or
`configure.win`, `meson.build` or `meson.options`, `.bazelrc`, Bazel's `BUILD`, `BUILD.bazel` and
`.bzl` files, Cargo config, `config.site`, CMake file or preset,
every JSON file a preset pulls in through its `include` list, and Rust, C and R source for four
groups. A preset that includes a file the lint cannot read is a violation. Comments are ignored,
including autoconf's `dnl`, and
the spellings that turn fast-math off (`-fno-fast-math`) pass. A line that has to name a banned flag,
such as a guard that greps a `Makeconf` for it, takes `lint-allow(numeric-flags): <reason>` on the
same line, or on a comment-only line above. The `libm` checks take no marker. A `Cargo.toml` or
`Cargo.lock` that is not valid TOML is a violation, because the `libm` checks cannot read it.

- The `libm` crate, as a dependency, a renamed dependency, a feature (`num-traits/libm`), a target
  table or a lockfile entry. `deny.toml` bans it for the whole graph too, which also catches
  transitive uses.
- Fast-math and its relatives (`-Ofast`, `-funsafe-math-optimizations`, `-ffinite-math-only` and
  more), MSVC's `/fp:fast`, Intel's `-fp-model fast`, also as two arguments, GCC's `optimize`
  attribute or `#pragma GCC optimize`, with or without parentheses, naming `Ofast` or a fast-math
  option without its `-f`, such as `associative-math`, `#pragma float_control(precise, off)`, clang's
  `#pragma clang fp reassociate(on)` and `reciprocal(on)`, and any `-ffp-contract` value other than
  `off`. clang 21 fuses and reassociates under `float_control(precise, off)`, and marks the
  arithmetic `reassoc` or `arcp` under the two `clang fp` pragmas.
- A CPU other than `x86-64`, `x86-64-v2`, `armv8-a` or `generic`, named by rustc's `target-cpu`,
  a compiler's `-march` or `-mcpu`, llc's `--mcpu`, clang `-cc1`'s `-target-cpu`, also through
  `-Xclang`, or an `arch=` or `cpu=` item of a C target attribute or pragma (see the next group).
  rustc 1.97 turns FMA on for 53 of its 131 x86_64 CPUs, such as `x86-64-v3` and `haswell`.
  `native` also makes the build depend on the host, so it is refused too. So is a CPU that the build
  computes, because it cannot be checked: a variable such as `$CPU`, `$(CPU)` or `%CPU%`, a format
  placeholder such as `format!("-march={cpu}")`, a backtick command, a flag with no name after it,
  as in `"-march=" + cpu`, or a name whose closing quote a variable, a `+` or more of a name
  follows, as in `-march=x86-64"$SUFFIX"` or the shell's `-march=x86-64"-v3"`. In C and Python,
  adjacent string literals join first, with or without space between them and across lines, in
  either quote in Python, and a Rust `concat!` on one line joins its literals, so `"-march=x86-64" "-v3"` names
  `x86-64-v3`. Each line of such a chain reports its own flags under its own marker. A flag that
  only the joined lines spell reports at the first line of the chain, and a reason on that line
  covers it. A message that a line of the chain already gave, reported or allowed, is not repeated
  for the chain. A name that code builds any other way, such as `format!` with literal arguments,
  a macro that continues a line with `\`, or literals with a blank or comment line between them,
  is not followed. In Python, lines join whether or not a bracket holds them, so a literal followed
  by a docstring on the next line reads as one name. An aarch64 `+ext` suffix such as `armv8-a+crc` keeps its baseline.
  Every aarch64 CPU has FMA, so there `-ffp-contract` decides whether the compiler fuses. An
  identifier such as `target_cpu` in code is not a flag. The places that name a CPU on purpose carry
  a reason.
  `crates/susie-lapack/build.rs` matches CRAN's `-mcpu=apple-m1` LAPACK. The Armadillo and eigen
  gate probes build at `-march=x86-64-v3` twice, once with `-ffp-contract=off` to show that wide
  vectors alone keep the bits, and once with contraction on to measure what FMA changes.
- FMA and the features that turn it on in rustc 1.97 and clang 21, which are every `avx512*` and
  `avx10*` feature, and in clang also `fma4`, `xop` and `amx-avx512`: `+fma` or `+avx512f` in a
  target-feature flag, `fma` with or without `+` in llc's `-mattr`, quoted or after a space,
  `-mfma`, `-mavx512f`, `-mxop` or `-mamx-avx512`, and a
  `#[target_feature]`
  that names one in any of its `enable` values. Its reason may sit beside the attribute or beside
  the `enable`. rustc's `+amx-avx512` keeps `mul_add` a call to libm, so it passes.
- In C, every string of a `target`, `__target__` or `target_clones` attribute and of a
  `#pragma GCC target`, read as comma-separated items, so `target("avx2", "fma")` and
  `target_clones("arch=haswell", "default")` are refused. A `no-` item such as `no-fma` turns a
  feature off and passes. Adjacent literals join, `_Pragma("GCC target(...)")` reads as the pragma
  it spells, and a pragma whose line ends in `\` continues on the next. In C sources, an argument
  that is not a string, such as a macro, fails closed, because its items cannot be read. The lint
  cannot tell an attribute from a function of the same name, so a call such as Boost's
  `boost::target(e, g)` fails closed too and takes a reason. clang 21
  fuses under `__target__` and `target_clones`. GCC's several
  strings and its pragma come from GCC's documentation, as no x86_64 GCC was run. A reason may sit
  beside the attribute or beside the item.
- Intel's `-x`, `-ax`, `/Qx` and `/Qax` codes that turn FMA on, in any case, such as `-xHost`,
  `-xKNL`, `-xhaswell` and `-xCORE-AVX2`, and MSVC's `/arch:AVX2`, `/arch:AVX512` and
  `/arch:AVX10`, also spelled `-arch:` (clang-cl sets `haswell` for `-arch:AVX2`), with Intel's
  `/arch:CORE-AVX2`, are refused for the same reason. A table in the lint names the Intel codes
  with FMA: the codes of Intel's 2021.7 documentation that clang 21 builds with FMA or that are
  Skylake parts, and clang's newer CPU names such as `GRANITERAPIDS`. Any other upper-case code
  of five or more characters is refused too, so a code newer than the table fails
  closed, unless it is `SSE2`, `SSE3`, `SSSE3`, `SSE4.1`, `SSE4.2`, `AVX`, `CORE-AVX-I`,
  `ATOM_SSE4.2` or `ATOM_SSSE3`. A code in any case that names AVX2 or AVX-512, such as
  `-xfoo-avx512`, is refused as well. Other short or lower-case codes pass, so tar's `-xZVF` and gcc's
  `-xassembler-with-cpp` do. C sources are not read for these, because `-xMIN` there is
  arithmetic. R, Python and Rust files are read in full, so an upper-case `-xMINIMUM` in their code
  is refused and takes a reason. No Intel compiler was run, so whether Intel's compilers take a
  lower-case code is not checked.

### `quiet-flags`

No `--quiet`, `--silent`, `-q` (alone or in a cluster such as `-qq`), or `curl -s` in scripts,
workflows, YAML, TOML, `Dockerfile` or `Containerfile`, `Makefile` or Python. A tool that fails
silently leaves only an exit code. Filter noisy output instead. A flag that tests state, such as
`grep -q`, takes
`# lint-allow(quiet-flags): <reason>` on the same line, or on a comment-only line above.

### `cargo-test-targets`

Every `--test <name>` in the files `quiet-flags` scans names an integration test that exists:
`tests/<name>.rs` or `tests/<name>/main.rs` in a directory that also holds a `Cargo.toml`. Cargo
stops with "no test target named" before it runs any test, and `sanitizers` runs only weekly, so a
deleted test file can break a scheduled job days after its PR merged. The lint reads
`--test name`, `--test=name`, `"--test", "name"` in a list, and a name on the line after
`--test \`. It skips a name a shell or workflow fills in, such as `"$1"` or `gate_"$n"`, and an
upper-case placeholder such as `NAME` in usage text. A `--test` that is not cargo's, such as
`rustc --test`, takes `# lint-allow(cargo-test-targets): <reason>` on the same line, or on a
comment-only line above.

A `'` between two letters, as in `Don't`, does not open a quote when this lint and `quiet-flags`
strip a trailing comment, so a contraction in a workflow step's `name` does not hide the comment
after it. A one- or two-letter Python string prefix, as in `r'...'`, still opens one.

### `derived-from`

Every `.rs` file under `crates/susie-core/src` carries one of these in its leading comments:

```text
//! Derived from: R 4.5.2 src/nmath/dnorm.c (dnorm4)
//! Original work: the oracle profile is this project's own design
```

`Derived from:` must name a source file (`.c`, `.h`, `.cpp`, `.f`, `.R` or `.Rmd`, with an optional
`:line`), on the same line or the next comment line. `Original work:` needs a reason. A file that only
declares `mod`, `use` and `extern crate` items, and anything under a `tests/` directory, needs
neither. The lint is default-deny because whether a file ports R code cannot be read off the code.

### `license-notice`

`LICENSE` is the GNU GPL version 2 text. `NOTICE` keeps susieR's copyright line,
`Copyright (c) 2017-2022, Gao Wang, Peter Carbonetto, Yuxin Zou, Kaiqian Zhang, Matthew Stephens`,
which BSD-3-Clause requires.

### Workflow hardening

- `action-pins`: every `uses:` is `owner/repo@<40-hex SHA>` followed by a `# vX.Y.Z` comment, a local
  `./` path, or a `sha256` image digest.
- `run-interpolation`: no `${{ ... }}` inside a `run:` script. The expression is pasted into the
  shell before it runs, so an event field becomes code. This includes `run:` inside a flow mapping.
  Pass values through `env:`.
- `workflow-permissions`: every workflow has a top-level `permissions:`, and no `permissions` that
  GitHub reads, at the top level or under `jobs.<id>`, resolves to `write-all`, with surrounding
  whitespace such as a block scalar's newline ignored. The lint parses the
  YAML with `saphyr-parser`, so quotes, tags, anchors, aliases, flow mappings and block scalars
  resolve as they do for GitHub, and a key elsewhere, such as in a script, does not count. A `<<`
  merge key counts too, under a job or under `jobs`, because GitHub does not document whether it
  supports one. A key the mapping sets itself after the `<<` overrides the same key from the
  merge, as YAML's merge key and Ruby's parser both read it. One set before the `<<` does not,
  because Ruby's parser applies the merge in order and lets it replace the key. A workflow the parser cannot read, that holds more than one YAML document, whose top level is
  not a mapping, or whose anchors
  and aliases hold more than 100,000 nodes, counting the copy each anchor keeps, is a violation.

## The workflows

All workflows declare `permissions: contents: read`, check out with `persist-credentials: false`, set
`timeout-minutes`, and use `shell: bash` for `run:` steps so a failing command before a pipe fails the step.

`ci.yml` runs `rust` (fmt, clippy and the default tests), `repo-lints` (the lint
crate's checks, portable validation-runner tests, `susie-lint all`, and a dry run of both discovery
commands), `supply-chain` (`cargo-deny`, `osv-scanner` across `Cargo.lock`, `tools/lint/Cargo.lock`,
`crates/parity/fuzz/Cargo.lock`, `crates/susie-core/fuzz/Cargo.lock` and `uv.lock`, `zizmor`, and
`actions/dependency-review-action` on pull requests, with binary tools pinned through
`taiki-e/install-action`), `hygiene` (`prek` and `shellcheck` pinned through
`taiki-e/install-action`), and `python-types` (`ty` over `python/pysusie`).

`gitleaks.yml` scans commit ranges (including merge commits via `--diff-merges=first-parent`) on pull
requests and pushes to `main` with a checksum-verified Gitleaks 8.30.1 binary (kept in step with
`prek.toml`). It scans candidate Git objects from an isolated bare mirror with `--ignore-gitleaks-allow`
and policy files read only from the protected base ref, and gives each push to `main` its own concurrency
group so consecutive pushes do not cancel an earlier push's range scan. Gitleaks can pass without reading
every change, so the step fails when Gitleaks' own `git log` fails or prints a message, and when a changed
file's name ends in a backslash. It shows Gitleaks binary files as text and renamed files in full.
`tools/tests/test_secret_scan_step.py` covers these cases.

`scorecard.yml` runs OpenSSF Scorecard on pushes to `main`, branch protection changes, weekly on
Mondays, and on demand (manual `workflow_dispatch` runs target `main`; dispatches on other branches skip
`analysis`), uploading SARIF results to GitHub code scanning with job-scoped write permissions and no
top-level `defaults` (as required by the Scorecard API verifier).

`codeql.yml` runs CodeQL on pull requests, pushes to `main` and weekly on Tuesdays, one job per
language (`actions`, `c-cpp`, `python`, `rust`), each with `build-mode: none`, and uploads the results
to GitHub code scanning with job-scoped write permissions. Scorecard's SAST check counts these check
runs on merged pull requests.

`native-probe.yml` first regenerates and checks the pinned Linux oracle corpus with
`tools/reproduce.sh`, then runs the `ibss`, `sumstats`, `univariate`, `m2a`, `m2b` and `m3`
lanes against that same fresh corpus. `tools/require-tests.py` requires one passing corpus test
per lane and propagates command failures, so a renamed filter cannot silently run zero tests.
`oracle/macos/lanes.sh` runs each macOS corpus test through it the same way. The `ibss`,
`sumstats`, `m2a`, `m2b` and `m3` corpus tests take their slices from their lines in
`oracle/corpus-lanes.txt` over the case layout under `oracle/cases`, and fail before they read a
case when the corpus lacks one of them, holds a slice `oracle/corpus.lock` does not name, or
holds another number of cases than the lock. The `univariate` test reads slices the lock does not
cover and makes none of these checks. The `m2b` and `m3` tests also fail on an empty or unknown slice
name in `SUSIE_M2B_SLICES` or `SUSIE_M3_SLICES`. Every reader of the slice lists fails, naming
the slice, when the layout and the lock disagree or a slice has case files in two groups:
`oracle/R/slices.R`, which `tools/reproduce.sh` tests with `oracle/R/test-slices.R` before it
generates the corpus, `oracle/lib/slices.sh`, which `SliceListTests` in
`tools/tests/test_validation.py` covers, and `crates/test-harness/src/corpus_slices.rs`.
`native-probe.yml` then runs the installed Python development wheel against the same corpus with
`oracle/python/lanes.sh`. The `vignette` step also generates sparse sufficient-statistics
cases with the same oracle, covering CSC and CSR inputs, standardization, logical matrices,
cancellation, a column variance that rounds below zero, and an incompatible outcome shape. The workflow then builds the shipped
`manylinux_2_28_x86_64` wheel via
`tools/wheel/build.sh` and verifies `links`, `pytest` and `regress` against that same corpus,
uploading both reports. The production wheel uses the standalone Rust `parity` executable for the comparison. Its
fixture calls that reset the Armadillo stream or burn draws run in the development wheel with
`parity-harness`. The `regress` and control steps fail a case whose call has neither a parity
handler nor an entry in `_NOT_EXPOSED` in `tools/parity_py/susie_parity/runner.py`, so a lost handler cannot
pass as a case the package does not expose. `wheels.yml` builds the `manylinux_2_28_x86_64` wheel
and runs `tools/wheel/test-wheel.sh` (which checks linkage via `tools/wheel/check-links.sh` and
runs `pytest`) across `ubuntu-22.04` and `ubuntu-24.04` on Python 3.10 through 3.13.
`bash oracle/test-generated.sh` checks its Linux Rust container against the oracle lock, generates
the kernel, constructor, SER, post-processing and four LAPACK dump suites there, and checks their
expected test counts. Its dedicated container defaults to 5 GiB for the 7,430-variable RSS case of
the post-processing corpus, `data-small-rss`. The three timing probes run through the performance
scripts named in their ignore reasons. `parity-macos.yml` runs the committed Rust fixtures and
builds and tests the macOS arm64 wheel on GitHub-hosted `macos-15` with pinned CRAN GNU Fortran
14.2.0. For full macOS oracle parity, use `oracle/macos/run.sh` and `oracle/macos/lanes.sh`
on an arm64 Mac with the OS build, R installation and packages in `oracle/macos/oracle.lock`.

`fuzz.yml` runs nightly at 03:17 UTC and on demand with a `seconds` input (1 to 3600, default 120).
`susie-lint discover fuzz` builds a job matrix from `crates/*/fuzz/Cargo.toml`, one job per `[[bin]]`.
Each job runs `run-fuzz.sh` on the pinned nightly and keeps the corpus between runs. When
`fuzz/seeds/<target>` exists, it is passed as a read-only second corpus, so every run starts from the
committed cases. A crash uploads `fuzz/artifacts/<target>`. A fuzz crate needs these things:

- `crates/<crate>/fuzz/Cargo.toml` with a `[[bin]]` per target and an empty `[workspace]` table,
  which cargo-fuzz writes for a standalone crate. Without the table, cargo rejects the crate inside
  the root workspace.
- A `fuzz_targets/<name>.rs` for each `[[bin]]`. A target file with no `[[bin]]` entry fails
  discovery, and `ci` runs discovery on every pull request.
- Target names of letters, digits, `_` and `-` only.
- `workspace = "../.."` under `[package]` in `crates/<crate>/Cargo.toml` when that crate has no path
  dependency on a sibling crate. Dependabot's job for the fuzz crate otherwise can't find the root
  workspace, and fails on the fields the crate inherits from it.

`oracle-fuzz.yml` runs nightly at 03:17 UTC and on demand with `seed` and `count` inputs. It draws
random problems through the pinned oracle with `oracle/fuzz/gen_fuzz.R`, and then diffs the wheel's
fits against them bit for bit with the `fuzz` step of `oracle/python/lanes.sh`.
[`corpus.md`](corpus.md#fuzzing) describes the cases and what the step fails on.

`kani.yml` runs every `#[kani::proof]` under `crates/` that is not behind `cfg(kani_heavy)`, with
`tools/lint/scripts/run-kani.sh <package> <harness>...`, on changes under `crates/`, weekly, and on
demand. The script fails unless every harness verified and at least one ran, because `cargo kani`
exits 0 when harnesses were deleted. It also fails when a harness leaves a `kani::cover!` unsatisfied
or unreachable, which Kani reports without failing the harness, so a harness whose inputs stop
reaching a path that one of its covers marks fails.

[`tools/lint/kani-expected.txt`](../tools/lint/kani-expected.txt) lists every harness with the covers
it satisfies and the seconds it takes on a CI runner. The `discover` job splits each package's
harnesses by their seconds into jobs of at most 15 minutes, or as long as the slowest harness if that
is longer, and fails when a package with Kani code has no line. Before a job verifies its harnesses,
the script compares the package's lines with the harnesses that `cargo kani list` finds, and fails
when one is missing on either side. It also fails when a harness satisfies another number of covers.
So a new proof cannot be left out of CI, removing a proof or a cover is a visible change to that file,
and so is Kani no longer printing its cover lines. To add a harness, add its line with any numbers,
run the script with its path, and copy the line it prints. Only the split uses the seconds, so a time
from another machine will do.

Kani installs from crates.io at an exact version,
because the Kani action calls other actions by mutable ref, and only its binaries are cached, because
`cargo kani setup` also installs a toolchain under `~/.rustup`. Add `unexpected_cfgs = { level = "warn", check-cfg = ['cfg(kani)', 'cfg(fuzzing)'] }` under
`[workspace.lints.rust]` before the first harness lands, or clippy `-D warnings` rejects the cfg.
`#[kani::stub]` needs `stubbing = true` in two tables. `cargo kani --package` from the root reads
`[workspace.metadata.kani.unstable]` in the root `Cargo.toml`, and a run from a crate's manifest
reads `[package.metadata.kani.unstable]` in that crate's `Cargo.toml`. `cargo kani list` reads
neither, so the script passes it `-Z stubbing`. The `susie-core` suite
takes about 75 minutes one harness at a time on a CI runner and peaks around 9 GB of RAM, and in
`parity`, CBMC on `repeated_names_reports_each_repeat_once_at_its_second_appearance` peaks around
11 GB. Public GitHub-hosted `ubuntu-24.04` runners provide 16 GB RAM, so `kani.yml` defaults to
`ubuntu-24.04` and uses the runner label in `vars.KANI_LARGE_RUNNER` when set.

`formal.yml` checks out `michael-denyer/agent-formal-verify` at `v0.4.33`, whose Lean checker
matches the committed statement fingerprints. It downloads the everystate release that
`EVERYSTATE_VERSION` names and checks the archive against `EVERYSTATE_SHA256`. It installs elan with `leanprover/lean-action` and the Lean
toolchain that `formal/lean/lean-toolchain` names, and runs `formal/check.sh`. The script runs everystate over each `formal/tla/<Name>.matrix` and
the mutation runner over each `<Name>.mutations`. It replays the R vectors in `formal/vectors`
through `IBSSLoop` and through the Lean definitions. It runs the Lean checker over `formal/lean`,
which fails on a `sorry`, an axiom beyond Lean's standard three, or a changed frozen statement, and
the mutation runner over each `formal/lean/Model/<Name>.mutations`. Exit codes 1 and 3 (a check
failed, a tool is missing) both fail the job. The script reads only the models and the committed
vectors. So `formal/check.sh` does not by itself prove a model still follows its code. Two Rust
tests tie the committed vectors to the port: `crates/susie-core/tests/formal_cs_vectors.rs` replays
`formal/vectors/cs.json` through `in_cs_x`, `susie_get_cs` and `susie_get_pip`, and
`crates/susie-core/src/fit/converge/tests.rs` (`ibss_control_vectors_match_r`) replays the 38
`CYCLE_WINDOW = 5` cases of `formal/vectors/ibss_control.json` through the production
`drive_ibss_loop` with scripted sweep and variance inputs. The corpus lanes cover the numerical
steps. A change to a file that a model's header cites updates the model in the same change and
reruns `formal/check.sh`.

## Formal models

[everystate](https://github.com/mattzcarey/everystate), a TLA+ model checker with TLC's command
line, explores every ordering of a TLA+ model's steps at the small sizes its matrix lists, and fails
when one breaks a property. A pass says nothing about larger sizes. Lean proves a theorem for every
input that meets its hypotheses. Each model's header names the lines of code it follows and its
assumptions. Its `.mutations` file plants bugs in copies of the model, and the check fails unless
everystate or Lean catches each one, which shows that the properties can fail.

| Model | What it checks | Boundary configuration |
|---|---|---|
| [`RefinePool`](../formal/tla/RefinePool.tla) | The worker pool of `fit/refine.rs` `candidates` fits every refinement candidate exactly once and returns them in `weights` order. Its workers' kernel budgets sum to at most the caller's. When a fit panics, `candidates` returns no partial result, and the panic leaves only after every worker has stopped. While the fits start with a SER, which may draw from the caller's stream, the caller never enters `candidates`, where a fit has no stream. Every worker and the caller finish. | 0 to 5 candidates on 1 to 4 workers, under machine budgets of 1 to 8 threads or a caller's budget of 2 or 3, and fits that start with a SER on 0 to 4 candidates |
| [`ArmaRngLock`](../formal/tla/ArmaRngLock.tla) | The process's Armadillo generator in `susie-py/src/mrash.rs`, locked by random-order `mr_ash`, `_arma_reset` and `_arma_random_order`, each with the GIL released. No call waits for the lock while it holds the GIL, so while a random-order fit holds the lock only the calls that wait for the generator stop, and other Python threads keep running. There is no deadlock and every call returns. Each call's draws are one unbroken stretch of the stream, and the stream's position counts the draws since the last reset, so taking the lock or recovering it from a panic moves nothing. A panic that poisons the lock does not block later calls. A fit with a fixed order never waits for or holds the lock. It also checks the free-threaded build without a GIL. | One call that draws nothing (`draws=0`), and three threads with and without the GIL |
| [`IBSSLoop`](../formal/tla/IBSSLoop.tla) | susieR's IBSS outer loop, which `fit/ibss.rs` and `fit/converge.rs` port. The loop runs at most `max_iter` iterations and always finishes. Each iteration fits, takes the objective and checks, then updates the variance unless the check converged. Iteration 1 never converges. The ELBO rule converges only on `0 <= diff < tol` with no pending lambda change. Alpha is averaged only on a PIP-path cycle, at the shortest lag. The ELBO messages and the non-convergence warning fire exactly when R's do. A NaN diff, or a NaN `lambda_bias_diff` on a check that would converge, stops the loop at that check. Replayed through the model, each of the 39 R cases in `formal/vectors/ibss_control.json` gives R's outcome and trace, and each of 14 port bugs gives a different one. | Windows 1, 2 and 5, `max_iter` up to 6, integer ELBO values around `Tol = 2`, and up to five alphas, one of which may hold a NaN |
| [`LdEigen`](../formal/tla/LdEigen.tla) | The lazy eigendecomposition of `LD` in `python/pysusie/_ld.py`, which `fit_loci`'s threads read through `_ld`. Each object makes at most one attempt that succeeds, and every `eigen` call that returns gives back the one decomposition its object holds; a decomposition the caller supplied is used as given. A call raises only for its own attempt's failure, so a failure is not cached and the next call tries again. The computation runs with the GIL released, and no thread waits for the lock while it holds the GIL. `computed` never waits and is true only after a decomposition is published. A copy or pickle gets its own lock and keeps the state. Every call returns. It also checks the free-threaded build without a GIL. | One to three threads with one to three calls each, attempts that fail at none, the first, the first two or every one, with and without a copy, with a supplied decomposition, and with and without the GIL |
| [`CredibleSet`](../formal/lean/Model/CredibleSet.lean) | `in_CS_x`, which `post/cs.rs` `in_cs_x` ports, selects the shortest prefix of the descending alphas that reaches the coverage, and of two equal alphas the lower index first. | Non-negative alphas, at least one, with the coverage at most their sum, in exact arithmetic. Above their sum every variable is selected |
| [`CsDedup`](../formal/lean/Model/CsDedup.lean) | `susie_get_cs`, which `post/cs.rs` ports, returns an effect exactly when `V` keeps it, its set misses the null column, no earlier effect has the same set under `dedup`, and it clears the purity filter. So a set whose first holder is filtered out never comes out. On the purity branch the sets come by purity, largest first, and ties in effect order. Each returned row holds its own effect's set, claimed coverage and purity. `cs_extension_corr` never drops a member or adds the null column, and purity is computed for every candidate, in effect order, and for nothing else. | Every input, in exact arithmetic |
| [`Pip`](../formal/lean/Model/Pip.lean) | `susie_get_pip`, which `post/pip.rs` ports, stays in [0, 1], never falls when an alpha rises, and never rises when effects are pruned. It keeps the effects whose `V` entry is a number above `prior_tol`, every effect when `V` is not numeric, and with `prune_by_cs` only those in `cs_index`. Each column but the null one is the PIP of the kept rows, each scaled by its slot weight when there are weights, and with no effect kept every column is 0. | Every alpha in [0, 1], in exact arithmetic |

The Lean theorems say nothing about floating point. The replay of `formal/vectors/cs.json` checks
the Lean definitions against R's values on every case, including two rows where R's x87
accumulation selects a different set than exact arithmetic would.
[formal/README.md](../formal/README.md) gives the vector format, the cases the vectors pin down,
and each model's limits.

Run one model with the helpers directly. They run TLC unless `TLC_ENGINE` names everystate:

```bash
export TLC_ENGINE=everystate
bash <skill-dir>/scripts/tlc-matrix.sh formal/tla/RefinePool.matrix
python3 <skill-dir>/scripts/mutate.py formal/tla/RefinePool.mutations
```

Kani checks the production functions themselves, for every input within a harness's bounds, and
says nothing about larger inputs. These harnesses guard arithmetic that the output bits depend on.

| Harnesses | What they check | Bounds |
|---|---|---|
| `rmath/arma/rng.rs` `sort_*` and `heap_sort_*` | The port of libstdc++'s `std::sort`, which `randperm` orders its draws with, never reads out of bounds or overflows. It returns its packets as a permutation in ascending order of value, with ties in input order at 8 packets of any value and at 16 packets valued 0 to 2. On ten recorded inputs `sort` leaves tied packets where GCC 16.2.0's `std::sort` does, one of them through the fall-back to `heap_sort`, and on two `heap_sort` leaves them where `std::partial_sort` does. | 8 packets of any value; 16 packets valued 0 to 2, which the insertion sort alone sorts; 17 packets valued 0 or 1 through one partition and the unguarded tail; `heap_sort` alone at 8 and 9. Recorded inputs of 17, 34 and 37 packets for `sort` and of 17 and 18 for `heap_sort`. `sort` itself on symbolic input at 17 is behind `cfg(kani_heavy)` and has not finished. |
| `rmath/arma/rng.rs` `randi_*`, `tempering_is_injective`, `next_u64_*`, `from_seed_*`, `mt19937_64_*` and `randperm_*` | `randi` scales every 64-bit draw to at most 2^31 - 1, so `as i32` truncates it as Armadillo's `(int)` cast does and never saturates. The tempering is a bijection, so the harness's symbolic state reaches every draw. `next_u64` refills a spent buffer and stays inside its 312 words. `ArmaRng::new()` holds libstdc++'s state for seed 5489, its draws and refilled words are libstdc++'s, and `randperm`, `random_order` and `randi` on that stream return what Armadillo 14.2.2 and susieR's `random_order_impl` do. | Every `u64` and any 312 words; eight crafted words; the seeded stream through `random_order(10, 2)`, `random_order(3, 0)` and `randperm` of 0, 1, 2 and 7 |
| `rmath/rng.rs` | R's `rbits` takes `bits / 16 + 1` draws and keeps the low `bits` bits of their 16-bit chunks, the first draw most significant, and `mask_bits` never panics at any width. `unif_rand` draws strictly inside (0, 1), and `chunk16` maps each such draw to a 16-bit chunk. `unif_index` returns the first draw below a whole bound up to 2^52, and draws nothing for a NaN bound, one at most 0 or one above 2^52. `sample`'s shuffle stays in bounds and emits distinct values, each at the step that drew it. The Mersenne Twister indexes inside its 624 words from any position R's `.Random.seed` can hold, moves one word per draw, and seeds itself with 4357 only at position 625. | `rbits` up to 52 bits from any 624 words; `unif_index` when one of its first two draws is below the bound, with `index_bits` exact; pools of up to 6; `genrand` from any position up to `i32::MAX`, with `sgenrand` stubbed |
| `parity/node.rs` | The parity check's f64 rule. `classify` sorts every bit pattern into R's NA, another NaN or a number as `R_IsNA` and `ISNAN` do. `same_f64` matches R's NA only with an NA, another NaN only with a NaN that is not NA, and a number only with its own bits, so `+0.0` and `-0.0` differ, and it is an equivalence. `ulp_distance` is 0 exactly when the bits match, is symmetric, and counts each step from a finite double to its neighbour further from zero, infinity included, as 1 on either sign. `repeated_names`, which `List::duplicate_names` calls, reports each name that appears more than once, NA included, once, in order of its second appearance. | Every `u64`; up to 4 names, each NA or one of two names, with `u8` standing in for `String` |
| `rmath/linpack.rs` | R's QR routines, which `lm_fit` and the univariate regressions call. `dqrdc2`, `dqrsl` and `dqrls` stay in bounds and never panic or wrap. `dqrdc2` returns a rank of at most min(n, p) and a pivot that is a permutation. `dqrls` hands each response its own solve and zeroes the coefficients past the rank. At rank 0 `dqrsl` returns `y` untransformed, and it stops back-substituting at a zero diagonal. `QrJob` decodes every job code digit by digit. On four fixed inputs `dqrdc2` and `dqrsl` return R 4.5.2's bits. `lm_fit`'s own checks never panic, it refuses more columns than R's integer holds, and it hands `dqrls` only conformable finite data and the caller's `tol`. | `dqrdc2` on every shape up to 2 by 2 and with a side of 3, `dqrsl` up to 3 rows, `dqrls` up to 2 by 2 with 2 responses, the BLAS stubbed in these; a 2 by 2 intercept design, a zero column, and R's 2 by 2 and 3 by 2 factorizations with the real BLAS, against R on macOS arm64 |
| `rmath/blas.rs` | `for_each_chunk` hands each element to exactly one call and makes at most `threads` calls; Kani runs its threaded lines, with each spawned chunk run in place. `threads_for` returns 1 to `max_threads` and more than one thread only for enough work. The row-partitioned `dgemv_n` gives each output the reference sweep's operands in its order, whatever `y` held, the column-blocked `dgemv_t` gives each output one dot product's operands in their order, and `dgemm_nn`, `dgemm_tn`, `dgemm_nt`, `dsyrk_ut` and `dsyrk_un` match their reference loop nests' operand order bit for bit. A product with no output rows returns an empty matrix. The real `update` runs in no default harness: an order-sensitive stand-in replaces it, and the oracle tests check its arithmetic. | Up to 8 elements; `dgemv_n` on 3 by 5, 2 by 4, 3 by 1, 2 by 6 and 1 by 3 on every thread count up to its rows, and 1 by 9 on one; `dgemv_t` on 2 by 9 on one thread and 1 by 17 on two; each `dgemm` on one shape on 2 threads and each `dsyrk` on one shape on 1 to 3; every `usize` for `threads_for` |

Beside each of these files a `.mutations` file plants bugs in it, and Kani catches each one with
agent-formal-verify 0.4.23's mutation runner: 12 in `parity/node.rs`, 25 in `rmath/arma/rng.rs`, 15 in
`rmath/rng.rs`, 23 in `rmath/linpack.rs` and 27 in `rmath/blas.rs`. No workflow runs these mutations.

## What these gates do not cover

- A hand-written `for` loop that accumulates `f64`, and a function that fuses by calling a helper
  from `rmath/`. The parity corpus is the check for both.
- `numeric-flags` reads text, not a compiler's parse, so it refuses or misses some spellings:
  - A line inside a multi-line `/* */` comment reads as code, so prose there that names a banned
    flag is refused.
  - A C call to a function named `target` with an argument that is not a string, such as
    `boost::target(e, g)`, and an upper-case `-xNAME` in R, Python or Rust code are refused and
    take a reason.
  - Intel's `ARROWLAKE-S`, `GRANITERAPIDS-D` and `GRACEMONT` codes, which clang 21 builds with
    FMA, pass in lower case, because the table lacks them. `-xIVYBRIDGE` is refused, though
    clang gives Ivy Bridge no FMA.
  - GCC's `__optimize__` spelling of the `optimize` attribute, MSVC's `/fp:contract` and
    `-fcx-limited-range` pass.
- `cargo-test-targets` accepts a name that is a test in any crate, not only in the one `-p`
  selects, because most commands name the package on another line or through a wrapper. It skips
  names that come from a shell variable, such as the target lists in `oracle/test-generated.sh`
  and the arguments to `oracle/rust-lane.sh` and `oracle/macos/lanes.sh`. It reads each line on its
  own, except that a line ending in `--test \` carries over to the next. It does not read `[[test]]` tables or `autotests = false`, which no crate uses.
- Under everystate, the action check explores a run again only when it holds at most 500,000
  distinct states. Two runs of `ArmaRngLock` and two of `LdEigen` hold 509,808 to 647,244, and
  every action already fires in a smaller run, so both checks pass. An action that fired only in a
  larger run would turn the check into a NOTE that names `TLC_ENGINE=tlc`.
- `workflow-permissions` caps a workflow at 100,000 nodes, not bytes, so a long scalar that many
  aliases repeat can take hundreds of megabytes before the lint decides.
- Other crates, integration tests under `crates/*/tests`, benches and the Python wrapper are not
  scanned by `fused-math` or `iter-reductions`. `crates/susie-core/src` is the only scope, and `SCOPE`
  in `tools/lint/src/fused_math.rs` is where another crate is added when it starts doing
  floating-point math. Unit tests inside `crates/susie-core/src` are scanned.

## Base-against-head equivalence

A change that should alter no output, such as a refactor, proves it by running the corpus at its
base commit and at its head and requiring every case to match bit for bit. On macOS arm64,
`oracle/macos/equivalence.sh` runs it in two worktrees, one at the base and one at the head:

```sh
oracle/macos/equivalence.sh write <base-worktree> <out-dir> \
  binary64=<linux-corpus> host=<macos-corpus>
oracle/macos/equivalence.sh compare <head-worktree> <out-dir> \
  binary64=<linux-corpus> host=<macos-corpus>
```

`binary64` runs the Linux corpus that `tools/reproduce.sh` makes under the `Binary64` profile, and
`host` runs the macOS corpus that `oracle/macos/run.sh oracle/gen_corpus.R` makes under the macOS
profile. `Binary64` is plain binary64 arithmetic with a 64-bit `long double`, so the x87 paths of
the x86_64 Linux profile do not run on a Mac. Name one or both profiles. For each, `write` runs
two ignored tests at the base. `crates/susie-core/tests/loop_equivalence.rs` dumps every case's
inputs, output, messages and, where the corpus case has one, trace in golden format, with a
`status.txt` that records a refusal, a load error or a panic.
`crates/susie-core/tests/loop_passes.rs` writes one line per case with the number of products with
the predictor matrix that the fit computed and reused. Those counts can change while the outputs
match. Only the cases that the golden harness sends straight to its fit get counts. The rest are
`skip`, such as the getters and outcome slices, whose fits record no counts, and calls the
harness has no entry for. A case that does not load is `load-error`, and one that panics is
`panic`.

`compare` runs the first test against those dumps with `parity::compare_cases` at default options,
and diffs the second test's pass counts against the base's. One `write` serves any number of
`compare` runs. `LOOP_EQ_SLICES`, a comma-separated list of slice names, limits the equivalence
test to those slices, and the test fails on a name that is not a slice. The test also fails when
the slices it runs hold no case. A case that never reaches a fit in base or head, such as a call
the harness has no entry for (`susie_get_cs`, `susie_ser` or `univariate_regression`, for
example), matches on its `status.txt` alone, so this test does not check its output. Each run
prints one `NOT RUN` line per such status with its count.

A worktree that lacks either test, such as a base older than them, gets the copy in the script's
own checkout for the run, and the copy is removed afterwards. Each mode writes the worktree's
commit, its count of changed files, the corpus and the slices to `<out-dir>/<profile>/<mode>.txt`,
and `compare` prints the base's record. The script exits 1 when a case differs, a pass count
differs, the base dumps are missing, or a test fails to build or run. Each test runs through
`tools/require-tests.py`, so a renamed test cannot pass by running nothing. Logs go to
`<out-dir>/<profile>/<mode>-<test>.log`. Each mode builds its worktree in release. On an Apple
Silicon Mac a run of both profiles takes about four and a half minutes after the first build.

## Updating a pin

Update a version in one place and everywhere it appears together: the hook `rev` in
`prek.toml` (the SHA and the `frozen:` comment), a `uses:` SHA and its comment in a
workflow, `tool:` in `taiki-e/install-action`, `KANI_VERSION`, `CARGO_FUZZ_VERSION` or the nightly
date in `fuzz.yml`. Dependabot keeps the `uses:` SHAs and lockfiles current with a 7-day cooldown.
It skips `hypothesis`, `numpy` and `pytest-randomly`, which `uv.lock` resolves to different versions
per Python version, and the oracle base image, which `oracle/oracle.lock` pins. The `agent-formal-verify` `ref:` in
`formal.yml` names the release whose helpers checked the models. `EVERYSTATE_VERSION` and
`EVERYSTATE_SHA256` there name the everystate release that checked them and the SHA-256 of its
`everystate-linux-x64.tar.gz`, which the release page lists. Dependabot does not update them. A
bump changes both, and the version in the `cargo install` line and text of
[formal/README.md](../formal/README.md#run-the-checks) with them. Those helpers need everystate
0.4.6 or later.
