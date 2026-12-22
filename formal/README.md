# Formal models of susieR's control flow

This directory holds two kinds of model. The TLA+ models of the port's thread protocols,
`RefinePool`, `ArmaRngLock` and `LdEigen`, are listed in
[the Formal models section of docs/validation.md](../docs/validation.md#formal-models). This file
describes the other kind, the models of susieR's control flow.

susieR's output depends on arithmetic in most places, and only the golden corpus can prove
the Rust port matches it there. In two places, control flow decides the output instead: the
IBSS outer loop, and credible-set construction. This directory models those two places.

R generates vectors for each model, and a checker confirms that the model agrees with every one
of them. `crates/susie-core/tests/formal_cs_vectors.rs` replays `cs.json` against the port, bit for
bit, and `crates/susie-core/src/fit/converge/tests.rs` (`ibss_control_vectors_match_r`) replays the 38
`CYCLE_WINDOW = 5` cases of `ibss_control.json` through the production `drive_ibss_loop`
with scripted sweep and variance inputs. The corpus lanes cover the numerical steps.

| Artifact | Follows (susieR 2.0.0, commit `4134b03`) | Describes (Rust, `crates/susie-core/src/`) | Checked by |
|---|---|---|---|
| [`tla/IBSSLoop.tla`](tla/IBSSLoop.tla), with [`tla/IBSSInputs.tla`](tla/IBSSInputs.tla) | `R/susie_workhorse.R:64-117`: the fixed-L loop, its step order, `max_iter`, and the non-convergence message and warning. `R/model_methods.R:196-300` (`check_convergence.default`): the skipped iteration 1, the rule `diff >= 0 && diff < tol`, the ELBO-decrease and NA/Inf messages, the PIP fallback, and the `lambda_bias_diff` guard. `R/susie_utils.R:298-363`: PIP convergence with cycle detection up to lag 5 and cycle averaging | `fit/ibss.rs` (`fit::ibss`) and `fit/converge.rs` (`fit::converge`) | everystate over [`tla/IBSSLoop.matrix`](tla/IBSSLoop.matrix); [`tla/IBSSLoop.mutations`](tla/IBSSLoop.mutations) |
| [`vectors/ibss_control.json`](vectors/ibss_control.json), from [`vectors/gen_ibss_control.R`](vectors/gen_ibss_control.R) | The same lines. Each case runs susieR's real loop and convergence code on a scripted fit | `fit::ibss` and `fit::converge` | [`vectors/check_ibss.py`](vectors/check_ibss.py) replays every case through `IBSSLoop.tla`, [`vectors/ibss_replay.mutations`](vectors/ibss_replay.mutations) lists port bugs the vectors must reject, and [`converge/tests.rs`](../crates/susie-core/src/fit/converge/tests.rs) (`ibss_control_vectors_match_r`) replays the 38 `CYCLE_WINDOW = 5` cases through `drive_ibss_loop` |
| [`lean/Model/CredibleSet.lean`](lean/Model/CredibleSet.lean) | `R/susie_utils.R:2568-2581` (`n_in_CS_x`, `in_CS_x`) and `R/susie_get_functions.R:335` (`which`) | `post/cs.rs` (`in_cs_x`) | `lake build`, the Lean checker's axiom audit, [`lean/Model/CredibleSet.mutations`](lean/Model/CredibleSet.mutations) |
| [`lean/Model/CsDedup.lean`](lean/Model/CsDedup.lean) | `R/susie_get_functions.R:326-445` (`susie_get_cs`): the `V`, null-column and `duplicated` filters, the purity filter, and ordering by purity | `post/cs.rs` (`susie_get_cs`) | the same, with [`lean/Model/CsDedup.mutations`](lean/Model/CsDedup.mutations) |
| [`lean/Model/Pip.lean`](lean/Model/Pip.lean) | `R/susie_get_functions.R:634-682` (`susie_get_pip`) | `post/pip.rs` (`susie_get_pip`) | the same, with [`lean/Model/Pip.mutations`](lean/Model/Pip.mutations) |
| [`vectors/cs.json`](vectors/cs.json), from [`vectors/gen_cs.R`](vectors/gen_cs.R) | The same lines, plus `get_purity` (`R/susie_utils.R:2621-2649`) for each set's purity | `post/cs.rs` and `post/pip.rs` | [`vectors/check_cs.py`](vectors/check_cs.py) runs every case through the Lean definitions, and [`formal_cs_vectors.rs`](../crates/susie-core/tests/formal_cs_vectors.rs) through `in_cs_x`, `susie_get_cs` and `susie_get_pip` |

## Run the checks

[`check.sh`](check.sh) runs everystate and the mutation runner over every TLA+ model, both vector
checkers, the Lean checker and the Lean mutations. It exits 0 when everything passes, 1 on any
failure, 3 when a tool is missing and nothing failed, and 2 on a usage error. The script needs
the `skills/formal-verify` directory of `michael-denyer/agent-formal-verify` at the release that
`.github/workflows/formal.yml` pins, which holds `tlc-matrix.sh`, `lean-check.sh` and `mutate.py`.
It also needs Python 3, elan with the toolchain named in [`lean/lean-toolchain`](lean/lean-toolchain),
and everystate at the version that `EVERYSTATE_VERSION` in `formal.yml` pins, 0.4.6 at present. The
`cargo install` line below installs everystate on `PATH`; set `EVERYSTATE` to its path if it is
elsewhere. `setup.sh tla` then checks that everystate runs, and `setup.sh lean` installs the Lean
toolchain:

```bash
cargo install --locked --version 0.4.6 everystate
FORMAL_VERIFY_DIR=<agent-formal-verify>/skills/formal-verify
TLC_ENGINE=everystate bash "$FORMAL_VERIFY_DIR/scripts/setup.sh" tla
bash "$FORMAL_VERIFY_DIR/scripts/setup.sh" lean "$PWD/formal/lean"
FORMAL_VERIFY_DIR="$FORMAL_VERIFY_DIR" bash formal/check.sh
```

`check.sh` sets `TLC_ENGINE=everystate` when `TLC_ENGINE` is unset or blank. `TLC_ENGINE=tlc` runs the same
checks with TLC instead, which needs Java 11 or later and the
[tla2tools 1.7.4 JAR](https://github.com/tlaplus/tlaplus/releases/tag/v1.7.4) saved as
`~/.cache/tla/tla2tools-v1.7.4.jar`.

The Lean project depends on Mathlib `v4.34.1`. The first run fetches Mathlib's prebuilt files
with `lake exe cache get`, which needs network access and about 6 GB of disk.

The vectors are committed. Regenerating them needs Docker and the `susie-oracle:dev` image:

```bash
formal/vectors/regen.sh
```

`oracle/run.sh` copies only `oracle/` and `tests/fixtures/` into the container. So
[`vectors/regen.sh`](vectors/regen.sh) passes each generator's text to `Rscript` as an argument
and evaluates it there.

## Vector format

Both files share these conventions:

* Every double is a 16-digit hex string holding its IEEE 754 binary64 bit pattern, most
  significant byte first. In Rust, read one with `f64::from_bits(u64::from_str_radix(s, 16)?)`.
  NA and NaN keep their payloads.
* Indices are 1-based, as in R.
* Each file records the oracle (R version, platform, `sizeof_longdouble`, BLAS, LAPACK, susieR
  commit) in `oracle`.
* A message is `{"class": "message" | "warning", "text": ...}`. The text is `conditionMessage`,
  with the trailing newline that `message()` adds. This is the same form as in
  `docs/golden-format.md`.

### `ibss_control.json`

Each case runs `susie_workhorse` itself, with susieR's `check_convergence.default`,
`check_alpha_pip_cycle_convergence` and `susie_get_pip`. Only the arithmetic is scripted:

* `ibss_fit` sets `model$alpha` to `script[i].alpha`. It also sets `model$V` to `script[i].V` and
  `model$runtime$lambda_bias_diff` to `script[i].lambda_bias_diff` when those are not null.
* `get_objective` returns `script[i].elbo`.
* `update_model_variance` adds 1 to `sigma2`, which starts at 1.

The model has class `susie`, with the case's `V` and `null_index`, so the PIP inside the
convergence check drops pruned effects and the null column, as in a real fit. `params` holds
`convergence_method`, `tol`, `max_iter`, `pip_stall_window` (null means susieR's 5) and
`prior_tol`. `model` holds `alpha0`, the initial alpha.

`expected` holds what the loop returns for that script, which a port driven with the same script
must reproduce:

* `niter`, `converged` and `convergence_reason` (null when R leaves it NULL).
* `alpha`, bit for bit. This is the cycle average when the loop stopped on a cycle.
* `elbo`, which is `elbo[2:(iter + 1)]`, and `sigma2`.
* `messages`, in order and with exact text.
* `events`, the order of the scripted calls:
  * `fit` events carry `sigma2_seen` and the tokens of the alpha the fit started from.
  * `check` events carry R's `converged`, `convergence_reason`, and `alpha_history` after the
    check, each entry as the set of tokens whose matrix is bit-identical to it.

`derived` holds the arithmetic R compared, so the model can read it directly:

* `elbo_diff[i]` is `elbo[i + 1] - prev_elbo`.
* `lag_diff[i]` lists, for the check at iteration `i`, the state diff
  `max(max|alpha - alpha_h|, max|PIP - PIP_h|)` against each entry of the history that check
  starts from, lag 1 first. `PIP_h` is the PIP R stored with that entry. The generator records the
  diffs at every check, on the PIP path or not, with susieR's own expressions.
* `tokens` names every alpha the loop could hold: `a0`, `a1` and so on, and `avg@i` for the
  cycle average made at iteration `i`.

Tags group the cases:

* `lambda` marks cases that set `lambda_bias_diff`, which only the `R_mismatch` path does.
  `pip_stall_window` cannot be set through `susie()`, so `pip-window-2` is tagged `internal`.
* `elbo` or `pip` names the convergence method. The other tags mark which rule a case exercises:
  `threshold`, `nonfinite`, `cycle`, `history`, `prune`, `message` or `max_iter`.

### `cs.json`

Each case calls `susie_get_cs(res, X, Xcorr, coverage, min_abs_corr, median_abs_corr, dedup,
squared, n_purity)`, with `res = list(alpha, V, null_index)`. It also calls `susie_get_pip` on
the same `res` with class `susie` and `prior_tol = 1e-9`. `inputs` holds every argument.

For each alpha row, `effects` records the parts of `in_CS_x`:

* `sorted` (`sort(x, decreasing = TRUE)`) and its `cumsum`.
* `n` (`n_in_CS_x`) and `order` (`order(x, decreasing = TRUE)`).
* `members` (`which(in_CS_x(x) != 0)`) and `claimed_coverage` (`sum(x[members])`).
* `purity` (`get_purity(members, ...)`), computed before any filtering.

`expected.sets` is susieR's return value:

* `cs`, a list of `{name, members}`.
* `cs_index`, `coverage` and `purity`, with its `columns` and `rows`.
* `requested_coverage`.
* `cs: null` stands for `cs = NULL`.

Without `X` or `Xcorr`, R returns no `cs_index` and no `purity`; each name `L<k>` carries the
effect index. `expected.pip` is the PIP vector. `pip_exact` marks cases whose alphas are dyadic,
so R computes the PIP without rounding.

## What the floating-point vectors pin down

R's `cumsum` and `sum` accumulate in x87 80-bit extended precision on x86_64 Linux. They round
each partial sum to a 64-bit significand and store doubles. `check_cs.py` confirms this bit for
bit on all 57 alpha rows, for both the cumulative sums and every claimed coverage.

Two rows show that the port must reproduce this accumulation, not exact arithmetic or plain
double addition:

* **`coverage-half-ulp`:** 0.5 + (0.45 − 2⁻⁵⁴) is half an ulp below 0.95 and rounds up to it. R
  selects 2 variables; exact arithmetic selects 3.
* **`coverage-long-double`:** R reaches 0.95 at 4 terms. Exact arithmetic needs 6, and plain
  double accumulation never reaches it.

The IBSS vectors depend on IEEE subtraction (`1.001 - 1 < 0.001`, case `elbo-inexact-tol`). They
also depend on the PIP's long-double `prod` inside the state diff. The model takes both as inputs
rather than modelling them.

The PIP history holds the PIPs R stored, not PIPs recomputed from the alpha history. Each entry's
PIP is taken under the prior variances `V` of the iteration that stored it, and the first entry,
`prev_alpha`, under the `V` of the first PIP-path check. In a real fit `V` changes every iteration
and can drop below `prior_tol`. Two cases pin this down:

* **`pip-history-stores-pip`:** `V[2]` drops to 0 while alpha stays the same. R does not converge
  until the next iteration, because it compares against a PIP stored under the old `V`. A port
  that recomputed the history's PIPs would converge one iteration early.
* **`elbo-history-init-current-v`:** the first history entry takes its PIP under the current `V`.

## The TLA+ model

`IBSSLoop.tla` is a state machine with one step per call in the loop: `Fit`, `Objective`,
`Check`, then `Variance` unless the check converged, and `Finish`. It does not model arithmetic.
Instead, the module `IBSSInputs` supplies:

* what each iteration produces;
* how `elbo - prev_elbo` compares with `tol`: `fail` (NA or infinite), `dec` (below −tol),
  `conv` (in [0, tol)) or `other`;
* at each check, which history entries lie within `tol` of the current alpha, by lag.

The committed `IBSSInputs.tla` explores small abstract domains:

* **ELBO values:** integers with `Tol = 2`, so diffs of −3 to 3 fall on every boundary. The value
  99 stands for NA.
* **Alphas:** up to five tokens. An entry is close to the current alpha when the tokens are close,
  and closeness need not be transitive. These inputs make closeness a function of the two alphas
  alone. The replay instead reads R's per-lag diffs, which include the stored PIPs.
* **Settings:** windows of 1, 2 and 5, `max_iter` up to 6, and the lambda guard on or off.
* **NaN inputs:** two runs add an alpha holding a NaN, and with it a `lambda_bias_diff` that may be
  NaN. The replay's inputs hold no NaN.

`check_ibss.py` swaps in an `IBSSInputs` built from the R vectors. It then requires the loop to
reproduce each case's outcome and trace, with no R outcome ever used as an input.

Under every exploration input, everystate checks that:

| Property | Guarantee |
|---|---|
| `IterBound`, `Termination` | The loop never runs more than `max_iter` iterations, and always finishes |
| `StepOrder` | Each iteration is fit, objective, check, then the variance update unless that check converged; nothing follows a converged check |
| `VarianceCount` | sigma2 is refreshed after every iteration except a converged one: the fit at iteration `i` sees `i - 1` updates, and a run ends with `niter - [converged]` of them |
| `NoConvergenceAtIter1` | Iteration 1 is never checked, so it never converges and never takes the PIP path |
| `ElboRule`, `ElboConverse` | The ELBO rule converges only on `0 <= diff < tol` with no pending lambda change, and after iteration 1 on every such diff |
| `PipRule`, `PipConverse` | The PIP rule converges only on a fixed point or a cycle with no pending lambda change, and on every one |
| `PrevElboIsLastElbo` | Each diff is taken against the previous iteration's ELBO, even a non-finite one. An NA at iteration k therefore sends iteration k + 1 down the PIP path too |
| `AveragingOnlyOnCycle` | Alpha is averaged only on the PIP path, at the shortest lag from 2 to min(window, history) that is within tol when lag 1 is not. The average covers the last lag − 1 history entries and the current alpha |
| `HistoryGrowth` | The PIP history stays NULL until the first PIP-path check, then grows only on PIP-path checks, up to the window. Under `convergence_method = "elbo"`, ELBO-path iterations leave it stale |
| `VarianceReadsCheckedAlpha`, `SweepReadsCurrentAlpha` | The variance update reads the alpha the check left, averaged or not, with the fit's own fitted values, and each sweep reads the products of the alpha it starts from, an average included |
| `NaNStops`, `TerminationOrStop` | In the runs with NaN inputs, no check completes on a NaN diff or on a NaN `lambda_bias_diff` that would converge. The loop stops at that check, after its objective and its non-finite message, and nothing runs after it; every run ends or stops |
| `MessageRule` | The NA/infinite message fires exactly on a failed diff under `"elbo"`, and the ELBO-decrease message exactly on `diff < -tol` on the ELBO path |
| `WarningRule` | The non-convergence message and warning come last, exactly when the loop ends unconverged, and only after `max_iter` iterations |

Here, an invariant is a property that holds in every reachable state. `Termination` is a
liveness property: something good eventually happens. It assumes weak fairness: a step that
stays possible is eventually taken. everystate explores 368,538 distinct states over 10 runs, the
same count as TLC, and 11 reach checks confirm that the runs visit the states the properties are
about. Examples are a
lag-5 cycle, a cycle average kept after the lambda guard un-converges, a stale-history
comparison, and a stop on a NaN diff and on a NaN `lambda_bias_diff`. Each of the 24 mutations in
`IBSSLoop.mutations` breaks the property it names.

The replay holds all 39 R cases in one run. Every R outcome agrees with the model,
including every check's alpha history and every fit's `sigma2`. Each of the 14 port bugs in
`ibss_replay.mutations` makes the replay disagree with R. Examples are appending the history on
every iteration, choosing the longest lag, refreshing sigma2 on the converged iteration,
ignoring the lambda guard, and seeding the history with the initial alpha.

## The Lean proofs

These theorems hold for every input under their stated hypotheses, in any ordered field (such
as ℚ or ℝ). They are statements about exact arithmetic and say nothing about floating point.
`lake build` checks every proof. The Lean checker then rejects any `sorry`, any declaration
that rests on an axiom other than `propext`, `Classical.choice` and `Quot.sound`, and any
change to the frozen statements in the `.statements` files. The mutation runner detects every
planted bug: 5 in `CredibleSet.mutations`, 7 in `CsDedup.mutations` and 4 in `Pip.mutations`.

### `CredibleSet`

`members x c` is `which(in_CS_x(x, c) != 0)`, 0-based. `membersWith` is the same thing with
`n` taken from given cumulative sums.

* **The shortest descending prefix that reaches coverage:**
  * `members_shortest`: when the alphas are non-negative and not empty, and coverage is at most
    their sum, the members' alphas sum to at least `coverage`, and every shorter prefix of the
    descending alphas falls short.
  * `selected_prefix_reaches` and `shorter_prefix_below` state the two halves separately.
  * `all_selected_of_short`: when the sum is below `coverage`, `n = length(x) + 1` and every
    variable is selected, as `o[1:(p+1)]` gives in R.
* **Order:**
  * `tie_rule`: of two equal alphas, the lower index is selected whenever the higher one is.
  * `larger_first`: a larger alpha is selected whenever a smaller one is.
  * `sortDesc_pairwise` and `sortDesc_perm`: the sorted values are descending and hold the same
    values as `x`.
* **The reported set:** `membersWith_sorted` says members come in increasing index order.
  `membersWith_length` gives `min(n, length(x))` members. `membersWith_sum` says their alphas
  sum to the first `n` descending values.
* **Bounded check:** with up to four alphas from {0, 1/4, 1/2, 3/4} and six coverages, `members`
  agrees with an independent rank-and-search construction. The inputs include a tie split by the
  cutoff and a row that falls short of coverage.

### `CsDedup`

* **`mem_outIdx_iff`:** an effect comes out exactly when all of these hold:
  * `V` keeps it;
  * its set is not empty and misses the null column;
  * under `dedup`, no earlier effect has the same set, whether or not that effect was filtered;
  * on the purity branch, it clears the purity filter, which uses OR across the active
    thresholds.
* **`duplicate_dropped` and `filtered_set_vanishes`:** the `duplicated` quirk. A set equal to
  any earlier set never comes out, so a set whose first holder `V` filters out vanishes entirely.
* **Output shape:**
  * `sets_nodup`: under `dedup`, the returned sets are distinct.
  * `outIdx_ordered`: on the purity branch, sets come by the ordering column, largest first,
    with ties in effect order.
  * `outIdx_effect_order`: without `X` or `Xcorr`, sets come in effect order.
  * `outIdx_none_iff`: `cs = NULL` exactly when no candidate survives, or, on the purity branch,
    none is kept.
* **Bounded check:** about 60,000 combinations of up to three effects and every flag agree with
  a separately written specification.

### `Pip`

* `pip_mem_unit`: `0 <= 1 - prod(1 - alpha_l) <= 1` when every `alpha_l` is in [0, 1].
* `pip_mono` and `pip_mono_at`: raising any alpha, or one alpha with the rest fixed, never
  lowers the PIP.
* `pip_sublist_le`: dropping effects, as the `V > prior_tol` pruning does, never raises it.

### The replay

`check_cs.py` turns every `cs.json` case into `#guard` checks: 286 at present. Each is fed R's
inputs as exact rationals.

* **Selection:** for every row, `order`, `n` and the members, computed from R's own cumulative
  sums, must equal R's values. Exact `n` must equal R's `n` on every row except the two
  boundary rows above, where the checker requires them to differ.
* **`susie_get_cs`:** the whole result must equal R's `cs` with `cs_index`, in order. This must
  hold from R's cumulative sums for every case, and in exact arithmetic for every case without a
  boundary row.
* **PIP:** `pipMatrix` must equal R's PIP exactly on the two dyadic cases.

## Limits

* **Rosetta:** the vectors were generated on Apple Silicon under Rosetta, which is treated as
  development-only evidence. A second run of `regen.sh` reproduced both files byte for
  byte, so regenerating on native x86_64 Linux and diffing the bytes settles it.
* **Out of scope:**
  * the greedy-L outer loop (`susie_workhorse.R:21-62`), the SuSiE-ash pass and `refine`;
  * `verbose` output;
  * `cs_extension_corr` (`susie_get_functions.R:377-381`), and `n_purity` sampling in
    `get_purity`;
  * the arithmetic of the ELBO, the state diff and purity, which the vectors record but no
    model checks.
* **`max_iter`:** the TLA+ runs use `max_iter` up to 6, the vectors up to 10, and both assume
  `max_iter >= 1`.
* **Floating point:** the Lean theorems hold for exact values only. Every floating-point claim
  above comes from the R vectors and `check_cs.py`, not from a proof.
