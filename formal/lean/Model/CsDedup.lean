import Model.CredibleSet
import Mathlib.Data.List.Dedup

/-!
# Credible-set filtering, dedup, extension, purity and ordering: `susie_get_cs`

Follows susieR 2.0.0 (commit 4134b03), `susie_get_cs` (`R/susie_get_functions.R:298-446`; the
model covers lines 326-441) and `extend_cs_by_correlation` (`:457-488`), from the per-effect sets
to the returned list. The Rust port is `post::cs::susie_get_cs`
(`crates/susie-core/src/post/cs.rs`) and, in the same file, its helpers
`select_candidate_effects` and `filter_and_order_by_purity`, and `extend_cs_by_correlation`.

* lines 327-344 (`select_candidate_effects`): an effect is a candidate when `V > 1e-9` (or `V`
  is not numeric), its set is non-empty and, with `null_index > 0`, its set does not hold the null
  column. `Effect.vKeep` takes the `V` verdict as given; `vKeepOf` builds it from `V`
  (`vKeepOf_getD`: strictly above the tolerance, so `V = 1e-9` drops its effect);
* lines 348-350 (`select_candidate_effects`): with `dedup = TRUE`,
  `include_idx * (!duplicated(cs))`. `duplicated` runs over all `L` sets, so a set equal to an
  earlier set is dropped even when that earlier set was itself filtered out above. Both then
  vanish;
* lines 352-358 (`susie_get_cs`): no candidate left gives `cs = NULL`;
* lines 366-373 (`susie_get_cs`): without `X` or `Xcorr`, the candidates in effect order,
  unfiltered by purity and not extended;
* lines 377-381 (`susie_get_cs`): with `cs_extension_corr`, each candidate's set becomes
  `sort(unique(c(cs, setdiff(in_tight_ld, null_index))))` (`extend`) and its claimed coverage is
  summed again over the extended set. This runs after dedup, so dedup never sees an extended set
  and two returned sets can be equal once extended (the first `rowsR` guard below: {1} and {2}
  both become {1, 2} and both come out). `rowsR_ext_superset` and `rowsR_ext_null_free`: an
  extended set keeps every member and never gains the null column;
* lines 384-390 (`susie_get_cs`): `PreparedCorr::purity` on each candidate's set, extended when
  extension is on, one candidate at a time in effect order. It draws from the RNG when a set
  has more than `n_purity` members, so the stream depends on which sets are scored, in which
  order, and on their extended sizes (`purities` threads the RNG state; a `V`-filtered effect
  draws nothing);
* lines 408-419 (`filter_and_order_by_purity`): a set is kept when it clears an active threshold
  (`min_abs_corr` on the min column, `median_abs_corr` on the median column, either one), or
  always when neither is set; none kept gives `cs = NULL`;
* lines 433-441 (`filter_and_order_by_purity`): the kept sets in
  `order(purity[, col], decreasing = TRUE)` order, `col` the min column when `min_abs_corr` is
  set, else the median column when `median_abs_corr` is set, else the min column. R's order is
  stable, so ties keep effect order.

`outIdx` and `getCS` take each effect's purity as given. `rowsR` follows R's and `cs.rs`'s own
indexing (`effect_indices` and `kept`, `is_pure` and `pure`, `ordering` over positions in
`is_pure`) and returns, per row, the 1-based effect, its set, its claimed coverage and its
purity. `rowsR_eq` proves those rows are `outIdx`'s effects in `outIdx`'s order, each with its
own set, coverage and purity, given that `get_purity` run over the candidates' sets in effect
order yields the purities `outIdx` reads. `get_purity`, `in_tight_ld` and the coverage sums are
given functions. Thresholds arrive already squared when `squared = TRUE` (lines 411, 415;
`filter_and_order_by_purity`). The Rust port must reproduce `formal/vectors/cs.json`.

Exact arithmetic in an ordered field only; nothing here describes floating point.

## Outside the model

An ordered field has no NaN and no error, so the following are described, not modelled. The
crafted fixtures named below are in `tests/fixtures/post/post-crafted/` and are replayed by
`cs_crafted_cases_match_oracle_fixtures` (`crates/susie-core/tests/post.rs`, Linux only).

* NaN `V`. R's `V > 1e-9` is NA; `* (lengths(cs) > 0)` (line 340) and the dedup `*` (line 349)
  keep it NA (`NA * 0` is NA), and only the null-column `& !(null_index %in% s)` (lines 341-344)
  turns it into a value (`NA & FALSE` is FALSE). Any NA left makes `sum(include_idx) == 0` stop
  with "missing value where TRUE/FALSE needed". `select_candidate_effects` carries NA as `None`,
  sets `Some(false)` when the set holds the null column, leaves `None` alone in dedup and returns
  `PostError::MissingValue`. Fixture `v-nan` (`V = (NaN, 1)`).
* `V` of the wrong length. `vKeepOf` assumes `V` has one entry per effect. R does not check:
  `V > 1e-9` is recycled against the sets (line 340). On the pinned susieR 2.0.0 with two
  effects, `V = 1` keeps both and `V = 0` drops both, silently, and a `V` of length 3 warns
  "longer object length is not a multiple of shorter object length" and returns a third set,
  `NULL`, with coverage `NA`. `susie_get_cs` returns `PostError::Shape` for any length other
  than `L` (documented in `docs/susier-divergences.md`). `cs_attainable` (`post/attainable.rs`)
  passes such a `V` on as it is, so `susie_get_cs` compares its length with the number of
  attained effects, not with `L`. With no attained effect it returns before that check.
* Argument errors. A threshold outside `[0, 1]` or not finite stops in R (lines 306-312) and
  returns `PostError::Threshold` from `check_threshold`; fixture `errors`, calls
  `min_high` and `median_negative`. One variable with several effects returns
  `PostError::OneVariable` from `susie_get_cs`; fixture `one-variable`. A NaN coverage stops in
  `in_cs_x` (see `CredibleSet`); fixture `error-paths`, call `coverage_nan`.
* `Xcorr` shape (fixes e81310d1 and d3769b11). With `check_symmetric`, a non-square `Xcorr`
  that `Rfast::is.symmetric` would read past returns `PostError::Shape`; one it calls
  asymmetric returns `PostError::NonConformableArrays`, as R's `Xcorr + t(Xcorr)` fails; an
  asymmetric square one is symmetrized with a warning. All three are in
  `PreparedCorr::prepare` (`post/corr.rs`). Fixtures `nonsquare-xcorr-tall-asym`, `nonsquare-xcorr-wide`,
  `nonsquare-xcorr-wide-const`, `nonsymmetric-xcorr`, and `error-paths` call `nonsquare_xcorr`.
* NaN purity. In R, `purity[, 1] >= t` is NA for a NaN purity; `FALSE | NA` is NA, which
  `which(keep)` drops, and `TRUE | NA` is TRUE, so with both thresholds set the other column can
  still keep the set. With neither set, `keep[] <- TRUE` keeps it, and `order(...,
  decreasing = TRUE)` puts it last. `filter_and_order_by_purity` gets the same verdicts from
  `>=` being false on NaN and the same order from `order_decreasing` putting NaN last. Fixture
  `errors`, call `nan_purity`, covers the default `min_abs_corr = 0.5` drop. No crafted fixture
  has both thresholds `NULL` and a NaN purity, or a NaN purity that the other threshold keeps.
* Extension inputs. `in_tight_ld` (`columns_above`, called by `extend_cs_by_correlation`) reads
  `|corr| > threshold` and treats a column holding a NaN as not tight, as R's
  `which(colSums(...) > 0)` drops the NA; for a `scaled_XtX` it returns positions within the set
  (the `CsCorr::ScaledXtX` arm). The `PostError::SubscriptOutOfBounds` of its subscripts, and of
  the coverage that `susie_get_cs` sums again, are outside `extend`. The committed fixtures
  `tests/fixtures/m3/getters2/extension-*` (nine cases, among them `extension-susie`,
  `extension-ss` and `extension-rss`) are replayed by `m3_fixtures_match_the_oracle`
  (`crates/susie-core/tests/m3.rs`), on Linux only. Whether any of them makes two sets
  extend to the same set is not checked.
* Callers. `finish` (`fit/finalize.rs`) passes the fit's `alpha`, `V` and `cs_extension_corr`.
  `Mismatch::after_init_update` (`fit/mismatch/mod.rs`) passes one row of `alpha`, so dedup has
  nothing to compare. `cs_attainable` (`post/attainable.rs`) first subsets `alpha` to the
  attained effects, and `V` with it when `V` has one entry per effect (R 541-543), so
  `duplicated` runs over the subset, and an effect the attainable filter drops no longer takes a
  later copy of its set down with it. It passes no correlation, so `susie_get_cs` returns before
  extension and purity, and `cs_attainable` maps the effect indices back afterwards. The Python
  getter `cs` (`crates/susie-py/src/getters.rs`) passes the caller's fit, correlation and options.

Source read at 1f3130bf8a97bd9be3fed85b83f0e087c5624997.
-/

set_option linter.unusedSectionVars false

namespace CsDedup

open CredibleSet

variable {α : Type*} [Field α] [LinearOrder α] [IsStrictOrderedRing α]

/-- What `susie_get_cs` holds for one effect when it filters. -/
structure Effect (α : Type*) where
  /-- `cs[[l]]`: the members, 1-based, in increasing order. -/
  set : List ℕ
  /-- `V[l] > 1e-9`, or `TRUE` when `V` is not numeric (line 329). -/
  vKeep : Bool
  /-- `get_purity(cs[[l]], ...)`: min, mean and median |corr| (line 388). -/
  purity : α × α × α

/-- Effect `l`, or an empty effect past the end. -/
def get (es : List (Effect α)) (l : ℕ) : Effect α := es.getD l ⟨[], false, (0, 0, 0)⟩

/-- `duplicated(cs)[l]`: some earlier effect has the same set, filtered or not. -/
def duplicated (es : List (Effect α)) (l : ℕ) : Bool :=
  (List.range l).any (fun i => (get es i).set == (get es l).set)

/-- Effect `l` is still a candidate after lines 327-351. -/
def included (es : List (Effect α)) (nullIdx : ℕ) (dedup : Bool) (l : ℕ) : Bool :=
  (get es l).vKeep && !(get es l).set.isEmpty &&
    !(decide (0 < nullIdx) && (get es l).set.contains nullIdx) && !(dedup && duplicated es l)

/-- The purity filter (lines 408-418). -/
def keep (minThr medThr : Option α) (pur : α × α × α) : Bool :=
  match minThr, medThr with
  | none, none => true
  | some a, none => decide (a ≤ pur.1)
  | none, some m => decide (m ≤ pur.2.2)
  | some a, some m => decide (a ≤ pur.1) || decide (m ≤ pur.2.2)

/-- The ordering column (lines 433-434). -/
def key (minThr medThr : Option α) (pur : α × α × α) : α :=
  if minThr.isSome then pur.1 else if medThr.isSome then pur.2.2 else pur.1

/-- The candidates, 0-based, in effect order. -/
def candidates (es : List (Effect α)) (nullIdx : ℕ) (dedup : Bool) : List ℕ :=
  (List.range es.length).filter (included es nullIdx dedup)

/-- The candidates that pass the purity filter. -/
def kept (es : List (Effect α)) (nullIdx : ℕ) (dedup : Bool) (minThr medThr : Option α) :
    List ℕ :=
  (candidates es nullIdx dedup).filter (fun l => keep minThr medThr (get es l).purity)

/-- One ordering key per effect. -/
def keys (es : List (Effect α)) (minThr medThr : Option α) : List α :=
  es.map (fun e => key minThr medThr e.purity)

/-- The effects `susie_get_cs` returns, 0-based, in output order; `none` is `cs = NULL`.
`purity = false` is the branch without `X` or `Xcorr`. -/
def outIdx (es : List (Effect α)) (nullIdx : ℕ) (dedup purity : Bool) (minThr medThr : Option α) :
    Option (List ℕ) :=
  if candidates es nullIdx dedup = [] then none
  else if !purity then some (candidates es nullIdx dedup)
  else if kept es nullIdx dedup minThr medThr = [] then none
  else some (sortBy (keys es minThr medThr) (kept es nullIdx dedup minThr medThr))

/-- `susie_get_cs`'s `cs` with `cs_index`: each returned set with its 1-based effect index. -/
def getCS (es : List (Effect α)) (nullIdx : ℕ) (dedup purity : Bool) (minThr medThr : Option α) :
    Option (List (ℕ × List ℕ)) :=
  (outIdx es nullIdx dedup purity minThr medThr).map (List.map fun l => (l + 1, (get es l).set))

/-- The per-effect sets from the alpha rows, through `in_CS_x` with the given cumulative sums. -/
def effectsOf (rows cums : List (List α)) (c : α) (vKeep : List Bool) (pur : List (α × α × α)) :
    List (Effect α) :=
  ((rows.zip cums).zip (vKeep.zip pur)).map fun ⟨⟨x, cs⟩, ⟨v, p⟩⟩ =>
    ⟨(membersWith cs x c).map (· + 1), v, p⟩

/-- `include_idx` from `V` (R 327-329, `select_candidate_effects`): `V[l] > 1e-9` for a numeric
`V`, and `TRUE` for a `V` that is not numeric (`none`; Rust's `v: None`). `tol` is the double
`1e-9`. -/
def vKeepOf (V : Option (List α)) (tol : α) (L : ℕ) : List Bool :=
  (List.range L).map fun l => match V with
    | none => true
    | some v => decide (tol < v.getD l 0)

/-- `extend_cs_by_correlation` on one set (R 457-474):
`sort(unique(c(cs, setdiff(in_tight_ld, null_index))))`, the `setdiff` only when
`null_index > 0`. `inTight s` is R's `in_tight_ld` for the set `s`, taken as given: the columns
whose absolute correlation with some member exceeds the threshold, or, for a `scaled_XtX`,
positions within the set (the `CsCorr::ScaledXtX` arm). -/
def extend (inTight : List ℕ → List ℕ) (nullIdx : ℕ) (s : List ℕ) : List ℕ :=
  ((s ++ (inTight s).filter (fun j => !(decide (0 < nullIdx) && j == nullIdx))).mergeSort
    (fun a b => decide (a ≤ b))).dedup

/-- `get_purity` on each set in turn, threading the RNG state: `sample` draws when a set has more
than `n_purity` members, so the sets and their order fix the stream (R 384-390, the purity loop
of the Rust `susie_get_cs`). -/
def purities {σ : Type*} (gp : σ → List ℕ → (α × α × α) × σ) : List (List ℕ) → σ → List (α × α × α)
  | [], _ => []
  | st :: rest, s => (gp s st).1 :: purities gp rest (gp s st).2

/-- The purity branch of `susie_get_cs` (R 360-441) as R and `cs.rs` index it:
`inc` is `effect_indices` (Rust's `kept`), `pur[i]` the purity of the `i`-th candidate, `isPure`
holds positions in `inc` (Rust's `pure`), and `order` sorts positions in `isPure`. Each row is
the 1-based effect, its set, its claimed coverage and its purity. `ext` is the extension step
(`id` when `cs_extension_corr` is `NULL`), applied after dedup and before purity (R 377-381);
`cov l s` is `sum(alpha[l, s])` (R 336-339, 379-380). `gp` is `get_purity`, run from RNG state
`s₀`. -/
def rowsR {σ : Type*} (es : List (Effect α)) (nullIdx : ℕ) (dedup : Bool)
    (minThr medThr : Option α) (ext : List ℕ → List ℕ) (cov : ℕ → List ℕ → α)
    (gp : σ → List ℕ → (α × α × α) × σ) (s₀ : σ) :
    Option (List (ℕ × List ℕ × α × (α × α × α))) :=
  let inc := candidates es nullIdx dedup
  let sets := inc.map fun l => ext (get es l).set
  let pur := purities gp sets s₀
  let isPure := (List.range inc.length).filter fun i => keep minThr medThr (pur.getD i (0, 0, 0))
  let ky := isPure.map fun i => key minThr medThr (pur.getD i (0, 0, 0))
  if inc = [] then none
  else if isPure = [] then none
  else some ((order ky).map fun k =>
    let i := isPure.getD k 0
    let l := inc.getD i 0
    (l + 1, sets.getD i [], cov l (sets.getD i []), pur.getD i (0, 0, 0)))

/-! ## Which effects come out -/

variable {es : List (Effect α)} {nullIdx : ℕ} {dedup purity : Bool} {minThr medThr : Option α}

theorem mem_candidates {l : ℕ} :
    l ∈ candidates es nullIdx dedup ↔ l < es.length ∧ included es nullIdx dedup l = true := by
  simp [candidates]

theorem mem_kept {l : ℕ} :
    l ∈ kept es nullIdx dedup minThr medThr ↔
      l ∈ candidates es nullIdx dedup ∧ keep minThr medThr (get es l).purity = true := by
  simp [kept]

/-- What `outIdx` returns when it returns a list. -/
theorem outIdx_some {out : List ℕ} (h : outIdx es nullIdx dedup purity minThr medThr = some out) :
    (purity = false ∧ out = candidates es nullIdx dedup) ∨
      (purity = true ∧ out = sortBy (keys es minThr medThr) (kept es nullIdx dedup minThr medThr)) := by
  unfold outIdx at h
  split_ifs at h with h1 h2 h3
  · cases purity
    · simp only [Option.some.injEq] at h
      exact Or.inl ⟨rfl, h.symm⟩
    · simp at h2
  · cases purity
    · simp at h2
    · simp only [Option.some.injEq] at h
      exact Or.inr ⟨rfl, h.symm⟩

theorem mem_outIdx {out : List ℕ} (h : outIdx es nullIdx dedup purity minThr medThr = some out)
    {l : ℕ} :
    l ∈ out ↔ l < es.length ∧ included es nullIdx dedup l = true ∧
      (purity = true → keep minThr medThr (get es l).purity = true) := by
  unfold outIdx at h
  split_ifs at h <;> cases h <;> cases purity <;>
    simp_all [candidates, kept, (sortBy_perm _ _).mem_iff, and_comm]

theorem duplicated_iff {l : ℕ} :
    duplicated es l = true ↔ ∃ i < l, (get es i).set = (get es l).set := by
  simp [duplicated, List.any_eq_true, List.mem_range]

/-- An effect comes out exactly when `V` keeps it, its set is non-empty, its set misses the null
column, no earlier effect (filtered or not) has the same set when `dedup` is on, and, on the
purity branch, it clears the purity filter. -/
theorem mem_outIdx_iff {out : List ℕ} (h : outIdx es nullIdx dedup purity minThr medThr = some out)
    {l : ℕ} :
    l ∈ out ↔ l < es.length ∧ (get es l).vKeep = true ∧ (get es l).set ≠ [] ∧
      (0 < nullIdx → nullIdx ∉ (get es l).set) ∧
      (dedup = true → ∀ i < l, (get es i).set ≠ (get es l).set) ∧
      (purity = true → keep minThr medThr (get es l).purity = true) := by
  rw [mem_outIdx h]
  have hinc : included es nullIdx dedup l = true ↔ (get es l).vKeep = true ∧
      (get es l).set ≠ [] ∧ (0 < nullIdx → nullIdx ∉ (get es l).set) ∧
      (dedup = true → ∀ i < l, (get es i).set ≠ (get es l).set) := by
    have hne : (!(get es l).set.isEmpty) = true ↔ (get es l).set ≠ [] := by simp
    have hn : (!(decide (0 < nullIdx) && (get es l).set.contains nullIdx)) = true ↔
        (0 < nullIdx → nullIdx ∉ (get es l).set) := by
      by_cases hpos : 0 < nullIdx <;> simp [hpos]
    have hd : (!(dedup && duplicated es l)) = true ↔
        (dedup = true → ∀ i < l, (get es i).set ≠ (get es l).set) := by
      cases dedup
      · simp
      · simp only [Bool.true_and, Bool.not_eq_true', Bool.eq_false_iff]
        rw [ne_eq, duplicated_iff]
        simp
    unfold included
    simp only [Bool.and_eq_true]
    rw [hne, hn, hd]
    tauto
  rw [hinc]
  tauto

/-- The `duplicated` quirk: with `dedup = TRUE`, a set equal to any earlier effect's set never
comes out, whether or not that earlier effect came out itself. -/
theorem duplicate_dropped (hd : dedup = true) {out : List ℕ}
    (h : outIdx es nullIdx dedup purity minThr medThr = some out) {i j : ℕ} (hij : i < j)
    (hset : (get es i).set = (get es j).set) : j ∉ out := by
  have hdup : duplicated es j = true :=
    List.any_eq_true.mpr ⟨i, List.mem_range.mpr hij, by simp [hset]⟩
  have hc : j ∉ candidates es nullIdx dedup := by simp [candidates, included, hd, hdup]
  unfold outIdx at h
  split_ifs at h <;> cases h
  · exact hc
  · rw [(sortBy_perm _ _).mem_iff, kept, List.mem_filter]
    exact fun hj => hc hj.1

/-- So a set whose first holder `V` filters out vanishes: neither that effect nor any later
effect with the same set comes out. -/
theorem filtered_set_vanishes (hd : dedup = true) {out : List ℕ}
    (h : outIdx es nullIdx dedup purity minThr medThr = some out) {i j : ℕ}
    (hv : (get es i).vKeep = false) (hij : i < j) (hset : (get es i).set = (get es j).set) :
    i ∉ out ∧ j ∉ out := by
  have hdup : duplicated es j = true :=
    List.any_eq_true.mpr ⟨i, List.mem_range.mpr hij, by simp [hset]⟩
  have hc : ∀ l ∈ out, l ∈ candidates es nullIdx dedup := by
    unfold outIdx at h
    split_ifs at h <;> cases h
    · exact fun _ hl => hl
    · exact fun l hl => (List.mem_filter.mp ((sortBy_perm _ _).mem_iff.mp hl)).1
  exact ⟨fun hi => by simpa [candidates, included, hv] using hc i hi,
    fun hj => by simpa [candidates, included, hd, hdup] using hc j hj⟩

/-- With `dedup = TRUE`, the returned sets are pairwise distinct. -/
theorem sets_nodup (hd : dedup = true) {out : List ℕ}
    (h : outIdx es nullIdx dedup purity minThr medThr = some out) :
    (out.map fun l => (get es l).set).Nodup := by
  have hnd : out.Nodup := by
    rcases outIdx_some h with ⟨_, rfl⟩ | ⟨_, rfl⟩
    · exact (List.nodup_range).filter _
    · exact (sortBy_perm _ _).nodup_iff.mpr (((List.nodup_range).filter _).filter _)
  rw [List.Nodup, List.pairwise_map]
  refine hnd.imp_of_mem (fun {a b} ha hb hab heq => ?_)
  rcases Nat.lt_or_gt_of_ne hab with hlt | hlt
  · exact duplicate_dropped hd h hlt heq hb
  · exact duplicate_dropped hd h hlt heq.symm ha

/-- On the purity branch, sets come out by the ordering column, largest first, and ties in
effect order. -/
theorem outIdx_ordered {out : List ℕ} (hp : purity = true)
    (h : outIdx es nullIdx dedup purity minThr medThr = some out) :
    out.Pairwise (Before (keys es minThr medThr)) := by
  unfold outIdx at h
  split_ifs at h with h1 h2 <;> cases h
  · simp [hp] at h2
  · exact sortBy_pairwise _ _

/-- Without `X` or `Xcorr`, sets come out in effect order. -/
theorem outIdx_effect_order {out : List ℕ} (hp : purity = false)
    (h : outIdx es nullIdx dedup purity minThr medThr = some out) : out.Pairwise (· < ·) := by
  rcases outIdx_some h with ⟨_, rfl⟩ | ⟨hp', _⟩
  · exact List.Pairwise.filter _ List.pairwise_lt_range
  · simp [hp] at hp'

/-- `cs = NULL` exactly when no candidate survives, or, on the purity branch, none is kept. -/
theorem outIdx_none_iff :
    outIdx es nullIdx dedup purity minThr medThr = none ↔
      candidates es nullIdx dedup = [] ∨
        (purity = true ∧ kept es nullIdx dedup minThr medThr = []) := by
  unfold outIdx
  split_ifs <;> cases purity <;> simp_all

/-! ## `V`, extension, purity order and the returned rows -/

/-- An effect passes the `V` test exactly when it exists and, for a numeric `V`, its entry is
strictly above `1e-9`. -/
theorem vKeepOf_getD {V : Option (List α)} {tol : α} {L l : ℕ} :
    (vKeepOf V tol L).getD l false = true ↔ l < L ∧ ∀ v, V = some v → tol < v.getD l 0 := by
  unfold vKeepOf
  rw [List.getD_eq_getElem?_getD]
  by_cases hl : l < L
  · cases V <;> simp [hl]
  · simp [hl]

private theorem getD_map_lt {β γ : Type*} {f : β → γ} {l : List β} {i : ℕ} (d : γ) (d' : β)
    (h : i < l.length) : (l.map f).getD i d = f (l.getD i d') := by
  simp [List.getD_eq_getElem?_getD, h]

private theorem range_map_getD {β : Type*} (l : List β) (d : β) :
    (List.range l.length).map (fun i => l.getD i d) = l := by
  apply List.ext_getElem (by simp)
  intro k h1 h2
  simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h2]

private theorem getD_lt_of_pairwise {l : List ℕ} (hl : l.Pairwise (· < ·)) {a b : ℕ}
    (hab : a < b) (hb : b < l.length) : l.getD a 0 < l.getD b 0 := by
  simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hb,
    List.getElem?_eq_getElem (show a < l.length by omega), Option.getD_some]
  exact List.pairwise_iff_getElem.mp hl a b (by omega) hb hab

private theorem getD_mem_of_lt {l : List ℕ} {i : ℕ} (h : i < l.length) : l.getD i 0 ∈ l := by
  simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h, Option.getD_some]
  exact List.getElem_mem h

private theorem filter_range_getD {β : Type*} (C : List ℕ) (f : ℕ → β) (q : β → Bool) (d : β) :
    ((List.range C.length).filter (fun i => q ((C.map f).getD i d))).map (C.getD · 0) =
      C.filter (fun l => q (f l)) := by
  conv_rhs => rw [← range_map_getD C 0]
  rw [List.filter_map]
  congr 1
  exact List.filter_congr (fun i hi => by
    rw [getD_map_lt d 0 (List.mem_range.mp hi)]; rfl)

/-- Each returned row of `rowsR`, before the purity is matched up, is a candidate's index and its
extended set. -/
private theorem mem_rowsR {σ : Type*} {es : List (Effect α)} {nullIdx : ℕ} {dedup : Bool}
    {minThr medThr : Option α} {ext : List ℕ → List ℕ} {cov : ℕ → List ℕ → α}
    {gp : σ → List ℕ → (α × α × α) × σ} {s₀ : σ} {rows : List (ℕ × List ℕ × α × (α × α × α))}
    (h : rowsR es nullIdx dedup minThr medThr ext cov gp s₀ = some rows) {r} (hr : r ∈ rows) :
    ∃ l ∈ candidates es nullIdx dedup, r.1 = l + 1 ∧ r.2.1 = ext (get es l).set := by
  unfold rowsR at h
  dsimp only at h
  split_ifs at h with h1 h2
  cases h
  obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hr
  rw [mem_order, List.length_map] at hk
  set isPure := (List.range (candidates es nullIdx dedup).length).filter fun i =>
    keep minThr medThr ((purities gp ((candidates es nullIdx dedup).map fun l =>
      ext (get es l).set) s₀).getD i (0, 0, 0))
  have hi : isPure.getD k 0 < (candidates es nullIdx dedup).length :=
    List.mem_range.mp (List.mem_of_mem_filter (getD_mem_of_lt hk))
  exact ⟨_, getD_mem_of_lt hi, rfl, getD_map_lt [] 0 hi⟩

/-- `cs_extension_corr` never drops a member: each returned set holds its effect's set. -/
theorem rowsR_ext_superset {σ : Type*} {es : List (Effect α)} {nullIdx : ℕ} {dedup : Bool}
    {minThr medThr : Option α} {inTight : List ℕ → List ℕ} {cov : ℕ → List ℕ → α}
    {gp : σ → List ℕ → (α × α × α) × σ} {s₀ : σ} {rows : List (ℕ × List ℕ × α × (α × α × α))}
    (h : rowsR es nullIdx dedup minThr medThr (extend inTight nullIdx) cov gp s₀ = some rows) :
    ∀ r ∈ rows, ∀ j ∈ (get es (r.1 - 1)).set, j ∈ r.2.1 := by
  intro r hr j hj
  obtain ⟨l, -, h1, h2⟩ := mem_rowsR h hr
  rw [h1, Nat.add_sub_cancel] at hj
  rw [h2]
  unfold extend
  rw [List.mem_dedup, List.mem_mergeSort, List.mem_append]
  exact Or.inl hj

/-- `cs_extension_corr` never adds the null column, so with `null_index > 0` no returned set
holds it, extended or not. -/
theorem rowsR_ext_null_free {σ : Type*} {es : List (Effect α)} {nullIdx : ℕ} {dedup : Bool}
    {minThr medThr : Option α} {inTight : List ℕ → List ℕ} {cov : ℕ → List ℕ → α}
    {gp : σ → List ℕ → (α × α × α) × σ} {s₀ : σ} {rows : List (ℕ × List ℕ × α × (α × α × α))}
    (h0 : 0 < nullIdx)
    (h : rowsR es nullIdx dedup minThr medThr (extend inTight nullIdx) cov gp s₀ = some rows) :
    ∀ r ∈ rows, nullIdx ∉ r.2.1 := by
  intro r hr
  obtain ⟨l, hl, -, h2⟩ := mem_rowsR h hr
  have hinc := (mem_candidates.mp hl).2
  have hnull : nullIdx ∉ (get es l).set := by
    intro hn
    simp [included, h0, hn] at hinc
  rw [h2]
  unfold extend
  rw [List.mem_dedup, List.mem_mergeSort, List.mem_append, List.mem_filter]
  rintro (hn | ⟨-, hn⟩)
  · exact hnull hn
  · simp [h0] at hn

/-- The rows `susie_get_cs` returns on the purity branch, as R and `cs.rs` index them, are the
effects `outIdx` picks, in its order, each with its own set (extended by `ext`), its own claimed
coverage and its own purity, provided `get_purity` run over the candidates' sets in effect order
from RNG state `s₀` gives the purities the filter and order read. So purity is computed for
every candidate, in effect order, and for nothing else, and `cs_index` does not depend on
`ext`. -/
theorem rowsR_eq {σ : Type*} {es : List (Effect α)} {nullIdx : ℕ} {dedup : Bool}
    {minThr medThr : Option α} {ext : List ℕ → List ℕ} {cov : ℕ → List ℕ → α}
    {gp : σ → List ℕ → (α × α × α) × σ} {s₀ : σ}
    (hpur : purities gp ((candidates es nullIdx dedup).map fun l => ext (get es l).set) s₀ =
      (candidates es nullIdx dedup).map fun l => (get es l).purity) :
    rowsR es nullIdx dedup minThr medThr ext cov gp s₀ =
      (outIdx es nullIdx dedup true minThr medThr).map (List.map fun l =>
        (l + 1, ext (get es l).set, cov l (ext (get es l).set), (get es l).purity)) := by
  unfold rowsR outIdx
  dsimp only
  rw [hpur]
  set C := candidates es nullIdx dedup with hC
  set P := C.map fun l => (get es l).purity with hP
  set isPure := (List.range C.length).filter fun i => keep minThr medThr (P.getD i (0, 0, 0))
  have hCs : C.Pairwise (· < ·) := List.Pairwise.filter _ List.pairwise_lt_range
  have hIs : isPure.Pairwise (· < ·) := List.Pairwise.filter _ List.pairwise_lt_range
  have hIlt : ∀ k < isPure.length, isPure.getD k 0 < C.length := fun k hk =>
    List.mem_range.mp (List.mem_of_mem_filter (getD_mem_of_lt hk))
  have hkept : isPure.map (C.getD · 0) = kept es nullIdx dedup minThr medThr :=
    filter_range_getD C (fun l => (get es l).purity) (keep minThr medThr) (0, 0, 0)
  set E : ℕ → ℕ := fun k => C.getD (isPure.getD k 0) 0
  have hmono : ∀ a b, a < isPure.length → b < isPure.length → (a ≤ b ↔ E a ≤ E b) := by
    intro a b ha hb
    constructor
    · intro hab
      rcases Nat.eq_or_lt_of_le hab with rfl | hlt
      · exact le_rfl
      · exact le_of_lt (getD_lt_of_pairwise hCs (getD_lt_of_pairwise hIs hlt hb) (hIlt b hb))
    · intro hab
      by_contra hba
      exact absurd hab (not_le.mpr
        (getD_lt_of_pairwise hCs (getD_lt_of_pairwise hIs (not_le.mp hba) ha) (hIlt a ha)))
  have hval : ∀ k < isPure.length,
      val (isPure.map fun i => key minThr medThr (P.getD i (0, 0, 0))) k =
        val (keys es minThr medThr) (E k) := by
    intro k hk
    have hE : E k < es.length := (mem_candidates.mp (getD_mem_of_lt (hIlt k hk))).1
    unfold val keys
    rw [getD_map_lt (0 : α) 0 hk, getD_map_lt (0 : α) ⟨[], false, (0, 0, 0)⟩ hE, hP,
      getD_map_lt ((0, 0, 0) : α × α × α) 0 (hIlt k hk)]
    rfl
  have hEmap : (List.range isPure.length).map E = isPure.map (C.getD · 0) := by
    conv_rhs => rw [← range_map_getD isPure 0]
    rw [List.map_map]
    rfl
  have hord : (order (isPure.map fun i => key minThr medThr (P.getD i (0, 0, 0)))).map E =
      sortBy (keys es minThr medThr) (kept es nullIdx dedup minThr medThr) := by
    unfold order sortBy
    rw [List.map_mergeSort (s := fun i j => decide (Before (keys es minThr medThr) i j))]
    · rw [List.length_map, ← hkept, hEmap]
    · intro a ha b hb
      rw [List.length_map, List.mem_range] at ha hb
      simp only [Before, hval a ha, hval b hb, hmono a b ha hb]
  have hnil : isPure = [] ↔ kept es nullIdx dedup minThr medThr = [] := by
    rw [← hkept, List.map_eq_nil_iff]
  by_cases h1 : C = []
  · simp [h1]
  · by_cases h2 : isPure = []
    · simp [h1, h2, hnil.mp h2]
    · simp only [h1, h2, (not_congr hnil).mp h2, ite_false, Bool.not_true, Option.map_some,
        Bool.false_eq_true]
      rw [← hord, List.map_map]
      congr 1
      apply List.map_congr_left
      intro k hk
      rw [mem_order, List.length_map] at hk
      simp only [Function.comp_apply, E, getD_map_lt ([] : List ℕ) 0 (hIlt k hk),
        getD_map_lt ((0, 0, 0) : α × α × α) 0 (hIlt k hk), P]

/-! ## Witnesses

Each property with hypotheses has a `.witness` that proves, on concrete effects over ℚ, that its
hypotheses can all hold at once. That is the only thing a witness shows. A property whose only
hypothesis is the `IsStrictOrderedRing` instance gets a witness that ℚ is such a field. -/

private theorem mem_candidates.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List (Effect α)) (_ : ℕ) (_ : Bool) (_ : ℕ), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], 0, false, 0, inferInstance⟩

private theorem mem_kept.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List (Effect α)) (_ : ℕ) (_ : Bool) (_ _ : Option α) (_ : ℕ), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], 0, false, none, none, 0, inferInstance⟩

/-- One effect, no filter and no purity branch: `outIdx` returns `some [0]`. -/
private theorem outIdx_some.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (es : List (Effect α)) (nullIdx : ℕ) (dedup purity : Bool) (minThr medThr : Option α)
    (out : List ℕ),
    IsStrictOrderedRing α ∧ outIdx es nullIdx dedup purity minThr medThr = some out :=
  ⟨ℚ, inferInstance, inferInstance, [⟨[1], true, (0, 0, 0)⟩], 0, false, false, none, none, [0],
    inferInstance, by decide⟩

private theorem mem_outIdx.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (es : List (Effect α)) (nullIdx : ℕ) (dedup purity : Bool) (minThr medThr : Option α)
    (out : List ℕ) (_ : ℕ),
    IsStrictOrderedRing α ∧ outIdx es nullIdx dedup purity minThr medThr = some out :=
  ⟨ℚ, inferInstance, inferInstance, [⟨[1], true, (0, 0, 0)⟩], 0, false, false, none, none, [0],
    0, inferInstance, by decide⟩

private theorem duplicated_iff.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List (Effect α)) (_ : ℕ), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], 0, inferInstance⟩

private theorem mem_outIdx_iff.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (es : List (Effect α)) (nullIdx : ℕ) (dedup purity : Bool) (minThr medThr : Option α)
    (out : List ℕ) (_ : ℕ),
    IsStrictOrderedRing α ∧ outIdx es nullIdx dedup purity minThr medThr = some out :=
  ⟨ℚ, inferInstance, inferInstance, [⟨[1], true, (0, 0, 0)⟩], 0, false, false, none, none, [0],
    0, inferInstance, by decide⟩

/-- Two effects with the set {1, 2}: with `dedup`, only the first comes out. -/
private theorem duplicate_dropped.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (es : List (Effect α)) (nullIdx : ℕ) (dedup purity : Bool) (minThr medThr : Option α)
    (out : List ℕ) (i j : ℕ), IsStrictOrderedRing α ∧ dedup = true ∧
    outIdx es nullIdx dedup purity minThr medThr = some out ∧ i < j ∧
    (get es i).set = (get es j).set :=
  ⟨ℚ, inferInstance, inferInstance, [⟨[1, 2], true, (0, 0, 0)⟩, ⟨[1, 2], true, (0, 0, 0)⟩], 0,
    true, false, none, none, [0], 0, 1, inferInstance, rfl, by decide, by decide, rfl⟩

/-- The quirk: `V` filters effect 0, and dedup drops effect 1, which has the same set. -/
private theorem filtered_set_vanishes.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (es : List (Effect α)) (nullIdx : ℕ) (dedup purity : Bool) (minThr medThr : Option α)
    (out : List ℕ) (i j : ℕ), IsStrictOrderedRing α ∧ dedup = true ∧
    outIdx es nullIdx dedup purity minThr medThr = some out ∧ (get es i).vKeep = false ∧
    i < j ∧ (get es i).set = (get es j).set :=
  ⟨ℚ, inferInstance, inferInstance,
    [⟨[1, 2], false, (0, 0, 0)⟩, ⟨[1, 2], true, (0, 0, 0)⟩, ⟨[4, 5], true, (0, 0, 0)⟩], 0,
    true, false, none, none, [2], 0, 1, inferInstance, rfl, by decide, rfl, by decide, rfl⟩

private theorem sets_nodup.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (es : List (Effect α)) (nullIdx : ℕ) (dedup purity : Bool) (minThr medThr : Option α)
    (out : List ℕ), IsStrictOrderedRing α ∧ dedup = true ∧
    outIdx es nullIdx dedup purity minThr medThr = some out :=
  ⟨ℚ, inferInstance, inferInstance, [⟨[1, 2], true, (0, 0, 0)⟩, ⟨[1, 2], true, (0, 0, 0)⟩], 0,
    true, false, none, none, [0], inferInstance, rfl, by decide⟩

/-- The purity branch with one effect that clears `min_abs_corr = 1/4`. -/
private theorem outIdx_ordered.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (es : List (Effect α)) (nullIdx : ℕ) (dedup purity : Bool) (minThr medThr : Option α)
    (out : List ℕ), IsStrictOrderedRing α ∧ purity = true ∧
    outIdx es nullIdx dedup purity minThr medThr = some out :=
  ⟨ℚ, inferInstance, inferInstance, [⟨[1], true, (1/2, 1/2, 1/2)⟩], 0, false, true,
    some (1/4), none, [0], inferInstance, rfl, by
      simp [outIdx, kept, candidates, included, keep, duplicated, sortBy, get]; norm_num⟩

private theorem outIdx_effect_order.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (es : List (Effect α)) (nullIdx : ℕ) (dedup purity : Bool) (minThr medThr : Option α)
    (out : List ℕ), IsStrictOrderedRing α ∧ purity = false ∧
    outIdx es nullIdx dedup purity minThr medThr = some out :=
  ⟨ℚ, inferInstance, inferInstance, [⟨[1], true, (0, 0, 0)⟩, ⟨[2], true, (0, 0, 0)⟩], 0, false,
    false, none, none, [0, 1], inferInstance, rfl, by decide⟩

private theorem outIdx_none_iff.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List (Effect α)) (_ : ℕ) (_ _ : Bool) (_ _ : Option α), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], 0, false, false, none, none, inferInstance⟩

private theorem vKeepOf_getD.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : Option (List α)) (_ : α) (_ _ : ℕ), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, none, 0, 0, 0, inferInstance⟩

/-- One effect {1}, extended by a tight column 2: the row is effect 1 with the set {1, 2}. -/
private theorem rowsR_ext_superset.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (σ : Type) (es : List (Effect α)) (nullIdx : ℕ) (dedup : Bool) (minThr medThr : Option α)
    (inTight : List ℕ → List ℕ) (cov : ℕ → List ℕ → α) (gp : σ → List ℕ → (α × α × α) × σ)
    (s₀ : σ) (rows : List (ℕ × List ℕ × α × α × α × α)) (r : ℕ × List ℕ × α × α × α × α) (j : ℕ),
    IsStrictOrderedRing α ∧
    rowsR es nullIdx dedup minThr medThr (extend inTight nullIdx) cov gp s₀ = some rows ∧
    r ∈ rows ∧ j ∈ (get es (r.1 - 1)).set :=
  ⟨ℚ, inferInstance, inferInstance, Unit, [⟨[1], true, (1, 1, 1)⟩], 0, false, none, none,
    fun _ => [1, 2], fun _ _ => 0, fun s _ => ((1, 1, 1), s), (),
    [(1, extend (fun _ => [1, 2]) 0 [1], 0, (1, 1, 1))],
    (1, extend (fun _ => [1, 2]) 0 [1], 0, (1, 1, 1)), 1, inferInstance,
    by simp [rowsR, candidates, included, duplicated, get, purities, keep, key, order, sortBy],
    List.mem_singleton_self _, by simp [get]⟩

/-- One effect {1} with null column 3 tight with it: the row's set stays {1}. -/
private theorem rowsR_ext_null_free.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (σ : Type) (es : List (Effect α)) (nullIdx : ℕ) (dedup : Bool) (minThr medThr : Option α)
    (inTight : List ℕ → List ℕ) (cov : ℕ → List ℕ → α) (gp : σ → List ℕ → (α × α × α) × σ)
    (s₀ : σ) (rows : List (ℕ × List ℕ × α × α × α × α)) (r : ℕ × List ℕ × α × α × α × α),
    IsStrictOrderedRing α ∧ 0 < nullIdx ∧
    rowsR es nullIdx dedup minThr medThr (extend inTight nullIdx) cov gp s₀ = some rows ∧
    r ∈ rows :=
  ⟨ℚ, inferInstance, inferInstance, Unit, [⟨[1], true, (1, 1, 1)⟩], 3, false, none, none,
    fun _ => [1, 3], fun _ _ => 0, fun s _ => ((1, 1, 1), s), (),
    [(1, extend (fun _ => [1, 3]) 3 [1], 0, (1, 1, 1))],
    (1, extend (fun _ => [1, 3]) 3 [1], 0, (1, 1, 1)), inferInstance, by norm_num,
    by simp [rowsR, candidates, included, duplicated, get, purities, keep, key, order, sortBy],
    List.mem_singleton_self _⟩

/-- One effect, no extension, and a `get_purity` that returns the effect's own purity. -/
private theorem rowsR_eq.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α) (σ : Type)
    (es : List (Effect α)) (nullIdx : ℕ) (dedup : Bool) (_ _ : Option α)
    (ext : List ℕ → List ℕ) (_ : ℕ → List ℕ → α) (gp : σ → List ℕ → (α × α × α) × σ) (s₀ : σ),
    IsStrictOrderedRing α ∧
    purities gp ((candidates es nullIdx dedup).map fun l => ext (get es l).set) s₀ =
      (candidates es nullIdx dedup).map fun l => (get es l).purity :=
  ⟨ℚ, inferInstance, inferInstance, Unit, [⟨[1], true, (1, 1, 1)⟩], 0, false, none, none, id,
    fun _ _ => 0, fun s _ => ((1, 1, 1), s), (), inferInstance, by decide⟩

/-! ## Bounded check

Up to three effects whose sets are {1} or {1, 2}, with either `V` verdict and one of three purity
profiles (min and median on opposite sides of 1/2 either way, or both exactly 1/2, so a set can
sit on a threshold and min and median orders can disagree), under every combination of
`nullIdx` in {0, 2}, `dedup`, the purity branch, and thresholds none, min 1/2, median 1/2, or
min 3/4 with median 1/2. `spec` restates lines 327-441 without `included`, `keep` or `mergeSort`:
it filters with the R conditions written out, keeps with the OR of the active thresholds, picks
the ordering column itself, and orders with insertion sort, which keeps ties in effect order. -/

/-- Insert `a` after every element whose key is at least `a`'s. -/
def insertDesc (k : ℕ → ℚ) (a : ℕ) : List ℕ → List ℕ
  | [] => [a]
  | b :: t => if k b < k a then a :: b :: t else b :: insertDesc k a t

def specKeep (minThr medThr : Option ℚ) (pur : ℚ × ℚ × ℚ) : Bool :=
  (minThr.isNone && medThr.isNone) || minThr.any (· ≤ pur.1) || medThr.any (· ≤ pur.2.2)

/-- The ordering column, restated: the median only when `median_abs_corr` alone is set. -/
def specKey (minThr medThr : Option ℚ) (pur : ℚ × ℚ × ℚ) : ℚ :=
  match minThr, medThr with
  | none, some _ => pur.2.2
  | _, _ => pur.1

def spec (es : List (Effect ℚ)) (nullIdx : ℕ) (dedup purity : Bool) (minThr medThr : Option ℚ) :
    Option (List ℕ) :=
  let ok := (List.range es.length).filter (fun l =>
    (get es l).vKeep && (get es l).set != [] &&
      !(nullIdx != 0 && (get es l).set.contains nullIdx) &&
      !(dedup && (List.range l).any (fun i => (get es i).set == (get es l).set)))
  let pure := ok.filter (fun l => specKeep minThr medThr (get es l).purity)
  let k := fun l => specKey minThr medThr (get es l).purity
  if ok = [] then none
  else if !purity then some ok
  else if pure = [] then none
  else some (pure.foldl (fun acc a => insertDesc k a acc) [])

def profiles : List (ℚ × ℚ × ℚ) := [(1/4, 1/4, 3/4), (3/4, 3/4, 1/4), (1/2, 1/2, 1/2)]

def effectChoices : List (Effect ℚ) :=
  [[1], [1, 2]].flatMap fun st => [true, false].flatMap fun v => profiles.map fun pr => ⟨st, v, pr⟩

def effectLists : ℕ → List (List (Effect ℚ))
  | 0 => [[]]
  | n + 1 => (effectLists n).flatMap (fun es => effectChoices.map (· :: es))

def boundedEffects : List (List (Effect ℚ)) := (List.range 4).flatMap effectLists

def thresholds : List (Option ℚ × Option ℚ) :=
  [(none, none), (some (1/2), none), (none, some (1/2)), (some (3/4), some (1/2))]

#guard boundedEffects.all fun es => [0, 2].all fun n => [true, false].all fun d =>
  [true, false].all fun pu => thresholds.all fun t =>
    outIdx es n d pu t.1 t.2 == spec es n d pu t.1 t.2

/- The quirk is in range: an effect filtered by `V` takes a later identical set down with it. -/
#guard getCS [⟨[1, 2], false, (1, 1, 1)⟩, ⟨[1, 2], true, (1, 1, 1)⟩, ⟨[4, 5], true, (1, 1, 1)⟩]
  0 true true (some (1/2 : ℚ)) none == some [(3, [4, 5])]
/- And dedup = FALSE keeps both copies (formal/vectors/cs.json, dedup-false). -/
#guard getCS [⟨[1, 2], true, (9/10, 9/10, 9/10)⟩, ⟨[1, 2], true, (9/10, 9/10, 9/10)⟩,
  ⟨[4, 5], true, (8/10, 8/10, 8/10)⟩] 0 false true (some (1/2 : ℚ)) none ==
  some [(1, [1, 2]), (2, [1, 2]), (3, [4, 5])]
/- Purity order with a tie (purity-filter-and-order): 0.95, then the two 0.9 sets in effect order. -/
#guard getCS [⟨[1, 2], true, (9/10, 9/10, 9/10)⟩, ⟨[3, 4], true, (4/10, 4/10, 4/10)⟩,
  ⟨[5, 6], true, (95/100, 95/100, 95/100)⟩, ⟨[7, 8], true, (9/10, 9/10, 9/10)⟩]
  0 true true (some (1/2 : ℚ)) none == some [(3, [5, 6]), (1, [1, 2]), (4, [7, 8])]

/-! ### Empty sets and a null column that is a whole set

`effectChoices` holds no empty set, and with `nullIdx = 2` no set is exactly the null column. This
grid runs the same comparison over sets {} and {1} with `nullIdx` in {0, 1}. -/

def effectChoicesEmpty : List (Effect ℚ) :=
  [[], [1]].flatMap fun st => [true, false].flatMap fun v => profiles.map fun pr => ⟨st, v, pr⟩

def effectListsOver (cs : List (Effect ℚ)) : ℕ → List (List (Effect ℚ))
  | 0 => [[]]
  | n + 1 => (effectListsOver cs n).flatMap (fun es => cs.map (· :: es))

#guard ((List.range 4).flatMap (effectListsOver effectChoicesEmpty)).all fun es =>
  [0, 1].all fun n => [true, false].all fun d => [true, false].all fun pu => thresholds.all fun t =>
    outIdx es n d pu t.1 t.2 == spec es n d pu t.1 t.2

/-! ### `V`, extension and the purity rows -/

/- `V > 1e-9` is strict, and a `V` that is not numeric keeps every effect. -/
#guard vKeepOf (some [1 / 10 ^ 9, 1]) (1 / 10 ^ 9 : ℚ) 2 == [false, true]
#guard vKeepOf none (1 / 10 ^ 9 : ℚ) 2 == [true, true]
/- `vKeepOf` feeding `effectsOf`: both alpha rows give the set {1, 2} at coverage 0.9, and
`V = (1e-9, 1)` filters effect 1. With dedup, effect 2's copy of the filtered set vanishes too;
without it, effect 2 comes out. -/
#guard getCS (effectsOf ([[1/2, 1/2], [1/4, 3/4]] : List (List ℚ))
  (([[1/2, 1/2], [1/4, 3/4]] : List (List ℚ)).map fun x => cumsum (sortDesc x)) (9/10)
  (vKeepOf (some [1 / 10 ^ 9, 1]) (1 / 10 ^ 9 : ℚ) 2) [(1, 1, 1), (1, 1, 1)])
  0 true false none none ==
  none
#guard getCS (effectsOf ([[1/2, 1/2], [1/4, 3/4]] : List (List ℚ))
  (([[1/2, 1/2], [1/4, 3/4]] : List (List ℚ)).map fun x => cumsum (sortDesc x)) (9/10)
  (vKeepOf (some [1 / 10 ^ 9, 1]) (1 / 10 ^ 9 : ℚ) 2) [(1, 1, 1), (1, 1, 1)])
  0 false false none none ==
  some [(2, [1, 2])]

/- `extend` keeps the set, adds the tight columns but not the null column, and sorts. -/
#guard extend (fun _ => [1, 2, 3]) 3 [1] == [1, 2]
#guard extend (fun _ => [2]) 0 [1] == [1, 2]
#guard extend (fun _ => [3, 1]) 0 [2] == [1, 2, 3]

/-- A stand-in for `get_purity` that draws once per set: the purity is the number of earlier
draws plus ten times the set's sum, so a row shows both which set was scored and how many
draws came before it. -/
def counterGp (s : ℕ) (st : List ℕ) : (ℚ × ℚ × ℚ) × ℕ :=
  let v : ℚ := s + 10 * st.sum
  ((v, v, v), s + 1)

/- Extension after dedup: {1} and {2} both extend to {1, 2}, and dedup, which ran first, keeps
both. Purity is scored on the extended sets (30 and 31, not 10 and 21), and the claimed coverage
(here the effect's 0-based index) stays with its effect. -/
#guard rowsR ([⟨[1], true, (0, 0, 0)⟩, ⟨[2], true, (0, 0, 0)⟩] : List (Effect ℚ)) 0 true none none
  (extend (fun _ => [1, 2]) 0) (fun l _ => (l : ℚ)) counterGp 0 ==
  some [(2, [1, 2], 1, (31, 31, 31)), (1, [1, 2], 0, (30, 30, 30))]
/- The `V`-filtered middle effect draws nothing: effect 3 is scored by the second draw (31). -/
#guard rowsR ([⟨[1], true, (0, 0, 0)⟩, ⟨[2], false, (0, 0, 0)⟩, ⟨[3], true, (0, 0, 0)⟩] :
  List (Effect ℚ)) 0 true none none id (fun l _ => (l : ℚ)) counterGp 0 ==
  some [(3, [3], 2, (31, 31, 31)), (1, [1], 0, (10, 10, 10))]
/- The purity filter drops the first candidate, so `pure` and the positions in it differ: the
row is effect 3 with its own coverage and purity. -/
#guard rowsR ([⟨[1], true, (0, 0, 0)⟩, ⟨[2], false, (0, 0, 0)⟩, ⟨[3], true, (0, 0, 0)⟩] :
  List (Effect ℚ)) 0 true (some 15) none id (fun l _ => (l : ℚ)) counterGp 0 ==
  some [(3, [3], 2, (31, 31, 31))]

end CsDedup
