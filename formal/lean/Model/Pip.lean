import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Algebra.Order.BigOperators.Group.List
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Algebra.Order.Ring.Rat
import Mathlib.Algebra.Field.Rat
import Mathlib.Tactic.Linarith

/-!
# PIP: `susie_get_pip`

Follows susieR 2.0.0 (commit 4134b03), `susie_get_pip` (`R/susie_get_functions.R:634-682`), and
its Rust port `post::pip::susie_get_pip`, with its helper `pip_rows`
(`crates/susie-core/src/post/pip.rs`). For each variable it returns `1 - prod_l (1 - alpha[l, j])`
over the effects it keeps:

```r
return(as.vector(1 - apply(1 - res, 2, prod)))      # line 681
```

* `pip a` is that expression for one variable, where `a` lists the kept effects' alphas.
* `pipMatrix` applies it column by column to the rows `keep` marks (R 664-665), after dropping
  the null column (R 637-638). R drops it only when `null_index` lies inside alpha, since a
  negative index past the last column drops nothing (`pip_rows` and `susie_get_pip`, fix bda2bb1b).
  `pipMatrix_eq` and `pipMatrix_length` say which columns come out, `pipMatrix_mem_unit` that
  each is in `[0, 1]`, and `pipMatrix_keep_mono` that keeping fewer rows never raises a PIP.
* `pipMatrixW` adds `res$slot_weights` (R 661, 667, 677-680; `pip_rows`). R subsets the
  weights with the rows, `slot_wt[include_idx]` (line 667), and Rust reads `sw[l]` by the
  original row `l`; `pipMatrixW_eq_rows` says each kept row is scaled by its own weight.
* `includeIdx` builds `include_idx` from `V`, `prior_tol`, `prune_by_cs` and `cs_index`
  (R 642-657, `susie_get_pip`); `mem_includeIdx` states it.
* `pipStops` is R's stop at line 665, "subscript out of bounds", when `include_idx` names a row
  past alpha's last, which `V` longer than alpha can do. The Rust `susie_get_pip` stops there too
  (`PostError::SubscriptOutOfBounds`).
* `susieGetPip` puts them together for the inputs where `pipStops` is false. With no effect kept, R scores one zero row with
  `slot_wt <- NULL` (R 669-671) and Rust returns zeros (`susie_get_pip`); `susieGetPip_no_row`
  states the length and that every entry is 0.

These are properties of exact arithmetic in an ordered field (ℚ for the replay, ℝ for the
statements). They say nothing about floating point: `prod` runs in R's `long double`
(`reduce::prod` in `pip_rows`). `formal/vectors/cs.json`'s pip cases are dyadic, so R computes
them exactly and its PIP equals `pipMatrix` bit for bit there.
`crates/susie-core/tests/formal_cs_vectors.rs` replays that file against the Rust port.

## Slot weights

`pipMatrixW_mem_unit` needs every weight in `[0, 1]`. Outside that range a PIP can leave
`[0, 1]`: susieR 2.0.0 gives `1.5` for alpha `(0.75, 0.25)` with weight 2 (a guard below).

* In a fit, each effect's weight is `sigmoid` of log odds clamped to `[-20, 20]`
  (`SlotState::update_c_hat` in `fit/slot.rs`) after every update. The skip threshold starts at
  0 and `c_hat_init` may not be negative (`SlotState::initialize`), so the first sweep updates
  every effect (`ModeStepper::sweep` in `fit/ibss.rs` skips one only when `SlotState::skips`
  says so). After any sweep the weights lie in `(0, 1)`, which is what `alpha_pip_cycle`
  (`fit/converge.rs`) and `ibss_finalize` (`finish` in `fit/finalize.rs`) pass after at least
  one iteration.
* Before any sweep a weight is `min(prior mean, 1 - 1e-10)` with a positive mean
  (`SlotState::initialize`; `positive` in `data/slot_prior.rs`), in `(0, 1)`, or the user's
  `c_hat_init`, which may exceed 1. A fit with `max_iter` below 1 runs no sweep and never
  finalizes: `max_iter_of` (`fit/ibss.rs`) refuses a negative count, and `drive_ibss_loop` stops
  on one in `[0, 1)`, as R does (case `max-iter-0.5` in
  `oracle/ibss/cases/ibss-invalid.json`). The exported `ibss_finalize` runs no sweep either:
  on a model straight from `ibss_initialize` it passes those weights, so a `c_hat_init` above 1
  reaches `susie_get_pip` there. The bound does not cover it.
* The Python getters (`FitArgs::extract` in `crates/susie-py/src/getters.rs`) pass the fit's
  `slot_weights` as given; `FitView::validate` (`post/mod.rs`), which `with_fit` calls, checks
  only their length.

The post fixtures pass no weights (`Fit::view` in `crates/susie-core/tests/post.rs`).
`run_getter` (`crates/test-harness/src/fit_golden/m3.rs`) passes a fit's weights to
`susie_get_pip`; I did not check which golden cases reach that call.

## Outside the model

* NA and NaN. A `V` entry `none` stands for NA or NaN: R's `NaN > prior_tol` is NA, which
  `which` drops, and Rust's `v[l] > prior_tol` is false (`susie_get_pip`). A NaN `prior_tol` drops
  every effect in both. Fixture `v-nan` (V = `(NaN, 1)`). A NaN or infinite weight is outside
  the field; R's `slot_wt <- NULL` (line 671) keeps it away from the zero row, whose PIP is
  then 0 as Rust's early return gives, and exact arithmetic cannot tell the two apart
  (`0 * w = 0`).
* A `V` longer than alpha. R's `which(res$V > prior_tol)` ranges over `V`, so an index past
  alpha's last row stops R at line 665 ("subscript out of bounds"; checked with susieR 2.0.0:
  alpha `(0.5, 0.5)` with `V = (1, 1)`, while `V = (1, 0)` gives `0.5 0.5`). The Rust
  `susie_get_pip` ranges over `V` too and stops; `pipStops` states when. Where it holds,
  `susieGetPip`'s mask would ignore the rows past the last, so its value there describes neither.
* Weights shorter than alpha's rows. R's `slot_wt[include_idx]` gives NA there; `sw[l]` in
  `pip_rows` would index past the end. The getters reject that length (`FitView::validate`),
  and a fit's weights have one entry per effect. The weight theorems assume equal lengths where
  it matters.
* Fixtures for the rest: `null-in-cs` (null column inside a set; `prune_by_cs` with no
  `cs_index`), `empty` (`V = (1e-9, 0, 1e-12)`, so no effect clears `prior_tol = 1e-9`),
  `v-null-hints` (`V = NULL`) and the `sets-*` cases' `pip_prune`. All are replayed by
  `cs_crafted_cases_match_oracle_fixtures` (`crates/susie-core/tests/post.rs`, Linux only).

Source read at 1f3130bf8a97bd9be3fed85b83f0e087c5624997.
-/

set_option linter.unusedSectionVars false

namespace Pip

variable {α : Type*} [Field α] [LinearOrder α] [IsStrictOrderedRing α]

/-- One column of `1 - apply(1 - res, 2, prod)`. -/
def pip (a : List α) : α := 1 - (a.map (1 - ·)).prod

/-- Every alpha lies in `[0, 1]`. -/
def InUnit (a : List α) : Prop := ∀ v ∈ a, 0 ≤ v ∧ v ≤ 1

theorem prod_one_sub_mem {a : List α} (h : InUnit a) :
    0 ≤ (a.map (1 - ·)).prod ∧ (a.map (1 - ·)).prod ≤ 1 := by
  induction a with
  | nil => simp
  | cons v t ih =>
    have hv := h v (by simp)
    obtain ⟨h0, h1⟩ := ih (fun w hw => h w (by simp [hw]))
    simp only [List.map_cons, List.prod_cons]
    constructor
    · exact mul_nonneg (by linarith [hv.2]) h0
    · calc (1 - v) * (t.map (1 - ·)).prod ≤ 1 * 1 :=
            mul_le_mul (by linarith [hv.1]) h1 h0 (by norm_num)
        _ = 1 := by norm_num

/-- `0 <= PIP <= 1` when every alpha is in `[0, 1]`. -/
theorem pip_mem_unit {a : List α} (h : InUnit a) : 0 ≤ pip a ∧ pip a ≤ 1 := by
  obtain ⟨h0, h1⟩ := prod_one_sub_mem h
  unfold pip
  constructor <;> linarith

/-- Raising alphas, within `[0, 1]`, never lowers the PIP. -/
theorem pip_mono {a b : List α} (hab : List.Forall₂ (· ≤ ·) a b) (ha : InUnit a)
    (hb : InUnit b) : pip a ≤ pip b := by
  suffices (b.map (1 - ·)).prod ≤ (a.map (1 - ·)).prod by unfold pip; linarith
  induction hab with
  | nil => simp
  | @cons v w t u hvw _ ih =>
    have hv := ha v (by simp)
    have hw := hb w (by simp)
    have ht : InUnit t := fun z hz => ha z (by simp [hz])
    have hu : InUnit u := fun z hz => hb z (by simp [hz])
    obtain ⟨hu0, _⟩ := prod_one_sub_mem hu
    simp only [List.map_cons, List.prod_cons]
    exact mul_le_mul (by linarith) (ih ht hu) hu0 (by linarith [hv.2])

/-- The PIP is monotone in each effect's alpha: raising one alpha, the rest fixed, never lowers
it. -/
theorem pip_mono_at (l₁ l₂ : List α) {v w : α} (hvw : v ≤ w)
    (h₁ : InUnit (l₁ ++ v :: l₂)) (h₂ : InUnit (l₁ ++ w :: l₂)) :
    pip (l₁ ++ v :: l₂) ≤ pip (l₁ ++ w :: l₂) := by
  suffices ((l₁ ++ w :: l₂).map (1 - ·)).prod ≤ ((l₁ ++ v :: l₂).map (1 - ·)).prod by
    unfold pip; linarith
  have h1 := (prod_one_sub_mem (a := l₁) fun z hz => h₁ z (by simp [hz])).1
  have h2 := (prod_one_sub_mem (a := l₂) fun z hz => h₂ z (by simp [hz])).1
  simp only [List.map_append, List.map_cons, List.prod_append, List.prod_cons]
  exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (by linarith) h2) h1

/-- Dropping effects (the `V > prior_tol` pruning) never raises the PIP. -/
theorem pip_sublist_le {a b : List α} (hab : a.Sublist b) (hb : InUnit b) : pip a ≤ pip b := by
  suffices (b.map (1 - ·)).prod ≤ (a.map (1 - ·)).prod by unfold pip; linarith
  induction hab with
  | slnil => simp
  | @cons t u v _ ih =>
    have hv := hb v (by simp)
    have hu : InUnit u := fun z hz => hb z (by simp [hz])
    have hP := (prod_one_sub_mem hu).1
    have hle := ih hu
    simp only [List.map_cons, List.prod_cons]
    nlinarith [hv.1, hv.2]
  | @cons_cons t u v _ ih =>
    have hv := hb v (by simp)
    have hu : InUnit u := fun z hz => hb z (by simp [hz])
    simp only [List.map_cons, List.prod_cons]
    exact mul_le_mul_of_nonneg_left (ih hu) (by linarith [hv.2])

/-- `susie_get_pip` on an alpha matrix given as rows: keep the rows marked `keep`, then drop the
1-based `nullIdx` column (0 for none). With no row kept, R uses a zero row (line 670), whose PIP
is 0, as `pip []` is. -/
def pipMatrix (rows : List (List α)) (keep : List Bool) (nullIdx p : ℕ) : List α :=
  let kept := (rows.zip keep).filterMap (fun rk => if rk.2 then some rk.1 else none)
  ((List.range p).filter (fun j => j + 1 ≠ nullIdx)).map
    (fun j => pip (kept.map (fun r => r.getD j 0)))

/-- `x[include_idx]` for a list with one entry per row: the entries whose `keep` is set, in row
order (R 665 and 667). -/
def subsetBy {β : Type*} (xs : List β) (keep : List Bool) : List β :=
  (xs.zip keep).filterMap (fun xk => if xk.2 then some xk.1 else none)

/-- The 0-based columns `susie_get_pip` returns: all `p` but the null column `nullIdx - 1`, which
is dropped only when it exists (R 637-638; `pip_rows` and `susie_get_pip`). -/
def pipCols (nullIdx p : ℕ) : List ℕ :=
  if nullIdx = 0 then List.range p else (List.range p).erase (nullIdx - 1)

/-- `susie_get_pip` with `res$slot_weights` `w` (R 661-681): `none` is `NULL`, the unweighted
line 681. Otherwise R subsets the weights with the rows (`slot_wt[include_idx]`, line 667) and
scales each kept row by its weight (`sweep(res, 1, slot_wt, "*")`, line 678), then takes
`1 - prod(1 - .)` per column. `pip_rows` computes `1 - alpha[l, j] * sw[l]` with `l` the
original row. -/
def pipMatrixW (rows : List (List α)) (keep : List Bool) (w : Option (List α)) (nullIdx p : ℕ) :
    List α :=
  match w with
  | none => pipMatrix rows keep nullIdx p
  | some ws =>
    let kw := subsetBy ws keep
    let res := (subsetBy rows keep).zipWith (fun r c => r.map (· * c)) kw
    pipMatrix res (res.map fun _ => true) nullIdx p

/-- R's `include_idx`, 0-based (R 642-657, `susie_get_pip`). `V = none` is a `V` that is not
numeric (R 645; Rust's `v: None`): every row. Otherwise `which(res$V > prior_tol)`, over `V`'s
own length; an entry `none` is NA or NaN, which `which` drops and Rust's `>` makes false. With
`prune_by_cs`, the effects in `cs_index`, in `include_idx`'s order (`intersect`, R 652-654), or
none when the fit has no `cs_index` (R 655-657). -/
def includeIdx (nRows : ℕ) (V : Option (List (Option α))) (tol : α) (pruneByCs : Bool)
    (csIndex : Option (List ℕ)) : List ℕ :=
  let byV := match V with
    | none => List.range nRows
    | some v => (List.range v.length).filter (fun l => (v.getD l none).any (fun x => decide (tol < x)))
  if pruneByCs then
    match csIndex with
    | some cs => byV.filter (fun l => cs.contains l)
    | none => []
  else byV

/-- R's `res$alpha[include_idx, , drop = FALSE]` (line 665) stops with "subscript out of bounds"
when `include_idx` names a row past alpha's last `nRows`; the Rust `susie_get_pip` returns
`PostError::SubscriptOutOfBounds` there. An empty `include_idx` never stops: R takes the zero
row first (line 664). -/
def pipStops (nRows : ℕ) (idx : List ℕ) : Bool := idx.any (nRows ≤ ·)

/-- `susie_get_pip(res, prune_by_cs, prior_tol)` on alpha `rows` of `p` columns. With no effect
kept, R scores one zero row with `slot_wt <- NULL` (R 669-671). -/
def susieGetPip (rows : List (List α)) (V : Option (List (Option α))) (tol : α) (pruneByCs : Bool)
    (csIndex : Option (List ℕ)) (w : Option (List α)) (nullIdx p : ℕ) : List α :=
  let idx := includeIdx rows.length V tol pruneByCs csIndex
  if idx = [] then pipMatrixW [List.replicate p 0] [true] none nullIdx p
  else pipMatrixW rows ((List.range rows.length).map fun l => idx.contains l) w nullIdx p

/-! ## The PIP vector -/

private theorem range_filter_null (nullIdx p : ℕ) :
    (List.range p).filter (fun j => j + 1 ≠ nullIdx) = pipCols nullIdx p := by
  unfold pipCols
  split_ifs with h
  · subst h
    exact List.filter_eq_self.mpr (fun j _ => by simp)
  · rw [List.nodup_range.erase_eq_filter]
    exact List.filter_congr (fun j _ => by
      rw [Bool.eq_iff_iff]
      simp only [decide_eq_true_eq, bne_iff_ne, ne_eq]
      constructor <;> intro hj hj' <;> apply hj <;> omega)

private theorem mem_subsetBy {β : Type*} {xs : List β} {keep : List Bool} {x : β}
    (h : x ∈ subsetBy xs keep) : x ∈ xs := by
  unfold subsetBy at h
  obtain ⟨⟨y, b⟩, hy, hb⟩ := List.mem_filterMap.mp h
  cases b <;> simp at hb
  exact hb ▸ (List.of_mem_zip hy).1

private theorem subsetBy_sublist {β : Type*} {keep₁ keep₂ : List Bool}
    (hk : List.Forall₂ (fun a b => a = true → b = true) keep₁ keep₂) (xs : List β) :
    (subsetBy xs keep₁).Sublist (subsetBy xs keep₂) := by
  induction hk generalizing xs with
  | nil => simp [subsetBy]
  | @cons a b as bs hab _ ih =>
    cases xs with
    | nil => simp [subsetBy]
    | cons x t =>
      have h := ih t
      unfold subsetBy at h ⊢
      cases a <;> cases b
      · simpa using h
      · simpa using h.cons x
      · simp at hab
      · simpa using h

private theorem subsetBy_all_true {β : Type*} (xs : List β) :
    subsetBy xs (xs.map fun _ => true) = xs := by
  induction xs with
  | nil => rfl
  | cons x t ih =>
    unfold subsetBy at ih ⊢
    simpa using ih

private theorem subsetBy_zipWith {β γ δ : Type*} (f : β → γ → δ) :
    ∀ (xs : List β) (ys : List γ) (keep : List Bool), ys.length = xs.length →
      (subsetBy xs keep).zipWith f (subsetBy ys keep) =
        (subsetBy (xs.zip ys) keep).map fun xy => f xy.1 xy.2
  | [], _, _, _ => by simp [subsetBy]
  | _ :: _, [], _, h => by simp at h
  | x :: xs, y :: ys, [], _ => by simp [subsetBy]
  | x :: xs, y :: ys, b :: bs, h => by
    have ih := subsetBy_zipWith f xs ys bs (by simpa using h)
    unfold subsetBy at ih ⊢
    cases b <;> simpa using ih

private theorem getD_map_mul (r : List α) (c : α) (j : ℕ) :
    (r.map (· * c)).getD j 0 = r.getD j 0 * c := by
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map]
  cases r[j]? <;> simp

private theorem inUnit_map_mul {r : List α} {c : α} (hr : InUnit r) (hc0 : 0 ≤ c) (hc1 : c ≤ 1) :
    InUnit (r.map (· * c)) := by
  intro v hv
  obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hv
  obtain ⟨h0, h1⟩ := hr a ha
  exact ⟨mul_nonneg h0 hc0, by nlinarith⟩

private theorem column_inUnit {rows : List (List α)} (h : ∀ r ∈ rows, InUnit r) (j : ℕ) :
    InUnit (rows.map fun r => r.getD j 0) := by
  intro v hv
  obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hv
  rw [List.getD_eq_getElem?_getD]
  cases hj : r[j]? with
  | none => simp
  | some a => simpa using h r hr a (List.mem_of_getElem? hj)

/-- `susie_get_pip` returns one PIP per column but the null column, the null column dropped only
when `1 <= nullIdx <= p`; entry `k` is `pip` of the kept rows' alphas in the `k`-th such column. -/
theorem pipMatrix_eq (rows : List (List α)) (keep : List Bool) (nullIdx p : ℕ) :
    pipMatrix rows keep nullIdx p =
      (pipCols nullIdx p).map fun j => pip ((subsetBy rows keep).map fun r => r.getD j 0) := by
  unfold pipMatrix
  rw [range_filter_null]
  rfl

/-- `p - 1` PIPs when the null index names a column of alpha, else `p`. -/
theorem pipMatrix_length (rows : List (List α)) (keep : List Bool) (nullIdx p : ℕ) :
    (pipMatrix rows keep nullIdx p).length = if 0 < nullIdx ∧ nullIdx ≤ p then p - 1 else p := by
  unfold pipMatrix
  rw [List.length_map, range_filter_null]
  unfold pipCols
  split_ifs with h1 h2 h2
  · omega
  · simp
  · rw [List.length_erase_of_mem (by simp; omega), List.length_range]
  · rw [List.erase_of_not_mem (by simp; omega), List.length_range]

/-- Every PIP lies in `[0, 1]` when every alpha does. -/
theorem pipMatrix_mem_unit {rows : List (List α)} (h : ∀ r ∈ rows, InUnit r) (keep : List Bool)
    (nullIdx p : ℕ) : ∀ v ∈ pipMatrix rows keep nullIdx p, 0 ≤ v ∧ v ≤ 1 := by
  intro v hv
  rw [pipMatrix_eq] at hv
  obtain ⟨j, -, rfl⟩ := List.mem_map.mp hv
  obtain ⟨h0, h1⟩ := prod_one_sub_mem
    (column_inUnit (rows := subsetBy rows keep) (fun r hr => h r (mem_subsetBy hr)) j)
  unfold pip
  constructor <;> linarith

/-- Keeping fewer effects never raises a PIP: `pip_sublist_le` on the rows `keep` selects. -/
theorem pipMatrix_keep_mono {rows : List (List α)} {keep₁ keep₂ : List Bool}
    (hk : List.Forall₂ (fun a b => a = true → b = true) keep₁ keep₂) (h : ∀ r ∈ rows, InUnit r)
    (nullIdx p : ℕ) :
    List.Forall₂ (· ≤ ·) (pipMatrix rows keep₁ nullIdx p) (pipMatrix rows keep₂ nullIdx p) := by
  unfold pipMatrix
  rw [List.forall₂_map_left_iff, List.forall₂_map_right_iff, List.forall₂_same]
  intro j _
  exact pip_sublist_le ((subsetBy_sublist hk rows).map _)
    (column_inUnit (fun r hr => h r (mem_subsetBy hr)) j)

/-- With slot weights, each kept row's alphas are scaled by that row's own weight: the rows and
weights are paired before the effects are pruned, as `slot_wt[include_idx]` (R 667) and
`sw[l]` (`pip_rows`) pair them. -/
theorem pipMatrixW_eq_rows {rows : List (List α)} {ws : List α} (hw : ws.length = rows.length)
    (keep : List Bool) (nullIdx p : ℕ) :
    pipMatrixW rows keep (some ws) nullIdx p =
      (pipCols nullIdx p).map fun j =>
        pip ((subsetBy (rows.zip ws) keep).map fun rw => rw.1.getD j 0 * rw.2) := by
  unfold pipMatrixW
  dsimp only
  rw [pipMatrix_eq, subsetBy_all_true, subsetBy_zipWith _ rows ws keep hw]
  simp only [List.map_map, Function.comp_def, getD_map_mul]

/-- With every alpha and every weight in `[0, 1]`, every weighted PIP lies in `[0, 1]`. -/
theorem pipMatrixW_mem_unit {rows : List (List α)} {ws : List α} (h : ∀ r ∈ rows, InUnit r)
    (hw : InUnit ws) (keep : List Bool) (nullIdx p : ℕ) :
    ∀ v ∈ pipMatrixW rows keep (some ws) nullIdx p, 0 ≤ v ∧ v ≤ 1 := by
  unfold pipMatrixW
  dsimp only
  apply pipMatrix_mem_unit
  intro r hr
  rw [← List.map_uncurry_zip_eq_zipWith] at hr
  obtain ⟨⟨a, c⟩, hac, rfl⟩ := List.mem_map.mp hr
  have ha := mem_subsetBy (List.of_mem_zip hac).1
  have hc := hw c (mem_subsetBy (List.of_mem_zip hac).2)
  exact inUnit_map_mul (h a ha) hc.1 hc.2

/-- Which effects `susie_get_pip` keeps: with a numeric `V`, those whose entry is a number above
`prior_tol` (strictly; NA, NaN and entries past `V`'s end are out); with a `V` that is not
numeric, every row; and with `prune_by_cs`, only effects in `cs_index`, none when there is no
`cs_index`. -/
theorem mem_includeIdx {nRows : ℕ} {V : Option (List (Option α))} {tol : α} {pruneByCs : Bool}
    {csIndex : Option (List ℕ)} {l : ℕ} :
    l ∈ includeIdx nRows V tol pruneByCs csIndex ↔
      (V = none → l < nRows) ∧ (∀ v, V = some v → ∃ x, v[l]? = some (some x) ∧ tol < x) ∧
      (pruneByCs = true → ∃ cs, csIndex = some cs ∧ l ∈ cs) := by
  have hv : ∀ v : List (Option α), (l < v.length ∧ (v.getD l none).any (fun x => decide (tol < x))
      = true) ↔ ∃ x, v[l]? = some (some x) ∧ tol < x := by
    intro v
    rw [List.getD_eq_getElem?_getD]
    constructor
    · rintro ⟨hl, ha⟩
      rw [List.getElem?_eq_getElem hl] at ha ⊢
      cases hx : v[l] with
      | none => simp [hx] at ha
      | some x => exact ⟨x, rfl, by simpa [hx] using ha⟩
    · rintro ⟨x, hx, hlt⟩
      exact ⟨(List.getElem?_eq_some_iff.mp hx).1, by simp [hx, hlt]⟩
  unfold includeIdx
  cases V with
  | none =>
    cases pruneByCs <;> [skip; cases csIndex] <;> simp
  | some v =>
    cases pruneByCs <;> [skip; cases csIndex] <;> simp [List.mem_filter, ← hv v]
    · tauto

/-- With no effect kept, `susie_get_pip` returns a 0 for every column but the null column. -/
theorem susieGetPip_no_row {rows : List (List α)} {V : Option (List (Option α))} {tol : α}
    {pruneByCs : Bool} {csIndex : Option (List ℕ)} (w : Option (List α)) (nullIdx p : ℕ)
    (h : includeIdx rows.length V tol pruneByCs csIndex = []) :
    susieGetPip rows V tol pruneByCs csIndex w nullIdx p =
      List.replicate (if 0 < nullIdx ∧ nullIdx ≤ p then p - 1 else p) 0 := by
  unfold susieGetPip
  simp only [h, ↓reduceIte]
  unfold pipMatrixW
  dsimp only
  have hlen := pipMatrix_length [List.replicate p (0 : α)] [true] nullIdx p
  rw [pipMatrix_eq, List.length_map] at hlen
  rw [pipMatrix_eq, ← hlen]
  apply List.eq_replicate_iff.mpr
  refine ⟨by simp, fun v hv => ?_⟩
  obtain ⟨j, -, rfl⟩ := List.mem_map.mp hv
  rcases lt_or_ge j p with hj | hj <;>
    simp [subsetBy, pip, List.getD_eq_getElem?_getD, hj]

/-! ## Witnesses

Each property with hypotheses has a `.witness` that proves, on concrete alphas in ℚ, that its
hypotheses can all hold at once. That is the only thing a witness shows. -/

private theorem prod_one_sub_mem.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (a : List α), IsStrictOrderedRing α ∧ InUnit a :=
  ⟨ℚ, inferInstance, inferInstance, [1/4, 1], inferInstance, by norm_num [InUnit]⟩

private theorem pip_mem_unit.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (a : List α), IsStrictOrderedRing α ∧ InUnit a :=
  ⟨ℚ, inferInstance, inferInstance, [1/4, 1], inferInstance, by norm_num [InUnit]⟩

private theorem pip_mono.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (a b : List α), IsStrictOrderedRing α ∧ List.Forall₂ (· ≤ ·) a b ∧ InUnit a ∧ InUnit b :=
  ⟨ℚ, inferInstance, inferInstance, [1/4], [1/2], inferInstance, by norm_num,
    by norm_num [InUnit], by norm_num [InUnit]⟩

private theorem pip_mono_at.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (l₁ l₂ : List α) (v w : α), IsStrictOrderedRing α ∧ v ≤ w ∧ InUnit (l₁ ++ v :: l₂) ∧
    InUnit (l₁ ++ w :: l₂) :=
  ⟨ℚ, inferInstance, inferInstance, [1/2], [1/4], 0, 1, inferInstance, by norm_num,
    by norm_num [InUnit], by norm_num [InUnit]⟩

private theorem pip_sublist_le.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (a b : List α), IsStrictOrderedRing α ∧ a.Sublist b ∧ InUnit b :=
  ⟨ℚ, inferInstance, inferInstance, [1/2], [1/4, 1/2], inferInstance, by simp,
    by norm_num [InUnit]⟩

private theorem pipMatrix_eq.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List (List α)) (_ : List Bool) (_ _ : ℕ), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], [], 0, 0, inferInstance⟩

private theorem pipMatrix_length.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List (List α)) (_ : List Bool) (_ _ : ℕ), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], [], 0, 0, inferInstance⟩

private theorem pipMatrix_mem_unit.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (rows : List (List α)) (keep : List Bool) (nullIdx p : ℕ) (v : α),
    IsStrictOrderedRing α ∧ (∀ r ∈ rows, InUnit r) ∧ v ∈ pipMatrix rows keep nullIdx p :=
  ⟨ℚ, inferInstance, inferInstance, [[1/2, 1/4]], [true], 0, 2, 1/2, inferInstance,
    by norm_num [InUnit], by
      rw [pipMatrix_eq]
      exact List.mem_map.mpr ⟨0, by simp [pipCols], by simp [subsetBy, pip]⟩⟩

/-- Effect 1 dropped by `keep₁` and kept by `keep₂`. -/
private theorem pipMatrix_keep_mono.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (rows : List (List α)) (keep₁ keep₂ : List Bool) (_ _ : ℕ),
    IsStrictOrderedRing α ∧ List.Forall₂ (fun a b => a = true → b = true) keep₁ keep₂ ∧
    ∀ r ∈ rows, InUnit r :=
  ⟨ℚ, inferInstance, inferInstance, [[1/2, 1/4], [1/4, 3/4]], [true, false], [true, true], 0, 2,
    inferInstance, by simp, by norm_num [InUnit]⟩

private theorem pipMatrixW_eq_rows.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (rows : List (List α)) (ws : List α) (_ : List Bool) (_ _ : ℕ),
    IsStrictOrderedRing α ∧ ws.length = rows.length :=
  ⟨ℚ, inferInstance, inferInstance, [[1/2, 1/2]], [1/2], [true], 0, 2, inferInstance, rfl⟩

private theorem pipMatrixW_mem_unit.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (rows : List (List α)) (ws : List α) (keep : List Bool) (nullIdx p : ℕ) (v : α),
    IsStrictOrderedRing α ∧ (∀ r ∈ rows, InUnit r) ∧ InUnit ws ∧
    v ∈ pipMatrixW rows keep (some ws) nullIdx p :=
  ⟨ℚ, inferInstance, inferInstance, [[1/2, 1/2]], [1/2], [true], 0, 2, 1/4, inferInstance,
    by norm_num [InUnit], by norm_num [InUnit], by
      rw [pipMatrixW_eq_rows rfl]
      exact List.mem_map.mpr ⟨0, by simp [pipCols], by simp [subsetBy, pip]; norm_num⟩⟩

private theorem mem_includeIdx.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : ℕ) (_ : Option (List (Option α))) (_ : α) (_ : Bool) (_ : Option (List ℕ)) (_ : ℕ),
    IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, 0, none, 0, false, none, 0, inferInstance⟩

/-- `prune_by_cs` on a fit without `cs_index` keeps no effect. -/
private theorem susieGetPip_no_row.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (rows : List (List α)) (V : Option (List (Option α))) (tol : α) (pruneByCs : Bool)
    (csIndex : Option (List ℕ)) (_ : Option (List α)) (_ _ : ℕ),
    IsStrictOrderedRing α ∧ includeIdx rows.length V tol pruneByCs csIndex = [] :=
  ⟨ℚ, inferInstance, inferInstance, [[1/2, 1/2]], none, 0, true, none, none, 0, 2, inferInstance,
    rfl⟩

/-! ## Bounded check

Every list of up to three alphas from {0, 1/4, 1/2, 3/4, 1}: the PIP lies in `[0, 1]`, and raising
the alphas pointwise never lowers it. -/

def alphaLists : ℕ → List (List ℚ)
  | 0 => [[]]
  | n + 1 => (alphaLists n).flatMap (fun l => [0, 1/4, 1/2, 3/4, 1].map (· :: l))

def boundedAlphas : List (List ℚ) := (List.range 4).flatMap alphaLists

#guard boundedAlphas.all fun a => decide (0 ≤ pip a ∧ pip a ≤ 1)
#guard boundedAlphas.all fun a => boundedAlphas.all fun b =>
  !(a.length == b.length && (a.zip b).all (fun p => decide (p.1 ≤ p.2))) || decide (pip a ≤ pip b)

/- susieR's pip-pruned case (formal/vectors/cs.json), which R computes exactly: effect 2 dropped
by V and column 4 dropped as the null column. -/
#guard pipMatrix [[1/2, 1/4, 1/8, 1/8], [1/16, 9/16, 1/4, 1/8], [1/4, 1/4, 1/4, 1/4]]
  [true, false, true] 4 4 == [(5/8 : ℚ), 7/16, 11/32]

/- Checked against susieR 2.0.0's `susie_get_pip` on hand-built fits. A null column in the middle
(`null_index = 2`): -/
#guard pipMatrix [[1/2, 1/4, 1/8, 1/8], [1/4, 1/4, 1/4, 1/4]] [true, true] 2 4 ==
  [(5/8 : ℚ), 11/32, 11/32]
/- a null index past the last column, which drops nothing: -/
#guard pipMatrix [[1/2, 1/4, 1/4]] [true] 5 3 == [(1/2 : ℚ), 1/4, 1/4]
/- slot weights `(2, 1/2)`; a weight above 1 can push a PIP out of `[0, 1]`: -/
#guard pipMatrixW [[1/2, 1/4], [1/2, 1/2]] [true, true] (some [2, 1/2]) 0 2 == [(1 : ℚ), 5/8]
#guard pipMatrixW [[3/4, 1/4]] [true] (some [2]) 0 2 == [(3/2 : ℚ), 1/2]
/- `V = (0, 1)` drops effect 1, and effect 2 keeps its own weight 1/2: -/
#guard susieGetPip [[1/2, 1/2], [1/4, 3/4]] (some [some 0, some 1]) (1/10^9) false none
  (some [1, 1/2]) 0 2 == [(1/8 : ℚ), 3/8]

/- The `empty` fixture: `V = (1e-9, 0, 1e-12)` with `prior_tol = 1e-9` keeps no effect, since
`>` is strict; with null index 8 the zero row gives seven zeros. -/
#guard includeIdx 3 (some [some (1/10^9 : ℚ), some 0, some (1/10^12)]) (1/10^9) false none == []
#guard susieGetPip [[1/2, 1/2], [1/4, 3/4], [1, 0]]
  (some [some (1/10^9 : ℚ), some 0, some (1/10^12)]) (1/10^9) false none none 8 8 ==
  List.replicate 7 0
/- NaN `V` (`v-nan`) drops its effect; a non-numeric `V` keeps every effect; `prune_by_cs`
without `cs_index` keeps none, and with it keeps `include_idx`'s order. -/
#guard includeIdx 2 (some [none, some (1 : ℚ)]) (1/10^9) false none == [1]
#guard includeIdx 3 (none : Option (List (Option ℚ))) (1/10^9) false none == [0, 1, 2]
#guard includeIdx 3 (none : Option (List (Option ℚ))) (1/10^9) true none == []
#guard includeIdx 3 (none : Option (List (Option ℚ))) (1/10^9) true (some [2, 0]) == [0, 2]
/- A `V` longer than alpha: R's `which` names row 2 of a one-row alpha, and R and the Rust port
stop. A zero past the last row, or `prune_by_cs` with a `cs_index` inside alpha, leaves nothing
past it, and neither stops. -/
#guard includeIdx 1 (some [some (1 : ℚ), some 1]) (1/10^9) false none == [0, 1]
#guard pipStops 1 (includeIdx 1 (some [some (1 : ℚ), some 1]) (1/10^9) false none)
#guard !pipStops 1 (includeIdx 1 (some [some (1 : ℚ), some 0]) (1/10^9) false none)
#guard !pipStops 1 (includeIdx 1 (some [some (1 : ℚ), some 1]) (1/10^9) true (some [0]))
#guard !pipStops 0 []

end Pip
