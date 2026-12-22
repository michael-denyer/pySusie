import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Algebra.Order.BigOperators.Group.List
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Algebra.Order.Ring.Rat
import Mathlib.Algebra.Field.Rat
import Mathlib.Tactic.Linarith

/-!
# Credible-set selection: `in_CS_x`

Follows susieR 2.0.0 (commit 4134b03), `R/susie_utils.R:2568-2581`:

```r
n_in_CS_x <- function(x, coverage = 0.9) sum(cumsum(sort(x, decreasing = TRUE)) < coverage) + 1
in_CS_x <- function(x, coverage = 0.9) {
  n <- n_in_CS_x(x, coverage); o <- order(x, decreasing = TRUE)
  result <- rep(0, length(x)); result[o[1:n]] <- 1; result }
```

and `which(status[i, ] != 0)` in `susie_get_cs` (`R/susie_get_functions.R:335`), which lists a
set's members by index. Indices here are 0-based; R's are 1-based.

* `order` is R's `order(x, decreasing = TRUE)`: larger value first, ties to the lower index
  (R's default radix method is stable). Ties make the key a strict total order on indices.
* `nWith cums c` is `sum(cums < coverage) + 1` for given cumulative sums. `nInCS` feeds it the
  exact prefix sums of the descending values; the vector replay also feeds it R's own `cumsum`
  output, so the selection logic is checked apart from R's arithmetic.
* `(order x).take n` is `o[1:n]`. When `n = length(x) + 1`, `o[1:n]` ends in `NA`, which R's
  assignment ignores, and `take` likewise returns the whole list.

The Rust port is `rmath::order::order_decreasing` (`crates/susie-core/src/rmath/order.rs`) and
`post::cs::in_cs_x` (`post/cs.rs`), which `select_candidate_effects` calls once per effect.
`formal/vectors/cs.json` holds R's values; `cs_vectors_match_r`
(`crates/susie-core/tests/formal_cs_vectors.rs`) replays those values against the Rust port.
The statements here concern exact arithmetic in an ordered field (ℚ for the replay, ℝ for the
statements). R's floating-point `cumsum` rounds, and `formal/vectors/cs.json` contains rows
where that rounding changes `n`.

## Outside the model

The crafted oracle fixtures named below (`tests/fixtures/post/post-crafted/`) are replayed by
`cs_crafted_cases_match_oracle_fixtures` (`crates/susie-core/tests/post.rs`), which runs on
Linux only.

* Rounding. `in_cs_x` sums the sorted alphas in R's `long double` and counts the sums
  `< coverage`. `members_shortest` and `selected_prefix_reaches` assume
  `coverage <= sum(x)` in exact arithmetic, which a float row can break: a user's
  `coverage = 1` with an alpha row whose float sum is `1 - eps` leaves every running sum below
  coverage, so `n = length(x) + 1`. `membersWith_of_length_le` covers that case for any
  cumulative sums: once `n >= length(x)`, every variable is in the set. Fixtures:
  `coverage-boundary` (coverage 0.75 and one ulp either side), `ulp-accumulator`, and
  `never-singleton`'s `cover1` calls.
* NaN (fix d3769b11). `order_decreasing` puts NaN and NA last, in index order. `in_cs_x`
  leaves them out of the sorted values before `cumsum`, as R's `sort` does, so `o[1:n]` can
  still reach and select a NaN alpha. A NaN `coverage` on a row with an entry that is not NaN,
  or a NaN running sum (a row holding `Inf` and `-Inf`), returns `PostError::NaArgument`, and
  `select_candidate_effects` stops `susie_get_cs` there. In R, `sum(cums < NaN)` is NA and
  `o[1:NA]` stops. The `error-paths` fixture's `coverage_nan` call guards the coverage case.
  No fixture has a NaN or infinite alpha.
* `order_decreasing` is shared by `Ash::purity` (`fit/ash/mask.rs`), `Eigen::of_ss`
  (`fit/inf.rs`), `univar_order` and `absolute_order` (`mrash/order.rs`), `summary`
  (`post/summary.rs`), and `in_cs_x` and `filter_and_order_by_purity` (`post/cs.rs`), since fix
  ecd8dbd3. Ties keep ascending
  index because `sort_by` is stable; `-0` ties `0` because `partial_cmp` calls them equal
  (R: `order(c(0, -0, NaN, 1), decreasing = TRUE)` is `4 1 2 3`). The unit test
  `order_decreasing_keeps_ties_and_puts_nan_last` (`rmath/order.rs`) checks ties and NaN, not
  `-0`; the `ties` fixture checks ties through `susie_get_cs`. In the model `-0 = 0`, so
  `tie_rule` covers `-0` in exact arithmetic only.
* An empty set. `membersWith_eq_nil_iff`: the set is empty exactly when `x` is. So the
  `!cs[l].is_empty()` test in `select_candidate_effects` (fix bda2bb1b) drops an effect only
  when alpha has no column, and `p = 0` is the only way to reach it.

Source read at 1f3130bf8a97bd9be3fed85b83f0e087c5624997.
-/

set_option linter.unusedSectionVars false

namespace CredibleSet

variable {α : Type*} [Field α] [LinearOrder α] [IsStrictOrderedRing α]

/-- `x[i]` for a 0-based index; 0 past the end. -/
def val (x : List α) (i : ℕ) : α := x.getD i 0

/-- `i` sorts no later than `j` in `order(x, decreasing = TRUE)`. -/
def Before (x : List α) (i j : ℕ) : Prop := val x j < val x i ∨ (val x i = val x j ∧ i ≤ j)

instance (x : List α) (i j : ℕ) : Decidable (Before x i j) := by
  unfold Before; infer_instance

theorem Before.trans' {x : List α} {i j k : ℕ} (h1 : Before x i j) (h2 : Before x j k) :
    Before x i k := by
  unfold Before at *
  rcases h1 with h1 | ⟨h1, h1'⟩ <;> rcases h2 with h2 | ⟨h2, h2'⟩
  · exact Or.inl (lt_trans h2 h1)
  · exact Or.inl (h2 ▸ h1)
  · exact Or.inl (h1 ▸ h2)
  · exact Or.inr ⟨h1.trans h2, h1'.trans h2'⟩

theorem Before.total (x : List α) (i j : ℕ) : Before x i j ∨ Before x j i := by
  unfold Before
  rcases lt_trichotomy (val x i) (val x j) with h | h | h
  · exact Or.inr (Or.inl h)
  · rcases le_total i j with h' | h'
    · exact Or.inl (Or.inr ⟨h, h'⟩)
    · exact Or.inr (Or.inr ⟨h.symm, h'⟩)
  · exact Or.inl (Or.inl h)

theorem Before.antisymm' {x : List α} {i j : ℕ} (h1 : Before x i j) (h2 : Before x j i) :
    i = j := by
  unfold Before at *
  rcases h1 with h1 | ⟨h1, h1'⟩ <;> rcases h2 with h2 | ⟨h2, h2'⟩
  · exact absurd (lt_trans h1 h2) (lt_irrefl _)
  · exact absurd (h2 ▸ h1) (lt_irrefl _)
  · exact absurd (h1 ▸ h2) (lt_irrefl _)
  · omega

/-- The indices `l` sorted as R's stable `order(x[l], decreasing = TRUE)` sorts them. -/
def sortBy (x : List α) (l : List ℕ) : List ℕ := l.mergeSort (fun i j => decide (Before x i j))

/-- R's `order(x, decreasing = TRUE)`, 0-based (`R/susie_utils.R:2577`). -/
def order (x : List α) : List ℕ := sortBy x (List.range x.length)

/-- `sort(x, decreasing = TRUE)` (`R/susie_utils.R:2569`). -/
def sortDesc (x : List α) : List α := (order x).map (val x)

/-- `cumsum`: entry `k` is the sum of the first `k + 1` values. -/
def cumsum (l : List α) : List α := (List.range l.length).map (fun k => (l.take (k + 1)).sum)

/-- `sum(cums < coverage) + 1` (`R/susie_utils.R:2569`). -/
def nWith (cums : List α) (c : α) : ℕ := cums.countP (fun s => decide (s < c)) + 1

/-- `n_in_CS_x` in exact arithmetic. -/
def nInCS (x : List α) (c : α) : ℕ := nWith (cumsum (sortDesc x)) c

/-- `o[1:n]`. -/
def selectedWith (cums x : List α) (c : α) : List ℕ := (order x).take (nWith cums c)

/-- `which(in_CS_x(x, coverage) != 0)`, 0-based, with `n` taken from `cums`. -/
def membersWith (cums x : List α) (c : α) : List ℕ :=
  (List.range x.length).filter (fun i => decide (i ∈ selectedWith cums x c))

/-- The credible set of one effect in exact arithmetic. -/
def members (x : List α) (c : α) : List ℕ := membersWith (cumsum (sortDesc x)) x c

/-! ## The order -/

theorem sortBy_perm (x : List α) (l : List ℕ) : List.Perm (sortBy x l) l := List.mergeSort_perm _ _

theorem sortBy_pairwise (x : List α) (l : List ℕ) : (sortBy x l).Pairwise (Before x) := by
  have h := List.pairwise_mergeSort (le := fun i j => decide (Before x i j))
    (fun a b c hab hbc => by simp only [decide_eq_true_eq] at *; exact hab.trans' hbc)
    (fun a b => by simpa using Before.total x a b) l
  exact h.imp (fun hab => by simpa using hab)

theorem order_perm (x : List α) : List.Perm (order x) (List.range x.length) := sortBy_perm _ _

theorem order_nodup (x : List α) : (order x).Nodup := by
  unfold order
  exact (sortBy_perm x _).nodup_iff.mpr List.nodup_range

theorem mem_order (x : List α) (i : ℕ) : i ∈ order x ↔ i < x.length := by
  unfold order
  rw [(sortBy_perm x _).mem_iff, List.mem_range]

theorem order_pairwise (x : List α) : (order x).Pairwise (Before x) := sortBy_pairwise _ _

theorem range_map_val (x : List α) : (List.range x.length).map (val x) = x := by
  apply List.ext_getElem (by simp)
  intro k h1 h2
  simp [val, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h2]

/-- `sort(x, decreasing = TRUE)` holds the same values as `x`. -/
theorem sortDesc_perm (x : List α) : List.Perm (sortDesc x) x := by
  have := (order_perm x).map (val x)
  rwa [range_map_val] at this

/-- `sort(x, decreasing = TRUE)` is descending. -/
theorem sortDesc_pairwise (x : List α) : (sortDesc x).Pairwise (· ≥ ·) := by
  unfold sortDesc
  rw [List.pairwise_map]
  exact (order_pairwise x).imp (fun h => by
    rcases h with h | ⟨h, _⟩
    · exact le_of_lt h
    · exact le_of_eq h.symm)

/-! ## Membership: the tie rule and index order -/

/-- `o[1:n]` is closed under the order: a variable that sorts earlier is selected whenever a
later one is. -/
theorem take_closed {x : List α} {n i j : ℕ} (hij : Before x i j) (hi : i < x.length)
    (hj : j ∈ (order x).take n) : i ∈ (order x).take n := by
  unfold order at *
  have hp := sortBy_pairwise x (List.range x.length)
  have hi' := (sortBy_perm x _).mem_iff.mpr (List.mem_range.mpr hi)
  rw [← List.take_append_drop n (sortBy x _), List.pairwise_append] at hp
  rw [← List.take_append_drop n (sortBy x _), List.mem_append] at hi'
  rcases hi' with h | h
  · exact h
  · -- `j` sorts before `i` as well, so they are equal.
    have hji := hp.2.2 j hj i h
    unfold Before at hij hji
    rcases hij with h1 | ⟨h1, h1'⟩ <;> rcases hji with h2 | ⟨h2, h2'⟩
    · exact absurd (lt_trans h1 h2) (lt_irrefl _)
    · exact absurd (h2 ▸ h1) (lt_irrefl _)
    · exact absurd (h1 ▸ h2) (lt_irrefl _)
    · exact (show i = j by omega) ▸ hj

theorem mem_membersWith {cums x : List α} {c : α} {i : ℕ} :
    i ∈ membersWith cums x c ↔ i ∈ selectedWith cums x c := by
  unfold membersWith
  rw [List.mem_filter, List.mem_range, decide_eq_true_eq]
  constructor
  · exact fun h => h.2
  · intro h
    exact ⟨(mem_order x i).mp (List.mem_of_mem_take h), h⟩

/-- Tie rule: of two variables with equal alpha, the lower index is selected whenever the higher
one is. -/
theorem tie_rule {cums x : List α} {c : α} {i j : ℕ} (hi : i < x.length)
    (hv : val x i = val x j) (hlt : i < j) (hj : j ∈ membersWith cums x c) :
    i ∈ membersWith cums x c := by
  rw [mem_membersWith] at *
  exact take_closed (Or.inr ⟨hv, le_of_lt hlt⟩) hi hj

/-- A variable with a larger alpha is selected whenever a smaller one is. -/
theorem larger_first {cums x : List α} {c : α} {i j : ℕ} (hi : i < x.length)
    (hv : val x j < val x i) (hj : j ∈ membersWith cums x c) : i ∈ membersWith cums x c := by
  rw [mem_membersWith] at *
  exact take_closed (Or.inl hv) hi hj

/-- Members are reported in increasing index order, as `which` returns them. -/
theorem membersWith_sorted (cums x : List α) (c : α) : (membersWith cums x c).Pairwise (· < ·) :=
  List.Pairwise.filter _ List.pairwise_lt_range

theorem membersWith_perm (cums x : List α) (c : α) :
    List.Perm (membersWith cums x c) (selectedWith cums x c) := by
  apply (List.perm_ext_iff_of_nodup ((List.nodup_range).filter _)
    ((order_nodup x).sublist (List.take_sublist _ _))).mpr
  intro i
  exact mem_membersWith

/-- The set has `min(n, length(x))` members. -/
theorem membersWith_length (cums x : List α) (c : α) :
    (membersWith cums x c).length = min (nWith cums c) x.length := by
  rw [(membersWith_perm cums x c).length_eq, selectedWith, List.length_take,
    (order_perm x).length_eq, List.length_range]

/-- The members' alphas sum to the first `n` descending values. -/
theorem membersWith_sum (cums x : List α) (c : α) :
    ((membersWith cums x c).map (val x)).sum = ((sortDesc x).take (nWith cums c)).sum := by
  rw [((membersWith_perm cums x c).map (val x)).sum_eq, selectedWith, sortDesc, List.map_take]

/-- Once `n >= length(x)`, every variable is in the set, whatever cumulative sums gave `n`. This is
the case of a float row that never reaches coverage, such as `coverage = 1` with alphas whose
float sum is `1 - eps`, where `members_shortest`'s `coverage <= sum(x)` does not hold. -/
theorem membersWith_of_length_le {cums x : List α} {c : α} (h : x.length ≤ nWith cums c) :
    membersWith cums x c = List.range x.length := by
  unfold membersWith selectedWith
  rw [List.take_of_length_le (by rw [(order_perm x).length_eq, List.length_range]; exact h)]
  exact List.filter_eq_self.mpr (fun i hi => by
    simpa [mem_order] using List.mem_range.mp hi)

/-- A set is empty exactly when `x` is: `n >= 1`, so `o[1:n]` takes at least one index of a
non-empty `x`, for any cumulative sums. -/
theorem membersWith_eq_nil_iff {cums x : List α} {c : α} :
    membersWith cums x c = [] ↔ x = [] := by
  rw [← List.length_eq_zero_iff, membersWith_length, ← List.length_eq_zero_iff]
  unfold nWith
  omega

/-! ## The size of the set: the shortest descending prefix that reaches coverage -/

/-- Prefix sums of a list of non-negative values are non-decreasing. -/
private theorem sum_take_mono {s : List α} (hs : ∀ v ∈ s, 0 ≤ v) {k m : ℕ} (hkm : k ≤ m) :
    (s.take k).sum ≤ (s.take m).sum := by
  have h := List.sum_take_add_sum_drop (s.take m) k
  rw [List.take_take, Nat.min_eq_left hkm] at h
  have : 0 ≤ ((s.take m).drop k).sum :=
    List.sum_nonneg (fun v hv => hs v (List.mem_of_mem_take (List.mem_of_mem_drop hv)))
  linarith

theorem cumsum_length (s : List α) : (cumsum s).length = s.length := by simp [cumsum]

theorem cumsum_getElem (s : List α) (k : ℕ) (hk : k < (cumsum s).length) :
    (cumsum s)[k] = (s.take (k + 1)).sum := by simp [cumsum]

theorem cumsum_pairwise {s : List α} (hs : ∀ v ∈ s, 0 ≤ v) : (cumsum s).Pairwise (· ≤ ·) := by
  unfold cumsum
  rw [List.pairwise_map]
  exact List.pairwise_lt_range.imp (fun h => sum_take_mono hs (by omega))

/-- In a non-decreasing list, the entries before position `countP (· < c)` are all below `c`. -/
private theorem lt_of_lt_countP {l : List α} (hl : l.Pairwise (· ≤ ·)) {c : α} {k : ℕ}
    (hk : k < l.countP (fun s => decide (s < c))) : ∃ h : k < l.length, l[k] < c := by
  induction l generalizing k with
  | nil => simp at hk
  | cons a t ih =>
    rw [List.pairwise_cons] at hl
    by_cases ha : a < c
    · rw [List.countP_cons_of_pos (by simpa using ha)] at hk
      cases k with
      | zero => exact ⟨by simp, by simpa using ha⟩
      | succ k =>
        obtain ⟨h, h'⟩ := ih (k := k) hl.2 (by omega)
        exact ⟨by simp; omega, by simpa using h'⟩
    · have : t.countP (fun s => decide (s < c)) = 0 :=
        List.countP_eq_zero.mpr (fun b hb => by
          have := hl.1 b hb
          simp only [decide_eq_true_eq]; intro hbc; exact ha (lt_of_le_of_lt this hbc))
      rw [List.countP_cons_of_neg (by simpa using ha), this] at hk
      omega

/-- In a non-decreasing list whose first `n` entries end below `c`, at least `n` entries are
below `c`. -/
private theorem countP_ge_of_lt {l : List α} (hl : l.Pairwise (· ≤ ·)) {c : α} {n : ℕ}
    (hn : n ≤ l.length) (hlt : ∀ h : 0 < n, l[n - 1]'(by omega) < c) :
    n ≤ l.countP (fun s => decide (s < c)) := by
  rcases Nat.eq_zero_or_pos n with h0 | hpos
  · omega
  have hall : (l.take n).countP (fun s => decide (s < c)) = n := by
    rw [List.countP_eq_length.mpr, List.length_take, Nat.min_eq_left hn]
    intro v hv
    obtain ⟨m, hm, rfl⟩ := List.getElem_of_mem hv
    rw [List.length_take] at hm
    have hm' : m < n := by omega
    simp only [List.getElem_take, decide_eq_true_eq]
    rcases Nat.lt_or_ge m (n - 1) with h | h
    · exact lt_of_le_of_lt (List.pairwise_iff_getElem.mp hl m (n - 1) (by omega) (by omega) h)
        (hlt hpos)
    · have : m = n - 1 := by omega
      subst this; exact hlt hpos
  have := List.countP_append (p := fun s => decide (s < c)) (l₁ := l.take n) (l₂ := l.drop n)
  rw [List.take_append_drop] at this
  omega

section size

variable {x : List α} {c : α}

private theorem sortDesc_nonneg (hx : ∀ v ∈ x, 0 ≤ v) : ∀ v ∈ sortDesc x, 0 ≤ v :=
  fun v hv => hx v ((sortDesc_perm x).mem_iff.mp hv)

private theorem sortDesc_length (x : List α) : (sortDesc x).length = x.length :=
  (sortDesc_perm x).length_eq

/-- The set always has at least one member's worth of size: `n >= 1`. -/
theorem nInCS_pos : 1 ≤ nInCS x c := by simp [nInCS, nWith]

/-- `n <= length(x) + 1`. -/
theorem nInCS_le : nInCS x c ≤ x.length + 1 := by
  have := List.countP_le_length (p := fun s => decide (s < c)) (l := cumsum (sortDesc x))
  rw [cumsum_length, sortDesc_length] at this
  simp only [nInCS, nWith]; omega

/-- No shorter descending prefix reaches coverage: for `1 <= k < n`, the top `k` alphas sum to
less than `coverage`. -/
theorem shorter_prefix_below (hx : ∀ v ∈ x, 0 ≤ v) {k : ℕ} (hk1 : 1 ≤ k) (hk : k < nInCS x c) :
    ((sortDesc x).take k).sum < c := by
  have hk' : k - 1 < (cumsum (sortDesc x)).countP (fun s => decide (s < c)) := by
    simp only [nInCS, nWith] at hk; omega
  obtain ⟨h, h'⟩ := lt_of_lt_countP (cumsum_pairwise (sortDesc_nonneg hx)) hk'
  rw [cumsum_getElem, Nat.sub_add_cancel hk1] at h'
  exact h'

/-- When the alphas reach coverage at all, the top `n` reach it, and `n <= length(x)`. -/
theorem selected_prefix_reaches (hx : ∀ v ∈ x, 0 ≤ v) (hne : x ≠ []) (htot : c ≤ x.sum) :
    nInCS x c ≤ x.length ∧ c ≤ ((sortDesc x).take (nInCS x c)).sum := by
  have hmono := cumsum_pairwise (sortDesc_nonneg hx)
  have hlen : (cumsum (sortDesc x)).length = x.length := by rw [cumsum_length, sortDesc_length]
  have htot' : c ≤ (sortDesc x).sum := by rwa [(sortDesc_perm x).sum_eq]
  have hpos : 0 < x.length := by
    cases x with
    | nil => exact absurd rfl hne
    | cons _ _ => simp
  have hle : nInCS x c ≤ x.length := by
    by_contra hgt
    have hcount : (cumsum (sortDesc x)).countP (fun s => decide (s < c)) = x.length := by
      have := nInCS_le (x := x) (c := c)
      simp only [nInCS, nWith] at this hgt ⊢
      omega
    obtain ⟨h, h'⟩ := lt_of_lt_countP hmono (c := c) (k := x.length - 1) (by omega)
    rw [cumsum_getElem, Nat.sub_add_cancel hpos, ← sortDesc_length x, List.take_length] at h'
    exact absurd htot' (not_le.mpr h')
  refine ⟨hle, ?_⟩
  by_contra hlt
  rw [not_le] at hlt
  have hcnt := countP_ge_of_lt hmono (c := c) (n := nInCS x c) (by omega) (fun hpos => by
    rw [cumsum_getElem, Nat.sub_add_cancel hpos]; exact hlt)
  simp only [nInCS, nWith] at hcnt
  omega

/-- When the alphas sum to less than coverage, `n = length(x) + 1` and every variable is in. -/
theorem all_selected_of_short (hx : ∀ v ∈ x, 0 ≤ v) (htot : x.sum < c) :
    nInCS x c = x.length + 1 ∧ (members x c).length = x.length := by
  have hmono := cumsum_pairwise (sortDesc_nonneg hx)
  have hlen : (cumsum (sortDesc x)).length = x.length := by rw [cumsum_length, sortDesc_length]
  have hcnt : x.length ≤ (cumsum (sortDesc x)).countP (fun s => decide (s < c)) := by
    apply countP_ge_of_lt hmono (c := c) (n := x.length) (by omega)
    intro hpos
    rw [cumsum_getElem, Nat.sub_add_cancel hpos, ← sortDesc_length x, List.take_length,
      (sortDesc_perm x).sum_eq]
    exact htot
  have hn : nInCS x c = x.length + 1 := le_antisymm nInCS_le (by simp only [nInCS, nWith]; omega)
  refine ⟨hn, ?_⟩
  rw [members, membersWith_length]
  change min (nInCS x c) x.length = x.length
  omega

/-- The selected set is the shortest descending prefix whose alphas reach coverage: its members'
alphas sum to at least `coverage`, and every shorter prefix of the descending alphas falls
short. -/
theorem members_shortest (hx : ∀ v ∈ x, 0 ≤ v) (hne : x ≠ []) (htot : c ≤ x.sum) :
    c ≤ ((members x c).map (val x)).sum ∧
    ∀ k, 1 ≤ k → k < (members x c).length → ((sortDesc x).take k).sum < c := by
  obtain ⟨hle, hreach⟩ := selected_prefix_reaches hx hne htot
  refine ⟨?_, fun k hk1 hk => ?_⟩
  · rw [members, membersWith_sum]; exact hreach
  · rw [members, membersWith_length] at hk
    exact shorter_prefix_below hx hk1 (by change k < min (nInCS x c) x.length at hk; omega)

end size

/-! ## Witnesses

Each property with hypotheses has a `.witness` that proves, on concrete values in ℚ, that its
hypotheses can all hold at once. That is the only thing a witness shows. A property whose only
hypothesis is the `IsStrictOrderedRing` instance gets a witness that ℚ is such a field. -/

private theorem Before.trans'.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (x : List α) (i j k : ℕ), IsStrictOrderedRing α ∧ Before x i j ∧ Before x j k :=
  ⟨ℚ, inferInstance, inferInstance, [2, 1, 1], 0, 1, 2, inferInstance,
    by norm_num [Before, val], by norm_num [Before, val]⟩

private theorem Before.total.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List α) (_ _ : ℕ), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], 0, 0, inferInstance⟩

private theorem Before.antisymm'.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (x : List α) (i j : ℕ), IsStrictOrderedRing α ∧ Before x i j ∧ Before x j i :=
  ⟨ℚ, inferInstance, inferInstance, [1], 0, 0, inferInstance, by simp [Before], by simp [Before]⟩

private theorem sortBy_perm.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List α) (_ : List ℕ), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], [], inferInstance⟩

private theorem sortBy_pairwise.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List α) (_ : List ℕ), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], [], inferInstance⟩

private theorem order_perm.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List α), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], inferInstance⟩

private theorem order_nodup.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List α), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], inferInstance⟩

private theorem mem_order.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List α) (_ : ℕ), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], 0, inferInstance⟩

private theorem order_pairwise.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List α), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], inferInstance⟩

private theorem range_map_val.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List α), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], inferInstance⟩

private theorem sortDesc_perm.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List α), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], inferInstance⟩

private theorem sortDesc_pairwise.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List α), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], inferInstance⟩

private theorem take_closed.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (x : List α) (n i j : ℕ),
    IsStrictOrderedRing α ∧ Before x i j ∧ i < x.length ∧ j ∈ (order x).take n :=
  ⟨ℚ, inferInstance, inferInstance, [1, 1], 2, 0, 1, inferInstance, by simp [Before, val],
    by simp, by
      rw [List.take_of_length_le (by rw [(order_perm _).length_eq]; simp), mem_order]; simp⟩

private theorem mem_membersWith.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ _ : List α) (_ : α) (_ : ℕ), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], [], 0, 0, inferInstance⟩

private theorem tie_rule.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (cums x : List α) (c : α) (i j : ℕ), IsStrictOrderedRing α ∧ i < x.length ∧
    val x i = val x j ∧ i < j ∧ j ∈ membersWith cums x c :=
  ⟨ℚ, inferInstance, inferInstance, [0], [1/2, 1/2], 1, 0, 1, inferInstance, by simp, rfl,
    by simp, by
      rw [mem_membersWith, selectedWith,
        List.take_of_length_le (by rw [(order_perm _).length_eq]; simp [nWith]), mem_order]
      simp⟩

private theorem larger_first.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (cums x : List α) (c : α) (i j : ℕ), IsStrictOrderedRing α ∧ i < x.length ∧
    val x j < val x i ∧ j ∈ membersWith cums x c :=
  ⟨ℚ, inferInstance, inferInstance, [0], [1/2, 1/4], 1, 0, 1, inferInstance, by simp,
    by norm_num [val], by
      rw [mem_membersWith, selectedWith,
        List.take_of_length_le (by rw [(order_perm _).length_eq]; simp [nWith]), mem_order]
      simp⟩

private theorem membersWith_sorted.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ _ : List α) (_ : α), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], [], 0, inferInstance⟩

private theorem membersWith_perm.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ _ : List α) (_ : α), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], [], 0, inferInstance⟩

private theorem membersWith_length.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ _ : List α) (_ : α), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], [], 0, inferInstance⟩

private theorem membersWith_sum.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ _ : List α) (_ : α), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], [], 0, inferInstance⟩

/-- Every running sum below coverage, as R's float `cumsum` can leave a row that sums to 1 under
`coverage = 1`: `n = 3` for two alphas. -/
private theorem membersWith_of_length_le.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (cums x : List α) (c : α), IsStrictOrderedRing α ∧ x.length ≤ nWith cums c :=
  ⟨ℚ, inferInstance, inferInstance, [1/2, 99/100], [1/2, 1/2], 1, inferInstance, by
    simp [nWith]; norm_num⟩

private theorem membersWith_eq_nil_iff.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ _ : List α) (_ : α), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], [], 0, inferInstance⟩

private theorem cumsum_length.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List α), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], inferInstance⟩

private theorem cumsum_getElem.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (s : List α) (k : ℕ), IsStrictOrderedRing α ∧ k < (cumsum s).length :=
  ⟨ℚ, inferInstance, inferInstance, [1/2], 0, inferInstance, by simp [cumsum]⟩

private theorem cumsum_pairwise.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (s : List α), IsStrictOrderedRing α ∧ ∀ v ∈ s, 0 ≤ v :=
  ⟨ℚ, inferInstance, inferInstance, [1/2, 1/4], inferInstance, by norm_num⟩

private theorem nInCS_pos.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List α) (_ : α), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], 0, inferInstance⟩

private theorem nInCS_le.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (_ : List α) (_ : α), IsStrictOrderedRing α :=
  ⟨ℚ, inferInstance, inferInstance, [], 0, inferInstance⟩

private theorem shorter_prefix_below.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (x : List α) (c : α) (k : ℕ),
    IsStrictOrderedRing α ∧ (∀ v ∈ x, 0 ≤ v) ∧ 1 ≤ k ∧ k < nInCS x c :=
  ⟨ℚ, inferInstance, inferInstance, [1/4, 1/2], 1, 2, inferInstance, by norm_num, by norm_num,
    by rw [(all_selected_of_short (x := ([1/4, 1/2] : List ℚ)) (by norm_num) (by norm_num)).1]
       simp⟩

private theorem selected_prefix_reaches.witness : ∃ (α : Type) (_ : Field α)
    (_ : LinearOrder α) (x : List α) (c : α),
    IsStrictOrderedRing α ∧ (∀ v ∈ x, 0 ≤ v) ∧ x ≠ [] ∧ c ≤ x.sum :=
  ⟨ℚ, inferInstance, inferInstance, [1/4, 3/4], 9/10, inferInstance, by norm_num, by simp,
    by norm_num⟩

private theorem all_selected_of_short.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (x : List α) (c : α), IsStrictOrderedRing α ∧ (∀ v ∈ x, 0 ≤ v) ∧ x.sum < c :=
  ⟨ℚ, inferInstance, inferInstance, [1/4, 1/2], 1, inferInstance, by norm_num, by norm_num⟩

private theorem members_shortest.witness : ∃ (α : Type) (_ : Field α) (_ : LinearOrder α)
    (x : List α) (c : α), IsStrictOrderedRing α ∧ (∀ v ∈ x, 0 ≤ v) ∧ x ≠ [] ∧ c ≤ x.sum :=
  ⟨ℚ, inferInstance, inferInstance, [1/4, 3/4], 9/10, inferInstance, by norm_num, by simp,
    by norm_num⟩

/-! ## Bounded check

Every list of up to four alphas from {0, 1/4, 1/2, 3/4} with every coverage from
{0, 1/4, 1/2, 3/4, 1, 5/4}, so ties at the cutoff, prefix sums equal to the coverage and rows that
never reach it all occur. `bySearch` rebuilds the set without `mergeSort` or `countP`: a variable's
rank counts the variables that sort before it, and the set is every variable of rank below the
least `k` whose top `k` reach coverage, or every variable when none does. -/

def rank (x : List ℚ) (i : ℕ) : ℕ :=
  ((List.range x.length).filter (fun j => decide (j ≠ i ∧ Before x j i))).length

def topSum (x : List ℚ) (k : ℕ) : ℚ :=
  (((List.range x.length).filter (fun i => decide (rank x i < k))).map (val x)).sum

def bySearch (x : List ℚ) (c : ℚ) : List ℕ :=
  let k := (((List.range x.length).map (· + 1)).find? (fun k => decide (c ≤ topSum x k))).getD
    x.length
  (List.range x.length).filter (fun i => decide (rank x i < k))

def listsOfLength : ℕ → List (List ℚ)
  | 0 => [[]]
  | n + 1 => (listsOfLength n).flatMap (fun l => [0, 1/4, 1/2, 3/4].map (· :: l))

def boundedInputs : List (List ℚ × ℚ) :=
  ((List.range 5).flatMap listsOfLength).flatMap
    (fun x => [0, 1/4, 1/2, 3/4, 1, 5/4].map (fun c => (x, c)))

#guard boundedInputs.all (fun xc => members xc.1 xc.2 == bySearch xc.1 xc.2)

/-- The bounded inputs reach the cases the theorems are about: a tie split by the cutoff, and a
non-empty row that never reaches coverage. -/
def tieSplit (x : List ℚ) (c : ℚ) : Bool :=
  (List.range x.length).any (fun i => (List.range x.length).any (fun j =>
    decide (val x i = val x j) && (members x c).contains i && !(members x c).contains j))

#guard boundedInputs.any (fun xc => tieSplit xc.1 xc.2)
#guard boundedInputs.any (fun xc => decide (xc.1 ≠ [] ∧ xc.1.sum < xc.2))

/- susieR's own example shapes (`formal/vectors/cs.json`, in exact decimals): the tie at the
cutoff goes to variable 1, and a row short of coverage selects every variable. -/
#guard members [3/10, 4/10, 3/10, 0, 0] (65/100 : ℚ) == [0, 1]
#guard members [1/10, 2/10, 1/10, 2/10, 1/10, 2/10, 1/10] (1/2 : ℚ) == [1, 3, 5]
#guard members [3/10, 3/10, 3/10] (95/100 : ℚ) == [0, 1, 2]
/- Float sums that never reach `coverage = 1` select every variable; zero coverage still selects
one; a row with no column selects none. -/
#guard membersWith [1/2, 99/100] [1/2, 1/2] (1 : ℚ) == [0, 1]
#guard members [1/4, 3/4] (0 : ℚ) == [1]
#guard members ([] : List ℚ) 1 == []

end CredibleSet
