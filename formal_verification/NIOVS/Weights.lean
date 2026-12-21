import NIOVS.Imports

/-!
# Transfer weights: expressions (9)–(11), Theorem 1 (17),
# independence of `ρ₀` (14), fallback estimation (15), (16), (24), window (1)

`U j` – unnormalized weights (9) for a fixed `i`-th station,
`J` – set of stations, `R ⊆ J` – excluded group, `J \ R` – retained stations.
-/

set_option linter.unusedSectionVars false

namespace NIOVS.Weights

open Finset

variable {ι : Type*} [DecidableEq ι] {V : Type*} [AddCommGroup V] [Module ℝ V]

/-- (9): sum of the transfer weights. -/
def S (U : ι → ℝ) (J : Finset ι) : ℝ := ∑ j ∈ J, U j

/-- (10): transfer indicator. -/
noncomputable def g (ε : ℝ) (U : ι → ℝ) (J : Finset ι) : ℝ := if ε < S U J then 1 else 0

/-- (10): normalized weights. -/
noncomputable def w (ε : ℝ) (U : ι → ℝ) (J : Finset ι) (j : ι) : ℝ :=
  g ε U J * U j / max (S U J) ε

/-- (11): weighted level `n_i` (and increment `d_i` for `x j = z j - z_{j|i}`). -/
noncomputable def lev (ε : ℝ) (U : ι → ℝ) (J : Finset ι) (x : ι → V) : V :=
  ∑ j ∈ J, w ε U J j • x j

variable {ε : ℝ} {U : ι → ℝ} {J R : Finset ι}

theorem w_of_gt (h : ε < S U J) (j : ι) : w ε U J j = U j / S U J := by
  simp [w, g, h, max_eq_left h.le]

theorem w_of_le (h : S U J ≤ ε) (j : ι) : w ε U J j = 0 := by
  simp [w, g, not_lt.mpr h]

theorem lev_of_gt (h : ε < S U J) (x : ι → V) :
    lev ε U J x = (S U J)⁻¹ • ∑ j ∈ J, U j • x j := by
  rw [lev, Finset.smul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [w_of_gt h, smul_smul, div_eq_inv_mul]

theorem lev_of_le (h : S U J ≤ ε) (x : ι → V) : lev ε U J x = 0 := by
  simp [lev, w_of_le h]

theorem w_nonneg (hU : ∀ j, 0 ≤ U j) (hε : 0 ≤ ε) (j : ι) : 0 ≤ w ε U J j := by
  unfold w g
  split_ifs
  · exact div_nonneg (by simpa using hU j) (le_max_of_le_right hε)
  · simp

/-- (10), (11): for `g_i = 1` the normalized weights sum to one. -/
theorem w_sum_one (hε : 0 < ε) (h : ε < S U J) : ∑ j ∈ J, w ε U J j = 1 := by
  rw [Finset.sum_congr rfl fun j _ => w_of_gt h j, ← Finset.sum_div]
  exact div_self (hε.trans h).ne'

/-- The sum over a subset does not exceed the sum over the whole set. -/
theorem S_sdiff_le (hU : ∀ j, 0 ≤ U j) : S U (J \ R) ≤ S U J :=
  Finset.sum_le_sum_of_subset_of_nonneg Finset.sdiff_subset fun j _ _ => hU j

/-- **Theorem 1, equalities (17).** If transfer remains possible after the group `R`
is excluded (`S'_i > ε`), then the difference of the levels before and after the change
equals `∑_{r ∈ R} w_{ir} (x_r - n'_i)`. For the increment take
`x j = z j - z_{j|i}`. -/
theorem thm1 (hε : 0 < ε) (hU : ∀ j, 0 ≤ U j) (hR : R ⊆ J) (hS' : ε < S U (J \ R))
    (x : ι → V) :
    lev ε U J x - lev ε U (J \ R) x = ∑ r ∈ R, w ε U J r • (x r - lev ε U (J \ R) x) := by
  have hsplit : S U J = S U (J \ R) + S U R := (Finset.sum_sdiff hR).symm
  have hSR : 0 ≤ S U R := Finset.sum_nonneg fun j _ => hU j
  have hSJ : ε < S U J := by rw [hsplit]; linarith
  have hS'pos : 0 < S U (J \ R) := hε.trans hS'
  have hT : ∑ j ∈ J, U j • x j = ∑ j ∈ J \ R, U j • x j + ∑ j ∈ R, U j • x j :=
    (Finset.sum_sdiff hR).symm
  have e1 : ∑ r ∈ R, w ε U J r • x r = (S U J)⁻¹ • ∑ j ∈ R, U j • x j := by
    rw [Finset.smul_sum]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [w_of_gt hSJ, smul_smul, div_eq_inv_mul]
  have e2 : ∀ v : V, ∑ r ∈ R, w ε U J r • v = (S U R / S U J) • v := by
    intro v
    rw [← Finset.sum_smul]
    congr 1
    rw [S, Finset.sum_div]
    exact Finset.sum_congr rfl fun r _ => w_of_gt hSJ r
  have hsub : ∀ v : V, ∑ r ∈ R, w ε U J r • (x r - v) =
      ∑ r ∈ R, w ε U J r • x r - ∑ r ∈ R, w ε U J r • v := by
    intro v
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun r _ => smul_sub _ _ _
  rw [hsub, e1, e2, lev_of_gt hSJ, lev_of_gt hS', hT]
  have coef : (S U J)⁻¹ - (S U (J \ R))⁻¹ = -(S U R / S U J * (S U (J \ R))⁻¹) := by
    have hSJpos : 0 < S U J := hε.trans hSJ
    rw [inv_sub_inv hSJpos.ne' hS'pos.ne']
    rw [hsplit] at hSJpos ⊢
    field_simp
    ring
  set a := (S U J)⁻¹
  set b := (S U (J \ R))⁻¹
  set X := ∑ j ∈ J \ R, U j • x j
  set Y := ∑ j ∈ R, U j • x j
  calc a • (X + Y) - b • X = (a - b) • X + a • Y := by module
    _ = (-(S U R / S U J * b)) • X + a • Y := by rw [coef]
    _ = a • Y - (S U R / S U J) • (b • X) := by module

/-- Corollary of Theorem 1: for `η_i = ∑_{r ∈ R} w_{ir} = 0` the differences (17) vanish. -/
theorem thm1_eta_zero (hε : 0 < ε) (hU : ∀ j, 0 ≤ U j) (hR : R ⊆ J)
    (hS' : ε < S U (J \ R)) (x : ι → V) (hη : ∑ r ∈ R, w ε U J r = 0) :
    lev ε U J x = lev ε U (J \ R) x := by
  have hw0 : ∀ r ∈ R, w ε U J r = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg fun r _ => w_nonneg hU hε.le r).mp hη
  have h := thm1 hε hU hR hS' x
  rw [Finset.sum_eq_zero fun r hr => by rw [hw0 r hr, zero_smul]] at h
  exact sub_eq_zero.mp h

/-- Text after (23): if `S_i ≤ ε` before the rebuild, then also `S'_i ≤ S_i ≤ ε`,
both levels are zero, i.e. the initial estimates coincide. -/
theorem no_transfer (hU : ∀ j, 0 ≤ U j) (h : S U J ≤ ε) (x : ι → V) :
    lev ε U J x = 0 ∧ lev ε U (J \ R) x = 0 :=
  ⟨lev_of_le h x, lev_of_le ((S_sdiff_le hU).trans h) x⟩

/-! ## New station: independence of `ρ₀` (text after (14)) -/

/-- (14): the link weight of the new station is the product of the spatial
and the correlation factors. -/
theorem k_factor (dsq ls lc ρ₀ : ℝ) :
    Real.exp (-(dsq / (2 * ls ^ 2)) - (1 - ρ₀) / lc ^ 2) =
      Real.exp (-(dsq / (2 * ls ^ 2))) * Real.exp (-((1 - ρ₀) / lc ^ 2)) := by
  rw [← Real.exp_add]
  ring_nf

/-- A normalized combination does not change when all unnormalized
weights are multiplied by one positive factor. -/
theorem normalized_smul_invariant {c : ℝ} (hc : c ≠ 0) (a : ι → ℝ) (J : Finset ι)
    (x : ι → V) :
    (S (fun j => c * a j) J)⁻¹ • ∑ j ∈ J, (c * a j) • x j =
      (S a J)⁻¹ • ∑ j ∈ J, a j • x j := by
  have hS : S (fun j => c * a j) J = c * S a J := by simp [S, Finset.mul_sum]
  have hX : ∑ j ∈ J, (c * a j) • x j = c • ∑ j ∈ J, a j • x j := by
    rw [Finset.smul_sum]
    exact Finset.sum_congr rfl fun j _ => mul_smul _ _ _
  rw [hS, hX, smul_smul, mul_inv, mul_comm c⁻¹, mul_assoc, inv_mul_cancel₀ hc, mul_one]

/-- **New station `r`, expressions (9)–(11).** The unnormalized weights of the new station
have the form `U_{rj} = exp(-(1-ρ₀)/l_c²) · V_j`, where `V_j` does not depend on `ρ₀`.
If `S_r > ε` holds for both values `ρ₀, ρ₀'`, the levels (and increments) of the new
station coincide. -/
theorem new_station_level_rho (lc ρ₀ ρ₀' : ℝ) (Vw : ι → ℝ) (J : Finset ι)
    (x : ι → V)
    (h1 : ε < S (fun j => Real.exp (-((1 - ρ₀) / lc ^ 2)) * Vw j) J)
    (h2 : ε < S (fun j => Real.exp (-((1 - ρ₀') / lc ^ 2)) * Vw j) J) :
    lev ε (fun j => Real.exp (-((1 - ρ₀) / lc ^ 2)) * Vw j) J x =
      lev ε (fun j => Real.exp (-((1 - ρ₀') / lc ^ 2)) * Vw j) J x := by
  rw [lev_of_gt h1, lev_of_gt h2,
    normalized_smul_invariant (Real.exp_pos _).ne' Vw J x,
    normalized_smul_invariant (Real.exp_pos _).ne' Vw J x]

/-! ## Fallback estimation: (15), (16), (24) -/

/-- (16): final estimate of the `i`-th station. `a j` – weights (15),
`χ` – fallback indicator, `y0` – initial estimates (2). -/
noncomputable def yhat (ε : ℝ) (a : ι → ℝ) (J : Finset ι) (χ : ℝ) (y0i : V) (y0 : ι → V) : V :=
  (1 - χ) • y0i + (χ / max (S a J) ε) • ∑ j ∈ J, a j • y0 j

theorem yhat_of_chi_one {a : ι → ℝ} (h : ε < S a J) (y0i : V) (y0 : ι → V) :
    yhat ε a J 1 y0i y0 = (S a J)⁻¹ • ∑ j ∈ J, a j • y0 j := by
  simp [yhat, max_eq_left h.le]

theorem yhat_of_chi_zero (a : ι → ℝ) (y0i : V) (y0 : ι → V) :
    yhat ε a J 0 y0i y0 = y0i := by
  simp [yhat]

/-- New station in the fallback estimation: if `A_r^* > ε` for both values of `ρ₀`,
the final estimate (16) does not depend on `ρ₀`. -/
theorem new_station_fallback_rho (lc ρ₀ ρ₀' : ℝ) (Va : ι → ℝ) (y0i : V) (y0 : ι → V)
    (h1 : ε < S (fun j => Real.exp (-((1 - ρ₀) / lc ^ 2)) * Va j) J)
    (h2 : ε < S (fun j => Real.exp (-((1 - ρ₀') / lc ^ 2)) * Va j) J) :
    yhat ε (fun j => Real.exp (-((1 - ρ₀) / lc ^ 2)) * Va j) J 1 y0i y0 =
      yhat ε (fun j => Real.exp (-((1 - ρ₀') / lc ^ 2)) * Va j) J 1 y0i y0 := by
  rw [yhat_of_chi_one h1, yhat_of_chi_one h2,
    normalized_smul_invariant (Real.exp_pos _).ne' Va J y0,
    normalized_smul_invariant (Real.exp_pos _).ne' Va J y0]

section Stability

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- **Relation (24).** For nonnegative weights (15) with `A_i^* > ε` and `χ_i = 1`
in both computations, the change of the final estimate (16) does not exceed the weighted sum of the changes
of the neighbours' initial estimates, and the latter does not exceed any bound `M` on these changes for stations
with `a_{ij} > 0` (in particular their maximum). -/
theorem eq24 (hε : 0 < ε) {a : ι → ℝ} (ha : ∀ j, 0 ≤ a j) (hA : ε < S a J)
    (y0i y0i' : E) (y0 y0' : ι → E) {M : ℝ}
    (hM : ∀ j ∈ J, 0 < a j → ‖y0 j - y0' j‖ ≤ M) :
    ‖yhat ε a J 1 y0i y0 - yhat ε a J 1 y0i' y0'‖ ≤
        ∑ j ∈ J, a j / S a J * ‖y0 j - y0' j‖ ∧
      ∑ j ∈ J, a j / S a J * ‖y0 j - y0' j‖ ≤ M := by
  have hApos : 0 < S a J := hε.trans hA
  constructor
  · rw [yhat_of_chi_one hA, yhat_of_chi_one hA, ← smul_sub, ← Finset.sum_sub_distrib,
      Finset.smul_sum]
    refine (norm_sum_le _ _).trans (le_of_eq (Finset.sum_congr rfl fun j _ => ?_))
    rw [← smul_sub, smul_smul, norm_smul, Real.norm_of_nonneg
      (mul_nonneg (inv_nonneg.mpr hApos.le) (ha j)), div_eq_inv_mul]
  · calc ∑ j ∈ J, a j / S a J * ‖y0 j - y0' j‖ ≤ ∑ j ∈ J, a j / S a J * M := by
          refine Finset.sum_le_sum fun j hj => ?_
          rcases (ha j).lt_or_eq with hpos | hzero
          · exact mul_le_mul_of_nonneg_left (hM j hj hpos) (div_nonneg (ha j) hApos.le)
          · simp [← hzero]
      _ = M := by
          rw [← Finset.sum_mul, ← Finset.sum_div, ← S, div_self hApos.ne', one_mul]

end Stability

/-! ## Storage window (1) and duration of the influence of a disconnected station -/

/-- (1): a sample with times `s ≤ a` enters the computation at time `t`. -/
def inWindow (H t s a : ℤ) : Prop := t - H ≤ s ∧ s ≤ a ∧ a < t

/-- If all samples of a station were received before `t₀` (`s ≤ a < t₀`), then from
time `t₀ + H` on none of them belongs to set (1). -/
theorem excluded_gone (H t₀ t s a : ℤ) (hsa : s ≤ a) (ha : a < t₀) (ht : t₀ + H ≤ t) :
    ¬ inWindow H t s a := by
  unfold inWindow
  omega

end NIOVS.Weights
