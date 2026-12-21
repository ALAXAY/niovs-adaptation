import NIOVS.Imports

/-!
# Bounds on the change of estimates: expressions (18)–(23), (28), corollary on the submatrix

Vectors of estimates use the Euclidean norm, matrices the spectral norm
(`Matrix.Norms.L2Operator`).
-/

namespace NIOVS.Bounds

open Matrix
open scoped Matrix.Norms.L2Operator

/-! ## Transform `f(x) = tanh(x / c₀)` (Table 1): `|f'(x)| ≤ 1 / c₀` -/

theorem hasDerivAt_tanh' (x : ℝ) :
    HasDerivAt Real.tanh
      ((Real.cosh x * Real.cosh x - Real.sinh x * Real.sinh x) / Real.cosh x ^ 2) x := by
  have hfun : Real.tanh = fun y => Real.sinh y / Real.cosh y := by
    funext y
    exact Real.tanh_eq_sinh_div_cosh (x := y)
  rw [hfun]
  exact (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) (Real.cosh_pos x).ne'

theorem tanh_deriv_bound (x : ℝ) :
    ‖(Real.cosh x * Real.cosh x - Real.sinh x * Real.sinh x) / Real.cosh x ^ 2‖ ≤ 1 := by
  have h1 : Real.cosh x * Real.cosh x - Real.sinh x * Real.sinh x = 1 := by
    linear_combination Real.cosh_sq (x := x)
  have hc : 1 ≤ Real.cosh x := Real.one_le_cosh x
  rw [h1, Real.norm_eq_abs, abs_of_nonneg (by positivity), div_le_one (by positivity)]
  nlinarith

/-- `tanh` is 1-Lipschitz. -/
theorem abs_tanh_sub_le (a b : ℝ) : |Real.tanh a - Real.tanh b| ≤ |a - b| := by
  have key := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le (s := Set.univ) (C := 1)
    (f := Real.tanh) (x := b) (y := a)
    (fun x _ => (hasDerivAt_tanh' x).hasDerivWithinAt) (fun x _ => tanh_deriv_bound x)
    convex_univ (Set.mem_univ _) (Set.mem_univ _)
  simpa [Real.norm_eq_abs] using key

theorem abs_tanh_div_sub_le {c0 : ℝ} (hc : 0 < c0) (a b : ℝ) :
    |Real.tanh (a / c0) - Real.tanh (b / c0)| ≤ |a - b| / c0 :=
  calc _ ≤ |a / c0 - b / c0| := abs_tanh_sub_le _ _
    _ = |a - b| / c0 := by rw [← sub_div, abs_div, abs_of_pos hc]

/-- Componentwise transform `f(x) = tanh(x / c₀)` of a vector of indicators. -/
noncomputable def fT {n : Type*} (c0 : ℝ) (x : EuclideanSpace ℝ n) : EuclideanSpace ℝ n :=
  WithLp.toLp 2 (fun i => Real.tanh (x i / c0))

theorem fT_zero {n : Type*} (c0 : ℝ) : fT c0 (0 : EuclideanSpace ℝ n) = 0 := by
  ext i
  simp [fT]

theorem fT_lipschitz {n : Type*} [Fintype n] {c0 : ℝ} (hc : 0 < c0)
    (x y : EuclideanSpace ℝ n) : ‖fT c0 x - fT c0 y‖ ≤ ‖x - y‖ / c0 := by
  rw [EuclideanSpace.norm_eq, EuclideanSpace.norm_eq]
  have hsum : ∑ i, ‖(fT c0 x - fT c0 y) i‖ ^ 2 ≤ ∑ i, (‖(x - y) i‖ / c0) ^ 2 := by
    refine Finset.sum_le_sum fun i _ => ?_
    have h := abs_tanh_div_sub_le hc (x i) (y i)
    simp only [fT, PiLp.sub_apply, Real.norm_eq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) h 2
  calc √(∑ i, ‖(fT c0 x - fT c0 y) i‖ ^ 2) ≤ √(∑ i, (‖(x - y) i‖ / c0) ^ 2) :=
        Real.sqrt_le_sqrt hsum
    _ = √(∑ i, ‖(x - y) i‖ ^ 2) / c0 := by
        rw [show ∑ i, (‖(x - y) i‖ / c0) ^ 2 = (∑ i, ‖(x - y) i‖ ^ 2) / c0 ^ 2 by
              rw [Finset.sum_div]
              exact Finset.sum_congr rfl fun i _ => div_pow _ _ _]
        rw [Real.sqrt_div' _ (by positivity), Real.sqrt_sq hc.le]

/-! ## Features that depend on `n`, `d`, `g` -/

section Blocks

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Features that depend on the level `n`, the increment `d` or the indicator `g`:
base vector – `v n`, `v d`, `ỹ = k p + v (z + d)`; block F₂ – `k v g (p - n)`, `v² d`, `v² n`;
block F₃ – `g v (n - z)`, `g v f(n - z)`, `g v f(d)`; block F₄ – `v f(n)`.
The other features (F₀, `k v (p - z)`, `v² z`, `v f(z)`, `v sgn(z) ln(1 + |z|/c₀)`, memory bands, etc.)
do not depend on `n` and `d`; F₁ and the scalar feature `v g` are treated separately in (21). -/
def featND (f : E → E) (k v g : ℝ) (z p n d : E) : Fin 10 → E :=
  ![v • n, v • d, k • p + v • (z + d), (k * v * g) • (p - n), (v ^ 2) • d, (v ^ 2) • n,
    (g * v) • (n - z), (g * v) • f (n - z), (g * v) • f d, v • f n]

/-- Block membership of the features: 1 – base vector, `β₂`, `β₃`, `β₄` – blocks of Table 1. -/
def blk (β2 β3 β4 : ℝ) : Fin 10 → ℝ := ![1, 1, 1, β2, β2, β2, β3, β3, β3, β4]

/-- Coefficient (19). -/
noncomputable def Cn (k v c0 β2 β3 β4 : ℝ) : ℝ :=
  1 + β2 * (k ^ 2 + v ^ 2) + β3 * (1 + c0⁻¹ ^ 2) + β4 * c0⁻¹ ^ 2

/-- Coefficient (20). -/
noncomputable def Cd (v c0 β2 β3 : ℝ) : ℝ := 2 + β2 * v ^ 2 + β3 * c0⁻¹ ^ 2

theorem norm_smul_sub (c : ℝ) (hc : 0 ≤ c) (x y : E) : ‖c • x - c • y‖ = c * ‖x - y‖ := by
  rw [← smul_sub, norm_smul, Real.norm_of_nonneg hc]

theorem sum_blk_expand (f : E → E) (k v g g' β2 β3 β4 : ℝ) (z p n d z' p' n' d' : E) :
    ∑ b : Fin 10, blk β2 β3 β4 b * ‖featND f k v g z p n d b - featND f k v g' z' p' n' d' b‖ ^ 2 =
      ‖v • n - v • n'‖ ^ 2 + ‖v • d - v • d'‖ ^ 2 +
        ‖(k • p + v • (z + d)) - (k • p' + v • (z' + d'))‖ ^ 2 +
      β2 * (‖(k * v * g) • (p - n) - (k * v * g') • (p' - n')‖ ^ 2 +
        ‖(v ^ 2) • d - (v ^ 2) • d'‖ ^ 2 + ‖(v ^ 2) • n - (v ^ 2) • n'‖ ^ 2) +
      β3 * (‖(g * v) • (n - z) - (g' * v) • (n' - z')‖ ^ 2 +
        ‖(g * v) • f (n - z) - (g' * v) • f (n' - z')‖ ^ 2 +
        ‖(g * v) • f d - (g' * v) • f d'‖ ^ 2) +
      β4 * ‖v • f n - v • f n'‖ ^ 2 := by
  simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, featND, blk, Matrix.cons_val_zero,
    Matrix.cons_val_succ]
  ring

/-- **Coefficients (19), (20).** For unchanged `g = 1` and unchanged own data of the station
the sum of squared norms of the feature changes does not exceed `v² (C_n ‖Δn‖² + C_d ‖Δd‖²)`,
provided `f` is `1/c₀`-Lipschitz (for `tanh(x/c₀)` see theorem `fT_lipschitz`). -/
theorem eq19_20 (f : E → E) {c0 : ℝ} (hf : ∀ x y, ‖f x - f y‖ ≤ ‖x - y‖ / c0)
    {k v β2 β3 β4 : ℝ} (hk : 0 ≤ k) (hv : 0 ≤ v) (h3 : 0 ≤ β3) (h4 : 0 ≤ β4)
    (z p n n' d d' : E) :
    ∑ b : Fin 10, blk β2 β3 β4 b * ‖featND f k v 1 z p n d b - featND f k v 1 z p n' d' b‖ ^ 2 ≤
      v ^ 2 * (Cn k v c0 β2 β3 β4 * ‖n - n'‖ ^ 2 + Cd v c0 β2 β3 * ‖d - d'‖ ^ 2) := by
  rw [sum_blk_expand]
  set a := ‖n - n'‖
  set b := ‖d - d'‖
  have T0 : ‖v • n - v • n'‖ = v * a := norm_smul_sub v hv n n'
  have T1 : ‖v • d - v • d'‖ = v * b := norm_smul_sub v hv d d'
  have T2 : ‖(k • p + v • (z + d)) - (k • p + v • (z + d'))‖ = v * b := by
    rw [show (k • p + v • (z + d)) - (k • p + v • (z + d')) = v • d - v • d' by module]
    exact T1
  have T3 : ‖(k * v * 1) • (p - n) - (k * v * 1) • (p - n')‖ = k * v * a := by
    rw [norm_smul_sub _ (by positivity), show (p - n) - (p - n') = n' - n by abel,
      norm_sub_rev, mul_one]
  have T4 : ‖(v ^ 2) • d - (v ^ 2) • d'‖ = v ^ 2 * b := norm_smul_sub _ (by positivity) d d'
  have T5 : ‖(v ^ 2) • n - (v ^ 2) • n'‖ = v ^ 2 * a := norm_smul_sub _ (by positivity) n n'
  have T6 : ‖(1 * v) • (n - z) - (1 * v) • (n' - z)‖ = v * a := by
    rw [norm_smul_sub _ (by positivity), show (n - z) - (n' - z) = n - n' by abel, one_mul]
  have T7 : ‖(1 * v) • f (n - z) - (1 * v) • f (n' - z)‖ ≤ v * a * c0⁻¹ := by
    rw [norm_smul_sub _ (by positivity), one_mul, mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ hv
    calc ‖f (n - z) - f (n' - z)‖ ≤ ‖(n - z) - (n' - z)‖ / c0 := hf _ _
      _ = a * c0⁻¹ := by rw [show (n - z) - (n' - z) = n - n' by abel, div_eq_mul_inv]
  have T8 : ‖(1 * v) • f d - (1 * v) • f d'‖ ≤ v * b * c0⁻¹ := by
    rw [norm_smul_sub _ (by positivity), one_mul, mul_assoc]
    exact mul_le_mul_of_nonneg_left ((hf d d').trans_eq (div_eq_mul_inv _ _)) hv
  have T9 : ‖v • f n - v • f n'‖ ≤ v * a * c0⁻¹ := by
    rw [norm_smul_sub _ hv, mul_assoc]
    exact mul_le_mul_of_nonneg_left ((hf n n').trans_eq (div_eq_mul_inv _ _)) hv
  rw [T0, T1, T2, T3, T4, T5, T6]
  have j7 := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) T7 2) h3
  have j8 := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) T8 2) h3
  have j9 := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) T9 2) h4
  unfold Cn Cd
  nlinarith [j7, j8, j9]

/-- **Expressions (21)–(23)** (transfer stops: `g` changes from 1 to 0, hence
`n' = d' = 0`). The sum of squared changes of the scalar feature `v g`, of block F₁ and of the features
`featND` equals `v² (1 + Q(n) + 2 Q(d) + ∑ β_l R_l)`. Only `f 0 = 0` is needed. -/
theorem eq21_23 (f : E → E) (hf0 : f 0 = 0) (k v e β1 β2 β3 β4 : ℝ) (z p n d : E) :
    (v * 1 - v * 0) ^ 2 +
      β1 * (‖(1 * v) • z - (0 * v) • z‖ ^ 2 + ‖((1 - 1) * v) • z - ((1 - 0) * v) • z‖ ^ 2 +
        ‖(1 * e * v) • z - (0 * e * v) • z‖ ^ 2) +
      ∑ b : Fin 10, blk β2 β3 β4 b * ‖featND f k v 1 z p n d b - featND f k v 0 z p 0 0 b‖ ^ 2 =
    v ^ 2 * (1 + ‖n‖ ^ 2 + 2 * ‖d‖ ^ 2 +
      β1 * ((2 + e ^ 2) * ‖z‖ ^ 2) +
      β2 * (k ^ 2 * ‖p - n‖ ^ 2 + v ^ 2 * (‖n‖ ^ 2 + ‖d‖ ^ 2)) +
      β3 * (‖n - z‖ ^ 2 + ‖f (n - z)‖ ^ 2 + ‖f d‖ ^ 2) +
      β4 * ‖f n‖ ^ 2) := by
  rw [sum_blk_expand]
  have hsq : ∀ (c : ℝ) (x : E), ‖c • x‖ ^ 2 = c ^ 2 * ‖x‖ ^ 2 := by
    intro c x
    rw [norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
  have r1 : (k • p + v • (z + d)) - (k • p + v • (z + 0)) = v • d := by module
  have r2 : (k * v * 1) • (p - n) - (k * v * 0) • (p - 0) = (k * v) • (p - n) := by module
  have r3 : (1 * v) • (n - z) - (0 * v) • (0 - z) = v • (n - z) := by module
  have r4 : (1 * v) • f (n - z) - (0 * v) • f (0 - z) = v • f (n - z) := by module
  have r5 : (1 * v) • f d - (0 * v) • f 0 = v • f d := by module
  have r6 : v • f n - v • f 0 = v • f n := by rw [hf0, smul_zero, sub_zero]
  have r7 : (1 * v) • z - (0 * v) • z = v • z := by module
  have r8 : ((1 - 1) * v) • z - ((1 - 0) * v) • z = (-v) • z := by module
  have r9 : (1 * e * v) • z - (0 * e * v) • z = (e * v) • z := by module
  rw [r1, r2, r3, r4, r5, r6, r7, r8, r9]
  simp only [smul_zero, sub_zero, hsq]
  ring

end Blocks

/-! ## From features to estimates: spectral norm -/

/-- If the change `x` of the feature vector satisfies `‖x‖² ≤ v² Q`, then the change of the estimate
`Wᵀ x` does not exceed `v ‖W‖₂ √Q`, where `‖W‖₂` is the spectral norm. -/
theorem matrix_step {m T : Type*} [Fintype m] [Fintype T] [DecidableEq m] [DecidableEq T]
    (W : Matrix m T ℝ) (x : m → ℝ) {v Q : ℝ} (hv : 0 ≤ v)
    (hx : ∑ i, x i ^ 2 ≤ v ^ 2 * Q) :
    ‖WithLp.toLp 2 (Wᵀ *ᵥ x)‖ ≤ v * ‖W‖ * Real.sqrt Q := by
  have h1 := Matrix.l2_opNorm_mulVec Wᵀ x
  have h2 : ‖Wᵀ‖ = ‖W‖ := by
    rw [← Matrix.conjTranspose_eq_transpose_of_trivial]
    exact Matrix.l2_opNorm_conjTranspose W
  have h3 : ‖WithLp.toLp 2 x‖ ≤ v * Real.sqrt Q := by
    rw [EuclideanSpace.norm_eq]
    simp only [Real.norm_eq_abs, sq_abs]
    calc √(∑ i, x i ^ 2) ≤ √(v ^ 2 * Q) := Real.sqrt_le_sqrt hx
      _ = v * √Q := by rw [Real.sqrt_mul (sq_nonneg v), Real.sqrt_sq hv]
  calc ‖WithLp.toLp 2 (Wᵀ *ᵥ x)‖ ≤ ‖Wᵀ‖ * ‖WithLp.toLp 2 x‖ := h1
    _ ≤ ‖W‖ * (v * Real.sqrt Q) := by rw [h2]; gcongr
    _ = v * ‖W‖ * Real.sqrt Q := by ring

/-- The squared Euclidean norm of a feature vector assembled from blocks equals the sum
of the squared norms of the blocks. -/
theorem sum_sq_blocks {B T : Type*} [Fintype B] [Fintype T] (β : B → ℝ)
    (D : B → EuclideanSpace ℝ T) :
    ∑ i : B × T, (β i.1 * D i.1 i.2) ^ 2 = ∑ b, β b ^ 2 * ‖D b‖ ^ 2 := by
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [EuclideanSpace.norm_sq_eq, Finset.mul_sum]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [Real.norm_eq_abs, sq_abs, mul_pow]

/-- **Inequality (18)** for the transform `f(x) = tanh(x / c₀)`.
Rows of `W` correspond to the features `featND` (block × component); rows of blocks
absent from the model (`β_l = 0`) may be taken as zero. -/
theorem eq18 {T : Type*} [Fintype T] [DecidableEq T] (W : Matrix (Fin 10 × T) T ℝ)
    {c0 : ℝ} (hc : 0 < c0) {k v β2 β3 β4 : ℝ} (hk : 0 ≤ k) (hv : 0 ≤ v)
    (h2 : β2 = 0 ∨ β2 = 1) (h3 : β3 = 0 ∨ β3 = 1) (h4 : β4 = 0 ∨ β4 = 1)
    (z p n n' d d' : EuclideanSpace ℝ T) :
    ‖WithLp.toLp 2 (Wᵀ *ᵥ fun i : Fin 10 × T => blk β2 β3 β4 i.1 *
        (featND (fT c0) k v 1 z p n d i.1 i.2 - featND (fT c0) k v 1 z p n' d' i.1 i.2))‖ ≤
      v * ‖W‖ * Real.sqrt (Cn k v c0 β2 β3 β4 * ‖n - n'‖ ^ 2 + Cd v c0 β2 β3 * ‖d - d'‖ ^ 2) := by
  have h01 : ∀ β : ℝ, (β = 0 ∨ β = 1) → 0 ≤ β ∧ β ^ 2 = β := by
    rintro β (rfl | rfl) <;> norm_num
  have hb : ∀ b, blk β2 β3 β4 b ^ 2 = blk β2 β3 β4 b := by
    intro b
    fin_cases b <;> simp [blk, (h01 _ h2).2, (h01 _ h3).2, (h01 _ h4).2]
  apply matrix_step W _ hv
  have hsum := sum_sq_blocks (blk β2 β3 β4)
    (fun b => featND (fT c0) k v 1 z p n d b - featND (fT c0) k v 1 z p n' d' b)
  simp only [PiLp.sub_apply] at hsum
  rw [hsum]
  simp only [hb]
  exact eq19_20 (fT c0) (fT_lipschitz hc) hk hv (h01 _ h3).1 (h01 _ h4).1 z p n n' d d'


/-- Corollary: for `k_i = 1` (`v_i = 0`) the estimate (2) does not depend on changes
of the set of neighbouring stations. -/
theorem eq18_k_one {T : Type*} [Fintype T] [DecidableEq T] (W : Matrix (Fin 10 × T) T ℝ)
    {c0 : ℝ} (hc : 0 < c0) {k β2 β3 β4 : ℝ} (hk : 0 ≤ k)
    (h2 : β2 = 0 ∨ β2 = 1) (h3 : β3 = 0 ∨ β3 = 1) (h4 : β4 = 0 ∨ β4 = 1)
    (z p n n' d d' : EuclideanSpace ℝ T) :
    ‖WithLp.toLp 2 (Wᵀ *ᵥ fun i : Fin 10 × T => blk β2 β3 β4 i.1 *
        (featND (fT c0) k 0 1 z p n d i.1 i.2 - featND (fT c0) k 0 1 z p n' d' i.1 i.2))‖ = 0 :=
  le_antisymm (by simpa using eq18 W hc hk le_rfl h2 h3 h4 z p n n' d d') (norm_nonneg _)

/-- The Euclidean norm of a subset of the components does not exceed the norm of the whole vector. -/
theorem sub_norm_le {m k : Type*} [Fintype m] [Fintype k] (e : k → m)
    (he : Function.Injective e) (v : m → ℝ) :
    ‖(WithLp.toLp 2 (fun i => v (e i)) : EuclideanSpace ℝ k)‖ ≤
      ‖(WithLp.toLp 2 v : EuclideanSpace ℝ m)‖ := by
  classical
  rw [EuclideanSpace.norm_eq, EuclideanSpace.norm_eq]
  apply Real.sqrt_le_sqrt
  calc ∑ i, ‖(WithLp.toLp 2 (fun i => v (e i)) : EuclideanSpace ℝ k) i‖ ^ 2
        = ∑ j ∈ Finset.univ.image e, ‖v j‖ ^ 2 := by
          rw [Finset.sum_image (fun a _ b _ h => he h)]
    _ ≤ ∑ j, ‖v j‖ ^ 2 :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun _ _ _ => by positivity
    _ = ∑ j, ‖(WithLp.toLp 2 v : EuclideanSpace ℝ m) j‖ ^ 2 := rfl

/-- **Corollary of Theorem 1.** The spectral norm of a submatrix formed by a subset of rows
(`W_{I₁}`, `W_{I₀}`) does not exceed the spectral norm of the full matrix `W`. -/
theorem submatrix_rows_norm_le {m k T : Type*} [Fintype m] [Fintype k] [Fintype T]
    [DecidableEq m] [DecidableEq k] [DecidableEq T]
    (W : Matrix m T ℝ) (e : k → m) (he : Function.Injective e) :
    ‖W.submatrix e id‖ ≤ ‖W‖ := by
  rw [Matrix.l2_opNorm_def (W.submatrix e id)]
  refine ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _) fun x => ?_
  simp only [LinearEquiv.trans_apply, LinearMap.coe_toContinuousLinearMap']
  rw [Matrix.toLpLin_apply]
  have hsub : W.submatrix e id *ᵥ WithLp.ofLp x = fun i => (W *ᵥ WithLp.ofLp x) (e i) := by
    funext i
    simp [Matrix.mulVec, dotProduct]
  rw [hsub]
  calc _ ≤ ‖(WithLp.toLp 2 (W *ᵥ WithLp.ofLp x) : EuclideanSpace ℝ m)‖ := sub_norm_le e he _
    _ ≤ ‖W‖ * ‖(WithLp.toLp 2 (WithLp.ofLp x) : EuclideanSpace ℝ T)‖ :=
        Matrix.l2_opNorm_mulVec W (WithLp.ofLp x)
    _ = ‖W‖ * ‖x‖ := by rw [WithLp.toLp_ofLp]

/-! ## Relation (28) -/

/-- **Relation (28).** `E = √(∑ ‖ŷ_ν - y_ν‖² / c)`, `c = T |Ω|`. The change of the RMSE does not
exceed the root-mean-square change of the estimates, and the latter does not exceed `√(∑ B_ν² / c)`,
if `‖ŷ_ν - ŷ'_ν‖ ≤ B_ν`. -/
theorem eq28 {Ω E : Type*} [Fintype Ω] [NormedAddCommGroup E] [NormedSpace ℝ E]
    {c : ℝ} (hc : 0 ≤ c) (y yh yh' : Ω → E) (B : Ω → ℝ)
    (hB : ∀ ν, ‖yh ν - yh' ν‖ ≤ B ν) :
    |√((∑ ν, ‖yh' ν - y ν‖ ^ 2) / c) - √((∑ ν, ‖yh ν - y ν‖ ^ 2) / c)| ≤
        √((∑ ν, ‖yh ν - yh' ν‖ ^ 2) / c) ∧
      √((∑ ν, ‖yh ν - yh' ν‖ ^ 2) / c) ≤ √((∑ ν, B ν ^ 2) / c) := by
  let N : (Ω → E) → ℝ := fun e => ‖(WithLp.toLp 2 e : PiLp 2 (fun _ : Ω => E))‖
  have hN : ∀ e : Ω → E, √((∑ ν, ‖e ν‖ ^ 2) / c) = N e / √c := by
    intro e
    rw [Real.sqrt_div' _ hc]
    congr 1
    simp only [N, PiLp.norm_eq_of_L2]
  constructor
  · have e1 := hN (fun ν => yh' ν - y ν)
    have e2 := hN (fun ν => yh ν - y ν)
    have e3 := hN (fun ν => yh ν - yh' ν)
    rw [e1, e2, e3, ← sub_div, abs_div, abs_of_nonneg (Real.sqrt_nonneg c)]
    gcongr
    calc |N (fun ν => yh' ν - y ν) - N (fun ν => yh ν - y ν)|
        ≤ ‖(WithLp.toLp 2 (fun ν => yh' ν - y ν) : PiLp 2 (fun _ : Ω => E)) -
            WithLp.toLp 2 (fun ν => yh ν - y ν)‖ := abs_norm_sub_norm_le _ _
      _ = N (fun ν => yh ν - yh' ν) := by
          rw [← norm_neg, ← WithLp.toLp_sub, ← WithLp.toLp_neg]
          congr 2
          funext ν
          simp only [Pi.neg_apply, Pi.sub_apply]
          abel
  · gcongr with ν
    exact hB ν

end NIOVS.Bounds
