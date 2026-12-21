import NIOVS.Imports

/-!
# Counting relations: expressions (13) and (25)
-/

namespace NIOVS.Counts

/-! ## Expression (13): number of features `D` and number of readout coefficients `P` -/

/-- Vector features of the base vector (`T` elements each): `v z`, four bands (7),
`v d`, `v n`, `ỹ`, `k p`. -/
def baseVec : List String := ["v z", "h2", "h6", "h12", "h24", "v d", "v n", "y~", "k p"]

/-- Scalar features: `k`, `v g`, two normalized delays, four diurnal-cycle components,
seven meteorological characteristics and their seven differences. -/
def scalars : List String :=
  ["k", "v g", "lag1", "lag2", "sin", "cos", "dsin", "dcos",
    "m1", "m2", "m3", "m4", "m5", "m6", "m7", "dm1", "dm2", "dm3", "dm4", "dm5", "dm6", "dm7"]

/-- Vector features of blocks F₀–F₄ (Table 1). -/
def blocks : Fin 5 → List String :=
  ![["e v z", "(1-e) v z"],
    ["g v z", "(1-g) v z", "g e v z"],
    ["k v (p-z)", "k v g (p-n)", "v^2 z", "v^2 d", "v^2 n"],
    ["g v (n-z)", "g v f(n-z)", "g v f(d)"],
    ["v f(z)", "v f(n)", "v sgn(z) ln(1+|z|/c0)"]]

/-- Number of features counted from the feature composition. -/
def Dcount (T : ℕ) (β : Fin 5 → ℕ) : ℕ :=
  scalars.length + T * (baseVec.length + ∑ l, β l * (blocks l).length)

/-- Expression (13) for `D`. -/
def D (T : ℕ) (β : Fin 5 → ℕ) : ℕ :=
  22 + T * (9 + 2 * β 0 + 3 * β 1 + 5 * β 2 + 3 * β 3 + 3 * β 4)

/-- **(13), first part**: the feature count matches the formula. -/
theorem eq13_D (T : ℕ) (β : Fin 5 → ℕ) : Dcount T β = D T β := by
  unfold Dcount D
  have h1 : scalars.length = 22 := rfl
  have h2 : baseVec.length = 9 := rfl
  have h3 : ∑ l, β l * (blocks l).length =
      2 * β 0 + 3 * β 1 + 5 * β 2 + 3 * β 3 + 3 * β 4 := by
    simp [Fin.sum_univ_five, blocks]
    ring
  rw [h1, h2, h3]
  ring

/-- **(13), second part**: `P = (D + 1) T` is the number of entries of the matrix `W`
of size `D × T` together with the bias vector `b ∈ ℝ^T`. -/
theorem eq13_P (Dn T : ℕ) : Fintype.card (Fin Dn × Fin T) + Fintype.card (Fin T) = (Dn + 1) * T := by
  simp [Fintype.card_prod]
  ring

/-! ## Expression (25): number of distinct reference times -/

/-- **(25)**: if every reference time equals the code `-1` or lies in the window
`t - H ≤ s < t`, then the number of distinct reference times does not exceed `min(M, H + 1)`. -/
theorem eq25 {ι : Type*} [DecidableEq ι] (J : Finset ι) (sstar : ι → ℤ) (t : ℤ) (H : ℕ)
    (h : ∀ i ∈ J, sstar i = -1 ∨ (t - H ≤ sstar i ∧ sstar i < t)) :
    (J.image sstar).card ≤ min J.card (H + 1) := by
  refine le_min Finset.card_image_le ?_
  have hsub : J.image sstar ⊆ insert (-1) (Finset.Ico (t - H) t) := by
    intro s hs
    obtain ⟨i, hi, rfl⟩ := Finset.mem_image.mp hs
    rcases h i hi with h1 | ⟨h1, h2⟩
    · simp [h1]
    · exact Finset.mem_insert_of_mem (Finset.mem_Ico.mpr ⟨h1, h2⟩)
  calc (J.image sstar).card ≤ (insert (-1) (Finset.Ico (t - H) t)).card :=
        Finset.card_le_card hsub
    _ ≤ (Finset.Ico (t - H) t).card + 1 := Finset.card_insert_le _ _
    _ = H + 1 := by simp

end NIOVS.Counts
