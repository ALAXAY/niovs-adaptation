import NIOVS.Imports

/-!
# Station memory: expressions (5), (6) and the invariance property

Sum (5) is written with the index `k = t - 1 - s`, i.e.
`A(t) = ∑_{k < H} q^k • u(t - 1 - k, t)`, where `u(s, t)` is the contribution of the sample with
measurement time `s` received before time `t`. Values of `u` lie in an arbitrary
real vector space (the pair `(m x, m)` in the paper).
-/

namespace NIOVS.Memory

variable {V : Type*} [AddCommGroup V] [Module ℝ V]

/-- Expression (5). -/
noncomputable def A (q : ℝ) (H : ℕ) (u : ℤ → ℤ → V) (t : ℤ) : V :=
  ∑ k ∈ Finset.range H, q ^ k • u (t - 1 - k) t

/-- Expression (6): the recursive memory update gives the same value as (5)
at time `t + 1`. The condition `u t t = 0` follows from (1): a sample with `s = t` is not yet
received before time `t` (`s ≤ a < t`). -/
theorem update (q : ℝ) (H : ℕ) (u : ℤ → ℤ → V) (t : ℤ) (hnow : u t t = 0) :
    A q H u (t + 1) =
      q • A q H u t - q ^ H • u (t - H) t +
        ∑ k ∈ Finset.range H, q ^ k • (u (t - k) (t + 1) - u (t - k) t) := by
  have h1 : ∑ j ∈ Finset.range (H + 1), q ^ j • u (t - j) t =
      ∑ k ∈ Finset.range H, q ^ (k + 1) • u (t - ((k + 1 : ℕ) : ℤ)) t +
        q ^ 0 • u (t - ((0 : ℕ) : ℤ)) t := Finset.sum_range_succ' _ _
  have h2 : ∑ j ∈ Finset.range (H + 1), q ^ j • u (t - j) t =
      ∑ j ∈ Finset.range H, q ^ j • u (t - j) t + q ^ H • u (t - H) t :=
    Finset.sum_range_succ _ _
  rw [Nat.cast_zero, sub_zero, pow_zero, one_smul, hnow, add_zero] at h1
  -- q • A(t) = ∑_{j < H} q^j • u(t - j, t) + q^H • u(t - H, t)
  have hqA : q • A q H u t =
      ∑ j ∈ Finset.range H, q ^ j • u (t - j) t + q ^ H • u (t - H) t := by
    rw [← h2, h1, A, Finset.smul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [smul_smul, ← pow_succ', show t - 1 - (k : ℤ) = t - ((k + 1 : ℕ) : ℤ) by push_cast; ring]
  have hA : A q H u (t + 1) = ∑ k ∈ Finset.range H, q ^ k • u (t - k) (t + 1) := by
    unfold A
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [show t + 1 - 1 - (k : ℤ) = t - k by ring]
  rw [hA, hqA]
  simp only [smul_sub, Finset.sum_sub_distrib]
  abel

/-- Without the condition `u t t = 0`, equality (6) is off by exactly the contribution `u(t, t)`. -/
theorem update_defect (q : ℝ) (H : ℕ) (u : ℤ → ℤ → V) (t : ℤ) :
    A q H u (t + 1) =
      q • A q H u t - q ^ H • u (t - H) t +
        ∑ k ∈ Finset.range H, q ^ k • (u (t - k) (t + 1) - u (t - k) t) + u t t := by
  have h1 : ∑ j ∈ Finset.range (H + 1), q ^ j • u (t - j) t =
      ∑ k ∈ Finset.range H, q ^ (k + 1) • u (t - ((k + 1 : ℕ) : ℤ)) t +
        q ^ 0 • u (t - ((0 : ℕ) : ℤ)) t := Finset.sum_range_succ' _ _
  have h2 : ∑ j ∈ Finset.range (H + 1), q ^ j • u (t - j) t =
      ∑ j ∈ Finset.range H, q ^ j • u (t - j) t + q ^ H • u (t - H) t :=
    Finset.sum_range_succ _ _
  rw [Nat.cast_zero, sub_zero, pow_zero, one_smul] at h1
  have hqA : q • A q H u t + u t t =
      ∑ j ∈ Finset.range H, q ^ j • u (t - j) t + q ^ H • u (t - H) t := by
    rw [← h2, h1, A, Finset.smul_sum]
    congr 1
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [smul_smul, ← pow_succ', show t - 1 - (k : ℤ) = t - ((k + 1 : ℕ) : ℤ) by push_cast; ring]
  have hA : A q H u (t + 1) = ∑ k ∈ Finset.range H, q ^ k • u (t - k) (t + 1) := by
    unfold A
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [show t + 1 - 1 - (k : ℤ) = t - k by ring]
  rw [hA, eq_sub_of_add_eq hqA]
  simp only [smul_sub, Finset.sum_sub_distrib]
  abel

/-- Equality `q^(a-s) q^(t-1-a) = q^(t-1-s)` for `s ≤ a ≤ t - 1` (text after (7)). -/
theorem weight_arrival (q : ℝ) (s a t1 : ℕ) (hsa : s ≤ a) (hat : a ≤ t1) :
    q ^ (a - s) * q ^ (t1 - a) = q ^ (t1 - s) := by
  rw [← pow_add]
  congr 1
  omega

/-- Sample: measurement time `s`, reception time `a`, contribution `u`. -/
structure Sample (V : Type*) where
  s : ℕ
  a : ℕ
  u : V

/-- Accumulation in arrival order: a sample received at time `a` enters
with weight `q^(a-s)` and is then multiplied by `q` every hour up to `t1 = t - 1`. -/
noncomputable def online (q : ℝ) (t1 : ℕ) (L : List (Sample V)) : V :=
  (L.map fun x => (q ^ (x.a - x.s) * q ^ (t1 - x.a)) • x.u).sum

/-- Sum (5) for the same set of samples. -/
noncomputable def direct (q : ℝ) (t1 : ℕ) (L : List (Sample V)) : V :=
  (L.map fun x => q ^ (t1 - x.s) • x.u).sum

/-- The accumulation does not depend on the reception times (given `s ≤ a ≤ t - 1`). -/
theorem online_eq_direct (q : ℝ) (t1 : ℕ) (L : List (Sample V))
    (h : ∀ x ∈ L, x.s ≤ x.a ∧ x.a ≤ t1) : online q t1 L = direct q t1 L := by
  unfold online direct
  congr 1
  refine List.map_congr_left fun x hx => ?_
  rw [weight_arrival q x.s x.a t1 (h x hx).1 (h x hx).2]

/-- A permutation of the samples does not change sum (5). -/
theorem direct_perm (q : ℝ) (t1 : ℕ) {L L' : List (Sample V)} (hp : L.Perm L') :
    direct q t1 L = direct q t1 L' :=
  (hp.map _).sum_eq

/-- Corollary: neither the arrival order nor the reception times affect the result. -/
theorem online_perm (q : ℝ) (t1 : ℕ) {L L' : List (Sample V)} (hp : L.Perm L')
    (h : ∀ x ∈ L, x.s ≤ x.a ∧ x.a ≤ t1) : online q t1 L = online q t1 L' := by
  have h' : ∀ x ∈ L', x.s ≤ x.a ∧ x.a ≤ t1 := fun x hx => h x (hp.mem_iff.mpr hx)
  rw [online_eq_direct q t1 L h, online_eq_direct q t1 L' h', direct_perm q t1 hp]

end NIOVS.Memory
