# Formal verification of the NIOVS formulas in Lean 4

The mathematical statements of the manuscript are formalized as definitions and theorems in Lean 4 with Mathlib. Every proof is checked by Lean. The files contain no `sorry`, and every theorem depends only on the standard axioms of Lean (`propext`, `Classical.choice`, `Quot.sound`), as `NIOVS/Axioms.lean` prints.

Versions: Lean 4.37.1, Mathlib v4.37.1. Equation numbers follow the manuscript version of 21 December 2026.

## Formulas and theorems

| Manuscript | Lean theorem | Result |
|---|---|---|
| (1); duration of the influence of a disconnected station | `Weights.excluded_gone` | proved |
| (5), (6) | `Memory.update` | proved under `u(t, t) = 0`, which follows from (1) (`s ≤ a < t`) |
| (6) without this condition | `Memory.update_defect` | the error equals exactly `u(t, t)` |
| text after (7): `q^(a−s) q^(t−1−a) = q^(t−1−s)`; permutation of samples | `Memory.weight_arrival`, `online_eq_direct`, `online_perm` | proved |
| (9)–(11): normalized weights, `g_i = 1` | `Weights.w_sum_one`, `w_nonneg` | proved |
| (13): `D`, `P = (D + 1)T` | `Counts.eq13_D`, `eq13_P` | proved (22 scalar features = k, vg, 2 + 4 + 7 + 7) |
| (14): factorization of `k_j^(r)` | `Weights.k_factor` | proved |
| text after (14): independence of `ρ₀` | `Weights.new_station_level_rho` | proved for `S_r > ε` at both values of `ρ₀` |
| (15), (16): fallback estimate independent of `ρ₀` | `Weights.new_station_fallback_rho` | proved for `A_r* > ε` at both values of `ρ₀` |
| Theorem 1, equalities (17) | `Weights.thm1` | proved (needs `U_ij ≥ 0`, `ε > 0`, `S'_i > ε`) |
| corollary `η_i = 0` | `Weights.thm1_eta_zero` | proved |
| (18)–(20) | `Bounds.eq19_20`, `Bounds.eq18` | proved for `f(x) = tanh(x/c₀)` |
| `\|f′(x)\| ≤ 1/c₀` | `Bounds.abs_tanh_sub_le`, `fT_lipschitz` | proved |
| (21)–(23) | `Bounds.eq21_23` + `Bounds.matrix_step` | exact equality at the feature level (needs `f(0) = 0`) |
| text after (23): `S_i ≤ ε` | `Weights.no_transfer` | proved |
| corollary: norm of a row submatrix | `Bounds.submatrix_rows_norm_le` | proved |
| corollary: `k_i = 1` | `Bounds.eq18_k_one` | proved |
| (24) | `Weights.eq24` | proved (`χ_i = 1`, `A_i* > ε` in both computations) |
| (25) | `Counts.eq25` | proved |
| (28) | `Bounds.eq28` | proved when the RMSE is computed from the initial estimates (2) |

Expressions (2), (3), (4), (7), (8), (12), (26), (27) are definitions or the problem statement. They enter the theorems as definitions and need no separate statement.

## Findings incorporated in the manuscript

1. **(6).** The recursion is exact only if a sample measured at hour `t` has not yet been received at time `t`, i.e. `u(t, t) = 0`. This follows from (1); the manuscript now states it after (6).
2. **(28).** The RMSE (27) is defined on the final estimates `ŷ`, whereas the first root in (28) contains `y^(0)`. Theorem `Bounds.eq28` holds for any estimates, so (28) is exact when the RMSE is computed from the initial estimates (2) without the fallback estimation (16). The experiment code does exactly this (`experiments/NIOVS_Exp10/bounds.py`); the manuscript now says so before (28).

## Build

```bash
lake exe cache get      # prebuilt Mathlib files
lake build
lake env lean NIOVS/Axioms.lean
```

Files:
- `NIOVS/Memory.lean` – (5), (6), invariance;
- `NIOVS/Weights.lean` – (9)–(11), (14)–(17), (24), (1);
- `NIOVS/Bounds.lean` – (18)–(23), (28), corollaries;
- `NIOVS/Counts.lean` – (13), (25).
