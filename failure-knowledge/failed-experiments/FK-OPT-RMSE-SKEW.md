# FK-OPT-RMSE-SKEW — Symmetric z*inner_loocv_rmse abstention caused 3.51x inflation and 12/13 false abstentions in LODO

- **Category:** `failed-experiments`
- **Evidence Class:** `REAL_DEFECT`
- **Lifecycle State:** `REGRESSION_VERIFIED`
- **Root-Cause Confidence:** `VERIFIED`
- **Affected Component / Version:** `src/amde_v8/optimizer_selector.py` / `Phase AC (c7153a3)`
- **First Known Commit / Run:** `c7153a360c96bac2041c665f3725136e057f2c19`
- **Environment:** 27-task optimization corpus (13 AB + 14 AC)
- **Last Reviewed:** `2026-12-25`

## Expected vs. Observed
- **Expected:** Large upside wins should not widen downside abstention bands and block safe selections.
- **Observed:** inner_loocv_rmse jumped from 0.01333 (blind) to median 0.04681 (LODO, 3.51x inflation), triggering 12 false abstentions (e.g. banknote-authentication regret 0.1574 vs blind 0.00143) vs 1 protective abstention.

## Root Cause
Symmetric RMSE treats huge positive wins (e.g. elevators +0.14734, banknote +0.15597) identically to negative losses when computing lower confidence bounds.

## Resolution
Added AsymmetricMADSelector, AsymmetricRiskSelector (LPM-2), and AsymmetricCVaRSelector in Phase AD (b19f7b0); asym_mad lowered 27-task LODO mean regret to 0.00935.

## Regression Test & Prevention Rule
- **Regression Test:** `tests/test_phase_ad_asymmetric_risk.py::test_upside_outliers_do_not_force_false_abstention_in_asymmetric_selectors`
- **Prevention Rule:** `RULE-ASYMMETRIC-DOWNSIDE-UNCERTAINTY`
- **AGKTI Reference:** `null`
