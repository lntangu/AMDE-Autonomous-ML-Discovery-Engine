# FK-OPT-LBFGS-NOISY — L-BFGS-B degraded vs norm_mom_rms and adam_mb on 8/10 noisy mini-batch tasks (batch=32)

- **Category:** `failed-experiments`
- **Evidence Class:** `EXPECTED_LIMITATION`
- **Lifecycle State:** `CLOSED`
- **Root-Cause Confidence:** `VERIFIED`
- **Affected Component / Version:** `src/amde_v8/optimizer_router.py` / `Phase AE (fbbca20 / d9b65b7)`
- **First Known Commit / Run:** `fbbca20ffb060b52409a9fac10ca3ca341ba9e8f`
- **Environment:** Regime B mini-batch benchmark (batch_size=32, 10 tasks x 3 seeds x 40 steps)
- **Last Reviewed:** `2026-12-25`

## Expected vs. Observed
- **Expected:** Router refuses Regime A L-BFGS-B routing when gradients are stochastic/noisy.
- **Observed:** Noisy L-BFGS-B lost to norm_mom_rms on 8/10 tasks and lost to adam_mb on 8/10 tasks; router refused Regime A on 10/10 tasks.

## Root Cause
Quasi-Newton curvature estimates and line search in L-BFGS-B assume smooth deterministic full-batch gradients.

## Resolution
Kept L-BFGS-B scoped strictly to Regime A smooth deterministic full-batch tasks via RegimeAwareOptimizerRouter.

## Regression Test & Prevention Rule
- **Regression Test:** `tests/test_phase_ae_router.py::test_regime_classification_routes_all_four_regimes`
- **Prevention Rule:** `null`
- **AGKTI Reference:** `null`
