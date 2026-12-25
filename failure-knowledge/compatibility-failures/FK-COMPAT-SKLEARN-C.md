# FK-COMPAT-SKLEARN-C — scikit-learn 1.10 deprecated LogisticRegression(C=...) emitted 21 FutureWarnings in CI

- **Category:** `compatibility-failures`
- **Evidence Class:** `REAL_DEFECT`
- **Lifecycle State:** `REGRESSION_VERIFIED`
- **Root-Cause Confidence:** `VERIFIED`
- **Affected Component / Version:** `src/amde_v8/compat.py` / `pre-ef4a5d0`
- **First Known Commit / Run:** `Phase M1 audit (prior to ef4a5d0)`
- **Environment:** Python 3.12/3.14 with scikit-learn 1.10+
- **Last Reviewed:** `2026-12-25`

## Expected vs. Observed
- **Expected:** Zero FutureWarnings while preserving identical regularization strength alpha = 1 / C across old and new sklearn.
- **Observed:** 21 FutureWarnings triggered by deprecated C argument.

## Root Cause
scikit-learn 1.10 introduced alpha=1/C and deprecated C without version-aware factory dispatch.

## Resolution
Added version-aware LogisticRegression builder in src/amde_v8/compat.py (ef4a5d0ba7f9e4921d46e187db115630a4de145b) dispatching alpha=1/C on sklearn 1.10+ and C on older versions.

## Regression Test & Prevention Rule
- **Regression Test:** `tests/test_phase_m_compat.py::test_build_logistic_regression_uses_alpha_for_sklearn_1_10_style`
- **Prevention Rule:** `null`
- **AGKTI Reference:** `null`
