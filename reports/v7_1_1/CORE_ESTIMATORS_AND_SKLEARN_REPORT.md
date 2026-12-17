# AMDE 7.1.1 Core Estimators & Scikit-Learn Compliance Report (Deliverable 4)

**Version:** `7.1.1` · **Branch / Candidate SHA:** `stabilization/amde-v7.1.1` @ `ec8511d5132a15242add9f53ab856ccd276101f5`
**Scope:** `AMDEClassifier`, `AMDERegressor`, `DynamicStackingEnsemble`, `DynamicStackingRegressor`, `TabularPreprocessor`, `duplicate_aware_train_val_split`.

---

## 1. Scikit-Learn `check_estimator` Compliance & Lifecycle Invariants

In `tests/unit/test_v7_1_1_estimator_contracts.py` (under `scikit-learn 1.9.1`, Python `3.14.4`):
- `test_sklearn_check_estimator_suite[AMDEClassifier]`: **PASSED** (zero xfail waivers; `check_array_api_input` skipped by sklearn because `SCIPY_ARRAY_API` is unset).
- `test_sklearn_check_estimator_suite[AMDERegressor]`: **PASSED** (zero xfail waivers; `check_array_api_input` skipped by sklearn because `SCIPY_ARRAY_API` is unset).
- Preserved backward-compatible alias synchronization in `tests/unit/test_v7_estimator_contracts.py` (`time_budget_s` <-> `time_budget`, `random_state` <-> `seed`, `clone()` parity, `Pipeline` and `cross_val_score` compatibility).

### Contract Guards Verified (`src/amde/wrapper.py`, `src/amde/preprocessing/tabular.py`, `src/amde/validation/split.py`)
- `__sklearn_tags__()` declares `allow_nan = True`, `categorical = True`, `string = True`, `sparse = False`, `requires_fit = True`, `target_tags.required = True`.
- Rejects complex arrays (`ValueError("Complex data not supported")`), sparse matrices (`TypeError`), `y=None` (`ValueError`), 0-sample/0-feature inputs, 1D `predict()` inputs, non-finite targets (`NaN`/`Inf`/`None`), and mismatched feature counts (`n_features_in_`).
- **Pre-Fit Error State Preservation (`BUG-CHAL-04`):** Phase 1–3 validations, `duplicate_aware_train_val_split`, and `TabularPreprocessor.fit_transform` stage state into local variables before committing to `self`, so a repeated `.fit()` raising pre-fit `TimeoutError` (`external_deadline_s` expired) or validation error preserves `is_fitted_`, `classes_`, `best_estimator_`, `preprocessor_`, and `budget_ledger_` intact.
- **Collision-Free NaN Duplicate Grouping (`BUG-CHAL-03`):** Removed the `1.23456789012345e300` sentinel from `split.py`; both Rust `canon_f64_bits` and the Python `uint64` bit-space fallback map `-0.0 -> +0.0` (`0`) and all NaN bit-patterns (`-nan`, signaling NaN, quiet NaN) to `0x7FF8000000000000`, never colliding with finite `1.23456789012345e300`.
- **Missingness Preservation (M10 H1):** Added opt-in `add_missing_indicators: bool = False` on `TabularPreprocessor` (preserving `test_categorical_preprocessing.py` default output shapes unchanged) and enabled it inside `AMDEClassifier`/`AMDERegressor` for numeric columns with meaningful missingness (`>= 5%` and `< 100%`).

---

## 2. Numerical Stability, Multiclass Alignment, Closed-Loop Intelligence & Constant Targets

| Scenario | 7.1.0 Failure Mode | 7.1.1 Remediation (`wrapper.py`, `tabular.py`, `engine.py`, `pipeline.py`, `search_space.py`) | Verified 7.1.1 Result (`ec8511d5`) |
|---|---|---|---|
| **B2 Digits (10-class)** | Collapsed to `0.0182` Macro-F1 | Class-index scattering by `estimator.classes_` in `_FittedAMDEPipeline`, `DynamicStackingEnsemble`, & OOF stacking; `.ravel()` 1D predictions; `pareto_frontier_[0]` dict unwrapping; validated stacking vs best single base model | **OMEGA v3.1:** **`0.974824`** Macro-F1; `test_b2_digits_multiclass_macro_f1_and_shapes` PASS (`proba` sum = `1.0`, `preds == classes_[argmax(proba)]`) |
| **D11 Rare Multiclass (15-class)** | Collapsed to `0.0283` Macro-F1 | Scatter probabilities strictly by `fold_est.classes_` when rare classes are absent in a CV fold | **OMEGA v3.1:** **`0.462145`** Macro-F1; `test_d11_rare_15class_alignment_and_non_collapse` PASS |
| **D06 Extreme Outliers (`1e16` Reg)** | Exploded to `R² = -2.944e164` | Float64 conditioning & robust scaling in `linear`/`mlp`/`kernel_svc`; reject `R² < -10` from archives; exclude unstable OOFs from `RidgeCV`; strict `DynamicStackingRegressor` `sum(pos_coef) > 1e-6` + `stack_r2 > best_refit_r2` guard | **OMEGA v3.1:** **`+0.968385` R²** (beats `best_base=0.900683`); `test_d06_extreme_outliers_regression_bounded_finite` PASS |
| **B4 Diabetes Regression** | `-0.6652` R² | Same numerical conditioning & stacking validation | **OMEGA v3.1:** **`+0.459751` R²** (beats `best_base=0.445712`) |
| **B5 / B6 / B7 / B8 (12s Budget)** | `B5` `0.807` (`5-seed std=0.119`), `B6` `0.937`, `B7` `0.819` | M10 H1–H3: missingness indicators, short-budget reserve ratios & adaptive caps, CatBoost/XGBoost/LGBM/SVR warmup diversity, `>=10`-class `>=100k`-cell isolation, backup-candidate fallback *(reverted aggressive `0.60` `>=10`-class reserve & `linear(l2)` reg warmup)* | **OMEGA v3.1:** `B5=0.914396` (5-seed `mean=0.906876, std_pop=0.005108`), `B6=0.971642`, `B7=0.962000`, `B8=0.797941`, `HW_MATRIX mean_delta=+0.001989` (`7/8` wins/ties) |
| **D13 Constant Targets** | Crashed base learners / hardcoded `1.0` | Explicit constant-target deterministic predictors in `AMDEClassifier` & `AMDERegressor` | **OMEGA v3.1:** `1.0` exact match against `3.5` (`0.0029s`); `test_constant_targets_supported_cleanly` PASS |

---

## 3. Determinism, Thread Safety & Persistence Roundtrips

From OMEGA v3.1 `PRODUCTION` checks (`benchmarks/OMEGA/v3.1/omega_v3_1_summary.json`):
- `pickle_sha256_roundtrip_exact`: **`true`**
- `joblib_sha256_roundtrip_exact`: **`true`**
- `thread_safety_8threads_exact`: **`true`**
- `same_seed_determinism_exact`: **`true`**
- `batch32_p50_ms = 1.898`, `batch32_p95_ms = 2.990`, `batch32_p99_ms = 3.918`
- `rss_cycles_mb = [434.68, 434.73, 434.74, 435.61, 435.61]` (`rss_slope_mb_per_cycle = 0.274`)
