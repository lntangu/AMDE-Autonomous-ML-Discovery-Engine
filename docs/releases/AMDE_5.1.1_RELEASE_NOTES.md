# AMDE v5.1.1 Release Notes

**Release Date:** 2026-11-27  
**Author & Lead Maintainer:** LNTA (<dutubelnta@gmail.com>)  
**Campaign:** `AMDE-V51-COMPREHENSIVE-RECOVERY-AND-RELEASE`

AMDE v5.1.1 unifies the `v1.4` reliability & provenance remediations (duplicate-aware splitting, balanced accuracy metric alignment, compute budget ledger, `ProcessSupervisor`) with the `v5.1.0` stabilization track and resolves remaining numerical, preprocessing, large-scale search, runtime budget, exception observability, packaging, and CI/CD issues.

## Key Fixes & Improvements
- **Zero-Leakage High-Cardinality & Numerical Boundary Safety (`TabularPreprocessor`):**
  - Stage-aware `float64` -> `float32` boundary handling converting +/-inf and values exceeding `np.finfo(np.float32).max * 0.999` to `np.nan` prior to `float64` median imputation, with explicit `numeric_telemetry_` and post-imputation finiteness assertions (no blind `np.nan_to_num` masking).
  - Cross-fitted Out-Of-Fold (5-fold) Empirical Bayes target + frequency encoding for high-cardinality columns during `fit_transform(X_train, y_train)` with full training maps for inference (`transform`), supporting binary, numeric, string, and multiclass targets cleanly.
  - Global `max_ohe_columns=512` dimension protection and vectorized `CategoricalDtype` encoding.
  - Explicit SciPy sparse matrix rejection (`TypeError`), full nullable extension dtype support (`Int64`, `Float64`, `boolean`, `string`, `datetime64`), and zero DataFrame fragmentation.
- **Duplicate-Aware Splitting Performance (`validation/split.py`):**
  - Replaced $O(N^2)$ group mask loops and 25M-call cell loops with vectorized column-wise canonical digest hashing (`O(sum(unique) + N*D)`) and $O(N \log N)$ `bincount`/`argsort`/`searchsorted` duplicate analysis, reducing 464k-row mixed-dtype splitting time from >65s to ~2.2s.
- **Large-Scale AutoML Accuracy & Strict Budget Governance (`wrapper.py`, `engine.py`, `pipeline.py`, `search_space.py`):**
  - Internal `LabelEncoder` mapping `[0..K-1]` inside `AMDEClassifier` eliminates `XGBClassifier` string-target crashes and speeds up `LGBMClassifier` fits on string-labeled datasets by ~10x.
  - Progressive two-stage stratified search (`20k` coarse screening -> `70k` capacity-scaled refinement -> full-dev refit / fast blend) with GBDT warmup queue and scale-weighted search priors.
  - End-to-end monotonic `hard_deadline` propagation across all 7 phases, LGBM mid-fit deadline callback, OS process isolation for blocking estimators (`MLP`, `SVC`, `GradientBoosting`) under tight budgets, adaptive CV splits on small budgets, and cleanup of owned temporary SQLite ledger directories.
- **Security, Packaging & CI Parity:**
  - JSON-escaped `canonical_json` dict keys and zero-copy `memoryview` data-split hashing (`core/identity.py`).
  - ZipSlip path traversal protection in `scripts/build_release.py`.
  - Synchronized package metadata (`5.1.1`) across `pyproject.toml`, `src/amde/__init__.py`, `CITATION.cff`, `README.md` (accurately listing all 7 model families), and `.github/workflows/ci.yml:73`.

## Measured Benchmark Highlights (Seed=42)
- **12-Case Edge-Case Stress Suite (`G01`–`G12`):** `12/12 PASSED` (`0` failures, `7.55s`–`11.08s` per case on 12s budget).
- **OpenML 6-Dataset Heterogeneous Suite (60s budget):** `6/6 PASSED` (`credit-g`: `0.7192`, `diabetes`: `0.7143`, `sick`: `0.9892`, `vehicle`: `0.8446`, `blood-transfusion`: `0.7740`, `car`: `0.9971`; all finished in `44.06s`–`59.46s`).
- **Large-Scale 5-Dataset Suite (120s budget):**
  - `bank-marketing` (`45,211x16`): Weighted F1 `0.90531` in `76.66s` (`FLAML 2.8.0`: `0.90374` in `120.25s`).
  - `eeg-eye-state` (`14,980x14`): Weighted F1 `0.95558` in `101.11s` (`FLAML 2.8.0`: `0.94857` in `130.10s`).
  - `adult` (`48,842x14`): Weighted F1 `0.87100` in `82.68s` (`FLAML 2.8.0`: `0.87197` in `120.26s`).
  - `covertype` (`581,012x54`): Weighted F1 `0.92499` in `119.23s` (`FLAML 2.8.0`: `0.90472` in `442.76s`).
  - `MiniBooNE` (`130,064x50`): Weighted F1 `0.94543` in `100.76s` (`FLAML 2.8.0`: `0.94881` in `134.84s`).
