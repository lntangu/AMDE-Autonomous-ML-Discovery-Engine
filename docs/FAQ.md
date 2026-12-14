# Frequently Asked Questions (FAQ)

### 1. How does AMDE compare to AutoGluon, FLAML, and Optuna?
They solve overlapping but distinct problems:
- **AutoGluon** excels at maximum out-of-the-box tabular accuracy via multi-layer bagging and foundation models (`#1` in Arena V2 `official_automl_qual_v2` IID mean rank `1.5714`).
- **FLAML** excels at cost-frugal hyperparameter optimization under tight budgets (`#2` IID, `#1` on the single Beyond-IID task in Arena V2).
- **Optuna** is a general-purpose define-by-run HPO engine for any custom training loop.
- **AMDE** focuses on **auditability, multi-objective latency/memory/accuracy Pareto trade-offs, tamper-evident SQLite WAL ledgers (`EventLedger`), and experimental symbolic optimizer discovery (`amde.v6`)** under a single lightweight MIT package. See [Competitive Positioning](launch/COMPETITIVE_POSITIONING.md) for a 13-dimension table.

### 2. Does AMDE support regression tasks?
**Yes in V7.1 Stable (`7.1.0`).** `AMDERegressor` supports tabular regression (`load_diabetes`, NumPy arrays, and pandas DataFrames with optional `RidgeCV` stacking via `DynamicStackingRegressor`), while `AMDEClassifier` remains strictly for binary/multiclass classification. Historically, Arena V2 (`official_automl_qual_v2`) evaluated the V5 classification-only adapter (`amde_v5_classifier`), which intentionally reported unsupported on the 2 regression tasks (`25%` failure rate across 8 datasets) rather than fabricating regression scores.

### 3. Did AMDE defeat Adam, RMSProp, or AlphaEvolve?
**No.** We publish those negative/inconclusive findings transparently across both historical V6/Arena benchmarks and V7.1 confirmatory OOD evaluation:
- In V7.1 Confirmatory OOD (`reports/v7/omega_confirmatory_v2_frozen_lr.json`, validation-frozen LR for all methods and baselines), human `adam` (`0.7213`), `adamw` (`0.7209`), and `Optuna_TPE_Parametric` (`0.7008`) scored higher mean confirmatory OOD fitness than `V7_Omega` (`0.6133`) under Protocol A (paired Holm verdicts vs baselines: `INCONCLUSIVE_NO_SIGNIFICANT_DIFF`).
- In historical V6 Campaign 2 Experiment 2, the automatically selected champion (`seed=37`) trailed `RMSProp` (`0.8146`) and `Adam` (`0.7999`) on Sealed OOD (`0.4461`), though post-hoc `seed=23` reached `0.8383`.
- In historical Arena V2.1 (`official_novelty_qual_v2_1`), `baseline_adamw` (`0.7187`) and `baseline_adam` (`0.7177`) ranked ahead of the top discovered candidate (`0.6769`) on `fresh_referee_ood_v2`.
- `AlphaEvolve`, `FunSearch`, `OpenEvolve`, `ShinkaEvolve`, and `CodeEvolve` were **not** executed head-to-head and remain `PAPER_REFERENCE_ONLY` or `NOT_INSTALLED`.

### 4. Is the SQLite `EventLedger` cryptographically immutable against root attackers?
**No.** It provides **tamper-evidence** (sequential SHA-256 block chaining from `GENESIS`). An attacker with write access to the local `.sqlite3` file could rewrite rows and recompute every downstream hash unless digests are anchored externally (e.g., via CI artifacts or Git tags).

### 5. Is `SealedHoldoutTest` a secure multi-tenant sandbox?
**No.** `SealedHoldoutTest` is an **in-process workflow guard** preventing search code from querying the holdout partition twice within a session. True OS/network isolation for untrusted code belongs to the offline Docker qualification runner described in [`docs/championship/OFFICIAL_RUNNER_SPEC.md`](championship/OFFICIAL_RUNNER_SPEC.md).

### 6. Does AMDE collect telemetry or phone home?
**No.** Neither the Python SDK, CLIs, nor the static website (`web/`) collect usage telemetry, analytics cookies, or background network calls.

### 7. How can I reproduce an official Arena V2 / V2.1 bundle?
```bash
amde-arena verify --run-dir results/arena/official/official_automl_qual_v2 --json
amde-arena verify --run-dir results/arena/official/official_discovery_sample_qual_v2 --json
amde-arena verify --run-dir results/arena/official/official_novelty_qual_v2_1 --json
```
Or run `python examples/quickstart.py` to test AMDE end-to-end locally in ~10 seconds.

### 8. Is `amde-v7-native` required to use AMDE V7.1?
**No.** Install `amde-automl==7.1.0` on its own for `AMDEClassifier`, `AMDERegressor`, `EventLedger`, and pure-Python discovery fallback. Installing matching `amde-v7-native==7.1.0` (Windows AMD64 / Linux x86_64) enables the optional CUDA-free Rust/PyO3 native runtime (`_amde_v7_native`).
