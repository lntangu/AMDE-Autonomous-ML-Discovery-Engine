# Frequently Asked Questions (FAQ)

### 1. How does AMDE compare to AutoGluon, FLAML, and Optuna?
They solve overlapping but distinct problems:
- **AutoGluon** excels at maximum out-of-the-box tabular accuracy via multi-layer bagging and foundation models (`#1` in Arena V2 `official_automl_qual_v2` IID mean rank `1.5714`).
- **FLAML** excels at cost-frugal hyperparameter optimization under tight budgets (`#2` IID, `#1` on the single Beyond-IID task in Arena V2).
- **Optuna** is a general-purpose define-by-run HPO engine for any custom training loop.
- **AMDE** focuses on **auditability, multi-objective latency/memory/accuracy Pareto trade-offs, tamper-evident SQLite WAL ledgers (`EventLedger`), and experimental symbolic optimizer discovery (`amde.v6`)** under a single lightweight MIT package. See [Competitive Positioning](launch/COMPETITIVE_POSITIONING.md) for a 13-dimension table.

### 2. Does `AMDEClassifier` support regression tasks yet?
**No.** In the current release, `AMDEClassifier` and `AMDE4Engine` tabular AutoML support **classification** (binary and multiclass) only. On the 2 regression tasks in Arena V2 (`official_automl_qual_v2`), `amde_v5_classifier` explicitly reported unsupported (`25%` overall failure rate across the 8-dataset suite) rather than fabricating regression scores.

### 3. Did AMDE v6 defeat Adam, RMSProp, or AlphaEvolve?
**No.** We publish those negative/inconclusive findings transparently:
- In Campaign 2 Experiment 2, the automatically selected champion (`seed=37`) trailed `RMSProp` (`0.8146`) and `Adam` (`0.7999`) on Sealed OOD (`0.4461`), though post-hoc `seed=23` reached `0.8383`.
- In Arena V2.1 (`official_novelty_qual_v2_1`), `baseline_adamw` (`0.7187`) and `baseline_adam` (`0.7177`) ranked ahead of the top discovered candidate (`0.6769`) on `fresh_referee_ood_v2`.
- `AlphaEvolve`, `FunSearch`, `OpenEvolve`, `ShinkaEvolve`, and `CodeEvolve` were **not** executed head-to-head and are marked `PAPER_REFERENCE_ONLY` or `NOT_INSTALLED`.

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
