# Getting Started with AMDE (5-Minute Walkthrough)

This guide takes you from zero to a verified AutoML run, a cryptographic audit check, and a bounded symbolic optimizer discovery run in under five minutes on CPU.

---

## 1. Prerequisites

- **Python:** 3.10, 3.11, 3.12, 3.13, or 3.14
- **OS:** Linux (Ubuntu 22.04+, WSL2) or Windows 10/11 / Server 2022
- **Hardware:** Standard CPU (GPU optional; not required)

See [Installation Guide](INSTALLATION.md) for virtual environment setup, extras, and troubleshooting.

---

## 2. Run the 5-Minute Quickstart Script

From a cloned repository (or after `pip install amde-automl`):

```bash
python examples/quickstart.py
```

The script executes four concrete stages in ~10 seconds:

1. **Hardware Probing (`HardwareProfile.detect()`):** Probes CPU cores, RAM, and non-blocking GPU metadata without slowing down CPU startup.
2. **Dataset Split:** Loads scikit-learn's Breast Cancer Wisconsin classification dataset (`569` samples, `30` features) with a stratified train/test split (`seed=42`).
3. **Tabular AutoML + SHA-256 Ledger (`AMDEClassifier`):**
   - Runs duplicate-aware train/validation splitting (`TabularPreprocessor` fitted strictly on training folds).
   - Evaluates diverse model families (`LightGBM`, `XGBoost`, `CatBoost`, `RandomForest`, `HistGradientBoosting`, `MLP`, `Linear`, `KernelSVC`).
   - Builds a `DynamicStackingEnsemble` ("Super Learner") and verifies the SQLite WAL `EventLedger` SHA-256 hash chain (`verify_chain()`).
4. **Experimental Symbolic Discovery (`amde.v6.SE_QDM_Engine`):**
   - Searches over typed `AlgIR` optimizer graphs for `budget=12` evaluations (`seed=11`) and prints the structural hash and human-readable update rule (`m_t`, `v_t`, `delta_t`).

---

## 3. Interpret What AMDE Produced

After fitting `clf = AMDEClassifier(...)`, inspect the audit and frontier attributes:

```python
print("Validation score:", clf.best_val_score_)
print("Pareto frontier size:", len(clf.pareto_frontier_))
print("Stacking active:", clf.is_stacking_active_, "models:", clf.stacking_models_count_)
print("Budget ledger:", clf.budget_ledger_["phases"])
print("SHA-256 ledger digest:", clf.ledger_sha256_)
```

- **`clf.budget_ledger_`:** Breaks down exact wall-clock seconds across `initialization`, `data_preparation`, `preprocessing`, `hyperparameter_search`, `ensemble_stacking`, `model_fitting`, and `finalization`.
- **`clf.pareto_frontier_`:** Lists non-dominated `(validation_loss, inference_latency_ms, peak_memory_mb)` candidates so you can trade accuracy against speed.
- **`ledger.verify_chain()`:** Recomputes every SHA-256 block hash in `experiment_events` from `GENESIS` to confirm no rows were silently modified or dropped.

---

## 4. Explore the CLIs

```bash
# Tabular runtime & hardware doctor
amde doctor

# Symbolic discovery CLI
amde-v6 info --json
amde-v6 baselines
amde-v6 verify --baseline adam
amde-v6 demo --budget 12 --seed 11

# Championship Arena CLI
amde-arena doctor --json
amde-arena championships list
amde-arena verify --run-dir results/arena/official/official_automl_qual_v2 --json
```

Next steps:
- Read the [User Guide](USER_GUIDE.md) for `AMDE4Engine` and `SealedHoldoutTest` workflows.
- Inspect honest empirical comparisons in [Benchmark Transparency](launch/BENCHMARK_TRANSPARENCY.md).
