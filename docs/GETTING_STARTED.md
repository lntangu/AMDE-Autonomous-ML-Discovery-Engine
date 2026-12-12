# Getting Started with AMDE (5-Minute Walkthrough)

This guide takes you from zero to verified Tabular AutoML runs (`AMDEClassifier` and `AMDERegressor`), an offline-verifiable SHA-256 `EventLedger` audit check, and a bounded symbolic optimizer discovery run on CPU.

---

## 1. Prerequisites

- **Python:** 3.10, 3.11, 3.12, 3.13, or 3.14
- **OS:** Linux (Ubuntu 22.04+, WSL2) or Windows 10/11 / Server 2022
- **Hardware:** Standard CPU (GPU optional; no CUDA required)

See [Installation Guide](INSTALLATION.md) for virtual environment setup, extras, and troubleshooting.

---

## 2. Quickstart Notebooks & Script

- **Script (`examples/quickstart.py`):**

```bash
python examples/quickstart.py
```

- **Notebooks (locally verified on CPU; hosted cloud `External execution: PENDING`):**
  - [`notebooks/AMDE_Colab_Quickstart.ipynb`](../notebooks/AMDE_Colab_Quickstart.ipynb) — Classification, Regression, `EventLedger` HMAC audit bundle, and `amde.v7` discovery quickstart.
  - [`notebooks/AMDE_Kaggle_Tabular_Quickstart.ipynb`](../notebooks/AMDE_Kaggle_Tabular_Quickstart.ipynb) — DataFrame / `SealedHoldoutTest` / `AMDERegressor` submission template.

The core `quickstart.py` script executes four concrete stages in ~10 seconds:

1. **Hardware Probing (`HardwareProfile.detect()`):** Probes CPU cores, RAM, and non-blocking GPU metadata without slowing down CPU startup.
2. **Dataset Split:** Loads scikit-learn's Breast Cancer Wisconsin classification dataset (`569` samples, `30` features) with a stratified train/test split (`seed=42`).
3. **Tabular AutoML + SHA-256 Ledger (`AMDEClassifier`):**
   - Runs duplicate-aware train/validation splitting (`TabularPreprocessor` fitted strictly on training folds).
   - Evaluates diverse model families (`LightGBM`, `XGBoost`, `CatBoost`, `RandomForest`, `HistGradientBoosting`, `MLP`, `Linear`, `KernelSVC`).
   - Builds a `DynamicStackingEnsemble` ("Super Learner") and verifies the SQLite WAL `EventLedger` SHA-256 hash chain (`verify_chain()`).
4. **Experimental Symbolic Discovery (`amde.v6.SE_QDM_Engine`):**
   - Searches over typed `AlgIR` optimizer graphs for `budget=12` evaluations (`seed=11`) and prints the structural hash and human-readable update rule (`m_t`, `v_t`, `delta_t`).

---

## 3. Classification & Regression Quickstarts

```python
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split
from amde import AMDEClassifier, AMDERegressor

# Classification
Xc, yc = load_breast_cancer(return_X_y=True)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, stratify=yc, random_state=42)
clf = AMDEClassifier(time_budget=10, random_state=42, ledger_path="clf_ledger.sqlite3")
clf.fit(Xc_tr, yc_tr)
print("Classifier Accuracy:", clf.score(Xc_te, yc_te), "| SHA-256:", clf.ledger_sha256_)

# Regression (R2 / negative-RMSE safe stacking)
Xr, yr = load_diabetes(return_X_y=True)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, random_state=42)
reg = AMDERegressor(time_budget=10, random_state=42, ledger_path="reg_ledger.sqlite3")
reg.fit(Xr_tr, yr_tr)
print("Regressor R2:", reg.score(Xr_te, yr_te), "| Pareto count:", len(reg.pareto_frontier_))
```

### Offline Ledger Audit & Workflow Guards

- **`clf.budget_ledger_`:** Breaks down exact wall-clock seconds across `initialization`, `data_preparation`, `preprocessing`, `hyperparameter_search`, `ensemble_stacking`, `model_fitting`, and `finalization`.
- **`ledger.export_audit_bundle(out_dir, hmac_key=...)` & `verify_audit_bundle(...)`:** Exports `events.jsonl` and `audit_anchor.json` verifiable offline without SQLite access (relative to trusted anchor custody / optional HMAC key; see [`docs/v7/HASH_CHAINED_LEDGER_TECHNICAL_ARTICLE.md`](v7/HASH_CHAINED_LEDGER_TECHNICAL_ARTICLE.md)).
- **`SealedHoldoutTest`:** An in-process single-use holdout guard preventing accidental repeated test querying within a Python script (not an adversarial VM sandbox).

---

## 4. Explore V7 Experimental Discovery & CLIs

```python
from amde.v6.benchmarks import build_discovery_tasks
from amde.v7 import AMDEV7DiscoveryEngine, V7DiscoveryConfig

cfg = V7DiscoveryConfig.omega_default(eval_budget=12, seed=11, workers=2)
res = AMDEV7DiscoveryEngine(cfg).discover(build_discovery_tasks())
print("Discovery fitness:", res["best_fitness"], "| Native Rust:", res["native_rust_active"])
```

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
- Inspect honest empirical comparisons in [Benchmark Transparency](launch/BENCHMARK_TRANSPARENCY.md) and [Hash-Chained Ledger Architecture](v7/HASH_CHAINED_LEDGER_TECHNICAL_ARTICLE.md).
