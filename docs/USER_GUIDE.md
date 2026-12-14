# AMDE User Guide (V7.1 Stable · `7.1.0`)

This guide covers all user-facing interfaces in `amde-automl==7.1.0` (and optional `amde-v7-native==7.1.0`):
1. **Tabular AutoML Classification & Regression (`AMDEClassifier`, `AMDERegressor` & V6-compatible `AMDE4Engine`)**
2. **Symbolic Optimizer Discovery (`amde.v7`/`amde-v7` & V6-compatible `amde.v6`/`amde-v6`)**
3. **Championship Arena Benchmarking (`amde-arena`)**

---

## 1. Tabular AutoML Classification & Regression (`AMDEClassifier` & `AMDERegressor`)

`AMDEClassifier` follows the scikit-learn `BaseEstimator` and `ClassifierMixin` contract for binary and multiclass tabular classification, while `AMDERegressor` follows `BaseEstimator` and `RegressorMixin` for continuous tabular regression.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from amde import AMDEClassifier, EventLedger

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)

clf = AMDEClassifier(
    time_budget=15,            # total seconds budget across prep, search, stacking, and refit
    random_state=42,           # deterministic seed
    use_stacking=True,         # build L2 DynamicStackingEnsemble from Top-K Pareto candidates
    stacking_k=5,
    ledger_path="wine_run.sqlite3",
    metric="balanced_accuracy",
)
clf.fit(X_train, y_train)
proba = clf.predict_proba(X_test)
print("Score:", clf.score(X_test, y_test))
print("Stacking active:", clf.is_stacking_active_, "count:", clf.stacking_models_count_)
print("Phases (s):", clf.budget_ledger_["phases"])

with EventLedger("wine_run.sqlite3") as ledger:
    ok, status = ledger.verify_chain()
    print("Ledger chain:", ok, status)
```

### Regression Workflow (`AMDERegressor`) & Important Boundaries

- **Continuous Regression (`AMDERegressor`):** Supports dense NumPy arrays and pandas DataFrames (including numeric/categorical/boolean columns, missing values, and `RidgeCV` meta-learning when `use_stacking=True`):

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from amde import AMDERegressor

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

reg = AMDERegressor(time_budget=15, random_state=42, ledger_path="diabetes_run.sqlite3")
reg.fit(X_train, y_train)
print("R2 score:", reg.score(X_test, y_test), "| Pareto size:", len(reg.pareto_frontier_))
```

- **Task Separation:** `AMDEClassifier` explicitly rejects continuous regression targets with a validation error rather than silently mis-scoring; use `AMDERegressor` for regression targets. Historical Arena V2 evaluated the V5 classification-only adapter (`amde_v5_classifier`).

---

## 2. Pareto Discovery Engine & Sealed Holdout (`AMDE4Engine`)

Use `AMDE4Engine` when you need direct control over multi-objective candidate search (`loss`, `inference_latency_ms`, `peak_memory_mb`) and a single-use `SealedHoldoutTest` workflow gate.

```python
from pathlib import Path
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from amde import AMDE4Engine, create_sealed_holdout

X, y = load_digits(return_X_y=True)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

holdout, token = create_sealed_holdout(X_test, y_test, dataset_name="digits")
engine = AMDE4Engine(n_features=X.shape[1], is_classification=True, seed=42, ledger_path=Path("digits_ledger.sqlite3"))

res = engine.search(X_train, y_train, X_val, y_val, dataset_name="digits", budget=20)
print("Incumbent val score:", res["incumbent_score"], "Pareto size:", res["pareto_size"])

# Single-use holdout evaluation (second call raises EvaluationError)
test_score = holdout.evaluate(engine.incumbent_candidate, X_train, y_train, token=token)
print("Sealed holdout accuracy:", test_score)
```

---

## 3. Experimental Symbolic Method Discovery (`amde.v6` & `amde-v6`)

`amde.v6` discovers mathematical optimization update rules expressed in typed stateful `AlgIR` (`m_t`, `v_t`, `delta_t`) completely offline using vectorized NumPy.

### Python API

```python
from amde.v6 import SE_QDM_Engine, build_discovery_tasks, run_adversarial_checks

tasks = build_discovery_tasks()[:2]
res = SE_QDM_Engine().run(tasks, budget=24, seed=11)
prog = res["best_program"]
print("Fitness:", res["best_fitness"], "Best LR:", res["best_lr"])
print(prog.describe())

checks = run_adversarial_checks(prog, lr=res["best_lr"])
print("Adversarial checks passed:", checks["all_passed"])
```

### Bounded CLI (`amde-v6`)

```bash
amde-v6 info --json
amde-v6 baselines --json
amde-v6 verify --baseline adamw --lr 0.03
amde-v6 demo --budget 12 --seed 11 --profile auto
amde-v6 hardware --profile auto
```

---

## 4. Championship Arena (`amde-arena`)

Inspect entrants, verify official immutable V2/V2.1 bundles locally, or run your own local smoke comparison:

```bash
# 1. Inspect local runtime, sandbox readiness, and registered entrants
amde-arena doctor --json
amde-arena entrants list

# 2. Cryptographically verify an official bundle shipped in the repository
amde-arena verify --run-dir results/arena/official/official_automl_qual_v2 --json
amde-arena verify --run-dir results/arena/official/official_novelty_qual_v2_1 --json

# 3. Validate a YAML competitor submission
amde-arena submission validate --file submissions/examples/amde_v5_example.yaml --json

# 4. Run a fast non-official smoke comparison locally
amde-arena run automl --suite smoke --out results/arena/smoke_local
```

> **Officiality Distinction:** Local runs outside a hardened offline container are labeled `SMOKE_NON_OFFICIAL` or `LOCAL_DEVELOPMENT`, never `OFFICIAL_SANDBOXED`.

---

## 5. V7.1 Native Diagnostics & Confirmatory OOD Discovery (`amde.v7` & `amde-v7`)

`amde.v7` adds CUDA-free CPU-first native execution (when `amde-v7-native==7.1.0` is installed alongside `amde-automl==7.1.0`) and validation-frozen OOD discovery evaluation (`fixed_lr` frozen from validation before confirmatory OOD tasks):

```bash
amde-v7 --version
amde-v7 info --json
amde-v7 devices --json
amde-v7 dispatch --dim 64 --steps 80 --json
amde-v7 discover --protocol eval_budget --eval-budget 6 --seed 11 --json
```

If `native_rust` is `false` in `amde-v7 info --json`, `amde-automl` falls back cleanly to pure Python. Device listing in `amde-v7 devices --json` is discovery metadata only and does not claim verified GPU workload execution.
