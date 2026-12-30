# AMDE v1.4 REMEDIATION REPORT: OBJECTIVE METRIC ALIGNMENT
**Campaign:** AMDE-V1.4-ENGINEERING-REMEDIATION  
**Modules:** `amde.evaluation.pipeline`, `amde.engine`, `amde.wrapper`, `amde.core.contracts`, `amde.core.identity`  
**Status:** IMPLEMENTED & VERIFIED  
**Date:** 2026-11-22  
**Author:** Principal ML Systems Engineer & Benchmark Fairness Engineer  

---

## 1. Executive Summary & Defect Diagnosis

In the historical AMDE v1.3 benchmark, AMDE exhibited an optimization metric mismatch:
- The head-to-head benchmark protocol evaluated competing AutoML frameworks on **Balanced Accuracy** (to protect against class imbalance artifacts).
- However, internal candidate evaluation inside `StandardEvaluationPipeline._execute_internal` hardcoded:
  `primary_metric = round(acc, 5)`
- `AMDEClassifier.score(X, y)` hardcoded:
  `return float(accuracy_score(y, y_pred))`
- `make_evaluation_cache_key()` defaulted to:
  `metric_id = "accuracy"`

### Forensic Impact:
On imbalanced datasets (e.g. `openml_banknote`, `churn`, or datasets with $>70\%$ majority class), the search engine favored naive candidates predicting the majority class because raw accuracy was high (e.g. 0.90), even though balanced accuracy was severely depressed ($\approx 0.50$). This directly impaired AMDE's competitiveness against AutoGluon and FLAML on Balanced Accuracy and Macro-F1.

---

## 2. Technical Remediation Architecture

A unified metric alignment architecture was implemented across all abstraction layers of AMDE:

### 2.1 Contracts & Identity (`amde.core.contracts`, `amde.core.identity`)
- Added `primary_metric_name: str = "balanced_accuracy"` to `EvaluationRequest`.
- Updated `make_evaluation_cache_key` to default to `metric_id="balanced_accuracy"` and accept explicit `metric_id`. This prevents cross-metric cache pollution (an evaluation cached under `accuracy` cannot be erroneously retrieved for a `balanced_accuracy` request).

### 2.2 Standardized Evaluation Pipeline (`amde.evaluation.pipeline`)
- `StandardEvaluationPipeline` accepts `metric: str = "balanced_accuracy"` in `__init__`.
- In `_execute_internal`, after model inference on $X_{\text{val}}$, all three standard classification metrics are computed:
  - `accuracy_score(y_val, y_pred)`
  - `f1_score(y_val, y_pred, average="macro", zero_division=0)`
  - `balanced_accuracy_score(y_val, y_pred)`
- Dynamically assigns `primary_metric` based on `request.primary_metric_name`:
  - `"balanced_accuracy"` $\rightarrow \text{bal\_acc}$
  - `"accuracy"` $\rightarrow \text{acc}$
  - `"macro_f1"` / `"f1_macro"` $\rightarrow \text{f1}$
- Populates `metrics` dictionary with all metrics for multidimensional Pareto optimization.

### 2.3 Discovery Engine (`amde.engine`)
- `AMDE4Engine.__init__` accepts `metric: str = "balanced_accuracy"`.
- Stores `self.metric` and initializes `StandardEvaluationPipeline(metric=self.metric)`.
- During `search()`, passes `primary_metric_name=self.metric` to `EvaluationRequest` and `metric_id=self.metric` to `make_evaluation_cache_key`.
- Archives and meta-controllers (`EliteArchive`, `ParetoArchive`, `EGADAController`) automatically operate on `res.primary_metric`, guaranteeing that candidate feedback, parent selection, and incumbent tracking all optimize the targeted benchmark metric.
- Returns `"primary_metric_name": self.metric` in search results dictionary.

### 2.4 High-Level Scikit-Learn Wrapper (`amde.wrapper`)
- `AMDEClassifier.__init__` accepts `metric: str = "balanced_accuracy"`.
- Passes `metric` down to `AMDE4Engine` and `StandardEvaluationPipeline`.
- Updated `AMDEClassifier.score(X, y)`:
  - When `self.metric == "balanced_accuracy"`, evaluates `balanced_accuracy_score(y, y_pred)`.
  - When `self.metric == "accuracy"`, evaluates `accuracy_score(y, y_pred)`.
  - When `self.metric in ("macro_f1", "f1_macro")`, evaluates `f1_score(y, y_pred, average="macro")`.
- Candidate selection for the dynamic stacking ensemble ranks candidates strictly by `val_score` under the configured metric.

---

## 3. Test Verification Suite

Implemented in `tests/unit/test_metric_alignment.py`. All 6 unit tests executed and passed:

| Test Name | Tested Component | Verification Objective | Outcome |
| :--- | :--- | :--- | :---: |
| `test_pipeline_balanced_accuracy_default` | `StandardEvaluationPipeline` | Default primary metric is balanced accuracy | PASS |
| `test_pipeline_accuracy_override` | `StandardEvaluationPipeline` | Explicit override to accuracy sets primary metric | PASS |
| `test_pipeline_macro_f1` | `StandardEvaluationPipeline` | Override to macro_f1 sets primary metric | PASS |
| `test_imbalanced_primary_metric_distinction` | `EvaluationPipeline` | On imbalanced data, primary_metric faithfully matches balanced_accuracy | PASS |
| `test_engine_metric_configuration` | `AMDE4Engine` | Engine forwards metric to candidates and history | PASS |
| `test_wrapper_score_metric_alignment` | `AMDEClassifier` | `clf.score()` returns balanced accuracy by default, accuracy when configured | PASS |

---

## 4. Architectural Invariant Sign-Off

- **Default Metric:** Strictly `"balanced_accuracy"`.
- **Cache Isolation:** Evaluation cache keys uniquely incorporate `metric_id`.
- **Ranking Consistency:** Pareto frontier, incumbent model, and stacking candidate selection all align with target metric.
- **Gate Status:** **VERIFIED**.
