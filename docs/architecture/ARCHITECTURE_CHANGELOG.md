# AMDE ARCHITECTURE CHANGELOG: v1.3 $\rightarrow$ v1.4
**Campaign:** AMDE-V1.4-ENGINEERING-REMEDIATION  
**Branch:** `research/amde-v1.4-remediation`  
**Base Release Commit:** `69ccbac71c986b7e54fa87deecd54fa988c23c6b`  
**Date:** 2026-11-22  
**Status:** IMPLEMENTED, TESTED & VERIFIED  

---

## 1. Overview of Architectural Evolution

The AMDE v1.4 release represents an engineering reconstruction focused on statistical integrity, zero-leakage validation, objective metric alignment, reliable process supervision, and cryptographic evidence provenance.

```
+---------------------------------------------------------------------------------------+
|                                    AMDE ARCHITECTURE v1.4                             |
+---------------------------------------------------------------------------------------+
|                                                                                       |
|   +-------------------------------------------------------------------------------+   |
|   |                           AMDEClassifier (amde.wrapper)                       |   |
|   |  - metric="balanced_accuracy" (Default)                                       |   |
|   |  - external_deadline_s support                                                |   |
|   |  - 7-Phase Execution Telemetry & self.budget_ledger_                          |   |
|   |  - Guarded Dynamic Stacking & Graceful Incumbent Fallback                     |   |
|   +-------------------------------------------------------------------------------+   |
|             |                                                  |                      |
|             v                                                  v                      |
|   +---------------------------------------+   +-----------------------------------+   |
|   | amde.validation.split                 |   | amde.runtime                      |   |
|   | - Canonical Feature Group Hashing     |   | - ProcessSupervisor (Tree Kill)   |   |
|   | - Zero-Crossover Group Splitting      |   | - Unbuffered Logging              |   |
|   | - Conflicting-Label Detection         |   | - Provenance Manifests (SHA-256)  |   |
|   | - self.validation_split_info_         |   | - verify_test_isolation()         |   |
|   +---------------------------------------+   +-----------------------------------+   |
|             |                                                                         |
|             v                                                                         |
|   +-------------------------------------------------------------------------------+   |
|   |                               AMDE4Engine (amde.engine)                       |   |
|   |  - metric parameter propagation                                               |   |
|   |  - deadline_timestamp enforcement in candidate loops                          |   |
|   |  - primary_metric_name in EvaluationRequest & CacheKey                         |   |
|   +-------------------------------------------------------------------------------+   |
|             |                                                                         |
|             v                                                                         |
|   +-------------------------------------------------------------------------------+   |
|   |                     StandardEvaluationPipeline (amde.evaluation)              |   |
|   |  - Accuracy, Macro-F1, and Balanced Accuracy computation                      |   |
|   |  - Dynamic primary_metric assignment based on primary_metric_name              |   |
|   +-------------------------------------------------------------------------------+   |
|                                                                                       |
+---------------------------------------------------------------------------------------+
```

---

## 2. Granular Module Changes

### 2.1 `amde.validation` (New Module)
- **`src/amde/validation/__init__.py`**: Exported `compute_duplicate_groups`, `duplicate_aware_train_val_split`.
- **`src/amde/validation/split.py`**:
  - Implemented `compute_duplicate_groups(X)`: Canonical float/string/categorical hashing via SHA-256, independent of $y$. Normalizes `-0.0` to `0.0`, canonicalizes NaNs and Inf, formats floats to 7 decimal places, NFC normalizes strings.
  - Implemented `duplicate_aware_train_val_split(X, y, val_size, random_state)`:
    - Identifies feature groups with identical feature representations.
    - Detects conflicting-label groups and guarantees atomic retention within a single split.
    - Enforces zero crossover: $\mathcal{G}_{\text{train}} \cap \mathcal{G}_{\text{val}} = \emptyset$.
    - Primary splitting: `StratifiedGroupKFold`.
    - Fallback splitting: `GroupShuffleSplit` and deterministic greedy bin-packing.
    - Failure guard: Raises explicit `ValueError` if all samples belong to 1 duplicate group.

### 2.2 `amde.core.contracts` & `amde.core.identity`
- **`src/amde/core/contracts.py`**:
  - Added `primary_metric_name: str = "balanced_accuracy"` to `EvaluationRequest`.
- **`src/amde/core/identity.py`**:
  - Updated `make_evaluation_cache_key`: changed default `metric_id` from `"accuracy"` to `"balanced_accuracy"`.

### 2.3 `amde.evaluation.pipeline`
- **`src/amde/evaluation/pipeline.py`**:
  - Added `__init__(self, metric: str = "balanced_accuracy")` to `StandardEvaluationPipeline`.
  - In `_execute_internal`:
    - Evaluates `accuracy_score`, `f1_score(average="macro")`, and `balanced_accuracy_score`.
    - Assigns `primary_metric` dynamically based on `request.primary_metric_name` (or `self.metric`), eliminating the hardcoded accuracy defect.

### 2.4 `amde.engine`
- **`src/amde/engine.py`**:
  - Added `metric: str = "balanced_accuracy"` parameter to `AMDE4Engine.__init__`.
  - Forwarded `metric` to `StandardEvaluationPipeline(metric=metric)`.
  - Added `deadline_timestamp: Optional[float] = None` to `AMDE4Engine.search()`.
  - Added deadline checks in the candidate evaluation loop.
  - Passed `primary_metric_name=self.metric` to `EvaluationRequest` and `metric_id=self.metric` to `make_evaluation_cache_key`.
  - Included `"primary_metric_name": self.metric` in search return payload.

### 2.5 `amde.wrapper`
- **`src/amde/wrapper.py`**:
  - Added `metric: str = "balanced_accuracy"` and `external_deadline_s: Optional[float] = None` to `AMDEClassifier.__init__`.
  - Replaced naive `train_test_split` with `duplicate_aware_train_val_split` in Phase 2 (`data_preparation`).
  - Stored `self.validation_split_info_` on the classifier.
  - Formalized 7-phase execution model (`initialization`, `data_preparation`, `preprocessing`, `hyperparameter_search`, `ensemble_stacking`, `model_fitting`, `finalization`).
  - Computed dynamic search deadline reserving $15\%$ (min 2.0s) for stacking and refit.
  - Forwarded `deadline_timestamp` to `AMDE4Engine.search()`.
  - Guarded dynamic stacking OOF cross-validation with time checks; implemented graceful fallback to incumbent model when time is depleted.
  - Assembled `self.budget_ledger_` with complete 10-field telemetry.
  - Updated `AMDEClassifier.score(X, y)` to evaluate according to `self.metric` (`balanced_accuracy`, `accuracy`, or `macro_f1`).

### 2.6 `amde.runtime` (New Submodules)
- **`src/amde/runtime/supervisor.py`**:
  - Created `ProcessSupervisor`:
    - Process-tree termination using `psutil.Process(pid).children(recursive=True)` for Linux and Windows.
    - Unbuffered stream capture (`PYTHONUNBUFFERED=1`, continuous disk flushing).
    - Preserves disk logs on forced termination or watchdog kill.
    - Structured JSONL event logging (`PROCESS_START`, `PHASE_TRANSITION`, `HEARTBEAT`, `TIMEOUT_TRIGGERED`, `PROCESS_EXIT`).
    - Granular exit classification (`COMPLETED`, `TIMEOUT`, `FAILED`, `CRASHED`, `CANCELLED`, `INVALID_RESULT`, `RESOURCE_LIMIT_EXCEEDED`).
- **`src/amde/runtime/provenance.py`**:
  - Created cryptographic manifest generator (`generate_provenance_manifest`):
    - SHA-256 for datasets, splits, configs, predictions, and logs.
    - Environment fingerprinting (`capture_environment_fingerprint`).
    - Composite cryptographic signature (`provenance_signature`).
  - Created `verify_test_isolation` and `DataIsolationError` (aliased as `TestIsolationError`).
- **`src/amde/runtime/__init__.py`**: Exported supervisor and provenance symbols.

---

## 3. Backward Compatibility & Public API Invariants

All Scikit-Learn standard interface contracts (`fit`, `predict`, `predict_proba`, `score`, `get_params`, `set_params`) remain 100% compliant and backward-compatible. Existing scripts utilizing `AMDEClassifier` continue to function without modification while automatically benefiting from zero-leakage validation, balanced accuracy optimization, and strict budget compliance.
