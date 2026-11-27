# AMDE v5.1.1 Defensive Security Threat Model & Attack Surface Analysis

## 1. System Trust Boundaries
1. **Caller Input Boundary (`AMDEClassifier.fit/predict`, `TabularPreprocessor`, `duplicate_aware_train_val_split`)**:
   - **Assets Protected:** Caller DataFrame immutability, numerical range integrity (`float32` bounds), memory stability (OHE dimension bounds), split zero-leakage guarantees.
   - **Threats:** Unconstrained One-Hot Encoding memory exhaustion (DoS via high cardinality), `CategoricalDtype` mutations/errors, `float64` -> `float32` overflow (`1e308`), training label leakage via target encoding, sparse matrix API confusion.
   - **Controls:** Defensive deep copy, stage-aware float64 boundary conversion + telemetry, `max_ohe_columns=512` cap + Out-Of-Fold Bayesian smoothed target encoding, explicit sparse rejection, vector duplicate isolation.
2. **Candidate Evaluation & Process Boundary (`StandardEvaluationPipeline.execute_isolated`, `ProcessSupervisor`)**:
   - **Assets Protected:** Host CPU/RAM availability, runtime budget SLA, clean OS process table (zero orphaned children).
   - **Threats:** Runaway C/Fortran/sklearn `fit()` blocking beyond configured `time_budget`, orphan child processes on worker crash or termination.
   - **Controls:** Spawn isolation (`multiprocessing.get_context("spawn")`) with hard monotonic wall-clock timeout and `psutil` process tree termination (`terminate` -> `kill`), LGBM deadline iteration callback, scale-aware estimator caps.
3. **Canonical Identity & Serialization (`canonical_json`, `pickle`, `build_release.py`)**:
   - **Assets Protected:** Cryptographic candidate/split hash integrity (`SHA-256`), filesystem safety during archive verification.
   - **Threats:** Key-injection producing malformed JSON in `canonical_json`, ZipSlip path traversal during archive verification/extraction, SQLite ledger file handle leaks or CWD clutter.
   - **Controls:** `json.dumps(norm_k)` key escaping, non-finite float rejection (`ValidationError`), path traversal check before `zipfile.ZipFile.extract`, managed `TemporaryDirectory` for default ledgers, `SHA256SUMS.txt` canonical LF verification.

## 2. Automated Tool Coverage & Gaps
- **Executed:** Custom AST Security Scan (`custom_ast_security_scan.py`), Secret Regex Scan (`secret_scan_summary.json` — 0 matches across 645 files), Exception Suppression Auditor (`exception_suppression_auditor.py`), Numerical Integrity Auditor (`numerical_integrity_auditor.py`), High-Cardinality Auditor (`high_cardinality_auditor.py`), Time-Budget Auditor (`time_budget_auditor.py`), ML Leakage Audit (`ml_leakage_audit.py`), Concurrency & GitHub Workflow Audits, `pip check` & SBOM (`sbom.json`).
- **Environment Gaps (Explicitly Disclosed):** External optional binaries `ruff`, `bandit`, `pip-audit`, and `hypothesis` are `NOT_INSTALLED` in this Python 3.14 environment and therefore marked `BLOCKED` / covered by custom local AST and runtime verifiers where applicable.
