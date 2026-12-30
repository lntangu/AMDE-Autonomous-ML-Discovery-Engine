# AMDE v1.4 REMAINING RISKS & PRE-BENCHMARK ADVISORY
**Campaign:** AMDE-V1.4-ENGINEERING-REMEDIATION  
**Document ID:** AMDE-V14-RISK-ASSESSMENT-01  
**Status:** ACTIVE AUDIT FINDING  
**Date:** 2026-11-22  
**Role:** Independent Forensic Auditor & Software Reliability Engineer  

---

## 1. Executive Summary

The AMDE v1.4 remediation campaign successfully eradicated the critical statistical and systemic defects discovered during the v1.3 audit:
1. Internal duplicate-feature data leakage is eliminated via canonical hashing and zero-crossover group partitioning.
2. Optimization metric misalignment is resolved; AMDE natively optimizes and scores on Balanced Accuracy.
3. Compute-budget overruns are eliminated via 7-phase wall-clock telemetry and dynamic deadline checks.
4. Process termination loss is solved via unbuffered pipe streaming and full process-tree termination.
5. Evidence provenance is mathematically secured via composite SHA-256 manifests.

However, prior to authorizing a preregistered, official Head-to-Head v1.4 benchmark campaign against AutoGluon and FLAML, four residual engineering and environmental risks must be actively managed.

---

## 2. Risk Matrix & Detailed Analysis

| Risk ID | Risk Title | Severity | Likelihood | Mitigation Status |
| :---: | :--- | :---: | :---: | :---: |
| **RSK-01** | System OpenMP (`libgomp.so.1`) Dynamic Linker Dependency | MEDIUM | HIGH | Preflight Container Guard |
| **RSK-02** | Stacking Out-Of-Fold Memory Scaling on High-Cardinality Multiclass | MEDIUM | LOW | Adaptive Stacking Cap |
| **RSK-03** | Thread Contention & CPU Oversubscription in Unpinned Environments | LOW | MEDIUM | Process Supervisor Pinning |
| **RSK-04** | Sub-15s Budget Saturation & Early Search Starvation | LOW | LOW | Guarded Incumbent Fast-Path |

---

### RSK-01: System OpenMP (`libgomp.so.1`) Dynamic Linker Dependency
- **Mechanism:** The upstream `lightgbm` binary distribution relies on the GNU OpenMP library (`libgomp.so.1`). In minimal Docker/WSL distributions where `libgomp1` is not installed by default via package managers, importing `lightgbm` triggers:
  `OSError: libgomp.so.1: cannot open shared object file: No such file or directory`
- **Current Behavior in AMDE:**
  - `_get_lgbm_classifier()` in `StandardEvaluationPipeline` catches `OSError` and attempts to link bundled PyTorch OpenMP libraries if available. If unresolvable, it raises an informative `EvaluationError`, allowing AMDE to continue searching across XGBoost, CatBoost, RandomForest, Linear, and MLP families without crashing.
- **Recommended Remediation for Official Benchmark:**
  - The benchmark runner preflight script (`PREFLIGHT.bat` / `preflight.sh`) must verify `libgomp.so.1` presence prior to benchmark initiation:
    ```bash
    dpkg -s libgomp1 >/dev/null 2>&1 || sudo apt-get install -y libgomp1
    ```

---

### RSK-02: Stacking Out-Of-Fold Memory Scaling on High-Cardinality Multiclass
- **Mechanism:** Dynamic Stacking constructs an out-of-fold (OOF) prediction probability matrix:
  $$M \in \mathbb{R}^{N \times (K \cdot C)}$$
  where $N$ is the number of training samples, $K$ is the number of ensemble models (up to 5), and $C$ is the number of distinct classes.
  For binary or moderate multi-class problems ($C \le 10, N \le 100{,}000$), $M$ consumes $<50\text{MB}$. However, on extreme datasets ($C \ge 100, N \ge 500{,}000$), $M$ can exceed several gigabytes.
- **Current Behavior in AMDE:**
  - `ProcessSupervisor` tracks resident set size (`peak_rss_mb`) and enforces `memory_limit_mb` (terminating cleanly if exceeded).
- **Recommended Benchmark Protocol:**
  - Datasets in the 10-dataset benchmark suite should maintain $C \le 20$ or activate a class-probability truncation policy when $C > 20$.

---

### RSK-03: Thread Contention in Multi-Process Execution
- **Mechanism:** In unconstrained multi-core environments, estimators like XGBoost, LightGBM, and OpenBLAS may attempt to spawn worker threads matching the total host core count ($N_{\text{threads}} = N_{\text{cores}}$). When multiple workers or background tasks run concurrently, thread thrashing can degrade wall-clock throughput.
- **Current Behavior in AMDE:**
  - Estimators are passed localized thread limits where applicable.
- **Recommended Benchmark Protocol:**
  - In the official H2H runner, pin CPU affinities or set environment variables:
    ```bash
    export OMP_NUM_THREADS=4
    export OPENBLAS_NUM_THREADS=4
    export MKL_NUM_THREADS=4
    ```

---

### RSK-04: Sub-15s Budget Saturation & Early Search Starvation
- **Mechanism:** On tiny budgets ($T < 15\text{s}$), the 7-phase execution model dynamically allocates $\approx 10\text{s}$ to search and $\approx 2\text{s}$ to refit/finalization, leaving insufficient time for 5-fold stacking cross-validation.
- **Current Behavior in AMDE:**
  - AMDE's dynamic budget accountant recognizes when $\text{remaining\_for\_stacking} < 1.5\text{s}$ and cleanly bypasses stacking, refitting the single incumbent model directly.
- **Recommendation:**
  - Stacking should be evaluated primarily in benchmark tiers with $T \ge 30\text{s}$, while $T=15\text{s}$ serves as a single-model latency stress test.

---

## 3. Engineering Sign-Off & Verdict

None of the identified residual risks constitute architectural blockers or methodological flaws. They are standard operational constraints inherent to automated machine learning systems and can be fully controlled through standard preflight checks and clean containerized execution environments.

AMDE v1.4 is deemed **ENGINEERING-READY** for pre-benchmark staging.
