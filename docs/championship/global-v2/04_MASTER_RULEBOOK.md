# 04 — Master Rulebook (Protocol 2.0.0)

1. **Eligibility Parity:** Every Main Track entrant must support `binary`, `multiclass`, and `regression`, run offline (`--network=none`), use an open/non-enterprise-gated license, be actively maintained, and run inside a pinned isolated container.
2. **Equal Compute Tiers:** Datasets are stratified into `small` (`60s`), `medium` (`180s`), and `large` (`300s`) wall-clock budgets. Every entrant receives identical CPU cores (`4` vCPU), RAM (`4–8 GiB` per task tier), and seed schedules.
3. **Disjoint Experimental Stages:**
   - **Stage A (Screening, 640 runs):** `32` datasets × `2` seeds (`[101, 202]`). Exploratory diagnostics only; **cannot** declare a champion or tune on Stage B test labels.
   - **Stage B (Confirmatory, 600 runs):** `30` strictly disjoint datasets × `2` seeds (`[303, 404]`). Official ranking inference basis.
   - **Stage C (Robustness, 80 runs):** `8` pre-registered perturbation conditions reported separately.
   - **Stage D (Independent Worker Replay, 30 runs):** `3` preselected cases per entrant executed on clean independent worker hosts.
4. **Zero-Leakage Contract:** Entrants fit strictly on `(X_train, y_train)` (and optional `X_val, y_val`). `X_test` and `y_test` remain inaccessible until evaluation. Any leakage audit failure yields `GC2Verdict.INVALIDATED`.
5. **No Silent Metric Substitution:** If a task pre-registers `roc_auc`, `pr_auc`, or `neg_log_loss` and an entrant omits valid class probabilities, the run is recorded under two-part failure accounting (`MISSING_PROBABILITIES`, `score=None`, lowering completion reliability) rather than substituting `balanced_accuracy`.
6. **Contingency Reserve (`17` runs):** Triggered solely by infrastructure faults (`WORKER_OOM_HOST`, `INFRA_CORRUPTION`, `ARTIFACT_TRANSFER_FAILURE`, `HARDWARE_INTERRUPT`)—never for `MODEL_FAILURE`, `TIMEOUT`, or selective reruns.
7. **Verdict Taxonomy:** `VERIFIED_WINNER`, `VERIFIED_TIE`, `INCONCLUSIVE`, `INCOMPLETE`, `NOT_ELIGIBLE`, `INVALIDATED`.
