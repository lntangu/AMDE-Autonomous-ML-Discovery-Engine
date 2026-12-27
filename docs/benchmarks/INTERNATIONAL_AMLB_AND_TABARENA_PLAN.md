# AMDE V8 — International Benchmark Readiness (AMLB & TabArena)

This campaign prepares a reproducible, fair benchmark harness **without delaying the V8 release** and **without claiming results from unexecuted competitor runs**.

## Execution Policy
1. **Freeze official V8 release baseline first** (after PR #58 → #59 merge and release tag).
2. **Primary external suite:** OpenML AutoML Benchmark (**AMLB**) — standardized train/test fold splits, fixed wall-clock budgets (`300s` / `3600s`), `>=12` independent dataset clusters (`n>=12` Holm-Bonferroni power floor, clustered per dataset before paired tests).
3. **Secondary suite:** **TabArena** — curated tabular regime diversity (imbalanced, high-dim, categorical-heavy, missingness, noisy, regression/binary/multiclass).
4. **Candidate baselines:** `AutoGluon`, `Auto-sklearn`, `FLAML`, `H2O AutoML` — every missing package is reported honestly as **`NOT_INSTALLED_IN_ENV`** (never fabricated or dropped silently).
5. **Metrics & provenance:** ROC-AUC / log-loss / accuracy / balanced accuracy / RMSE / R², wall-clock runtime, peak RSS (`VmHWM`), exact package versions, deterministic seeds, failure rate, and 95% bootstrap CIs. Negative outcomes are preserved untouched.
6. **Competition isolation:** The **Novartis survival workstream** remains strictly separated outside the stable V8 release branch so competition-specific feature engineering never contaminates core V8 contracts.

## Runnable Harness
`benchmarks/run_amlb_v8_adapter.py` probes competitor availability honestly and executes dry-run / offline validation of the common split/seed/metric/provenance schema (never tunes on hidden test splits).
