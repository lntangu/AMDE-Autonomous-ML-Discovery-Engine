# 16 — Risk Register

| ID | Risk | Severity | Likelihood | Mitigation / Current State |
|---|---|---|---|---|
| **R1** | Low statistical power (`0.31`–`0.66` Holm-9) for moderate effects ($d_z \le 0.50$) at $N_B=30$ (`r=0.65`) | High | High | Pre-registered in `08_STATISTICAL_ANALYSIS_PLAN.md` (`scripts/gc2_power_simulation.py`); report `INCONCLUSIVE` / `VERIFIED_TIE` honestly instead of forcing a winner. |
| **R2** | Dependency conflicts across 10 AutoML systems (`H2O`, `FEDOT`, `TPOT2`, `PyCaret`, `BlueCast`) | High | Resolved | Verified exact pins in 11 isolated environments & per-entrant Dockerfiles (`pandas<3` FEDOT, `sklearn<1.7` TPOT2, `six>=1.16` PyCaret, `MPLBACKEND=Agg` BlueCast, `libgomp1`, `openjdk-17`). |
| **R3** | H2O 3.48+ enterprise license gate (`H2O_LICENSE_KEY`) | High | Mitigated | Strictly pinned `h2o==3.46.0.12` (Apache-2.0 OSS); `GC2H2OAutoMLAdapter` programmatically rejects `3.48+` in unit-tested check. |
| **R4** | Local Windows host lacks running Linux Docker Engine (`com.docker.service` stopped) | High | Confirmed | Preflight (`runner.py`) fails closed (`BLOCKED_DOCKER_DAEMON_UNAVAILABLE`) for `OFFICIAL_SANDBOXED`; requires Linux Docker worker host before official launch. |
| **R5** | Categorical encoding loss when loading OpenML datasets | Medium | Mitigated | `src/amde/arena/gc2/datasets.py` preserves native categorical/string/boolean dtypes via Parquet + explicit schema JSON across all 62 staged tasks. |
| **R6** | Untrusted third-party PR code escaping standard Docker | Critical | Mitigated (Policy) | Standard Docker scoped to Tier 1/2 vetted OSS packages; arbitrary external PRs blocked without gVisor (`runsc`) or Firecracker/Kata microVMs. |
| **R7** | Silent metric substitution or cohort-dependent score normalization | High | Mitigated | `evaluate_gc2_predictions` enforces `MISSING_PROBABILITIES`; primary scoring uses fixed pre-registered skill baselines (`norm_rmse_skill`, `2*(ROC_AUC-0.5)`, etc.) with two-part completion accounting. |
| **R8** | Upstream public OpenML Stage B label exposure | Medium | Disclosed | Explicitly tagged `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED`; Stage B test targets are held by the evaluator and never passed to `adapter.run_task()`. |
