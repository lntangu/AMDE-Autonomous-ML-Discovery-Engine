# 16 — Risk Register

| ID | Risk | Severity | Likelihood | Mitigation |
|---|---|---|---|---|
| **R1** | Low statistical power (`<45%` Holm-9) for small effects ($d_z \le 0.50$) at $N_B=30$ | High | High | Pre-registered in SAP (`08_STATISTICAL_ANALYSIS_PLAN.md`); report `INCONCLUSIVE` honestly instead of forcing a winner. |
| **R2** | Dependency conflicts across 10 AutoML systems (`H2O` JVM, `BlueCast` Python<3.13, `AutoGluon`) | High | High | Separate per-entrant container images (`competitor_registry_draft.json`) instead of V2.1's single monolithic Dockerfile. |
| **R3** | H2O 3.48+ enterprise license check (`H2O_LICENSE_KEY`) | High | Confirmed | Strictly pin `h2o==3.46.0.12` (Apache-2.0 OSS); disqualify `3.48.x` (`DISABLED_BY_LICENSE`). |
| **R4** | Local Windows host lacks running Docker daemon for container qualification | Medium | Confirmed | Build & qualify all containers on Linux CI / dedicated Linux worker fleet; mark host runs `DEMO_NON_OFFICIAL`. |
| **R5** | Categorical encoding loss in V2.1 `load_openml_task_dataset` (`cat.codes`) | Medium | High | Preserve string/categorical schema in GC2 dataset staging before live Stage A/B run. |
| **R6** | Untrusted third-party PR code escaping Docker | Critical | Low (curated) | Keep Tier 1/2 curated only; require Firecracker/Kata microVMs before opening arbitrary third-party submissions. |
| **R7** | Silent probability fallback masking bad calibration | Medium | Medium | `evaluate_gc2_predictions` enforces `MISSING_PROBABILITIES` penalty floor with zero `balanced_accuracy` substitution. |
