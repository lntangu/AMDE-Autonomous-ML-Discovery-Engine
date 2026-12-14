# Decision Log — AMDE Global Championship II (`AMDE-GC2-ULTIMATE-001`)

| ID | Date | Decision | Rationale & Evidence |
|---|---|---|---|
| **D-001** | `2026-12-14` | Isolate work in a clean git worktree (`research/amde-global-championship-ii`) rooted at `v7.1.0` (`6289f30`) | Preserves dirty owner checkout (`05cda25`) and `release-amde-automl` untouched. |
| **D-002** | `2026-12-14` | Host Observatory under `web/observatory/` instead of editing `web/index.html` | `verify_v7_1_public_surface.py` and `verify_web_pwa.py` enforce exact assertions on V7.1 PWA files. |
| **D-003** | `2026-12-14` | Pin `h2o==3.46.0.12` (Apache-2.0) and exclude `3.48.x` | H2O 3.48+ enforces commercial `H2O_LICENSE_KEY` check on `h2o.init()`. |
| **D-004** | `2026-12-14` | Classify `amde_v5_classifier` as `HISTORICAL_REFERENCE`; enter `amde_v7_1_automl` (`AMDEClassifier` + `AMDERegressor`) | V5 lacks regression; equal rules require binary, multiclass, and regression support. |
| **D-005** | `2026-12-14` | Replace V2.1 `-rmse`, fallback `balanced_accuracy`, and sequential Elo with `norm_rmse_skill`, strict `MISSING_PROBABILITIES`, and order-invariant Bradley-Terry MLE | Eliminates cross-dataset scale distortion, silent calibration masking, and dataset-order Elo drift. |
| **D-006** | `2026-12-14` | Require full 95% CI inside `[-rope_delta, +rope_delta]` for `VERIFIED_TIE` | Prevents high-variance alternating wins (`mean_diff=0`, wide CI) from falsely declaring equivalence. |
| **D-007** | `2026-12-14` | Use SSE (`GET /api/v2/events/stream`) + SQLite WAL over WebSockets | Minimum complexity for strictly read-only telemetry with `Last-Event-ID` cursor replay. |
| **D-008** | `2026-12-14` | Report `25.00%` pure reuse / `33.64%` net effective savings (`150.0 PD`), refuting `~45%` | Empirical effort breakdown across 11 modules shows Observatory backend (`100%` new) and UI (`75%` new) dominate effort. |
| **D-009** | `2026-12-14` | Enforce Stage A exploratory ceiling (`INCOMPLETE`), failure floor `-0.05`, and full SQL column parity in `verify_event_chain()` | Resolved Pass-1 independent audit (`bc92e25`) findings preventing Stage A winner declarations, valid `0.0` vs failed ties, and SQL column tampering. |
