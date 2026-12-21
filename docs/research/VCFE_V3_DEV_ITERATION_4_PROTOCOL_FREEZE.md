# VCFE v3 Iteration #4 — Frozen Protocol Record

**Freeze Manifest:** `docs/research/VCFE_V3_DEV_ITERATION_4_FREEZE_MANIFEST.json`  
**`freeze_manifest_sha256`:** `809e1f4c4bc668f12c6c2960c30f60c109dce56f06a6bfbb929acd2c2341d61d`  
**`model_sha256`:** `97bbe8da077a97dcb9c9d5317d86d711df5eee4626dc27eaa13c69bba1d556b5`  
**Status:** **`FROZEN_INTERNAL_PHASE_D_PROTOCOL`** *(Legacy `build_vcfe_suite_v3(split="holdout")` & `build_vcfe_suite_v4(split="holdout")` remain hard-blocked with `HoldoutAccessError`; this freeze covers Iteration #4's disjoint internal single-shot holdout seeds `10101..10103` only, NOT `Q-10` external replication.)*

- **Generator:** `vcfe-v3-dev-iter4-4.0.0` (`OPTION_B_HEALTHY_PLUS_FAULT_WITH_EQUIVALENCE_CLASSES`, `96` worlds/seed: `12` healthy, `54` single, `18` multi, `12` NI)
- **IPC Protocol:** `vcfe-ipc-4.0.0` (fresh OS process per episode, HMAC-SHA256 CSPRNG capability token, unique monotonic `req_id`, wall-clock watchdog timer, chunked 64 KiB stderr cap)
- **4-Way Pairwise-Disjoint Seed Partitions:**
  - `FIT_SEEDS_V4 = (7101, 7102, 7103, 7104, 7105, 7106)` (`576` worlds × `4` sequential trajectories = `9,216` transitions)
  - `DECISION_CAL_SEEDS_V4 = (8101, 8102, 8103)` (`288` worlds → fitted `T* = 0.9`, `tau_selective_risk = 0.65 [FEASIBLE]`, `tau_coverage_constrained = 0.55 [FEASIBLE]`)
  - `EVAL_SEEDS_V4 = (9101, 9102, 9103)` (`288` worlds)
  - `FINAL_HOLDOUT_SEEDS_V4 = (10101, 10102, 10103)` (`288` untouched worlds, executed single-shot)
- **Primary Frozen Candidate:** `v4_seq_vod_ni_bayes` (`benchmark_prevalence_v4`: `p_healthy=0.125, p_single=0.5625, p_multi=0.1875, p_ni=0.125`, `DecisionCostModelV4` defaults including `loss_wrong_ni_commit=1.50`, `loss_abstain_ni=0.10`, `loss_abstain_ident=0.45`).
