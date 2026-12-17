# GC2 Fairness & Competition Integrity Audit

**Date:** `2026-12-17`  
**Protocol:** `2.0.0` (`docs/championship/global-v2/04_MASTER_RULEBOOK.md`, `07_BENCHMARK_PROTOCOL_1367.md`)  
**Verdict:** **`PASS (Protocol & Code Controls)` / `BLOCKED (Live Hardware Enforcement Verification)`**

---

## 1. Fairness Invariants Verified

| Requirement | Mechanism & Observed Evidence | Status |
|---|---|---|
| **Official Roster & Track Separation** | `competitor_registry_draft.json` (`22` entries: `10` Main Track `ELIGIBLE`, `2` Track B `TRACK_SEPARATED`, `3` Track C, `1` Track D, `6` historical/excluded) validated against `competitor_registry.schema.json` (`10/10` Main Track). `amde_v7_1_automl` pinned to published `7.1.1` (`7b033ec7`). | `PASS` (`cli validate-registry`, `test_registry_covers_exact_10_main_and_2_track_b`) |
| **Equal Compute & Thread Budgets** | `FROZEN_TIER_RESOURCE_POLICY` enforces identical `4` vCPU, `4` threads (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=4`), `4g`/`8g` RAM, `--memory-swap==--memory`, `--pids-limit=256`, `+60s` kill grace, and `60s`/`180s`/`300s` budgets across all 10 Main Track entrants (`benchmark_campaign_1367.yaml`, 11 Dockerfiles). | `PASS` (`test_frozen_resource_parity_across_policy_dockerfiles_and_yaml`) |
| **Zero Dataset Leakage & Disjointness** | `62` OpenML datasets (`32` Stage A + `30` Stage B) verified zero overlap across `dataset_id`, `external_id`, `openml_data_id`, `dataset_family_key`; `0/62` train/test row overlap; `load_staged_dataset_splits(..., verify_hash=True)` fails closed on missing manifest or SHA-256 tamper. | `PASS` (`test_gc2_datasets.py`, `5/5`) |
| **Holdout & Post-Fit `X_test` Boundary** | `y_test` never staged in `/input` (`gc2_container_worker.py` aborts if `y_test.json` present); all external adapters inspect `X_test` strictly after `.fit()`/`.train()`; `AMDEv71AutoMLAdapter` passes live `_XTestGuard` proxy check. | `PASS` (`test_post_fit_x_test_boundary_for_all_adapters`) |
| **Strict Retry & Contingency Rules** | `CampaignBudgetEnforcer` caps total attempts at `1,367` (`1,350` scheduled + `17` contingency), blocks `#1,368`, rejects model/timeout retries (`MODEL_FAILURE`, `TIMEOUT`), and allows retries only for `4` pre-registered infra classes. | `PASS` (`test_budget_enforcer_blocks_attempt_1368_and_forbids_model_retries`) |
| **Blind Scheduling & Zero Disappearance** | `AdaptiveBenchmarkController` anonymizes entrant IDs in `anonymized_schedule` and verifies per-dataset parity; `statistics.py` retains all 10 eligible systems on all 8 boards even with 0 valid runs. | `PASS` (`test_adaptive_controller_fairness_and_anonymity`) |
| **GPU / CPU Policy** | Main Track enforces `cpu_only_parity` (`cuda_used: False`, `gpu_required: false`); Track B TFMs (`tabicl_v2`, `tabpfn_v2`) are strictly `TRACK_SEPARATED` and never enter Main Track boards. | `PASS` |

---

## 2. Unverified Live Fairness Controls

- **Live Container Cgroup/Quota Enforcement:** Equal CPU/RAM/PID enforcement under Linux Docker + `runsc` is configured identically in `build_hardened_docker_resource_flags()` and `runner.py`, but runtime enforcement across all 10 entrant images remains `NOT RUN` on this workstation (`G5: BLOCKED`).
- **OpenML Upstream Public Status:** Raw OpenML tasks are public upstream (`PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED`), accurately disclosed in `dataset_staging_manifest.json` and `preflight`.
