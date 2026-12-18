# GC2 Neutral Interleaved Scheduler — Fairness Audit & Independent Verification

- **Reference Campaign ID:** `AMDE-GC2-NEUTRAL-REFERENCE-001`
- **Scheduler Version:** `2.2.0-neutral-balanced-latin`
- **Independent Verifier:** `scripts/verify_gc2_schedule_independently.py (stdlib-only, generator-independent)` (`verified=True`)
- **Frozen Config SHA-256:** `d0a8f6af6991565e16f5eea789ecb4fdbdddf0d40fa2fb96387d8fa6ad2f60db`
- **Schedule SHA-256:** `94b479ebfc1b2adbd6e5f404d8a83413af964b29a0d3e751819e521fdbb424d7` (independently recomputed: `94b479ebfc1b2adbd6e5f404d8a83413af964b29a0d3e751819e521fdbb424d7`)
- **Task Manifest SHA-256:** `12902bae43dd73e082ffc6d0ae6946d5285fece1891d65c1aad7174ac4b063ca` (independently recomputed: `12902bae43dd73e082ffc6d0ae6946d5285fece1891d65c1aad7174ac4b063ca`)
- **Total Eligible Entrants / Tasks / Cohorts:** `10` / `1350` / `135`

## 1. Algorithm Description
Inputs (eligible entrants by entrant_id, datasets by (tier_order, dataset_id), and sorted seeds) are canonicalized before scheduling so competitor_registry_draft.json document order has zero effect. Full cohort blocks of size N use independent SHA-256 hash base permutations rotated across positions 1..N; trailing stage remainder cohorts step through a shared global cyclic Latin permutation so per-stage and overall positional counts satisfy max-min <= 1 (Stage B exact max-min == 0).

## 2. Overall Positional Distribution (135 Cohorts x 10 Positions)

| Entrant | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P9 | P10 | Min | Max | Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `amde_v7_1_automl` | 13 | 14 | 14 | 14 | 14 | 14 | 13 | 13 | 13 | 13 | 13 | 14 | 1 |
| `autogluon_tabular` | 13 | 13 | 13 | 13 | 14 | 14 | 14 | 14 | 14 | 13 | 13 | 14 | 1 |
| `bluecast_automl` | 14 | 13 | 13 | 13 | 13 | 13 | 14 | 14 | 14 | 14 | 13 | 14 | 1 |
| `fedot_automl` | 13 | 13 | 14 | 14 | 14 | 14 | 14 | 13 | 13 | 13 | 13 | 14 | 1 |
| `flaml_automl` | 14 | 14 | 14 | 13 | 13 | 13 | 13 | 13 | 14 | 14 | 13 | 14 | 1 |
| `h2o_automl_oss` | 14 | 14 | 14 | 14 | 14 | 13 | 13 | 13 | 13 | 13 | 13 | 14 | 1 |
| `lightautoml` | 13 | 13 | 13 | 14 | 14 | 14 | 14 | 14 | 13 | 13 | 13 | 14 | 1 |
| `mljar_supervised` | 13 | 13 | 13 | 13 | 13 | 14 | 14 | 14 | 14 | 14 | 13 | 14 | 1 |
| `pycaret_core` | 14 | 14 | 14 | 14 | 13 | 13 | 13 | 13 | 13 | 14 | 13 | 14 | 1 |
| `tpot2_automl` | 14 | 14 | 13 | 13 | 13 | 13 | 13 | 14 | 14 | 14 | 13 | 14 | 1 |

## 3. Per-Stage Balance Summary

| Stage | Cohorts | Max-Min Diff |
|---|---:|---:|
| `stage_a_screening` | 64 | 1 |
| `stage_b_confirmatory` | 60 | 0 |
| `stage_c_robustness` | 8 | 1 |
| `stage_d_independent_replay` | 3 | 1 |

## 4. Registry Permutation Invariance (T1 & T12)

- **All variants invariant:** `True`

| Registry Order Variant | Schedule SHA-256 | Task Manifest SHA-256 | Exact Match |
|---|---|---|---|
| `reversed` | `94b479ebfc1b2adbd6e5f404d8a83413af964b29a0d3e751819e521fdbb424d7` | `12902bae43dd73e082ffc6d0ae6946d5285fece1891d65c1aad7174ac4b063ca` | `True` |
| `shuffled` | `94b479ebfc1b2adbd6e5f404d8a83413af964b29a0d3e751819e521fdbb424d7` | `12902bae43dd73e082ffc6d0ae6946d5285fece1891d65c1aad7174ac4b063ca` | `True` |
| `alphabetical_asc` | `94b479ebfc1b2adbd6e5f404d8a83413af964b29a0d3e751819e521fdbb424d7` | `12902bae43dd73e082ffc6d0ae6946d5285fece1891d65c1aad7174ac4b063ca` | `True` |
| `deliberately_amde_last` | `94b479ebfc1b2adbd6e5f404d8a83413af964b29a0d3e751819e521fdbb424d7` | `12902bae43dd73e082ffc6d0ae6946d5285fece1891d65c1aad7174ac4b063ca` | `True` |

## 5. Dataset Stratification & Coverage Parity
- **Identical total time budget across all 10 entrants:** `True` (`16860s`)
- **Stage A stratification `small -> medium -> large`:** `True` (`small=240`, `medium=380`, `large=20`)
- **Stage B stratification `small -> medium -> large`:** `True` (`small=340`, `medium=220`, `large=40`)

## 6. Control Plane Enforcement, Provenance & Concurrency Semantics
- `/api/v2/control/campaigns/enqueue` rejects `OFFICIAL_SANDBOXED` payloads unless `scheduler_version == '2.2.0-neutral-balanced-latin'`, `frozen_config_sha256`, `schedule_sha256`, `task_manifest_sha256`, contiguous `1..N` order indexes, complete cohorts, and positional balance invariants (`max-min <= 1`) ALL validate and recompute identically inside Control Plane.
- `ensure_official_campaign_opened()` verifies neutral provenance against D1 recomputed hashes (`NEUTRAL_PROVENANCE_VERIFIED`), classifies unmodified pre-repair campaigns cleanly as `LEGACY_FIXED_ORDER`, and fails closed on partial/inconsistent provenance.
- **Lease query:** `SELECT * FROM cluster_tasks WHERE state = 'QUEUED' AND campaign_id = ? AND officiality = ? ORDER BY order_index ASC, task_id ASC LIMIT 1`
- **Concurrency semantics:** Control Plane guarantees deterministic planned_order_index assignment and conflict-free atomic lease priority. Self-hosted official supervisor runs SERIAL_SINGLE_WORKER to preserve thermal/cache position exposure; under concurrent multi-worker leases, wall-clock execution start order is not serialized globally.

## 7. `ACTIVE_CAMPAIGN_FROZEN_DEFINITION_INTEGRITY` (`AMDE-GC2-ULTIMATE-001`)
- **Verified immutable frozen task definitions (`1,350` rows, contiguous `1..1350`):** `True`
- **Baseline Schedule SHA-256:** `6ec7f76475d0d5e2c2152f505e34262f6e3a24ec984ecce62dd7d7cf6ce02720`
- **Observed Frozen Definition SHA-256:** `6ec7f76475d0d5e2c2152f505e34262f6e3a24ec984ecce62dd7d7cf6ce02720`
- **Mutable Runtime State Summary (expected to evolve during live execution):** `{"max_attempt_number": 2, "note": "Mutable runtime columns (state, attempt_number, worker_id, lease_id, updated_utc) evolve normally during execution.", "state_counts": {"COMPLETED": 70, "FAILED": 20, "LEASED": 1, "QUEUED": 1259}}`
- **Methodology Limitation Disclosure:** Active campaign AMDE-GC2-ULTIMATE-001 was frozen before neutral scheduler hardening and executes in fixed registry order (LEGACY_FIXED_ORDER, amde_v7_1_automl at cohort position 10/10). Its 1,350 immutable task definitions remain preserved without modification.

## 8. Automated Test Results

- **manifest_sha256_entries:** `1402/1402 verified`
- **node_control_plane_conformance:** `14/14 PASS (0 failed, 0 skipped)`
- **python_e2e_worker_r2_referee:** `PASS (exact Python/Node schedule_sha256 & task_manifest_sha256 parity)`
- **python_fairness_and_provenance:** `9/9 PASS (0 failed, 0 skipped)`
- **python_gc2_full_discovery:** `96 run: 95 PASS, 0 FAIL, 1 skipped (Docker daemon active check)`
- **python_v7_1_1_lifecycle:** `5/5 PASS`
