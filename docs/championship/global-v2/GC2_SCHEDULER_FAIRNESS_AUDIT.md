# GC2 Neutral Interleaved Scheduler — Independent Fairness Audit Report

- **Reference Campaign ID:** `AMDE-GC2-NEUTRAL-REFERENCE-001`
- **Scheduler Version:** `2.2.0-neutral-balanced-latin`
- **Frozen Config SHA-256:** `d0a8f6af6991565e16f5eea789ecb4fdbdddf0d40fa2fb96387d8fa6ad2f60db`
- **Schedule SHA-256:** `94b479ebfc1b2adbd6e5f404d8a83413af964b29a0d3e751819e521fdbb424d7`
- **Total Eligible Entrants / Tasks / Cohorts:** `10` / `1350` / `135`

## 1. Algorithm Description
Inputs (eligible entrants by entrant_id, datasets by (tier_order, dataset_id), and sorted seeds) are canonicalized before scheduling so competitor_registry_draft.json document order has zero effect. Within each stage, full cohort blocks of size N use independent SHA-256 hash base permutations rotated across positions 1..N; trailing stage remainder cohorts step through a shared global cyclic Latin permutation so per-stage and overall positional counts satisfy max-min <= 1 (and Stage B max-min == 0).

## 2. Overall Positional Distribution (135 Cohorts × 10 Positions)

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

| Stage | Cohorts | Max-Min Diff | Balanced |
|---|---:|---:|---|
| `stage_a_screening` | 64 | 1 | `True` |
| `stage_b_confirmatory` | 60 | 0 | `True` |
| `stage_c_robustness` | 8 | 1 | `True` |
| `stage_d_independent_replay` | 3 | 1 | `True` |

## 4. Registry Permutation Invariance (T1 & T12)

- **All variants invariant:** `True`

| Registry Order Variant | Schedule SHA-256 | Matches Baseline | Exact Sequence Equal |
|---|---|---|---|
| `reversed` | `94b479ebfc1b2adbd6e5f404d8a83413af964b29a0d3e751819e521fdbb424d7` | `True` | `True` |
| `shuffled` | `94b479ebfc1b2adbd6e5f404d8a83413af964b29a0d3e751819e521fdbb424d7` | `True` | `True` |
| `alphabetical_asc` | `94b479ebfc1b2adbd6e5f404d8a83413af964b29a0d3e751819e521fdbb424d7` | `True` | `True` |
| `deliberately_amde_last` | `94b479ebfc1b2adbd6e5f404d8a83413af964b29a0d3e751819e521fdbb424d7` | `True` | `True` |

## 5. Dataset Stratification & Coverage Parity
- **Identical (stage, dataset, seed) coverage across all 10 entrants:** `True` (`135` tasks/entrant)
- **Identical total time budget across all 10 entrants:** `True` (`16860s`)
- **Stage A stratification `small -> medium -> large`:** `True` (`small=240`, `medium=380`, `large=20`)
- **Stage B stratification `small -> medium -> large`:** `True` (`small=340`, `medium=220`, `large=40`)

## 6. Control Plane Dispatch & Retry Recovery Conformance (T8 & T9)
- **Lease query:** `SELECT * FROM cluster_tasks WHERE state = 'QUEUED' AND campaign_id = ? AND officiality = ? ORDER BY order_index ASC, task_id ASC LIMIT 1`
- Duplicate `order_index` rejected (`400 Bad Request`) in `/api/v2/control/campaigns/enqueue` so `task_id ASC` never acts as an alphabetical tie-breaker.
- `scheduler_version`, `schedule_sha256`, and `frozen_config_sha256` persisted into `campaigns.spec_json` on open.
- `reapExpiredTasks` requeues attempt-2 contingency retries preserving original frozen `order_index`.

## 7. Active Campaign Immutability & Methodology Limitation (`AMDE-GC2-ULTIMATE-001`)
- **Verified unmodified:** `True`
- **Baseline Schedule SHA-256:** `6ec7f76475d0d5e2c2152f505e34262f6e3a24ec984ecce62dd7d7cf6ce02720`
- **Observed Schedule SHA-256:** `6ec7f76475d0d5e2c2152f505e34262f6e3a24ec984ecce62dd7d7cf6ce02720`
- **Active rows in D1:** `1350`
- **Methodology Limitation Disclosure:** Active campaign `AMDE-GC2-ULTIMATE-001` was frozen prior to this repair using registry document order (`amde_v7_1_automl` at slot 10/10 per cohort). It has NOT been mutated or retroactively corrected; future official campaigns require a new campaign ID with `2.2.0-neutral-balanced-latin`.

## 8. Automated Test Results

- **manifest_sha256_entries:** `1401/1401 verified`
- **node_control_plane_including_T8_T9:** `14/14 PASS (0 failed, 0 skipped)`
- **python_v7_1_1_lifecycle:** `5/5 PASS`
- **python_fairness_T1_to_T7_T9_to_T12:** `8/8 PASS (0 failed, 0 skipped)`
- **python_gc2_full_suite:** `95 run: 94 PASS, 0 FAIL, 1 skipped (Docker daemon active check)`
