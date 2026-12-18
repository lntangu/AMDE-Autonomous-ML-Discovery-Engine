# 09 — Adaptive Compute Controller

**Implementation:** `AdaptiveBenchmarkController` in `src/amde/arena/gc2/adaptive.py`

## 1. Objective & Design Constraints
Optimize **scientific information per unit of compute** during execution without biasing official confirmatory comparisons.

## 2. Mechanisms Implemented & Specified
1. **Difficulty & Tier Stratification:** Schedules `small` (`60s`) -> `medium` (`180s`) -> `large` (`300s`) ordered canonically by `(tier_order, dataset_id)` so container or adapter incompatibilities surface within the first few minutes rather than after hours of large-dataset runs.
2. **Neutral Balanced Latin Interleaving (`2.2.0-neutral-balanced-latin`):** Canonicalizes eligible entrants by `entrant_id` (making scheduling invariant to competitor registry document order), then applies deterministic SHA-256 block-cyclic Latin permutations over cohorts of size $N$ (with a shared remainder cycle across incomplete stage remainders). Every entrant rotates uniformly across positions $1 \dots N$ with exact $\max - \min = 0$ positional balance whenever stage cohorts are divisible by $N$ (Stage B: $60$ cohorts $\Rightarrow 6$ runs at every slot $1 \dots 10$ per entrant) and $\max - \min \le 1$ otherwise (Stage A: $64$ cohorts $\Rightarrow 6$ or $7$ per slot; full campaign: $135$ cohorts $\Rightarrow 13$ or $14$ per slot).
3. **Container Image Affinity Batching:** Optional flag (`container_batching=False` in official balanced runs) that preserves unique-image rotation and avoids positional bias across distinct entrant container images.
4. **Frozen Confirmatory Policy:** `freeze_confirmatory_policy()` locks all budget tiers and scheduling rules before Stage B begins; Stage B hidden test labels are never inspected by the controller.
5. **Fairness & Dispatch Invariant Gate:** `verify_fairness_invariants(schedule)` mathematically verifies multiset parity (`dataset_id`, `seed`, `budget_s`), strict unique `order_index` monotonicity, and positional balance, and persists `scheduler_version` + `schedule_sha256` + `frozen_config_sha256` prior to Control Plane enqueue.
6. **Failure-Aware Advisories & Early Diagnostic Logging:** Logs infrastructure warnings for immediate operator triage without dropping official tasks or granting AMDE extra retries; expired-lease contingency retries retain their frozen `order_index`.

## 3. Active Campaign Methodology Limitation (`AMDE-GC2-ULTIMATE-001`)
The live campaign `AMDE-GC2-ULTIMATE-001` was frozen and opened prior to the `2.2.0-neutral-balanced-latin` supervisor integration using sequential registry order in `build_frozen_tasks()`, placing `amde_v7_1_automl` at position 10 of 10 in every dataset/seed cohort (`BASELINE_SCHEDULE_SHA256 = 6ec7f76475d0d5e2c2152f505e34262f6e3a24ec984ecce62dd7d7cf6ce02720`). Per frozen-protocol immutability rules, `AMDE-GC2-ULTIMATE-001` is preserved strictly read-only without schedule mutation; this fixed-order execution sequence is documented as a known methodology limitation of that campaign, and all future official campaigns require `2.2.0-neutral-balanced-latin` (verified in `docs/championship/global-v2/GC2_SCHEDULER_FAIRNESS_AUDIT.md`).
