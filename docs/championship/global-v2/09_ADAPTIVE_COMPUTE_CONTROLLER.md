# 09 — Adaptive Compute Controller

**Implementation:** `AdaptiveBenchmarkController` in `src/amde/arena/gc2/adaptive.py`

## 1. Objective & Design Constraints
Optimize **scientific information per unit of compute** during execution without biasing official confirmatory comparisons.

## 2. Mechanisms Implemented & Specified
1. **Difficulty & Tier Stratification:** Schedules `small` (`60s`) -> `medium` (`180s`) -> `large` (`300s`) so container or adapter incompatibilities surface within the first few minutes rather than after hours of large-dataset runs.
2. **Anonymized Deterministic Interleaving:** Orders entrants per `(campaign_id, stage, dataset_id, seed)` using SHA-256 digests of entrant index—preventing alphabetical thermal or cache-warmth bias.
3. **Container Image Affinity Batching:** Groups runs sharing a container image within a dataset-seed slice while keeping the first-seen image order hash-randomized, reducing Docker layer thrashing.
4. **Frozen Confirmatory Policy:** `freeze_confirmatory_policy()` locks all budget tiers and scheduling rules before Stage B begins; Stage B hidden test labels are never inspected by the controller.
5. **Fairness Invariant Gate:** `verify_fairness_invariants(schedule)` mathematically verifies that every entrant receives the exact same `(dataset_id, seed, budget_s)` multiset.
6. **Failure-Aware Advisories & Early Diagnostic Logging:** Logs infrastructure warnings for immediate operator triage without dropping official tasks or granting AMDE extra retries.
