# AMDE Championship Arena — Execution & Verification Ledger

**Protocol:** AMDE Championship Protocol (`amde.arena.protocol`)  
**Branch:** `research/amde-championship-arena` -> `research/amde-v6-public-beta` (PR #19)  
**Starting Base Commit:** `519d07e571edc18f1298b61509351450b363115e`

## 1. Execution Principles

- Every entry in this ledger records **real executed steps**, **exact artifact paths**, **verified metrics**, **honest failure/exclusion disclosures**, and **SHA-256 verification status**.
- No simulated scores, fabricated external runs, or cherry-picked baselines are permitted.
- `AMDEv5ClassifierAdapter` must fit strictly on `X_train, y_train` (never fitting on `X_val`), matching all other AutoML competitors.

## 2. Campaign Log

| Stage | Scope | Status | Evidence / Notes |
| --- | --- | --- | --- |
| Baseline Sync | Reconciled PR #19, PR #17, protected branches, and OpenML 8-dataset metadata | Done | HEAD `519d07e571edc18f1298b61509351450b363115e`; all 8 OpenML datasets verified `Public` |
| Phase 1 | Protocol verdicts, container `--user 10001:10001` hardening + security self-test, AutoML fairness & real external adapters, OpenML staging + sharded runner, compute-efficiency & discovery-linked novelty | In Progress | Updating `src/amde/arena/*` |
| Phase 2 | Official Docker image + offline sandboxed GitHub Actions qualification (`arena-official-qualification.yml`) | Pending | CPU-only ephemeral `--network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges --user 10001:10001` |
| Phase 3 | Local verification, `amde-arena verify/reproduce/report`, leaderboard & PWA integration, championship docs | Pending | `results/arena/official/` |
| Phase 4 | Independent security/diff audit, full test/PWA/Playwright/wheel checks, final CI pass & PR #19 reconciliation | Pending | Do NOT merge PR #19 or PR #17 |
