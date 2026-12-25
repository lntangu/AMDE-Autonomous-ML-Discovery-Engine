# AMDE V8 Content Consolidation & Branch Integration Final Report

- **Generated (UTC):** `2026-12-25T10:03:42Z`
- **Repository:** `lntangu/amde-v8-foundation` (`private: true`, default branch `main`)
- **Status:** **`PASS_WITH_PLAN_AND_ARTIFACT_LIMITATIONS`**

## Summary of Real Content Consolidated
- **Files audited:** `252` tracked files (see [`CONTENT_INVENTORY.md`](CONTENT_INVENTORY.md) and [`CONTENT_MIGRATION_MATRIX.csv`](CONTENT_MIGRATION_MATRIX.csv)).
- **Docs reorganized (PR #6, CI `51766705688` `5/5 PASS`):** `25` files moved via `git mv` into 17 canonical topical categories; `docs/adr/`, `docs/audit/`, `docs/v8/` eliminated; `25` `file:///` links converted to relative links; `0` broken links (see [`DOCUMENTATION_REORGANIZATION_REPORT.md`](DOCUMENTATION_REORGANIZATION_REPORT.md)).
- **Experiments consolidated (PR #7, CI `51766826316` `5/5 PASS`):** `7` experimental programs organized across all `11` `experiments/` directories with negative results preserved and explicit `SHADOW_MODE_ONLY` production boundary (see [`EXPERIMENT_CONSOLIDATION_REPORT.md`](EXPERIMENT_CONSOLIDATION_REPORT.md)).
- **Failure knowledge integrated (PR #8, CI `51766830187` `5/5 PASS`):** `18` verified records (`10` `REGRESSION_VERIFIED`, `5` `CLOSED`, `2` `DEFERRED`, `1` `OPEN`), `9` linked prevention rules, `0` fabricated entries, `0` missing evidence links (see [`FAILURE_KNOWLEDGE_FINAL_REPORT.md`](FAILURE_KNOWLEDGE_FINAL_REPORT.md)).
- **Duplication & clutter audit:** `0` exact duplicate groups, `0` tracked archive binaries, `0` unverified source deletions (see [`CONTENT_DUPLICATION_REPORT.md`](CONTENT_DUPLICATION_REPORT.md)).
- **Integration & promotion:** PRs #6, #7, #8 merged into `develop` (`b2def54c3731893aac6c0b5c1cd30a13642ee12b`); PR #9 promotes integrated `develop` → `main`, after which all 5 long-lived branches are fast-forward synchronized to `main` (see [`BRANCH_INTEGRATION_REPORT.md`](BRANCH_INTEGRATION_REPORT.md)).
- **Validation:** `validate_governance.py --require-branches --require-failure-records` `PASS` (`0` errors); `ruff` clean; full `pytest` **`78 passed, 1 skipped`** (see [`FINAL_REPOSITORY_VALIDATION_REPORT.md`](FINAL_REPOSITORY_VALIDATION_REPORT.md)).
