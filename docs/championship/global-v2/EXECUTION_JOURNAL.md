# Execution Journal — AMDE Global Championship II (`AMDE-GC2-ULTIMATE-001` & `002`)

## Phase 0–4: Baseline Audit, Reuse Matrix, 1,367 Design & SAP (Candidate `35c904c6`)
- Audited `v7.1.0` (`6289f302`), isolated worktree on `research/amde-global-championship-ii`, created governance/protocol/SAP/registry/Observatory vertical slice (`PR #27`).
- Pass-1 independent review (`bc92e25`, FAIL) and Pass-2 independent review (`3391d15`, CONDITIONAL PASS) resolved into `35c904c6`.

## Completion-002 Phase 0: CI Fixes & Optional Dependency Boundary (`afb1d56`)
- **Changes:** Moved FastAPI/Uvicorn into `[observatory]` optional extra (`pyproject.toml`), lazy PEP 562 `__getattr__` in `src/amde/arena/gc2/__init__.py`, converted `test_gc2_*` suites to `unittest.TestCase` with `test_optional_dependency_isolation`, added `jsonschema` to `arena-validation.yml`, synced `SHA256SUMS.txt`.
- **Verified:** `run_unit_tests.py` (`tests=639 failures=0 errors=0 skipped=26`), `verify_v7_1_public_surface.py` (`31` surfaces), `verify_web_pwa.py` (`19` routes), `gc2-observatory-integration` PASS.

## Completion-002 Phase 1: Statistical Forensic Overhaul (`7a4fddd`)
- **Changes:** Eliminated `_normalize_records_per_dataset()` cohort min-max distortion and `-0.05` failure floor in `src/amde/arena/gc2/statistics.py`; added pre-registered fixed skill baselines (`2*(ROC_AUC-0.5)`, `pr_auc` prevalence skill, constant-probability `neg_log_loss` skill, train-mean `norm_rmse_skill`), two-part failure accounting (`RecordOutcomeKind`: `VALID`, `ENTRANT_FAILURE`, `INFRA_INVALID`), anti-survivorship guard, zero silent composite renormalization, full `eligible_entrants` visibility, and `viz_cohort_percentile` for viz only. Synced `protocol_version_draft.json`, `08_STATISTICAL_ANALYSIS_PLAN.md`, and `scripts/gc2_power_simulation.py`.

## Completion-002 Phase 2: All 10+2 Adapters Completed & Qualified (`724943d`)
- **Changes:** Implemented `src/amde/arena/gc2/adapters.py` (`10` Main Track + `2` Track B), `scripts/gc2_qualify_adapters.py`, `tests/unit/test_gc2_adapters.py` (`7/7` ok), and `docs/championship/global-v2/adapter_qualification_report.json`. Fixed `BlueCastAdapter` GUI plot `do_epoll_wait` deadlock (`MPLBACKEND=Agg` + `.fit()`).
- **Verified:** All `10/10` Main Track adapters passed 8-check live integration across `11` isolated WSL2/Windows envs; `tabicl_v2` (`2.2.1`, Track B) cleanly returned structured offline `unavailable_external_access`; `724943d` passed `AMDE CI`, `AMDE Arena Validation`, `AMDE Arena Leaderboard Integrity`, and `Verify AMDE V7.1 Static Web PWA`.

## Completion-002 Phase 3: Secure Linux Container Specifications (`5b3ba25`)
- **Changes:** Created `11` hardened non-root Dockerfiles (`USER 10001:10001`, verified package/OS pins) and `docker/gc2/build_and_qualify.py`, generating `docker/gc2/image_manifest.json` (`BLOCKED_DOCKER_DAEMON_UNAVAILABLE`, host specs measured honestly) plus `test_container_dockerfiles_and_image_manifest_security` (`4/4` ok).

## Completion-002 Phase 4: 62 Real, Disjoint OpenML Datasets Staged (`12ad2b4`)
- **Changes:** Implemented `src/amde/arena/gc2/datasets.py` preserving native categorical/string/boolean dtypes via Parquet + dtype schema JSON, 5 split policies, leakage audits, honest `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED`, and external staging (`C:\Users\Admin\Downloads\AMDE_GC2_STAGED_DATA`). Enhanced `budget.py` 4-key disjointness (`dataset_id`, `external_id`, `openml_data_id`, `dataset_family_key`). Generated `dataset_staging_manifest.json`, updated `benchmark_campaign_1367.yaml`, `test_gc2_datasets.py` (`3/3` ok), `test_gc2_*` + `validate-budget` (`9/9` ok).

## Completion-002 Phase 5–6: Runner, Preflight, Complete Observatory API/UI (`b17b58a`)
- **Changes:** Implemented `src/amde/arena/gc2/runner.py` (`evaluate_campaign_preflight` 10 gates fail-closed on `OFFICIAL_SANDBOXED`, `GC2CampaignRunner` with `psutil` telemetry + immutable V2.1 bundles, `run_local_smoke_campaign`), updated `store.py`, `cli.py` (`preflight`, `run-local-smoke`, official-only default `serve-observatory`), `api.py` (`include_demo=False` default, `/campaigns`, `/datasets/{id}`, `/historical`, `/releases`, `/export/{board}.csv`, `Cache-Control`), `web/observatory/` UI & regenerated `demo_snapshot.json`, `test_gc2_runner_and_preflight.py`, expanded `test_gc2_observatory_vertical_slice.py`.
- **Verified:** `34/34` GC2 unit tests OK, `3/3` Observatory Playwright/API integration tests passed, `verify_v7_1_public_surface.py` PASS, `verify_web_pwa.py` PASS, `1312/1312` SHA-256 entries verified (`6/6` manifest completeness tests OK).

## Next Phase
- **Commit G & Push:** Synchronize governance docs (`05`–`07`, `11`, `14`–`16`, `18`, `DECISION_LOG`, `EXECUTION_JOURNAL`, `MASTER_REPORT`), sync `SHA256SUMS.txt`, push, and conduct fresh exact-SHA Phase 8 independent read-only review + Phase 9 `GC2_FINAL_COMPLETION_REPORT.md`.

## Completion-002 Phase 7–9: Audits Pass 3–6 & Final Qualification (`6af7aa98` -> `32a8928b`)
- **Pass 3 (`6af7aa98`, FAIL — 0C/2H/3M/4L):** Identified invalid `FailureClass` attributes and missing `OFFICIAL_SANDBOXED` `docker run` dispatch. Remediated in `ecba09f` + Python 3.10 `pyarrow` `ModuleNotFoundError` CI fix `d0683892` (`AMDE CI` green).
- **Pass 4 (`d0683892`, FAIL — 0C/6H/2M/4L):** Identified `--entrypoint python`, POSIX mount perms, CSV digit-categorical `NaN`, `_to_numeric_matrix` `NaN` crash, lazy `PyYAML`, and 59/60 Stage B veto. Remediated in `7c98efef`.
- **Pass 5 (`7c98efef`, FAIL — 0C/1H/1M/3L):** Verified all 12/12 Pass-4 items resolved (`62/62` datasets clean); caught `@sha256:` local image pull defect and duplicated `test_gc2_adapters.py` splice. Remediated in `32a8928b`.
- **Pass 6 (`32a8928b`, `G10: PASS` — 0C/0H/1M/2L):** Verified all `5/5` Pass-5 items resolved (`34/34` GC2 unit, `3/3` Playwright/API, `1,312/1,312` `SHA256SUMS.txt`, `6/6` manifest tests, V7.1 surface/PWA PASS). Authored `GC2_FINAL_COMPLETION_REPORT.md` with honest verdict **`CONDITIONAL — SPECIFIC BLOCKERS REMAIN`** (`G6`, `G11`, `G12` external Linux Docker daemon blocker).
