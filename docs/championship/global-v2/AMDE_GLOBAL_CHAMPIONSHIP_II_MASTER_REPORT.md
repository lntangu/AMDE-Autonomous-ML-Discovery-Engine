# AMDE Global Championship II — Master Report

**Mission IDs:** `AMDE-GC2-ULTIMATE-001` / `AMDE-GC2-COMPLETION-002`  
**Protocol Version:** `2.0.0`  
**Baseline Release:** `v7.1.0` (`6289f3021ad5c7666b2d2522c030b33641661139` on `release-amde-automl`)  
**Research Branch:** `research/amde-global-championship-ii` (PR `#27`)  
**Updated Date:** `2026-12-14`

---

## 1. Executive Summary & Scope Distinction

AMDE Global Championship II evolves Championship Arena V2.1 (`1.0.0`) into an open, reproducible, resource-bounded (`1,367` executions) benchmarking platform while keeping V1, V2, V2.1, V6, V7 Alpha, and `v7.1.0` artifacts immutable.

| Capability Area | Implemented | Tested | Verified | Deployed / Publicly Released |
|---|---:|---:|---:|---|
| Protocol `2.0.0`, JSON Schemas, `1,367` Budget Validator & Enforcer | Yes | Yes | Yes | Research branch PR `#27` (not released to production) |
| Fixed-Baseline Statistics Engine (`norm_rmse_skill`, two-part failure accounting, non-substituted composite, BT-MLE, Holm, ROPE) | Yes | Yes | Yes | — |
| Equal-Rules Competitor Adapters (`10/10` Main Track qualified + Track B `TabICL`) | Yes | Yes (live in 11 isolated envs + unit tests) | Yes | — |
| `62` Real OpenML Datasets (`32` Stage A + `30` Stage B, native dtypes, 4-key disjointness, leakage audit) | Yes | Yes | Yes (staged locally outside Git + SHA-256 manifest) | — |
| Hardened Container Fleet (`docker/gc2/`, `11` non-root Dockerfiles) | Spec Yes | Static Security Yes | **BLOCKED (Host Linux Docker Engine unavailable)** | Not yet built on Linux container host |
| Fail-Closed Preflight Runner, Read-Only Observatory API (`include_demo=False` default), CSV Export, 9-View UI | Yes | Yes (`34/34` unit + `3/3` Playwright/API) | Yes | Local API + static snapshot only; production site untouched |
| Live `1,367`-Run Official Campaign & Champion Ranking | Infrastructure Coded | Local smoke tested (`DEMO_NON_OFFICIAL`) | **NOT_RUN** | **Pending Linux container fleet & Phase 8 exact-SHA audit** |

## 2. Verified Implementation Evidence (`Completion-002`)
1. **Optional Dependency & CI Isolation (`afb1d56`):** FastAPI/Uvicorn isolated behind `amde-automl[observatory]` via PEP 562 lazy `__getattr__` (`src/amde/arena/gc2/__init__.py`). Core GC2 modules import cleanly in `[dev,tabular,arena]`.
2. **Forensic Statistics Redesign (`7a4fddd`):** Removed cohort-dependent min-max normalization and `-0.05` floor in `src/amde/arena/gc2/statistics.py`. Scores use pre-registered fixed skill baselines with separate predictive quality vs two-part completion reliability accounting, strict non-substituted composite rules, and full eligible-entrant visibility.
3. **10+2 Competitor Adapters Qualified (`724943d`):** Implemented and qualified all 10 Main Track entrants (`AutoGluon 1.6.3`, `FLAML 2.8.0`, `LightAutoML 0.4.2`, `MLJAR 1.4.1`, `H2O OSS 3.46.0.12`, `FEDOT 0.7.5`, `TPOT2 1.1.0`, `PyCaret Core 3.5.0`, `BlueCast 1.6.4`, `AMDE V7.1.0`) plus isolated Track B probe (`TabICL 2.2.1`) across `11` isolated environments (`docs/championship/global-v2/adapter_qualification_report.json`).
4. **Hardened Container Specs (`5b3ba25`):** Added 11 non-root Dockerfiles (`USER 10001:10001`) and `docker/gc2/build_and_qualify.py`. `docker/gc2/image_manifest.json` honestly records `BLOCKED_DOCKER_DAEMON_UNAVAILABLE` on the unprivileged Windows host.
5. **62 Verified Disjoint OpenML Datasets (`12ad2b4`):** Staged all 62 real open-licensed datasets (`32` Stage A + `30` Stage B) preserving native categoricals in Parquet + schema JSON outside Git (`dataset_staging_manifest.json`, `benchmark_campaign_1367.yaml`), verifying zero overlap across all 4 identity keys and disclosing `PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED`.
6. **Fail-Closed Preflight Runner & Completed Observatory (`b17b58a`..`HEAD`):** Implemented `src/amde/arena/gc2/runner.py` & `scripts/gc2_container_worker.py`, updated `api.py` (official-only `include_demo=False` default, `/campaigns`, `/datasets/{id}`, `/historical`, `/releases`, `/export/{board}.csv`), `cli.py`, and `web/observatory/` (`34/34` unit + `3/3` integration + V7.1 surface + PWA green).

## 3. Remaining Prerequisites for Official 1,367-Run Campaign
1. ~~Fresh exact-SHA independent read-only audit~~ — **Completed (`G10: PASS` on exact code SHA `32a8928b0028e446df492f89c8d7c97f3eb25276` via Pass-6 auditor `beef4df0-5b9f-4744-9597-4f3db3c33ec0`).** Full details in [`GC2_FINAL_COMPLETION_REPORT.md`](./GC2_FINAL_COMPLETION_REPORT.md) and [`INDEPENDENT_REVIEW_REPORT.md`](./INDEPENDENT_REVIEW_REPORT.md).
2. Linux host with active Docker Engine (and gVisor `runsc` / Kata microVM if external untrusted submissions are admitted) to execute `docker/gc2/build_and_qualify.py --build` so gates `G6`, `G11`, and `G12` can transition from `BLOCKED`/`NOT_RUN` to `PASS`.
