# AMDE Global Championship II — Master Report

**Mission ID:** `AMDE-GC2-ULTIMATE-001`  
**Protocol Version:** `2.0.0`  
**Baseline Release:** `v7.1.0` (`6289f3021ad5c7666b2d2522c030b33641661139` on `release-amde-automl`)  
**Research Branch:** `research/amde-global-championship-ii`  
**Audit & Build Date:** `2026-12-14`

---

## 1. Executive Summary & Scope Distinction

AMDE Global Championship II evolves Championship Arena V2.1 (`1.0.0`) into a rigorous, resource-bounded (`1,367` executions), statistically defensible AutoML benchmarking foundation while preserving 100% of V1, V2, V2.1, and V7.1 artifacts untouched.

| Capability Area | Implemented | Tested | Verified | Deployed / Publicly Released |
|---|---:|---:|---:|---|
| Protocol `2.0.0`, JSON Schemas, `1,367` Budget Validator & Enforcer | Yes | Yes | Pending Independent Review | Not deployed (Research branch only) |
| Equal-Rules Competitor Registry (`10` Main Track) & `AMDEv71AutoMLAdapter` | Yes | Yes (AMDE V7.1 cls+reg live) | Pending Independent Review | External 9 containers not yet built/run |
| Adaptive Controller (`AdaptiveBenchmarkController`) | Yes | Yes | Pending Independent Review | — |
| 8-Board Statistics Engine (`norm_rmse_skill`, BT-MLE, Holm, ROPE) | Yes | Yes | Pending Independent Review | — |
| SQLite WAL Store, SHA-256 Event Chain, Read-Only FastAPI + SSE | Yes | Yes | Pending Independent Review | Local dev vertical slice only |
| Observatory 9-View UI (2D Pareto/CI, 3D Universe/Activity, a11y, CSP) | Yes | Yes (Playwright live + static) | Pending Independent Review | Static snapshot + local FastAPI only |
| Full `1,367`-Run Live Linux Container Campaign | Designed (`10`, `15`, `18`) | No | No | **NOT YET EXECUTED** (requires Linux Docker fleet) |

## 2. Key Scientific & Engineering Outcomes

1. **Forensic Reuse Audit (`01_V21_FORENSIC_AUDIT.md`, `02_REUSE_REFACTOR_REPLACE_BUILD_NEW.md`):**
   - Verified V2.1 baseline (`38 passed`, `9/9` official bundles verified, `verify_v7_1_public_surface.py` & `verify_web_pwa.py` pass).
   - Effort-weighted analysis across 11 subsystems (`150.0 PD`) yields **`25.00%` Reuse**, **`21.60%` Refactor**, **`7.53%` Replace**, and **`45.87%` Build New** (**`33.64%` effective net work saved**)—refuting the earlier `~45%` heuristic hypothesis.
2. **Global Competitor Roster (`05_COMPETITOR_ECOSYSTEM.md`, `06_COMPETITOR_ELIGIBILITY.md`):**
   - `10` Main Track entrants (`autogluon_tabular`, `flaml_automl`, `lightautoml`, `mljar_supervised`, `h2o_automl_oss` pinned `3.46.0.12`, `fedot_automl`, `tpot2_automl`, `pycaret_core`, `bluecast_automl`, `amde_v7_1_automl`).
   - Strict track isolation for Track B (`TabPFN`, `TabICL`), Track C (`LightGBM`, `XGBoost`, `CatBoost`), Track D (`amde_v7_discovery`), and excluded/historical entries (`amde_v5_classifier` classification-only, `h2o_secure_3_48` enterprise license gate, `auto-sklearn`/`GAMA`/`EvalML`/`Auto-PyTorch`).
3. **1,367-Execution Protocol & Statistical Power (`07_BENCHMARK_PROTOCOL_1367.md`, `08_STATISTICAL_ANALYSIS_PLAN.md`):**
   - `640` Stage A (32 datasets × 2 seeds) + `600` Stage B (30 strictly disjoint datasets × 2 seeds) + `80` Stage C (8 perturbations) + `30` Stage D (3 replay cases) + `17` contingency reserve = `1,367`.
   - Power simulations + V2 empirical variance ratio (`r=0.648`) confirm `30 × 2` outperforms `12 × 5` and `6 × 10` under the 600-run confirmatory budget, while transparently disclosing `< 45%` Holm-9 power for moderate effects ($d_z \le 0.50$).
4. **Observatory Vertical Slice (`web/observatory/` + `src/amde/arena/gc2/api.py`):**
   - Read-only FastAPI + SSE (`Last-Event-ID` cursor), SHA-256 hash-chained SQLite WAL events, strict CSP, 2D Pareto & CI plots, 3D Benchmark Universe & Live Activity with 2D fallback & reduced-motion support, and unmistakable `DEMO — NON-OFFICIAL` labeling.

## 3. Independent Review History (`INDEPENDENT_REVIEW_REPORT.md`)
- **Pass 1 (`bc92e25`):** Independent read-only auditor (`f3e314ba-73ff-4b92-a3d5-0cb80aa3f268`) reported `FAIL` with 6 High and 6 Medium findings. All 6 High and 6 Medium findings were resolved, verified (`14/14` GC2 + `36/36` V2.1/V7.1), and committed at `3391d15`.
- **Pass 2 (`3391d15`):** Fresh-context, read-only Pass-2 auditor (`60ae0401-ca96-4c9f-bf34-e6b6d7241d1e`) reported **`CONDITIONAL PASS`** with **zero Critical and zero High findings**, confirming all Pass-1 High/Medium/Low remediations and noting 2 minor Medium items (stale `0.0`/`~18.2h` doc lines and Stage C-only/missing-cell fallback edge cases) plus Phase 7–8 `NOT_YET_RUN`. Those 2 residual Medium and 4 Low notes were also resolved and re-verified prior to opening the Draft PR.

## 4. Exact Next Actions to Reach Live Campaign Qualification
1. Implement the 6 planned Phase 7 `amde.arena.gc2.adapters.*` wrappers (`LightAutoML`, `MLJAR`, `FEDOT`, `PyCaret`, `BlueCast`, `TabICL`), align `H2OAutoMLAdapter`/`TPOTAutoMLAdapter` IDs & tier RAM caps, build & security-audit the 10 per-entrant Linux Docker containers (`amde-gc2-*`), and update `load_openml_task_dataset` to preserve native categorical dtypes.
2. Pre-stage all 62 disjoint Stage A/B datasets with SHA-256 checksums (sealing Stage B confirmatory test labels in the referee vault).
3. Provision a 4-worker (`16` vCPU) Linux container fleet (~`18.8 hours` estimated worst-case wall time) to execute Stage A -> freeze policy -> Stage B -> Stage C -> Stage D.
