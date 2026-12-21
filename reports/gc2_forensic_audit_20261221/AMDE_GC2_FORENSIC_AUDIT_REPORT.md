# AMDE Global Championship II (`AMDE-GC2-ULTIMATE-001`): Forensic Audit, Qualification Review (`NO-GO`), and Reproducible Evaluation

**Qualification Status:** **`NO-GO` — Championship Leaderboard Publication Blocked Pending Protocol `2.1.0` Re-Execution**  
**Campaign Audited:** `AMDE-GC2-ULTIMATE-001` (`SELF_HOSTED_LOCAL` deployment profile, Protocol `2.0.0`)  
**Audit Date:** `2026-12-21`  
**Execution Period:** `2026-12-18T05:55:08Z` to `2026-12-21T00:22:34Z` (`66.46` wall-clock hours, single host)  
**Protected Software Reference:** `amde-automl==7.1.1` (`v7.1.1` commit `7b033ec7e48f44dcb48f5de8e227ae3a91621c46`, unmodified)  
**Launch Code Commit:** `2d864729fa7bfd078df200f326031757cb1ed689` (`gc2/self-hosted-official-launch`)  
**Audit & Remediation Branch Base:** `e0ae1ecbc63a9d2dc043b6dd88701b7e738e4e51` (`gc2/neutral-interleaved-scheduler`, PR #36)  
**Event Chain Head Hash:** `e61ce2548e19ec02452efc53c91b13ca64d2854c0503d5a939bffc7a9172a2f7` (`4,055 / 4,055` events cryptographically verified)

> [!CAUTION]
> **DO NOT cite the previously displayed `AMDE-GC2-ULTIMATE-001` standings as a valid championship ranking.**  
> Although the underlying cryptographic evidence ledger, R2 prediction blobs (`1,351 / 1,351`), referee evidence bundles (`949 / 949`), and staged datasets (`62 / 62`) are authentic and intact, **this audit discovered three CRITICAL and four HIGH benchmark-harness/fairness defects** that materially alter standings, erase Stage C/D and the 20%-weighted generalization component, asymmetrically crippled competitors, and ran all 135 cohorts in fixed registry order. Re-scoring the exact same frozen R2 prediction artifacts without retraining moves **`mljar_supervised` from `#5` to `#1`**, **`h2o_automl_oss` from `60%` to `100%` completion**, and **`amde_v7_1_automl` from `#3` to `#4`** (`P(<=3)` dropping from `39.4%` to `4.4%`).

---

## 1. Executive Summary

| Dimension | Verdict | Concise Finding |
|---|---|---|
| **Campaign Evidence Integrity (`G0`)** | **PASS** | `4,055/4,055` hash-chained events, `1,351/1,351` R2 blobs, `949/949` referee bundles, and `62/62` staged datasets verified byte-for-byte. |
| **Execution Provenance (`G1`)** | **CONDITIONAL** | Single worker `w_local_wsl2_1`, gVisor `runsc`, `0` duplicate prediction hashes, `y_test_absent_verified=True`. Conditional: `cpu_pct=0` on `1,351/1,351` runs, Stage C never perturbed inputs, `OFFICIAL_SANDBOXED` is a project-defined self-hosted label. |
| **Benchmark Fairness (`G2`)** | **FAIL** | AutoGluon lacked LightGBM/XGBoost/CatBoost/FastAI & bagging/stacking; LightAutoML omitted CatBoost/NN; H2O capped JVM at `-Xmx1536m` on 8 GiB tiers; AMDE omitted `X_val/y_val`; `LEGACY_FIXED_ORDER` kept AMDE at P10/10 for all 135 cohorts; Referee label-type bug hit 4 competitors (`116` runs) asymmetrically. |
| **Ranking Correctness (`G3`)** | **FAIL** | Reference snapshot displays `predictive_quality` (`amde` `#3`) instead of `overall_complete_automl` (`flaml` `#3`, `amde` `#4`), labels `mean_score` (skill) as `Composite` while `composite_score` is `null` for all 10 entrants, loses 100% of Stage C/D (`110/110`) and `generalization` (`10/10` beyond-IID datasets), and drops `leakage_audit_passed` from `/api/v2/runs`. |
| **Statistical Qualification (`G4`)** | **CONDITIONAL** | Pre-registered dataset-clustered Holm-Bonferroni sign-flip inference is sound on complete pairs and honestly returned `INCONCLUSIVE`, but rankings are highly unstable under Referee-bug remediation and single-dataset outliers (`oml_eucalyptus_temporal`). |
| **Reproducibility (`G6`)** | **PASS** | Clean-room script [`reproduce_gc2_audit.py`](./reproduce_gc2_audit.py) regenerates every table and chart solely from sanitized [`data/`](./data/) exports. Internal replay only; **not** third-party external replication. |
| **Publication Qualification** | **`NO-GO`** | Leaderboard publication as a valid championship result is **blocked**. Only this transparent forensic audit report and defect remediation PR are authorized pending `AMDE-GC2-ULTIMATE-002` (Protocol `2.1.0`). |

### What Actually Happened to `AMDE-GC2-ULTIMATE-001`

1. **Referee Label-Type Bug (`GC2-AUD-001`, CRITICAL):** `116 / 1,240` (`9.4%`) Stage A+B runs (`37` H2O, `31` TPOT2, `30` PyCaret, `18` MLJAR) were rejected as `INVALID_ARTIFACT` with scikit-learn's `ValueError: Mix of label input types (string and number)` (e.g., `[0, 1]` vs `['0', '1']`, `['bad', 'good']`, or `'1.'` vs `'1'`). Zero runs of AMDE, AutoGluon, LightAutoML, FLAML, FEDOT, or BlueCast hit this bug. Read-only diagnostic inspection of the exact frozen R2 prediction blobs confirmed **`111 / 116` score validly** (`5` PyCaret runs genuinely lack probabilities).
2. **Stage C & D False `LEAKAGE_VIOLATION` + Unperturbed Stage C (`GC2-AUD-002`, CRITICAL):** `110 / 110` Stage C (`80`) and Stage D (`30`) runs failed with `LEAKAGE_VIOLATION` because `remote_referee.py:1265-1268` enforced `task['stage'] == dataset_manifest['stage']`, rejecting every reuse of `stage_a_screening` datasets. Furthermore, **zero perturbation transform code existed** in `src/amde/arena/gc2/` or `scripts/gc2_local_supervisor.py`, so Stage C actually ran unperturbed clean datasets!
3. **Asymmetric Container Builds & Presets (`GC2-AUD-003`, CRITICAL):** `docker/gc2/Dockerfile.autogluon_tabular` installed `autogluon.tabular==1.6.3` **without** `[lightgbm,xgboost,catboost,fastai]`, causing runtime `ImportError` warnings for LightGBMLarge, XGBoost, and FastAI while disabling bagging/stacking (`num_bag_folds=0, num_stack_levels=0`). `LightAutoMLAdapter` restricted `use_algos` to `[["linear_l2", "lgb", "lgb_tuned"]]` (omitting installed CatBoost/PyTorch). `Dockerfile.h2o_automl_oss` hardcoded `JAVA_TOOL_OPTIONS="-Xmx1536m"` even on 8 GiB medium/large tiers.
4. **Fixed-Order Scheduling (`GC2-AUD-004`, HIGH):** All `135 / 135` cohorts executed in `LEGACY_FIXED_ORDER` (`autogluon_tabular` always P1/10, `flaml` P2/10, `lightautoml` P3/10, ..., `amde_v7_1_automl` always P10/10), predating PR #36 (`2.2.0-neutral-balanced-latin`).
5. **Erased `generalization` Component (`GC2-AUD-005`, HIGH):** `scripts/gc2_local_supervisor.py:342,375,412` and `adaptive.py:192,263,337` read nonexistent `ds.get("split_kind", "iid")` (the manifest stores `category`), recording `split_kind='iid'` for all `1,351 / 1,351` runs and forcing `generalization = null` and `composite_score = null` for all 10 entrants.
6. **Fail-Closed Bypass & Reporting Ambiguity (`GC2-AUD-006`, `GC2-AUD-007`, HIGH):** Although `cluster_evidence_blobs` recorded `leakage_audit_passed: false` for all 110 Stage C/D runs, `runs.payload_json` (served by `/api/v2/runs`) dropped the field, bypassing `statistics.py:1029`'s `INVALIDATED` gate. Meanwhile `GC2_FINAL_LEADERBOARD.json` stamped `provisional: false` and `sufficient_for_conclusions: true`, and the Control Plane still reported `campaign_status: "RUNNING"`.

---

## 2. Campaign Identity, Scope & Data Preservation

- **Campaign ID:** `AMDE-GC2-ULTIMATE-001` (`DEMO_NON_OFFICIAL` canary `GC2-CANARY-20261218T055416Z` verified strictly isolated: `1` run, `3` events, `1` R2 blob).
- **Remote Cloudflare Worker Check:** `https://amde-gc2-control-plane.lnta17092012.workers.dev/api/v2/overview` returned `campaign_id: "none"`, `status: "AWAITING_OFFICIAL_OPENING"`, `total_recorded_runs: 0`. The entire campaign executed locally on `SELF_HOSTED_LOCAL` (`http://127.0.0.1:8787`, WSL2 Ubuntu, Intel `i7-8850H`, 6 vCPU / 11 GiB WSL2 RAM, Docker `runsc` gVisor `release-20261214.0`).
- **Original Runtime Evidence Preservation:** Zero writes were performed to the live `.gc2_local_runtime/` store, `AMDE_GC2_LAUNCH`, `AMDE_GC2_SCHEDULER_REPAIR`, or `v7.1.1` release artifacts. All audits read from an immutable SQLite online-backup snapshot (`SNAPSHOT_MANIFEST.json` SHA-256s archived in [`data/campaign_summary.json`](./data/campaign_summary.json)).
- **Timeline Gaps (> 15 min):** `15.2 min` (`2026-12-18T07:21:43Z -> 07:36:54Z`, pause/resume + `bluecast` lease expiry on `oml_credit_g` s101) and `101.4 min` (`2026-12-19T02:34:23Z -> 04:15:48Z`, daemon restart interrupting `flaml` `oml_bike_sharing_temporal` s202 with Docker exit code `125`).
- **Meaning of `OFFICIAL_SANDBOXED`:** Project-defined label indicating local Control Plane + gVisor `runsc` container isolation + `y_test_absent_verified=True` + SHA-256 artifact binding. **It is NOT an independent third-party audit, international certification, or secret-holdout evaluation.**

---

## 3. Complete Execution Reconciliation (1,350 Planned / 1,351 Attempts)

| Store / Artifact | Expected | Observed | Verification Result |
|---|---:|---:|---|
| Planned Schedule (`cluster_tasks`) | `1,350` | `1,350` | `949` `COMPLETED` + `401` `FAILED` (`640 A + 600 B + 80 C + 30 D`) |
| Recorded Run Attempts (`runs`) | `1,350` + retries | `1,351` | `+1` authorized contingency retry: `bluecast_automl` `oml_credit_g` s101 (`a1` `HARDWARE_INTERRUPT` lease expiry → `a2` `MODEL_FAILURE` bracketed feature names) |
| Contingency Reserve (`17` max) | `<= 17` | `1` consumed | `cluster_budget_reservations` confirms `retry_..._bluecast_automl_oml_credit_g_s101_a2` |
| `supervisor_checkpoints` | `1,350` | `1,349` | Missing `flaml_automl` `oml_bike_sharing_temporal` s202 (`a1`, Dec 19 daemon restart, exit `125`) |
| R2 Prediction Blobs (`_mf_objects`) | `1,351` | `1,351` | `1,350` `AMDE-GC2-ULTIMATE-001` + `1` canary; `0` missing, `0` size mismatch, `0` bad SHA-256 |
| `referee_evidence` Bundles | `949` valid | `949` | `0` missing files, `0` bad SHA-256 |
| D1 `events` Hash Chain | `4,055` | `4,055` | `0` broken `prev_event_hash` links, `0` bad canonical SHA-256 (`3` canary + `4,052` campaign) |
| Duplicate `prediction_artifact_sha256` | `0` | `0` | No cross-entrant artifact reuse or cached-output contamination detected |
| Staged OpenML Datasets | `62` | `62` | `62/62` on-disk `content_sha256` verified; `62` unique OpenML IDs/families; `0/62` train/test overlap (`oml_bitcoin_heist_temporal` Stage A has `3` train/val boundary overlaps) |

### Outcome Breakdown per Entrant (135 Scheduled Tasks Each)

![Execution Outcome Reconciliation](./figures/03_completion_vs_coverage.png)

| Entrant | Valid A | Valid B | Total Valid (`/135`) | Stage B `INVALID_ARTIFACT` (Bug) | Stage A `INVALID_ARTIFACT` (Bug) | Timeout (A / B) | Model Fail / Exit 125 | Missing Proba | Stage C+D False Leakage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `amde_v7_1_automl` | 64 | 60 | **124** | 0 | 0 | 0 / 0 | 0 | 0 | 11 |
| `autogluon_tabular` | 64 | 60 | **124** | 0 | 0 | 0 / 0 | 0 | 0 | 11 |
| `lightautoml` | 64 | 59 | **123** | 0 | 0 | 0 / 1 | 0 | 0 | 11 |
| `flaml_automl` | 63 | 60 | **123** | 0 | 0 | 0 / 0 | 1 (exit 125*) | 0 | 11 |
| `mljar_supervised` | 58 | 47 | **105** | 12 | 6 | 0 / 1 | 0 | 0 | 11 |
| `fedot_automl` | 51 | 49 | **100** | 0 | 0 | 13 / 11 | 0 | 0 | 11 |
| `h2o_automl_oss` | 50 | 36 | **86** | 24 | 13 | 1 / 0 | 0 | 0 | 11 |
| `bluecast_automl` | 44 | 33 | **77** | 0 | 0 | 12 / 17 | 18 (+1 cont.) | 0 | 11 |
| `pycaret_core` | 44 | 30 | **74** | 20 | 10 | 10 / 8 | 0 | 2 | 11 |
| `tpot2_automl` | 7 | 6 | **13** | 18 | 13 | 44 / 36 | 0 | 0 | 11 |

*\*`flaml_automl` `oml_bike_sharing_temporal` s202 hit Docker exit code `125` (`grpc: context canceled`) at exact Dec 19 daemon restart timestamp; misclassified as `MODEL_FAILURE` instead of `HARDWARE_INTERRUPT`.*

---

## 4. Formal Metric Definitions (Resolving `100%` Completion vs `91.8%` Coverage & `124 valid / 30d`)

| Displayed Label | Actual Formula & Meaning | Numerator | Denominator | Failure / Invalid Handling | Code Location |
|---|---|---|---|---|---|
| `Mean Rank` (`predictive_quality`) | Mean dataset-level ordinal rank over **30 Stage B datasets** (2 seeds averaged per dataset; lower better) | Sum of dataset ordinal ranks | `30` Stage B datasets | Failed datasets receive averaged tail ranks strictly below valid entrants | `statistics.py:666-705` |
| `Composite` (in supplied table) | **Mislabeling!** Actually `mean_score` = mean Stage B fixed-baseline skill `[-1, 1]` over valid datasets only | Sum of dataset valid skill scores | `valid_datasets` (survivor-only!) | Excluded from numerator & denominator (causes survivorship bias!) | `observatory.js:394`, `statistics.py:737-748` |
| Real `composite_score` | `0.45*PQ + 0.20*Gen + 0.15*Rel + 0.10*Rob + 0.10*CE`; **`null` for all 10 entrants** because `Gen` & `Rob` are `null` | Weighted sum | Complete 5 components required | No renormalization; `composite_status="INCOMPLETE_COMPONENTS"` | `statistics.py:938-984` |
| `p74`, `p56`, etc. | `viz_cohort_percentile` — cohort min-max relative score strictly for visualization | `v - min` | `max - min` | Valid datasets only | `statistics.py:567-587` |
| `BT Rating` | Bradley-Terry MLE Elo-scaled (`1500 + 400*log10(pi)`, Laplace `1e-4`, mean `1500`) over Stage B pairwise dataset wins | Pairwise wins (valid beats failed) | All 30 × 9 pairs | Failed entrant loses pairwise vs valid entrant; two failures tie `0.5/0.5` | `statistics.py:464-501` |
| `Completion` (`100%`) | **Stage B only!** `valid_runs / (valid_runs + entrant_failures)` | Stage B valid runs | `60` Stage B runs | Excludes infra failures (0 in Stage B); ignores Stages A, C, D | `statistics.py:759-762` |
| `Coverage` (`91.8%`) | **All 4 stages (A+B+C+D)!** `all_stage_valid_runs / 135` | Valid runs across A+B+C+D (`124` for AMDE = `64 A + 60 B`) | `135` (`1,350 / 10` scheduled) | Stage C (`8`) + Stage D (`3`) all failed false `LEAKAGE_VIOLATION` → max possible = `124/135 = 91.85%` | `statistics.py:1331-1341` |
| `124 valid / 30d` | **Mixed-scope label!** `124` all-stage valid runs concatenated with `30` Stage B valid datasets | All stages | Stage B datasets | Confusing; fixed in branch Observatory UI | `observatory.js:417` |
| `Mean Time` (`114.03s`) | Mean `host_wall_time_s` (includes container startup!) across **valid Stage B runs only** | Sum of valid wall times | `valid_runs` | **Excludes timeouts/failures** (hides `tpot2`'s `80` timeouts) | `statistics.py:646-647, 794` |

### Why Reference Standings Differed From `GC2_FINAL_LEADERBOARD.csv`

- **Supplied reference table** came from the Observatory's `predictive_quality` board (sorted by `mean_rank`): `amde_v7_1_automl` **`#3`** (`4.3833`) vs `flaml_automl` **`#4`** (`4.4000`, a razor-thin gap of `0.0167` — **one rank place across 60 dataset-ranks**).
- **`GC2_FINAL_LEADERBOARD.csv`** came from `overall_complete_automl` (sorted by `provisional_weighted_contribution` when `composite_score` is `null`): **`flaml_automl` `#3`** vs **`amde_v7_1_automl` `#4`**, and **`fedot_automl` `#5`** vs `mljar_supervised` `#6` vs `bluecast_automl` `#7`.
- **`mean_score` explains FEDOT > AMDE:** `fedot_automl` scored `0.5021` strictly on its `49` completed Stage B runs while timing out on `11 / 60` runs (pushing its `mean_rank` down to `6.350`, whereas `amde` completed `60 / 60` at `0.4692`).

---

## 5. Comprehensive Fairness, Provenance, Resource & Scheduler Audit

### 5.1 Entrant Provenance & Asymmetry Matrix

Full SBOM JSON: [`data/entrant_provenance_matrix.json`](./data/entrant_provenance_matrix.json).

| Entrant | Pinned Ver. | Python | Key Installed Stack | `X_val` Used? | Fixed Cohort Pos. | Material Fairness / Execution Issues |
|---|---|---|---|---:|---:|---|
| `amde_v7_1_automl` | `7.1.1` | `3.12` | `lgb 4.7.0, xgb 3.4.1, cb 1.2.10` | **No** (`holdout=0`) | `P10/10` | Always ran last; did not receive `X_val/y_val` |
| `autogluon_tabular` | `1.6.3` | `3.11` | **`torch` only (NO lgb/xgb/cb/fastai!)** | Yes | `P1/10` | **CRITICAL:** missing GBDTs/FastAI; `num_bag_folds=0, num_stack_levels=0` |
| `bluecast_automl` | `1.6.4` | `3.12` | `xgb 2.1.4` | No | `P9/10` | `16` XGBoost label crashes + `2` `credit_g` bracket errors + `29` timeouts |
| `fedot_automl` | `0.7.5` | `3.11` | `lgb 4.7.0, xgb 3.2.0, cb 1.2.10` | No | `P6/10` | `24` timeouts |
| `flaml_automl` | `2.8.0` | `3.12` | `lgb 4.7.0, xgb 2.1.4` | Yes | `P2/10` | `1` Docker exit `125` misclassified as `MODEL_FAILURE` |
| `h2o_automl_oss` | `3.46.0.12` | `3.11` | OpenJDK 17 (`-Xmx1536m`) | Yes | `P5/10` | **Hardcoded 1.5 GiB JVM heap** on 8 GiB tiers; `37` Referee label rejections |
| `lightautoml` | `0.4.2` | `3.11` | `lgb 4.7.0, xgb 2.1.4, cb 1.2.10, torch` | Yes | `P3/10` | Adapter restricted to `['linear_l2', 'lgb', 'lgb_tuned']` |
| `mljar_supervised` | `1.4.1` | `3.12` | `lgb 4.7.0, cb 1.2.10` | Yes (concat CV) | `P4/10` | `18` Referee label rejections |
| `pycaret_core` | `3.5.0` | `3.12` | `lgb 4.6.0` (no xgb/cb) | Yes | `P8/10` | `30` Referee label rejections + `18` timeouts + `2` missing proba + read-only log warn |
| `tpot2_automl` | `1.1.0` | `3.12` | `lgb 4.7.0, xgb 3.4.1, dask` | No | `P7/10` | `processes=False`; `80` timeouts + `31` Referee label rejections |

### 5.2 Scheduler Audit (`LEGACY_FIXED_ORDER` vs PR #36)

![Scheduler Position Audit](./figures/09_scheduler_position_audit.png)

Every single entrant occupied **one fixed position across all `135 / 135` cohorts** (`autogluon` P1, `flaml` P2, `lightautoml` P3, ..., `amde_v7_1_automl` P10). Within-stage Spearman correlations between `order_index` and `(train_time_s - budget_s)` varied by entrant (`Stage B`: `flaml` `rho=+0.543, p<0.001`; `amde` `rho=-0.255, p=0.050`; `autogluon` `rho=+0.161, p=0.219`). Note that strong negative `order_index` vs `skill_score` (`rho=-0.52` to `-0.68`) primarily reflects tier stratification (`small` datasets scheduled first, harder `medium/large` later) rather than thermal drift.

### 5.3 Resource Parity & Runtime Overhead

![Stage B Runtime Decomposition](./figures/04_runtime_and_overhead.png)

Nominal tier caps were identical across entrants (`small=60s/4g`, `medium=180s/8g`, `large=300s/8g`, `hard_wall_grace_s=60s`, `4` vCPU, `4` threads, `--network=none`, `--read-only`, `--pids-limit=256`, `--memory-swap==--memory`). However:
- `cpu_pct` was **`0.0` on `1,351 / 1,351` runs** — CPU utilization parity could **not** be empirically verified.
- `host_wall_time_s` added **`12.27s` (FLAML) to `24.69s` (LightAutoML)** cold-start overhead on top of `reported_train_time_s`, pushing `30%`–`100%` of completed Stage B runs past nominal `budget_s` (and hitting hard kill caps at `124s / 244s / 366s`).
- Valid-only `mean_train_time_s` hides timeout cost: `tpot2_automl` shows `116.64s` valid-only vs `140.28s` across all 60 attempts; `fedot_automl` shows `133.59s` valid-only vs `161.98s` all attempts.

---

## 6. Reconstructed Results & Diagnostic Sensitivity Analysis

> [!IMPORTANT]
> **Diagnostic Label-Normalized Rescore** below simply applies exact canonical string/numeric token matching (and alphabetical `LabelEncoder` mapping for TPOT2, verified `1.0000` `proba_argmax_agree` on all 31 runs) to the **exact same frozen R2 prediction blobs** from `AMDE-GC2-ULTIMATE-001` — **no retraining, no hyperparameter changes, no new executions**. It is presented strictly as **forensic sensitivity evidence** showing how severely `GC2-AUD-001` corrupted the displayed standings.

![Primary vs Diagnostic Mean Rank](./figures/01_primary_vs_diagnostic_ranks.png)

### 6.1 Stage B Side-by-Side (30 Datasets × 2 Seeds = 60 Cells)

| Entrant | Off. `#` | Off. `MR` | Off. `MR_cell` | Off. Skill (95% CI) | Off. Comp. | **Diag. `#`** | **Diag. `MR`** | **Diag. Skill (95% CI)** | **Diag. Comp.** | **FA (`0` / `-1`) Off.** | **Beyond-IID (10d, Diag)** |
|---|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---:|
| `mljar_supervised` | 5 | 4.4833 | 4.4000 | 0.4507 `[0.280, 0.619]` | 78.3% | **1** | **3.5000** | 0.4936 `[0.352, 0.625]` | **98.3%** | 0.3605 / 0.1605 | 0.2692 |
| `lightautoml` | 1 | 3.3000 | 3.5583 | 0.5328 `[0.415, 0.640]` | 98.3% | **2** | **3.6333** | 0.5328 `[0.415, 0.640]` | 98.3% | 0.5328 / 0.5328 | **0.3905** |
| `autogluon_tabular` | 2 | 3.5000 | 3.6833 | 0.5168 `[0.402, 0.630]` | 100.0% | **3** | **3.9000** | 0.5168 `[0.402, 0.630]` | 100.0% | 0.5168 / 0.5168 | 0.3509 |
| **`amde_v7_1_automl`** | **3** | **4.3833** | **4.0833** | **0.4692 `[0.327, 0.600]`** | **100.0%** | **4** | **5.0167** | **0.4692 `[0.327, 0.600]`** | **100.0%** | **0.4692 / 0.4692** | **0.2389** |
| `flaml_automl` | 4 | 4.4000 | 4.0333 | 0.5001 `[0.378, 0.618]` | 100.0% | **5** | **5.1333** | 0.5001 `[0.378, 0.618]` | 100.0% | 0.5001 / 0.5001 | 0.3134 |
| `h2o_automl_oss` | 8 | 6.7000 | 6.5833 | 0.3905 `[0.253, 0.528]` | 60.0% | **6** | **5.2333** | 0.5115 `[0.397, 0.624]` | **100.0%** | 0.2343 / -0.1657 | 0.3427 |
| `pycaret_core` | 9 | 6.9167 | 6.7500 | 0.3530 `[0.205, 0.505]` | 50.0% | **7** | **6.2000** | 0.4888 `[0.350, 0.627]` | **75.0%** | 0.1765 / -0.3235 | 0.2190 |
| `bluecast_automl` | 6 | 6.0333 | 6.8167 | 0.4931 `[0.345, 0.640]` | 55.0% | **8** | **6.6167** | 0.4931 `[0.345, 0.640]` | 55.0% | 0.3616 / 0.0950 | 0.3386 |
| `fedot_automl` | 7 | 6.3500 | 6.1583 | 0.5021 `[0.342, 0.649]` | 81.7% | **9** | **7.1833** | 0.5021 `[0.342, 0.649]` | 81.7% | 0.4184 / 0.2517 | 0.2390 |
| `tpot2_automl` | 10 | 8.9333 | 8.9333 | 0.3525 `[0.143, 0.582]` | 10.0% | **10** | **8.5833** | 0.4947 `[0.325, 0.663]` | **40.0%** | 0.0470 / -0.8197 | 0.2598 |

![Stage B Skill with 95% CI](./figures/02_stage_b_skill_with_ci.png)

### 6.2 Category, Per-Dataset & Stage A Screening Results

![Category Heatmap](./figures/05_category_heatmap.png)

![Per-Dataset Heatmap](./figures/06_per_dataset_heatmap.png)

- **Stage A Screening (32 datasets × 2 seeds, official recorded):** `autogluon_tabular` `#1` (`MR=3.16`, `0.6713`), `mljar_supervised` `#2` (`3.69`, `0.6697`), `flaml_automl` `#3` (`3.81`, `0.6570`), `lightautoml` `#4` (`4.81`, `0.6393`), **`amde_v7_1_automl` `#5` (`5.08`, `0.5736`)**.
- **Leave-One-Dataset-Out Sensitivity (dropping `oml_eucalyptus_temporal`, 29 datasets, diagnostic rescore):** `mljar_supervised` `0.5337`, `lightautoml` `0.5312`, `autogluon_tabular` `0.5296`, `h2o_automl_oss` `0.5245`, `flaml_automl` `0.5219`, `amde_v7_1_automl` `0.5117`.
- **Top-6 Common-Case (`19/30` Stage B datasets, official recorded):** `lightautoml` `0.5472`, `autogluon` `0.5237`, `flaml` `0.5037`, `mljar` `0.4864`, `fedot` `0.4667`, `amde` `0.4568`.

---

## 7. Statistical Qualification & Ranking Stability

![Ranking Sensitivity](./figures/07_ranking_sensitivity.png)

![Bootstrap Rank Stability](./figures/08_bootstrap_rank_stability.png)

### Paired Dataset-Level Comparisons (30 Independent Dataset Families, 20,000 Sign-Flip Reps + Holm-Bonferroni)

| Comparison | `n` | Mean Skill Diff | 95% Boot CI | W / L | Sign-Flip `p` | Holm `p_adj` | Wilcoxon `p` |
|---|---:|---:|---|---:|---:|---:|---:|
| *Official:* `lightautoml` vs `autogluon_tabular` | 30 | `+0.0159` | `[-0.0073, +0.0496]` | 16 / 13 | 0.4070 | 0.8141 | 0.2748 |
| *Official:* `lightautoml` vs `amde_v7_1_automl` | 30 | `+0.0635` | `[+0.0001, +0.1680]` | 20 / 10 | 0.1090 | 0.3271 | 0.0699 |
| *Official:* `lightautoml` vs `flaml_automl` | 30 | `+0.0327` | `[+0.0002, +0.0852]` | 21 / 9 | 0.0781 | 0.3124 | 0.0197 |
| *Official:* `flaml_automl` vs `amde_v7_1_automl` | 30 | `+0.0309` | `[-0.0078, +0.0870]` | 15 / 15 | 0.3472 | — | 0.8394 |
| *Diagnostic:* `mljar_supervised` vs `lightautoml` | 30 | `-0.0392` | `[-0.1285, +0.0108]` | 14 / 16 | 0.6688 | 1.0000 | 0.6263 |
| *Diagnostic:* `mljar_supervised` vs `autogluon_tabular` | 30 | `-0.0233` | `[-0.0820, +0.0097]` | 16 / 14 | 0.8300 | 1.0000 | 0.5838 |
| *Diagnostic:* `mljar_supervised` vs `amde_v7_1_automl` | 30 | `+0.0244` | `[+0.0018, +0.0566]` | **22 / 8** | 0.0465 | 0.2327 | **0.0020** |
| *Diagnostic:* `mljar_supervised` vs `flaml_automl` | 30 | `-0.0065` | `[-0.0463, +0.0164]` | **24 / 6** | 0.9999 | 1.0000 | **0.0010** |
| *Diagnostic:* `mljar_supervised` vs `fedot_automl` | 25 | `+0.0272` | `[+0.0130, +0.0418]` | 20 / 5 | 0.0018 | **0.0129** | 0.0013 |

*Note on `n=30` power:* Under Holm-9 correction, `30 × 2` has `< 45%` power for moderate effects (`d_z <= 0.50`). Overlapping CIs are **not** significance tests. Note also the difference between **`amde_v7_1_automl` vs `flaml_automl`**: on official recorded Stage B, `amde` leads `MR_ds` by `-0.0167` (`4.3833` vs `4.4000`), while `flaml` leads `MR_cell` (`4.0333` vs `4.0833`), `BT_cell` (`1627.5` vs `1623.2`), `mean_score` (`0.5001` vs `0.4692`), `Beyond-IID` (`0.3134` vs `0.2389`), and `overall_complete_automl` (`#3` vs `#4`).

---

## 8. Discussion: Where AMDE V7.1.1 Performed Well vs. Weakly

- **Strengths Observed:** `100%` Stage A+B reliability (`124/124` valid, zero crashes, zero timeouts, zero `INVALID_ARTIFACT` rejections); competitive on IID regression (`0.4425`, tied within `0.008` of top 8 complete entrants); modest peak RSS (`697.2 MiB` avg vs `1,502.6 MiB` LightAutoML and `1,189.8 MiB` AutoGluon); wins over FLAML on `oml_blood_transfusion` (`0.4715` vs `0.3465`, `+0.1250`).
- **Clear Weaknesses Observed:** Severe multiclass log-loss weakness on **`oml_pendigits`** (`0.5878` skill, log-loss `0.766–1.132` vs `0.980–0.990` / log-loss `0.022–0.045` for every other valid entrant — **~25× worse log-loss**) and **`oml_eucalyptus_temporal`** (`-0.7629` skill, log-loss `-3.73 / -2.39` vs LightAutoML `+0.5788`), dragging AMDE's beyond-IID average down to `0.2389` (vs LightAutoML `0.3905`, AutoGluon `0.3509`, H2O `0.3427`, FLAML `0.3134`). In Stage A screening, AMDE placed `#5` (`0.5736` vs `0.6713` AutoGluon).
- **What This Experiment Cannot Establish:** Because `GC2-AUD-001`..`GC2-AUD-005` invalidate fairness and Stage C/D coverage, `AMDE-GC2-ULTIMATE-001` cannot establish any valid championship placement for AMDE or any competitor — and must never be cited as proving global, universal, or third-party-certified superiority.

---

## 9. Defect Register & Remediation Summary

Complete machine-readable register: [`data/defect_register.json`](./data/defect_register.json).

- **Fixed on branch `audit/gc2-forensic-qualification-20261221` (with regression tests):** `GC2-AUD-001` (`statistics.py`, `adapters.py`), `GC2-AUD-002` (Referee Stage C/D reuse check in `remote_referee.py`), `GC2-AUD-005` (`derive_split_kind()` in `adaptive.py`), `GC2-AUD-006` (`leakage_audit_passed` propagation in `index.mjs` + belt-and-suspenders `statistics.py` check), `GC2-AUD-007` (`gc2_final_report.py`, `observatory.js`, `index.mjs` `COMPLETED_PENDING_FINALIZATION`), `GC2-AUD-012` (`multiple_comparisons.py` `<= alpha`).
- **Pre-existing fix inherited from PR #36 (`e0ae1ec`):** `GC2-AUD-004` (`2.2.0-neutral-balanced-latin` scheduler).
- **Open items requiring Protocol `2.1.0` (`AMDE-GC2-ULTIMATE-002`):** `GC2-AUD-002` (implement 8 deterministic Stage C perturbations), `GC2-AUD-003` (rebuild AutoGluon `[lightgbm,xgboost,catboost]` + H2O un-capped JVM images; `2.0.0` Dockerfiles were preserved unmodified so `image_manifest.json` remains consistent with built `2.0.0` digests), `GC2-AUD-008` (`X_val` parity), `GC2-AUD-009` (Docker exit `125` classification), `GC2-AUD-010` (cgroup `cpu_pct` telemetry), `GC2-AUD-011` (BlueCast input contract). See [`AMDE_GC2_NEXT_CAMPAIGN_PROTOCOL_2_1_0.md`](./AMDE_GC2_NEXT_CAMPAIGN_PROTOCOL_2_1_0.md).

---

## 10. Limitations & Conflict-of-Interest Disclosure

- **Conflict of Interest:** `amde_v7_1_automl` is developed by the same project (`lntangu/AMDE-Autonomous-ML-Discovery-Engine`) that designed, operated, and audited GC2. All unfavorable findings against AMDE (including dropping from `#3` to `#4`, `oml_pendigits` 25× worse log-loss, Stage A `#5`, and `NO-GO` blocking of the published leaderboard) are reported verbatim without suppression.
- **Project-Operated, Not External Certification:** Clean-room replay verifies internal arithmetic reproducibility from sanitized exports only; **independent external third-party replication (`G13`) has NOT been performed**.
- **Public OpenML Suites:** All 62 datasets derive from public OpenML tasks (`PUBLIC_OPENML_NOT_SECRET_EVALUATOR_GATED`); labels were evaluator-gated at runtime (`y_test_absent_verified=True`), not cryptographically secret from upstream OpenML URLs.
- **Hardware Scope:** Single Windows/WSL2 laptop (`i7-8850H`, 6 vCPU, 11 GiB RAM) running CPU-only serial gVisor containers. Results do not generalize to multi-GPU or large-RAM enterprise hardware.

---

## 11. Reproducibility Appendix

All sanitized artifacts live in [`./data/`](./data/) and checksums in [`./SHA256SUMS_AUDIT_PACKAGE.txt`](./SHA256SUMS_AUDIT_PACKAGE.txt). Zero tokens, credentials, private URLs, or host filesystem paths are included.

```bash
cd reports/gc2_forensic_audit_20261221
python reproduce_gc2_audit.py --out /tmp/gc2_repro.json --verify-against data/expected_outputs.json
python generate_charts.py --results-json /tmp/gc2_repro.json --summary-json data/campaign_summary.json --out-dir /tmp/gc2_figs
```

Expected verification output: `CLEAN_ROOM_VERIFY: match=True sha256=e161c9299419d261a11bf250f2b992aeefa730ddb1e413b0775a92f4a467919e`.
