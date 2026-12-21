# AIM ULTRA — Canonical Foundation & Post-Foundation Status

**Updated:** 2026-12-21 (UTC+07:00)  
**Active Integration Branch:** `research/aim-ultra-completion` (branched from `research/vcfe-blind-v2` @ `b9c30ffe08c2a2ffa49c4a95a053f97ce132a011`)  
**Worktree:** `C:\Users\Admin\Downloads\amde-aim-ultra`  
**Protected Baselines (Unchanged):**
- Tag `v7.1.1`: object `4ea46e661f33b83a02b93173a3447ea8b40d80e6` → commit `7b033ec7e48f44dcb48f5de8e227ae3a91621c46`
- Foundation anchor: `faed1e5f21bc83f25b0afb052294bf8426e57f55`
- Foundation baseline: `c15799816f0808e89601b77815e00ce51bf8a5e8`
- Foundation HEAD: `879f98456914bb691ff4028d29f43d28d5db3e2c` (also VCFE v1 historical evidence, untouched)
- VCFE v2 frozen branch: `research/vcfe-blind-v2` @ `b9c30ffe08c2a2ffa49c4a95a053f97ce132a011` (untouched; erratum recorded separately in `docs/research/VCFE_V2_ERRATUM_20261220.md`)
- AIM V3 reference (read-only): `94ea47f358a4e8f5418e688e8411693da19919e4`
- Dirty original repo (untouched): `05cda2582ca30300db63b6abd3bb2dc3739e3219` (`25` dirty status lines)
- Planning workspace (read-only): `aim_ultra_architecture_plan` @ `05cda2582ca30300db63b6abd3bb2dc3739e3219`

**Current Status:** Foundation **G0–G11 PASS** (CI green 4/4). VCFE v1 **G16–G19 COMPLETE (`G17 = FAIL`, archived read-only)**. VCFE v2 **G20–G24 PASS**, **G25 `CONDITIONAL PASS`** (valid reproducible synthesis & strong improvement over v1 on multi-cause/proper-scoring, **negative/not-supported** vs strong hybrid rule baselines `static_rule_probes`/`dynamic_rule_probes`). **M0 (`b412eed`), M0.1 (`ae6b4d6`, `331acc4`), M1 (`8e71825`), M1.1 (`f32df06`), Phase A–D (`eeda039`), Phase D VCFE v3 Iterations #2 (`1283a17`, Draft PR `#40`) & #3 (`953a941`, Draft PR `#41`), and Phase D VCFE v3 Iteration #4 (`research/vcfe-v3-dev-iteration-4`, verdict `VERIFIED WITH LIMITATIONS`: 100% OS-process IPC w/ HMAC capability tokens, genuine healthy controls w/o `reached_target` shortcut, formal `AMBIG::*` NI equivalence, exact 49×48 NI-aware Bayes loss, sequential calibration, 4-way disjoint splits + single-shot internal holdout `fc_ni=0/36`, `brier 0.3017–0.3364`, `ECA 0.6111–0.6736` vs dynamic rules `0.5000`) complete pending review. Phases E–H & `Q-10` external replication NOT yet started.**

## 0. Progress Estimates (Weighted Engineering Estimates — Not Probabilities)

- **Foundation WBS (narrow frozen G0–G9 checklist + G11 CI):** `100%` (historical frozen baseline)
- **Foundation Completion (strict engineering rubric):** **`89.54%`** `[81.31%, 94.86%]` *(pre-M1: `86.30%`; delta `+3.24` pts from `F-03` `0.90→0.95`, `F-06` `0.80→0.92`, `F-10` `0.80→0.92`)*
- **Functional AIM ULTRA Product Completion:** **`33.82%`** `[26.07%, 41.38%]` *(pre-M1: `30.57%`; delta `+3.25` pts from `P-1.2` `0.90→0.95`, `P-1.3` `0.45→0.90`, `P-2.3` `0.25→0.45`; binary-only conservative floor intuition: `~18–22%`)*
- **Qualification / Readiness Completion:** **`21.60%`** `[18.04%, 24.46%]` *(pre-M1: `19.20%`; delta `+2.40` pts from `Q-01` `0.78→0.92`, `Q-06` `0.05→0.15`)*
- **Mandatory Post-M6 Condition:** Repeat **full-system Track B qualification** under enforced Linux cgroup v2 `memory.max = 2147483648` bytes *after* M6 integrates real local AMF/Strategic Reasoner (M5 core result alone is insufficient).
- **Mandatory Stable-Release Blocker:** `Q-10` external independent replication (`PENDING_EXTERNAL` — outside primary authoring host, OS user, and model-subagent environment).

## 0.1 M0, M0.1 & M1 Deliverables (`research/aim-ultra-completion`)

| Phase | Deliverable | Path | Evidence |
|---|---|---|---|
| M0 | CI branch + Python 3.14 matrix | `.github/workflows/aim-ultra-foundation.yml` | Added `research/aim-ultra-completion` trigger & Python `'3.14'` |
| M0 | Dated VCFE v2 erratum | `docs/research/VCFE_V2_ERRATUM_20261220.md` | Documents `b8bc3a3` vs `01c71f7` discrepancy & null vault metadata without altering frozen files |
| M0 | G24 phase profile | `docs/aim-ultra/G24_PHASE_PROFILE.json` | Dev end-to-end `140.42s` (`0.35%` unexplained). **Profiling clarifications:** (1) ledger sub-timers (`read_rows_unlocked_s`, `sha256_file_s`, `atomic_write_both_store_and_anchor_s`) **overlap** and must NOT be summed as exclusive phases; (2) the `~33.94s` difference (`eval_compute_and_stats_s = 59.5341s` minus `method_wall_sum_s = 25.5983s`) is **not yet independently attributed** and remains an unresolved profiling target. |
| M0 | Track B cgroup v2 probe & report | `scripts/aim_ultra/probe_cgroup_v2.py`, `docs/aim-ultra/CGROUP_V2_CAPABILITY_CHECK.md` | WSL2 Ubuntu **`CAPABLE_VERIFIED`** (`memory.max=2147483648`, `memory.swap.max=0`, `bwrap 0.11.1`); Kaggle `NOT_CHECKED_NO_SESSION` |
| M0.1 | Separate research manifest (Option 1) | `manifests/research/RESEARCH_MANIFEST_POLICY.json`, `manifests/research/SHA256SUMS_AIM_ULTRA.txt`, `scripts/aim_ultra/verify_research_manifest.py`, `tests/aim_ultra/test_research_manifest.py` | Root `SHA256SUMS.txt` byte-identical (`aedc09d1...`, `1,274/1,274`); research `4,797/4,797`; `overlap=0`, `missing=0`, `extra=0`; CI run `50700224506`: **`6/6 success`**. Unmodified `AMDE CI` `test_manifest_covers_all_git_tracked_files` classified `EXPECTED_CONTRACT_CONFLICT` (NOT green). |
| M1 | Synchronous SQLite WAL ledger | `src/amde/aim_ultra/ledger_wal.py`, `scripts/aim_ultra/bench_wal_ledger.py`, `docs/aim-ultra/M1_WAL_BENCHMARK_{WIN,LINUX}.json` | `WAL + synchronous=FULL + BEGIN IMMEDIATE`, persistent thread-local conn, idempotency conflict rejection, `fast_head()` vs streaming audit, multi-proc & crash-kill tests, JSONL export/replay parity. Win NTFS `50k` = `96.67s` (`1.93 ms` mean, `50k/1k=1.075`); WSL2 ext4 `50k` = `7.95s` (`0.158 ms` mean, `50k/1k=0.944`). |
| M1 | Content-addressed cache (CAS) | `src/amde/aim_ultra/cas_cache.py` | Full provenance `CacheKey`, SHA-256 verification, quarantine recovery, symlink/traversal guards, `BLIND_HOLDOUT` zero-read/write refusal, `requires_independent_verification=True`. |
| M1 | Resource profiles & 6-metric accounting | `src/amde/aim_ultra/resource_v2.py` | `HOST_2GIB_CGROUP` / `DEV_WORKSTATION` / `KAGGLE_DUAL_T4` (non-pooled `gpu_0`/`gpu_1`, BF16 disabled on `sm_75`), honest `SOFTWARE_SELF_CAP_ONLY` on Windows, thread oversubscription guard. |
| M1 | Failure Atlas | `src/amde/aim_ultra/failure_atlas.py` | Typed negative-evidence SQLite WAL store rejecting success statuses, optional `WalEventLedger` linkage. |
| M1 | Custody metadata validation | `src/amde/aim_ultra/data.py` | `validate_custody_metadata`, `verify_custody_receipt`, `seal(..., require_custody_metadata=True)`; historical `null` receipts honestly classified `HISTORICAL_NULL_METADATA` (frozen VCFE v2 receipt untouched). |
| M1.1 | Targeted integrity hardening | `ledger_wal.py`, `cas_cache.py`, `resource_v2.py`, `failure_atlas.py`, `data.py`, `tests/aim_ultra/test_m1_1_hardening.py` | Commit `f32df06`; CI run `50705298474` `6/6 success` (`90 passed, 1 skipped` each); AMDE CI `50705298403` `EXPECTED_CONTRACT_CONFLICT` only. |
| Phase A | Forensic closure of M1.1 (`f32df06`) | `docs/aim-ultra/M1_1_FORENSIC_CLOSURE.md` + 5 targeted fixes | Closed `FA-01` (Atlas SQL index column tamper), `FA-02` (forged `DatasetFingerprint` & non-string receipt scalars), `FA-03` (`cgroup_source` & override guard), `FA-04` (dangling symlink, conflict orphan blob, `max_entries` LRU), `FA-05` (`_closed`, `ts`, `export_jsonl` snapshot & anchor symlink). |
| Phase B | Master blueprint & canonical inventory | `MASTER_FEATURE_INVENTORY.{json,md}`, `AIM_ULTRA_MASTER_ARCHITECTURE.md`, `KAGGLE_INTEGRATION_RUNBOOK.md` | 45 unique capabilities reconciled across V6/V7.1.1/AIM-V3/Foundation/VCFE v1-v3/AMF/SECS/Multi-Model/Kaggle/UI/Governance; 13 Mermaid architecture/lifecycle diagrams; contradictions explicitly logged. |
| Phase C | Kaggle Cloud integration foundation (optional) | `src/amde/aim_ultra/providers/{__init__,base,kaggle}.py`, `tests/aim_ultra/test_kaggle_provider.py` | Zero hard deps; presence-only auth check; slug/flag injection guards; `is_private=True`/`enable_internet=False` defaults; opt-in `allow_mutation=True` & double-gated competition submit; separate `gpu_0`/`gpu_1` `allow_bf16=False` on `sm_75`; 8/8 mocked tests pass. Live session NOT yet executed. |
| Phase D | VCFE v3 design & dev-only slice | `docs/research/VCFE_V3_DESIGN_AND_PREREGISTRATION_DRAFT.md`, `src/amde/aim_ultra/vcfe_v3/`, `tests/aim_ultra/test_vcfe_v3.py`, `docs/research/VCFE_V3_DEV_EXPLORATORY_REPORT.json` | 6 distinct dev mechanisms (holdout hard-blocked pre-freeze), posterior-free rule baselines, VoD 2-step lookahead & EC2; `0` unnecessary post-`y2` probes vs `14` (v2 frozen). `DEV_EXPLORATORY_ONLY` — NOT blind holdout proof. |
| Phase D #2 | VCFE v3 Iteration #2 (`research/vcfe-v3-dev-iteration-2`) | `vcfe_v3/{benchmark,calibration,engine,eval}.py`, `scripts/aim_ultra/run_vcfe_v3_dev_iter2.py`, `VCFE_V3_DEV_ITERATION_2_{PREREGISTRATION_DRAFT.md,REPORT.json,REPORT.md}` | **CONDITIONAL** (no WBS inflation): FIX-001 (`13,188` exhaustive NI checks, `MI=0.0`), FIX-002 (conditional `false_conf_ni_rate`, `null` denominators), FIX-003 (disjoint `4101–4103` → `3001/5201/5202` + 6-fold LOMO). Proper scoring improved (`brier 1.0956→0.9457`, `multi 0.1296→0.4630`), **negative ECA vs rule baselines (`0.3056–0.3492` vs `0.4563`) under fixed `tau_abstain=0.55`**. Holdout still hard-blocked. |
| Phase D #3 | VCFE v3 Iteration #3 (`research/vcfe-v3-dev-iteration-3`) | `vcfe_v3/{isolation_ipc,_candidate_worker,priors,calibration_v2,decision,engine_v2}.py`, `tests/aim_ultra/test_vcfe_v3_iter3.py`, `scripts/aim_ultra/run_vcfe_v3_dev_iter3.py`, `VCFE_V3_DEV_ITERATION_3_{PREREGISTRATION_DRAFT.md,REPORT.json,REPORT.md}` | **CONDITIONAL** (no WBS inflation): FIX-004 (subprocess JSON-lines IPC, 10-vector hostile test PASS; honest non-VM scope), FIX-005 (hierarchical prior; high `TV=0.1604` sensitivity `0.75/0.25` vs `0.50/0.50`), FIX-006 (3-way disjoint `576/336/336`, `brier 1.0995→0.8459`, `multi 0.1667→0.4444`; `132/324` zero-support L2 & `696/972` L3 backoff; LOMO `0.4940→0.4583`), FIX-007 (`sel_risk` `ECA 0.5179`, `loss 0.5289` vs `dynamic_rule_probes` `0.4524`, `0.5687`, **but `fc_ni=9/48 (18.75%)`** at `conf=0.978263` from canonical `gt|twin` matching pair-interaction + `72/336` faulty `reached_target=True` short-circuit). Holdout hard-blocked. |
| Phase D #4 | VCFE v3 Iteration #4 (`research/vcfe-v3-dev-iteration-4`) | `vcfe_v3/{ipc_v4,_worker_v4,benchmark_v4,decision_v4,calibration_v4,eval_v4}.py`, `tests/aim_ultra/test_vcfe_v3_iter4.py`, `scripts/aim_ultra/run_vcfe_v3_dev_iter4.py`, `VCFE_V3_DEV_ITERATION_4_{PROTOCOL_FREEZE.md,FREEZE_MANIFEST.json,EVAL_REPORT.json,FINAL_HOLDOUT_REPORT.json,REPORT.md}` | **VERIFIED WITH LIMITATIONS** (no WBS inflation): 100% fresh OS-process IPC (`vcfe-ipc-4.0.0`, HMAC-SHA256 tokens, `req_id`, watchdog, stderr cap), genuine healthy controls (`12/seed`, no `reached_target` shortcut, fixed dead discrepancy flags), single-cause `AMBIG::*` NI (`13,188` checks, `ONE_OF!=BOTH`), exact 49×48 NI-aware Bayes loss (`2,352` pairs), sequential trajectory fit (`coarse_pooling_insufficient=True`, `max_tv=1.0`), 4-way disjoint `576/288/288/288` + frozen single-shot holdout (`freeze=809e1f4c...`): **`fc_ni=0/36`** across all V4 models (vs `3/36` legacy/rules), `brier 0.3017–0.3364`, `loss 0.3402–0.3663`, `ECA 0.6111–0.6736` (vs `0.5000` dynamic rules); honest limitations: `h_sp=0.3333` on `seq_*_ni_bayes`, LOMO `0.6007` (`fc_ni=3/36` in heavy-tail fold), `G=6` CI width, non-VM IPC, NOT `Q-10`. |

## 1. Gate Summary (G0–G25)

| Gate | Status | Commit | Key Evidence |
|---|---|---|---|
| G0–G9 — AIM ULTRA Foundation | **PASS** (100% frozen Foundation WBS) | `c157998` | Local `31/1` skip; V7.1.1 `33/33`; Round-3 read-only reviewer **PASS** |
| G10 — Remote CI baseline | **PASS** *(2 CI defects recorded)* | `c157998` | Run `50499081190`: 4/4 `failure` (`30/2`); symlink guard PASSED on Ubuntu + Windows |
| G11 — Close 2 LOW findings + CI fixes | **PASS** | `820898d` | Run `50499610226`: **4/4 `success`** (`36 passed, 1 skipped`) |
| G12–G15 — VCFE v1 Pilot | **PASS (G15 audit later completed as G17 = FAIL)** | `e77b823`..`879f984` | CI `50500693073`: 4/4 `success` (`44/1` skip). Archived untouched (`docs/research/vcfe_evidence/`). |
| G16 — VCFE v1 Forensic Revalidation | **PASS** | `7c7d136` | `docs/research/VCFE_V1_FORENSIC_AUDIT.md` (hash/chronology/code identity verified; ephemeral store caveat recorded) |
| G17 — VCFE v1 Independent Audit | **FAIL** *(completed; attempt 1 `403`, attempt 2 `fdf9df0a`)* | `037fd86` | `3 CRITICAL`, `12 HIGH`, `6 MEDIUM`, `6 LOW` — invalidated v1 causal/NI/metric claims |
| G18 — VCFE v1 Statistical & Metric Audit | **PASS** | `7c7d136` | Caught missing priors (`m=6` vs `8`), H4/H5 endpoint mismatches, `macro_f1`/`brier`/`IG/cost` bugs |
| G19 — VCFE v1 Scientific Adjudication | **PASS** | `037fd86` | `docs/research/VCFE_V1_SCIENTIFIC_ADJUDICATION.md` (v1 classified as informative pilot with defects) |
| G20 — VCFE v2 Research & Selection | **PASS** | `b69e633` | Exact 46-hypothesis GDE + adaptive greedy EIG + proper scoring (`docs/research/VCFE_V2_BENCHMARK_DESIGN.md`) |
| G21 — VCFE v2 Benchmark & Preregistration | **PASS (FROZEN)** | `37bfdb1` | `docs/research/VCFE_V2_PREREGISTRATION.md` (SHA-256 `1b11ad171ee90d76aeaa43ca8a5dc0831b830d220023256e78c97ed5b0fb72a6`) |
| G22 — VCFE v2 Implementation & Dev Verification | **PASS** | `c4d0558`..`01c71f7` | `src/amde/aim_ultra/vcfe_v2/`, `tests/aim_ultra/test_vcfe_v2.py` (`7+1` tests), `dev` oracle `96/96` |
| G23 — VCFE v2 Pre-Holdout Audit (3 Rounds) | **PASS (`GO`)** | `37bfdb1` | R1 `fffaeeec` **FAIL** (`c4d0558`) → R2 `f0cf06ff` **FAIL** (`4ff31e1`) → R3 `f4d0fa5d` **PASS** (`b8bc3a3`, `0` C/H/M; `MI(blk;is_ni)=0.0`) |
| G24 — VCFE v2 Single-Shot Blind Holdout | **PASS** | `01c71f7` + evidence commit | `448/448` valid (`0` excluded), `0` errors, **`4,480/4,480 VERIFIED_OFFLINE_MATCH`**, `4,487/4,487` LF-only `SHA256SUMS.txt`, `peak_rss=94.312 MiB` (`windows_peak_wset`), canceled `task-617` preserved in `vcfe_v2_evidence_aborted_20261220/` |
| G25 — VCFE v2 Post-Holdout Scientific Audit | **CONDITIONAL PASS** | evidence commit | `f7024fcc` verified custody/crypto/replay/stats verbatim; narrowed claims & flagged hybrid baseline sharing, 17-formula diversity, and myopic EIG starvation |

- **Foundation Progress:** **100% / 100%** (frozen WBS G0–G9 + remote CI green after G11).
- **Total AIM ULTRA Product Progress:** Separate / **NOT COMPLETE** (next high-value work: non-myopic/multi-step probe planning fixing EIG starvation vs `dynamic_rule_probes`, truly distinct nonlinear/noisy fault mechanisms, real LLM-weight AMF optimization, DSE/Challenger, AMDE V8 integration).

## 2. VCFE v2 Blind Holdout Summary (`docs/research/vcfe_v2_evidence/`, `G = 28` family instances / `17` formulas, `N = 448`)

| Method | Role | ECA | Multi Exact | Macro-F1 | Abst F1 | False Conf | Brier Proper | LogLoss | ECEa | Risk@MaxCov (Cov) | Probes | Unnec |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_prior` (`R=5`) | Baseline | 0.1366 | 0.0000 | 0.1063 | 0.0000 | 0.0000 | 0.7986 | 3.5122 | 0.0304 | 0.8634 (1.000) | 0.00 | 0.000 |
| `majority_prior` | Baseline | 0.1875 | 0.0000 | 0.0727 | 0.0000 | 0.0000 | 0.8000 | 3.5111 | 0.0708 | 0.8125 (1.000) | 0.00 | 0.000 |
| `symptom_heuristic` | Baseline | 0.2545 | 0.0000 | 0.1225 | 0.0000 | 0.0000 | 0.8706 | 3.5542 | 0.3196 | 0.7455 (1.000) | 0.00 | 0.000 |
| `static_rule_probes` *(GDE-backed)* | Baseline | 0.7701 | 0.6607 | 0.6677 | 0.5714 | 0.0000 | 0.2190 | 0.6811 | 0.1076 | 0.0617 (0.688) | 3.04 | 0.000 |
| **`dynamic_rule_probes` *(GDE-backed)*** | **Strong Baseline** | **0.8058** | 0.6607 | 0.7146 | **0.6222** | 0.0000 | **0.1873** | **0.6064** | 0.1318 | 0.0586 (0.723) | **2.61** | 0.000 |
| `vcfe_v1_frozen` | Frozen Prior | 0.7455 | 0.1607 | 0.5737 | 0.5926 | 0.0223 | 0.3584 | 2.2961 | 0.1565 | 0.1175 (0.703) | 2.61 | N/A |
| `vcfe_v2_gde_rand` (`R=5`) | Ablation | 0.6473 | 0.3357 | 0.6608 | 0.4148 | 0.0000 | 0.3065 | 0.8775 | 0.0733 | 0.0000 (0.522) | 3.29 | 0.061 |
| `vcfe_v2_gde_no_abstain` | Ablation | 0.6830 | 0.8393 | 0.7067 | 0.0000 | 0.0000 | 0.2392 | 0.7271 | 0.0908 | 0.3170 (1.000) | 2.95 | 0.085 |
| `vcfe_v2_gde_no_multi` | Ablation | 0.7879 | 0.0000 | 0.5256 | 0.7000 | 0.1049 | 0.3304 | 2.0616 | 0.1772 | 0.1366 (0.768) | 2.63 | 0.000 |
| **`vcfe_v2_gde_eig`** | **Candidate** | 0.7634 | **0.8393** | **0.7681** | 0.5138 | **0.0000** | 0.2392 | 0.7271 | 0.1274 | **0.0000** (0.638) | 2.95 | 0.085 |
| `oracle_upper_bound` | Upper bound | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0866 | 0.0625 | 0.0000 (0.875) | 0.00 | 0.000 |

### Confirmatory Hypotheses (`m = 8`, Holm-Bonferroni, 100k MC sign-flip, 10k family bootstrap)
- **CONFIRMED (6/8):** `H1a` vs `random_prior` (`+0.6268`, `p_holm=8e-5`), `H1b` vs `majority_prior` (`+0.5759`, `p_holm=8e-5`), `H1c` vs `symptom_heuristic` (`+0.5089`, `p_holm=8e-5`), `H2` vs `no_multi` on `multi_exact` (`+0.8393`, `p_holm=8e-5`), `H3` vs `gde_rand` (`+0.1161`, `p_holm=8e-5`), `H4` vs `no_abstain` on `abst_f1` (`+0.5215`, `p_holm=8e-5`).
- **NOT SUPPORTED (2/8):** `H1d` vs `static_rule_probes` (`-0.0067`, `[-0.0313, +0.0179]`, `p_holm=0.7233`); `H1e` vs `dynamic_rule_probes` (`-0.0424`, `[-0.0759, -0.0112]`, `p_holm=0.0547`).

## 3. Next Concrete Action

Design a **vcfe-v3** research spike strictly on `dev` targeting the exact G25 bottleneck: **replace myopic 1-step Shannon EIG over 45 subsets + `0.96` confirmation probes with a hybrid/expected-value-of-diagnosis acquisition policy (`immediate stop at y2=True` + calibrated multi-cause exploration)** benchmarked against **posterior-free** rule baselines AND `dynamic_rule_probes`, over genuinely unseen *fault mechanisms* (not just 17 smooth low-dim objective formulas) under a fresh preregistration — keeping both `vcfe_evidence/` (`v1`) and `vcfe_v2_evidence/` (`v2`) permanently immutable.
