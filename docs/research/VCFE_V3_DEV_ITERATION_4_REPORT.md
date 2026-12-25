# VCFE v3 Iteration #4 — Forensic Completion, Evidence & Freeze Report

**Status:** **`PHASE D ITERATION 4 VERIFIED WITH LIMITATIONS`** *(NOT `COMPLETE` for the entire AIM ULTRA platform; subsequent Phases E–H and `Q-10` external replication remain separate roadmap work.)*  
**Date:** 2026-12-21  
**Baseline Commit:** `953a941c77b3521e8698f11862f97e5970a9ceaa` (`research/vcfe-v3-dev-iteration-3`; Draft PR `#41`)  
**Working Branch:** `research/vcfe-v3-dev-iteration-4`  
**Versions:** Generator `vcfe-v3-dev-iter4-4.0.0` · Calibration `vcfe-v3-calib-iter4-4.0.0` · Prior `vcfe-v3-hier-prior-4.0.0` · IPC `vcfe-ipc-4.0.0` · Uniform Budget `B = 4`  
**Freeze Manifest:** `docs/research/VCFE_V3_DEV_ITERATION_4_FREEZE_MANIFEST.json` — SHA-256 `809e1f4c4bc668f12c6c2960c30f60c109dce56f06a6bfbb929acd2c2341d61d`  
**Model Digest:** `97bbe8da077a97dcb9c9d5317d86d711df5eee4626dc27eaa13c69bba1d556b5`  
**Eval Report:** `docs/research/VCFE_V3_DEV_ITERATION_4_EVAL_REPORT.json`  
**Single-Shot Final Holdout Report:** `docs/research/VCFE_V3_DEV_ITERATION_4_FINAL_HOLDOUT_REPORT.json`  
**Execution:** Windows 11, Python `3.14.7`, NumPy `2.5.5`, `max_workers=6` independent single-threaded OS subprocesses, `2,448.469s` total wall time, **`0` failures/timeouts** across all evaluated subprocess episodes.

---

## 1. Conclusive Diagnosis of the `AMDE CI` Failure (§3)

- **Runs inspected:** `AMDE CI` push `50730968205` (completed `failure`) and pull_request `50730995705` (completed `failure`); `AIM ULTRA Foundation` `50730995807` (`6/6 success`, `119 passed, 1 skipped` each).
- **Exact root cause:** Parsed full `50730968205` failed log (`1,813` lines across all `10` OS/Python jobs — `INTEGRATION_GATE total=15 failed=0`, `UNIT_GATE tests=672 failures=1 errors=0` on every job; `run_full_test_suite.py` only prints the tail of `unit.log`, cutting off the header inside the large list diff). Reproduced locally via `python -m unittest tests.unit.test_manifest_completeness -v`:
  - **Sole failing test:** `tests.unit.test_manifest_completeness.ManifestCompletenessTests.test_manifest_covers_all_git_tracked_files` (`tests/unit/test_manifest_completeness.py:120`).
  - **Assertion:** `AssertionError: Tracked files missing from SHA256SUMS.txt: [...]` listing research-branch files under `docs/research/`, `manifests/research/`, `scripts/aim_ultra/`, `src/amde/aim_ultra/`, and `tests/aim_ultra/`.
  - All other 5 tests in `test_manifest_completeness.py` pass (`test_verify_manifest_script_returns_zero` → `1,274/1,274`).
- **Resolution & honest classification:** Under the **Option 1 immutable release contract** (§14: root V7.1.1 `SHA256SUMS.txt` must remain byte-identical, and protected tests/workflows must not be altered or weakened), this conflict is **inherently structural on any research branch**. Zero files in the release contract were modified; `AMDE CI` MUST remain classified **`FAILURE — EXPECTED_CONTRACT_CONFLICT`** (NOT green!).

---

## 2. Forensic Closure Status Table (`FIX-004` through `FIX-010`)

| Item | Previous Defect | Root-Cause Fix & Regression Protection | Status |
|---|---|---|---|
| **FIX-004** — Process Boundary & Tokens | `_make_proxy(auth)` closures captured `PrivilegedCaseAuthority`; deterministic tokens recoverable from public fields; missing `req_id`/`protocol_version`/watchdog timer. | Removed proxy closures from ALL Iteration #4 paths: `run_candidate_episode_ipc()` runs **every** strategy in a fresh OS subprocess (`shell=False`, scrubbed env, temp `cwd`, `PYTHONPATH=src/`, `vcfe-ipc-4.0.0`, monotonic unique `req_id`, HMAC-SHA256 CSPRNG `case_token` checked via `hmac.compare_digest`, chunked 64 KiB stderr drain, `threading.Timer` wall-clock watchdog, non-zero exit fail-closed). Verified by 10-vector hostile test + timeout + 128 KiB stderr crash test. **Scope caveat:** OS-process memory/IPC isolation, NOT VM/gVisor syscall sandboxing. | **VERIFIED WITH LIMITATIONS** |
| **FIX-005** — Healthy/Faulty Semantics | No healthy controls existed; `base["reached_target"]=True` short-circuited `72/216` single-fault cases to `NO_FAULT` (`0.99`). | Added `12` genuinely healthy (`NO_FAULT`) controls per seed (`96` worlds/seed; exact `MI(blocked_set; category)=0.0`). Removed blind `reached_target` short-circuit from **all** strategies in `_worker_v4.py`. Also fixed dead diagnostic flags (`backend_discrepancy_detected`, `eval_discrepancy_detected`, `shift_detected`) in `BlindCaseHandleV4.execute_intervention()` (which previously called `_simulate_mechanism_v3` *after* removing the fault from `rem_causes`!). | **VERIFIED** |
| **FIX-006** — Non-Identifiability Semantics | Canonical NI state activated `gt | twin` (2 causes), causing `pair_interaction` to emit `9/48 (18.75%)` NI false confidence at `conf=0.978263`. | Replaced with explicit `AMBIG::A|B` (`ONE_OF(A,B)`) equivalence classes (`48` hypotheses total) simulated from a symmetric **single-cause** representative. Exhaustive `12 × 1,099 = 13,188` twin checks PASS; `ONE_OF(A,B) != BOTH(A,B)` verified `12/12`; probe-resolution vs persistent-ambiguity tests PASS. Achieved **`0/36 (0.0000)`** NI false confidence across ALL V4 models on both `EVAL` and untouched `FINAL_HOLDOUT`. | **VERIFIED** |
| **FIX-007** — NI-Aware Cost-Consistent Loss | `expected_commit_loss()` ignored `P(NI | obs)` and `loss_wrong_ni_commit`. | Implemented exact 49-action × 48-state `expected_decision_losses_v4()` in pure `decision_v4.py` matching `realized_decision_loss_v4()` identically. Exhaustively verified across all **`2,352`** pure pairs + dense random distribution (`<= 1e-12`). | **VERIFIED** |
| **FIX-008** — Sequential Trajectory Likelihoods | Single-step baseline probes pooled coarsely on `(action, hit, rem_bucket, base_ctx, mech)`. | Trained `SequentialModelV4` on **real `B=4` sequential trajectories** (`576` worlds × `4` = `9,216` transitions). `audit_coarse_pooling_sufficiency()` proved **`coarse_pooling_insufficient=True` (`max_tv=1.0`, `426/753` pairs > `0.10`)**. Separated `structurally_impossible` (`162`) from `unobserved_reachable` (`459`), `exact_l3_low_support_backoff` (`173`), and `seq_l4_low_support_backoff` (`849`). | **VERIFIED WITH LIMITATIONS** *(L4 backoff trade-off)* |
| **FIX-009** — Calibration & Prior Methodology | No probability calibration or 4th untouched final holdout; ambiguous prior rationale. | Strict 4-way disjoint seeds (`FIT` `7101..7106`, `DECISION_CAL` `8101..8103`, `EVAL` `9101..9103`, `FINAL_HOLDOUT` `10101..10103`), compile-time asserted. Added temperature scaling (`T*=0.9`, NLL `0.764013 → 0.762512` on `DECISION_CAL` only), threshold calibration (`tau_sel=0.65 FEASIBLE`, `tau_cov70=0.55 FEASIBLE`), prior sensitivity across 3 presets, and `model_sha256` covering 100% of serialized tables. | **VERIFIED WITH LIMITATIONS** *(prior sensitivity & coarse reliability in `[0.4, 0.6]`)* |
| **FIX-010** — Statistical Validity & Reporting | Missing healthy specificity/sensitivity, NI ambiguity F1, reliability bins, seed-cluster CIs, failure counts. | `eval_v4.py` reports full denominators (`n_worlds`, `n_families`, `n_seeds`), `healthy_specificity`/`fp_rate`, `fault_sensitivity`/`fn_rate`, `ni_exact_accuracy`, `ni_safe_abstain_rate`, `ni_ambiguity_f1`, `ambig_on_multi_error_count`, `reliability_bins`, `eca_cluster_ci95`, `loss_cluster_ci95`, `eca_seed_cluster_ci95`, `budget_utilization_mean`, `mean_wall_seconds`, and `n_failures_or_timeouts`. | **VERIFIED** *(coarse `G=6` CI width disclosed)* |
| **§11 Single-Shot Final Holdout** | Not previously executed on a frozen protocol. | Source+config+model+`T*`+`tau` frozen into `VCFE_V3_DEV_ITERATION_4_FREEZE_MANIFEST.json` (`809e1f4c...`) **before** single-shot execution of `FINAL_HOLDOUT_SEEDS_V4` (`288` untouched worlds). **Legacy `split="holdout"` remains hard-blocked.** | **VERIFIED WITH LIMITATIONS** *(internal 6-formula fresh-seed holdout; NOT `Q-10` external)* |

---

## 3. Disjoint Evaluation (`EVAL_SEEDS_V4`, `n = 288`) & Single-Shot Final Holdout (`FINAL_HOLDOUT_SEEDS_V4`, `n = 288`)

### A. Single-Shot Frozen Final Holdout (`10101..10103`, `G = 6` families, `MI = 0.0` on all 3 checks, `0` failures, `0` unnec post-`y2`)

| Method | ECA `[Fam 95% CI]` `[Seed 95% CI]` | `h_sp` | `f_sn` | Single | Multi | `ni_ex` | `fc_ni` (`cnt/36`) | Brier | LogLoss | ECE | Loss | Probes / Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posterior_free_static_rules` | `0.3785 [0.3194,0.4375] [0.375,0.3854]` | `0.6667` | `0.3611` | `0.2840` | `0.1111` | `0.0000` | `0.0833 (3/36)` | `null` | `null` | `null` | `0.6975` | `3.587 / 4.176` |
| `posterior_free_dynamic_rules` | `0.5000 [0.4618,0.5347] [0.500,0.500]` | `0.6667` | `0.5000` | `0.4444` | `0.2778` | `0.0000` | `0.0833 (3/36)` | `null` | `null` | `null` | `0.6142` | `3.264 / 3.374` |
| `dynamic_rule_probes` | `0.5000 [0.4618,0.5347] [0.500,0.500]` | `0.6667` | `0.5000` | `0.4444` | `0.2778` | `0.0000` | `0.0833 (3/36)` | `0.8631` | `6.0431` | `0.3038` | `0.6142` | `3.264 / 3.374` |
| `vcfe_v2_gde_eig_frozen` | `0.5000 [0.3160,0.6806] [0.500,0.500]` | `0.6667` | `0.4167` | `0.4012` | `0.4074` | `0.0000` | `0.0833 (3/36)` | `0.8061` | `5.9459` | `0.2234` | `0.5551` | `3.285 / 3.243` |
| `v4_seq_vod_ni_bayes` *(primary frozen)* | `0.6111 [0.5035,0.7118] [0.6042,0.6146]` | `0.3333` | `0.5675` | `0.5432` | `0.7407` | `0.4167` | **`0.0000 (0/36)`** | `0.3364` | `0.6901` | `0.1913` | `0.3574` | `3.490 / 3.044` |
| `v4_seq_vod_temp_scaled_ni_bayes` (`T*=0.9`) | `0.6424 [0.5694,0.7118] [0.6354,0.6458]` | `0.5000` | `0.5794` | `0.5617` | `0.7407` | `0.4167` | **`0.0000 (0/36)`** | `0.3363` | `0.6793` | `0.1618` | `0.3663` | `3.490 / 3.044` |
| `v4_seq_vod_fixed055` (`tau=0.55, T*=0.9`) | **`0.6736 [0.6285,0.7153] [0.6667,0.6771]`** | `0.5000` | **`0.6984`** | **`0.6173`** | `0.7407` | **`0.9167`** | **`0.0000 (0/36)`** | `0.3363` | `0.6793` | **`0.1306`** | `0.3517` | `3.490 / 3.044` |
| `v4_seq_vod_sel_risk` (`tau=0.65, T*=0.9`) | `0.6111 [0.5035,0.7118] [0.6042,0.6146]` | `0.3333` | `0.5675` | `0.5432` | `0.7407` | `0.4167` | **`0.0000 (0/36)`** | `0.3363` | `0.6793` | `0.1931` | **`0.3402`** | `3.490 / 3.044` |
| `v4_seq_ec2_ni_bayes` | `0.6146 [0.5035,0.7222] [0.5938,0.6250]` | `0.3333` | `0.5714` | `0.5247` | `0.8148` | `0.4167` | **`0.0000 (0/36)`** | `0.3201` | `0.6774` | `0.1804` | `0.3518` | `3.295 / 2.962` |
| `v4_seq_eig_ni_bayes` | `0.6181 [0.5139,0.7222] [0.5938,0.6354]` | `0.3333` | `0.5754` | `0.4938` | **`0.9259`** | `0.4167` | **`0.0000 (0/36)`** | **`0.3017`** | **`0.6375`** | `0.1790` | `0.3612` | **`3.219`** / `3.182` |

### B. Key `EVAL` Ablations & Honest Negative Findings
- **Coarse vs Exact vs Sequential Likelihood (`EVAL`, `n = 288`):**
  - `v4_coarse_vod_ni_bayes`: `ECA 0.6632`, `h_sp 0.6667`, `brier 0.4576`, `ll 1.1560`, `loss 0.4047`
  - `v4_exact_vod_ni_bayes`: `ECA 0.6319`, `h_sp 0.3333`, `brier 0.3602`, `ll 0.7698`, `loss 0.3472`
  - `v4_seq_vod_ni_bayes`: `ECA 0.6215`, `h_sp 0.3333`, `brier 0.3363`, `ll 0.7175`, `loss 0.3543`
  - Sequential likelihoods slash proper-scoring error (`brier 0.4576 → 0.3363`, `ll 1.1560 → 0.7175`) and decision loss (`0.4047 → 0.3472–0.3543`), while `coarse` retains higher `h_sp` (`0.6667` vs `0.3333`) due to `849/2,231` low-support L4 backoffs.
- **No-Abstain Upper Bound (`EVAL`):** `v4_seq_vod_no_abstain` achieves `ECA 0.7778`, `h_sp 1.0000`, `m 0.9815`, `ni_ex 1.0000`, `fc_ni 0.0000` (proving `NO_FAULT` and `AMBIG::*` posteriors rank #1 correctly, even when Bayes cost rejects marginal confidence `< 0.55–0.65`!).
- **6-Fold LOMO Pooled (`EVAL`, zero target-mechanism exposure):** `ECA 0.6007 [0.5139, 0.6944]`, `h_sp 0.5000`, `multi 0.7778`, `brier 0.4468`, `loss 0.4089`, **`fc_ni 0.0833 (3/36)`** — all `3` NI false-confidence cases occurred in the `v3_dev_heavy_tail_outlier` fold (`fc_ni=0.5000`); the other 5 folds had `0.0000`.
- **Reliability Bins (`v4_seq_eig` on `FINAL_HOLDOUT`):** Well-calibrated at high confidence (`[0.8,0.9]: n=43, acc=93.0%`; `[0.9,1.0]: n=112, acc=100.0%`), **overconfident** in `[0.4,0.6]` (`[0.4,0.5]: n=57, mean_conf=0.486, acc=5.3%`; `[0.5,0.6]: n=67, mean_conf=0.548, acc=26.9%`).
- **Prior & Cost Sensitivity (`EVAL`):** `equal_category_v4` lifts `h_sp` to `1.0000` (`ECA 0.6493`, `brier 0.4260`); `conservative_multi_v4` achieves `ECA 0.6597`, `brier 0.3231`, `loss 0.3367`. Setting `loss_abstain_ident=0.65` lifts `h_sp` to `1.0000` (`ECA 0.7431`, `ECE 0.0817`, `fc_ni 0.0000`).
- **Acquisition comparison:** On untouched `FINAL_HOLDOUT`, `v4_seq_eig_ni_bayes` slightly outperformed primary `v4_seq_vod_ni_bayes` on `ECA` (`0.6181` vs `0.6111`), `multi_exact` (`0.9259` vs `0.7407`), and `brier` (`0.3017` vs `0.3364`), while `v4_seq_vod_sel_risk` achieved the lowest holdout `loss` (`0.3402`). Reported honestly with zero post-hoc winner switching.

---

## 4. Remaining Limitations & Explicit Closure Verdict

- **Not `Q-10` external replication** (`PENDING_EXTERNAL` remains a stable-release blocker).
- **Same 6 mechanism formulas in `FINAL_HOLDOUT`** (fresh disjoint seeds `10101..10103`; unseen mechanism generalization is estimated via 6-fold LOMO, `ECA 0.6007`).
- **Subprocess IPC != VM/gVisor sandbox** (`syscall_isolation = NOT_AVAILABLE_SUBPROCESS_ONLY`).
- **Coarse `G = 6` family cluster CIs** (overlapping at the lower tail between `dynamic_rule_probes` and `v4_seq_*_ni_bayes`, non-overlapping for `v4_seq_vod_fixed055` and `v4_seq_vod_temp_scaled_ni_bayes`).
- **`AMDE CI` remains `FAILURE` solely on `test_manifest_covers_all_git_tracked_files`** (`EXPECTED_CONTRACT_CONFLICT` preserving frozen V7.1.1 root `SHA256SUMS.txt`).
- **Phase D / VCFE v3 Iteration 4 Verdict:** **`VERIFIED WITH LIMITATIONS`** — ready to publish once to existing Draft PR `#41` (no merge, no release, Phases E–H remain separate future work).
