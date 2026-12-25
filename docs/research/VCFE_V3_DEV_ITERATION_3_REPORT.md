# AIM ULTRA — VCFE v3 Dev Iteration #3 Report

**Status:** **`DEV_EXPLORATORY_ONLY — NOT FROZEN — NO BLIND HOLDOUT — NO SUPERIORITY CLAIM`**  
**Overall Verdict:** **`PHASE D ITERATION 3 CONDITIONAL`**  
**Date:** 2026-12-21  
**Baseline Commit:** `1283a17ef70d05793742065e60107fd6d07eea12` (`research/vcfe-v3-dev-iteration-2`; Draft PR `#40` preserved untouched)  
**Working Branch:** `research/vcfe-v3-dev-iteration-3`  
**Machine-Readable Report:** `docs/research/VCFE_V3_DEV_ITERATION_3_REPORT.json`  
**Preregistration Draft:** `docs/research/VCFE_V3_DEV_ITERATION_3_PREREGISTRATION_DRAFT.md` (`DRAFT — NOT FROZEN`)  
**Versions:** Generator `vcfe-v3-dev-iter2-2.0.0` · Prior `vcfe-v3-hier-prior-1.0.0` · Calibration `vcfe-v3-calib-iter3-2.0.0` · Uniform Budget `B = 4`  
**Runtime:** Windows 11 (`Windows-11-10.0.26300-SP0`), Python `3.14.7`, NumPy `2.5.5`, single-threaded CPU, `785.547s` wall (`run_vcfe_v3_dev_iter3.py`, pure deterministic leaf memoization + exact likelihood-vector caching).

---

## 1. Executive Decision (`CONDITIONAL`)

All four structural engineering fixes (`FIX-004`, `FIX-005`, `FIX-006`, `FIX-007`) are implemented and verified with automated tests and disjoint experiments. However, **Iteration #3 is NOT freeze-ready** for preregistration or blind holdout because empirical evaluation exposed three real scientific defects/limitations alongside genuine proper-scoring and multi-cause gains:

| Fix | Structural Engineering | Empirical / Scientific Outcome | Status |
|---|---|---|---|
| **FIX-004** — Privileged-State Isolation | Separate `PrivilegedCaseAuthority`, zero-reference `CandidateSessionProxy`, separate-process JSON-lines IPC (`shell=False`, scrubbed env, isolated tempdir `cwd`, `MAX_IPC_MESSAGE_BYTES=262,144`, forbidden-key wire guard). Clean & hostile 10-vector subprocess tests PASS (`9/9` malformed/exhausted/cross-case rejections, `0` leaked specs/handles/env/cwd). | **Honest boundary:** real OS-process memory/IPC isolation against Python introspection; NOT VM/gVisor syscall isolation against native exploits on bare Windows. | **PASS** *(scoped)* |
| **FIX-005** — Hierarchical Single/Multi Prior | Exact `P(S) = P(category) * P(S | category)` (`p_single + p_multi = 1.0`, normalized within categories). Invalid priors fail closed. | Strong prior sensitivity revealed: `equal_category` (`0.50/0.50`) yields `ECA 0.5446, multi 0.7917, loss 0.4689` vs `benchmark_prevalence` (`0.75/0.25`) `ECA 0.4940, multi 0.4444, loss 0.5373` (`TV = 0.1604`). | **PASS** *(high sensitivity)* |
| **FIX-006** — Action-Conditioned Calibration | Strict 3-way disjoint split (`FIT` 576 / `DECISION_CAL` 336 / `EVAL` 336), hierarchical L1→L2→L3 empirical-Bayes shrinkage, explicit support counts, `pair_interaction` vs `independent_noisy_or` ablation, 6-fold LOMO. | `brier_proper` improved `1.0995 → 0.8459` (`-0.2536`), `log_loss` `6.6167 → 4.5679` (`-2.0488`), `multi_exact` `0.1667 → 0.4444` (`+0.2777`). **Negative findings:** `132/324` zero-support L2 cells (`54` structurally impossible `(hit=1, rb=2)` + `78` unobserved reachable) & `696/972` low-support L3 backoffs; `pair_interaction` introduced `9/48 = 18.75%` NI false confidence; LOMO pooled `vod_cost_bayes` dropped `0.4940 → 0.4583` (near `dynamic_rule_probes = 0.4524`). | **CONDITIONAL** |
| **FIX-007** — Independent Decision-Cost Calibration | Transparent `DecisionCostModel`, thresholds calibrated strictly on `DECISION_CAL_SEEDS_V3` (`tau_selective_risk=0.35 [feasible=False]`, `tau_cov70=0.35 [feasible=True]`). | `vcfe_v3_ac_vod_sel_risk` reached `ECA 0.5179` (`loss 0.5289`) vs `dynamic_rule_probes` `0.4524` (`loss 0.5687`), **but** `fc_ni = 0.1875` (`9/48` vs `0/48`) violated `max_fc_ni=0.05` across **every** `tau ∈ [0.10, 0.90]`! Overlapping 6-family cluster CIs prevent any superiority claim. | **CONDITIONAL** |

---

## 2. Three-Way Disjoint Seed Partitions & Calibration Support

- **`FIT_SEEDS_V3`:** `(4101..4108)` — `576` identifiable cases, `5,184` single-step probes (NI excluded).
- **`DECISION_CAL_SEEDS_V3`:** `(6101..6104)` — `336` cases (includes `48` NI cases).
- **`EVAL_SEEDS_V3_ITER3`:** `(3001, 5201, 5202, 5203)` — `336` cases (`216` single, `72` multi, `48` NI; `MI(blocked_set; is_ni) = 0.0`, `MI(len(allowed); is_ni) = 0.0`).
- **Frozen Model Digests:**
  - `pair_interaction_corrected`: `98577ef89979043f80c288716ecfc106f61f1a7b4491028724f38ffeb99e1aaf`
  - `independent_noisy_or`: `af59e07307ebb426b41f599c27cdfd39943a3b9bbb708165b749fe192cc3e65a`
- **Support Accounting (`support_summary`):**
  - L2 `(mech, action, hit, rem_bucket)`: `324` total cells; **`132` zero-support pooled to L1** (`54` structurally impossible `(hit=1, rem_bucket=2)` for 1–2-cause faults + `78` genuinely unobserved reachable cells).
  - L3 `(mech, action, hit, rem_bucket, base_ctx)`: `972` total cells; `276` well-supported (`n >= 5`); **`696` low-support backed off to L2**.
- **Subprocess IPC Smoke Check:** `worker_exit_code=0`, `malformed_requests_rejected=0`, `ipc_messages_sent=3`, `ipc_messages_received=2`.

---

## 3. Primary Evaluation Matrix (`EVAL_SEEDS_V3_ITER3`, `n = 336`, `B = 4`)

All posterior-based methods report 6-family cluster bootstrap 95% CIs (`2,000` resamples — coarse resolution since `G = 6`). Posterior-free baselines correctly report `null` for `brier_proper` and `log_loss`.

| Method | ECA `[95% CI]` | Single | Multi | `fc_ni` (`cnt/48`) | Abst F1 | Brier | LogLoss | Exp Loss `[95% CI]` | Probes / Cost | Unnec Post-`y2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posterior_free_static_rules` | `0.3363 [0.3036, 0.3690]` | `0.2546` | `0.1389` | `0.0000 (0/48)` | `0.4873` | `null` | `null` | `0.6967 [0.6636, 0.7365]` | `2.762 / 3.2232` | `0` |
| `posterior_free_dynamic_rules` | `0.4524 [0.4256, 0.4851]` | `0.4259` | `0.1667` | `0.0000 (0/48)` | `0.5581` | `null` | `null` | `0.5687 [0.5460, 0.5890]` | `2.399 / 2.3747` | `0` |
| `dynamic_rule_probes` | `0.4524 [0.4256, 0.4851]` | `0.4259` | `0.1667` | `0.0000 (0/48)` | `0.5581` | `1.0995` | `6.6167` | `0.5687 [0.5460, 0.5890]` | `2.399 / 2.3747` | `0` |
| `vcfe_v2_gde_eig_frozen` | `0.4077 [0.2738, 0.5357]` | `0.3704` | `0.1250` | `0.0000 (0/48)` | `0.5275` | `1.1015` | `6.7376` | `0.6544 [0.6191, 0.6890]` | `2.646 / 2.3908` | `71` |
| `vcfe_v3_vod_lookahead` *(uncal)* | `0.4077 [0.2738, 0.5357]` | `0.3704` | `0.1250` | `0.0000 (0/48)` | `0.5275` | `1.0964` | `6.5223` | `0.5891 [0.5635, 0.6159]` | `2.455 / 2.1414` | `0` |
| `vcfe_v3_ac_eig_fixed055` | `0.4643 [0.3244, 0.6012]` | `0.4028` | `0.4167` | `0.1875 (9/48)` | `0.4643` | **`0.7879`** | **`3.9912`** | `0.5373 [0.4359, 0.6411]` | `2.295 / 2.1619` | `0` |
| `vcfe_v3_ac_ec2_fixed055` | `0.4613 [0.3244, 0.5952]` | `0.4028` | `0.4028` | `0.1875 (9/48)` | `0.4727` | `0.8757` | `4.6055` | `0.5479 [0.5005, 0.6001]` | `2.476 / 2.1577` | `0` |
| `vcfe_v3_ac_vod_noisyor_fixed055` | `0.4256 [0.2976, 0.5476]` | `0.4028` | `0.1111` | `0.0000 (0/48)` | **`0.5714`** | `1.0172` | `5.0561` | `0.5894 [0.5474, 0.6492]` | `2.360 / 2.0622` | `0` |
| `vcfe_v3_ac_vod_no_immediate_stop` | `0.4911 [0.3780, 0.6042]` | `0.4213` | `0.4861` | `0.1875 (9/48)` | `0.5032` | `0.8495` | `4.5741` | `0.5868 [0.5489, 0.6330]` | `2.750 / 2.3702` | `56` |
| `vcfe_v3_ac_vod_fixed055` | `0.4940 [0.3810, 0.6071]` | `0.4398` | `0.4444` | `0.1875 (9/48)` | `0.5065` | `0.8459` | `4.5679` | `0.5373 [0.4989, 0.5779]` | `2.583 / 2.2396` | `0` |
| `vcfe_v3_ac_vod_cost_bayes` | `0.4940 [0.3810, 0.6071]` | `0.4398` | `0.4444` | `0.1875 (9/48)` | `0.5065` | `0.8459` | `4.5679` | `0.5373 [0.4989, 0.5779]` | `2.583 / 2.2396` | `0` |
| `vcfe_v3_ac_vod_sel_risk` (`tau=0.35`)* | `0.5179 [0.4107, 0.6161]` | `0.4630` | `0.4861` | `0.1875 (9/48)` | `0.5379` | `0.8459` | `4.5679` | **`0.5289 [0.4994, 0.5656]`** | `2.583 / 2.2396` | `0` |
| `vcfe_v3_ac_vod_cov70` (`tau=0.35`) | `0.5179 [0.4107, 0.6161]` | `0.4630` | `0.4861` | `0.1875 (9/48)` | `0.5379` | `0.8459` | `4.5679` | **`0.5289 [0.4994, 0.5656]`** | `2.583 / 2.2396` | `0` |
| `vcfe_v3_ac_vod_no_abstain` | `0.4673 [0.4226, 0.5060]` | `0.5231` | `0.6111` | `1.0000 (48/48)` | `null` | `0.8459` | `4.5679` | `0.7370 [0.6873, 0.7988]` | `2.583 / 2.2396` | `0` |
| `oracle_upper_bound` | `1.0000 [1.0000, 1.0000]` | `1.0000` | `1.0000` | `0.0000 (0/48)` | `1.0000` | `0.0000` | `0.0000` | `0.0000 [0.0000, 0.0000]` | `0.000 / 0.0000` | `0` |

*\*`tau_selective_risk=0.35` was **`feasible=False`** on `DECISION_CAL_SEEDS_V3` (`min fc_ni = 0.2083 > 0.05` across `tau ∈ [0.10, 0.90]`), falling back to minimum decision loss.*

---

## 4. Three Root-Cause Scientific Findings (Critical for Iteration #4)

### Finding 1 — Why `pair_interaction` Caused `9/48 (18.75%)` NI False Confidence (`conf = 0.978263`)
Isolated multi-cause ablation (`n = 72`):
- `independent_noisy_or`: `multi_exact = 0.1111`, `brier = 1.3766`, `log_loss = 4.9058`, **`fc_ni = 0/48 (0.0000)`**.
- `pair_interaction_corrected`: `multi_exact = 0.4444` (`+0.3333`), `brier = 0.7834`, `log_loss = 3.0699`, **`fc_ni = 9/48 (0.1875)`**.

Every single one of the `9` false-confidence NI cases had the exact same prediction **`('RESOURCE_BUDGET_LIMIT', 'STATE_MEMORY_INTERFERENCE')`** with **`confidence = 0.978263`**, spanning `bounded_barrier` (`3`), `periodic_drift` (`2`), `coupled_saddle` (`2`), `stochastic_grad` (`1`), and `sparse_block_stiff` (`1`). Because `_canonical_ni_active_state(spec)` generates NI worlds by activating **`gt | twin`** (both causes simultaneously), the canonical NI baseline *literally matches* the empirical 2-cause pair-feature signature of `('RESOURCE_BUDGET_LIMIT', 'STATE_MEMORY_INTERFERENCE')`! Pairwise observational equivalence between Twin A and Twin B still holds (`MI = 0.0`), yet the *union* 2-cause hypothesis steals `97.8%` probability mass.

### Finding 2 — `72/336` Faulty Single-Cause Eval Cases Short-Circuited to `NO_FAULT`
`72` out of `216` (`33.3%`) single-cause faulty cases in `EVAL_SEEDS_V3_ITER3` had `baseline_obs["reached_target"] == True` (`heavy_tail_outlier: 17`, `coupled_saddle: 16`, `stochastic_grad: 15`, `sparse_block_stiff: 15`, `periodic_drift: 9`). Because `engine_v2.py` (line 139) returns `("NO_FAULT",)` immediately when `base["reached_target"]` is `True`, all methods forfeit those `72` cases (capping `single_exact <= 0.6667` and `ECA <= 0.7857`). *(A bug in the initial `cost_sensitivity` script loop also dropped `NO_FAULT` short-circuits via `apply_decision_rule`; fixed in `run_vcfe_v3_dev_iter3.py` and recomputed with exact `0.000000` parity against `vcfe_v3_ac_vod_cost_bayes = 0.537277`.)*

### Finding 3 — Prior Sensitivity, Cost Sensitivity, & LOMO Transfer Gap
- **Hierarchical Prior Sensitivity (`vcfe_v3_ac_vod_cost_bayes`):**
  - `sens_pmulti_0.1000` (`p_multi=0.10`): `ECA 0.5089`, `single 0.4630`, `multi 0.4444`, `loss 0.5339`, `TV 0.0770`, `top1_agree 0.9792`
  - `conservative_multi` (`p_multi=0.15`): `ECA 0.4940`, `single 0.4398`, `multi 0.4444`, `loss 0.5408`, `TV 0.0479`, `top1_agree 0.9940`
  - `benchmark_prevalence` (`p_multi=0.25`): `ECA 0.4940`, `single 0.4398`, `multi 0.4444`, `loss 0.5373`, `TV 0.0000`, `top1_agree 1.0000`
  - `equal_category` (`p_multi=0.50`): `ECA 0.5446`, `single 0.4028`, `multi 0.7917`, `loss 0.4689`, `TV 0.1604`, `top1_agree 0.8899`
  - `legacy_v2_unnormalized` (`p_multi=0.6875`): `ECA 0.4643`, `single 0.2778`, `multi 0.7917`, `loss 0.5083`, `TV 0.2235`, `top1_agree 0.8095`
  - *(Note: `benchmark_prevalence` is strictly NOT a real-world deployment prior.)*
- **Decision-Cost Sensitivity (`loss_abstain_ident`, fixed `eval_vod_posts`, `NO_FAULT` preserved):**
  - `0.25`: `ECA 0.4464`, `abst_n 123`, `abst_f1 0.4561`, `fc_ni 0.1875`, `loss 0.5071`
  - `0.45`: `ECA 0.4940`, `abst_n 106`, `abst_f1 0.5065`, `fc_ni 0.1875`, `loss 0.5373` *(exact parity with `vcfe_v3_ac_vod_cost_bayes`)*
  - `0.65`: `ECA 0.5089`, `abst_n 101`, `abst_f1 0.5235`, `fc_ni 0.1875`, `loss 0.5675`
  - `0.85`: `ECA 0.4851`, `abst_n 39`, `abst_f1 0.3448`, `fc_ni 0.6875`, `loss 0.6861`
- **6-Fold LOMO Pooled (`n = 336`, zero target-mechanism exposure):**
  - `eig`: `ECA 0.4643`, `multi 0.4167`, `fc_ni 0.1875`, `brier 0.8404`, `loss 0.5980`
  - `vod_cost_bayes`: `ECA 0.4583`, `multi 0.4444`, `fc_ni 0.1875`, `brier 0.8806`, `loss 0.5691` *(down from `0.4940` in-distribution)*
  - `ec2`: `ECA 0.4524`, `multi 0.4167`, `fc_ni 0.1875`, `brier 0.9025`, `loss 0.5920`
  - Hardest mechanisms (`vcfe_v3_ac_vod_cost_bayes` in-dist → LOMO): `bounded_barrier` (`0.3036 → 0.2321`), `periodic_drift` (`0.2857 → 0.2321`). Strongest: `stochastic_grad` (`0.6429 → 0.6071`), `sparse_block_stiff` (`0.6250 → 0.6429`), `coupled_saddle` (`0.6071 → 0.6071`).

---

## 5. Recommended Next Work (Iteration #4 — Still Dev-Only)

1. Redesign the non-identifiable case generator (or explicitly add an abstention/NI structural state) so `gt | twin` does not spuriously create a high-confidence 2-cause pair match.
2. Remove the blind `if base["reached_target"]: return ("NO_FAULT",)` short-circuit when backend/evaluator/shift faults can spoof target attainment.
3. Expand `FIT_SEEDS_V3` or adopt structured partial pooling across actions to shrink the `78` unobserved reachable L2 cells and `696` L3 backoffs.
4. Keep `Q-10` (`PENDING_EXTERNAL`), Kaggle live qualification, and Phase E blocked until VCFE v3 passes a fresh pre-holdout audit with `G >= 20` genuinely distinct mechanisms.
