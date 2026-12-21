# VCFE v3 — Dev Iteration #2 Engineering & Scientific Report

**Status:** **`DEV_EXPLORATORY_ONLY` — NOT FROZEN, NOT BLIND HOLDOUT, NO SUPERIORITY CLAIM**  
**Decision:** **`PHASE D ITERATION 2 CONDITIONAL`** *(FIX-001, FIX-002, and FIX-003 closed with reproducible evidence; NOT ready to freeze for blind holdout because calibrated V3 loses on overall ECA to rule baselines under fixed `tau_abstain=0.55` and shows partial-only LOMO transfer.)*  
**Date:** 2026-12-21  
**Baseline Commit:** `eeda039140c222030b77bc8c1f5f169db0e443a2` (`research/aim-ultra-completion`, untouched)  
**Working Branch:** `research/vcfe-v3-dev-iteration-2`  
**Generator Version:** `vcfe-v3-dev-iter2-2.0.0` · **Calibration Version:** `vcfe-v3-calib-1.0.0`  
**Machine-Readable Report:** [`VCFE_V3_DEV_ITERATION_2_REPORT.json`](VCFE_V3_DEV_ITERATION_2_REPORT.json)  
**Reproducible Runner:** [`scripts/aim_ultra/run_vcfe_v3_dev_iter2.py`](../../scripts/aim_ultra/run_vcfe_v3_dev_iter2.py)  
**Preregistration Draft:** [`VCFE_V3_DEV_ITERATION_2_PREREGISTRATION_DRAFT.md`](VCFE_V3_DEV_ITERATION_2_PREREGISTRATION_DRAFT.md)

---

## 1. Closure of FIX-001, FIX-002, and FIX-003

- **FIX-001 (True Non-Identifiability & Observation-Channel Integrity):**
  - Replaced asymmetric `alias_baseline_override` with symmetric `_canonical_ni_active_state(spec) = frozenset(sorted(gt | twin))` inside both `BlindCaseHandleV3.__init__()` and `execute_intervention()` with `reveal_backend=reveal_eval=reveal_shift=False` and common random-number stream `obj.seed + 7919`.
  - Added exact balanced decoy masking across all 84 cases per seed (`54` single, `18` multi, `12` NI; `len(allowed)=7` uniformly): **`MI(blocked_set; is_ni) = 0.0`**, **`MI(len(allowed); is_ni) = 0.0`** (verified per seed and pooled over 252 cases).
  - Alternated both twin directions evenly across mechanisms (`3× BE`, `3× EV`, `3× RS`, `3× RBL`).
  - Added defensive `copy.deepcopy` on `baseline_obs` and `execute_intervention()` returns, clean `__repr__`, and label-free error messages.
  - **Exhaustive equivalence proof (seed `3001`):** all `12/12` NI cases passed uncached baseline + all 7 uncached single-action checks + **all `1,099` permitted action sequences up to `B=4` (`13,188` exhaustive sequence checks)** across all 11 public fields (`initial_loss`, `final_loss`, `steps_executed`, `oscillation_count`, `diverged`, `reached_target`, `eval_discrepancy_detected`, `backend_discrepancy_detected`, `shift_detected`, `incremental_positive`, `cost`).
- **FIX-002 (Explicit Metric Denominators & Subgroup Reporting):**
  - Added `false_conf_count` (explicitly defined as *all* non-abstaining predictions on NI cases), `false_conf_above_tau_count` (`conf >= 0.55`), `false_conf_overall_rate`, `false_conf_ni_rate`, `non_identifiable_case_count`, `non_abstaining_ni_count`, `abstention_precision/recall/f1`, `brier_n`, `log_loss_n`, `ece_top1`, `by_category`, `by_mechanism`, `by_twin_pair`, and family-cluster bootstrap 95% CIs (`B=2,000`, `G=6` families — coarse resolution disclosed).
  - Undefined denominators emit `null` (never `0.0`); posterior-free methods emit `null` for `brier_proper`, `log_loss`, and `ece_top1`.
  - Adversarial tests verified exact `0/12`, `1/12` (distinguishing `< tau_high`), `12/12` (`false_conf_ni_rate=1.0` vs `false_conf_overall_rate=0.1429`), and `0`-NI (`null`) cases.
  - Original `docs/research/VCFE_V3_DEV_EXPLORATORY_REPORT.json` (`ea9a6bf989be418f654eb47c4297dfdc034335649dff8e1318678f5ea60fb7d3`) left untouched.
- **FIX-003 (Mechanism-Aware Disjoint Bayesian Calibration):**
  - Added `src/amde/aim_ultra/vcfe_v3/calibration.py` implementing frozen `CalibratedModelV3` with joint belief `P(m, S)` initialized uniformly over latent mechanisms (zero hidden family identity exposed at inference time), noisy-OR 5-bit baseline likelihoods, and Laplace-smoothed (`alpha=1.0`) 4-outcome causal probe likelihoods.
  - Strictly disjoint splits: `CALIBRATION_SEEDS_V3 = (4101, 4102, 4103)` (`base_n=216` identifiable cases, `probe_n=1,944` offline probes, NI excluded) vs `EVALUATION_SEEDS_V3 = (3001, 5201, 5202)` (`n=252`: `162` single, `54` multi, `36` NI). Frozen `calibration_config_sha256 = 541b13844d926e3a29a00bd3bf693ff7c9715e4c4a573c98f4732a73a8013534`.
  - Frozen `vcfe_v2/` implementation and `4,487/4,487` evidence remained byte-identical.

---

## 2. Disjoint Evaluation Results (`n = 252`, `6 mechanisms × 3 eval seeds`, `B = 4`)

Runtime: `663.143s` · Platform: `Windows-11-10.0.26300-SP0` · Python `3.14.7` · NumPy `2.5.5` · Config digest: `28f159f3f8c3bf4eda6bb038ef6821aa3efb28d8d80ea645a4034a07d6e2f85f`  
Suite digests: `3001: 570127864f534ee2` · `5201: 567feb2ef587d345` · `5202: f7f41fe48cab5843` · Pooled `MI = 0.0`.

| Method | ECA `[95% cluster CI]` | Single | Multi | `fc_ni` (`k/36`) | `fc_all` | Abst F1 | Brier (`n=216`) | LogLoss | ECE top-1 | Cost | Unnec post-`y2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `posterior_free_static_rules` | `0.3413` | `0.2593` | `0.1481` | `0.0000` (`0/36`) | `0.0000` | `0.4865` | `null` | `null` | `null` | `3.2317` | `0` |
| **`posterior_free_dynamic_rules`** | **`0.4563`** `[0.4246, 0.5000]` | `0.4259` | `0.1852` | `0.0000` (`0/36`) | `0.0000` | **`0.5538`** | `null` | `null` | `null` | `2.3952` | `0` |
| **`dynamic_rule_probes`** | **`0.4563`** `[0.4246, 0.5000]` | `0.4259` | `0.1852` | `0.0000` (`0/36`) | `0.0000` | **`0.5538`** | `1.0939` | `6.5886` | `0.4942` | `2.3952` | `0` |
| `vcfe_v2_gde_eig_frozen` | `0.4087` `[0.2778, 0.5357]` | `0.3704` | `0.1296` | `0.0000` (`0/36`) | `0.0000` | `0.5255` | `1.0956` | `6.7016` | `0.4458` | `2.4103` | `53` |
| `vcfe_v3_vod_lookahead` *(uncal)* | `0.4087` `[0.2778, 0.5357]` | `0.3704` | `0.1296` | `0.0000` (`0/36`) | `0.0000` | `0.5255` | `1.0909` | `6.4996` | `0.4365` | `2.1603` | `0` |
| `vcfe_v3_ec2` *(uncal)* | `0.4087` | `0.3704` | `0.1296` | `0.0000` (`0/36`) | `0.0000` | `0.5255` | `1.0901` | `6.4799` | `0.4345` | `2.1813` | `0` |
| **`vcfe_v3_eig_calibrated`** *(isolation)* | `0.3492` `[0.2778, 0.4206]` | `0.1667` | **`0.4630`** | `0.0000` (`0/36`) | `0.0000` | `0.4138` | **`0.9457`** | **`4.6221`** | `0.4419` | `2.1603` | `0` |
| `vcfe_v3_vod_calibrated` | `0.3056` `[0.2540, 0.3571]` | `0.2099` | `0.1296` | `0.0000` (`0/36`) | `0.0000` | `0.3711` | `0.9739` | `4.7821` | `0.4566` | `2.3321` | `0` |
| `vcfe_v3_ec2_calibrated` | `0.2817` `[0.2024, 0.3611]` | `0.1728` | `0.1296` | `0.0000` (`0/36`) | `0.0000` | `0.3770` | `1.0359` | `4.9078` | `0.4540` | **`2.0123`** | `0` |
| `vcfe_v3_vod_calibrated_no_abstain` | `0.3810` `[0.3095, 0.4524]` | **`0.4815`** | `0.3333` | **`1.0000`** (`36/36`) | `0.1429` | `null` | `0.9739` | `4.7821` | **`0.4134`** | `2.3321` | `0` |
| `vcfe_v3_vod_calibrated_no_immediate_stop` | `0.2500` | `0.1111` | `0.1667` | `0.0000` (`0/36`) | `0.0000` | `0.3462` | `0.9947` | `4.8257` | `0.4533` | `2.8016` | `130` |
| `oracle_upper_bound` | `1.0000` | `1.0000` | `1.0000` | `0.0000` (`0/36`) | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0` |

### Leave-One-Mechanism-Family-Out (LOMO, 6 folds, zero target-mechanism leakage)

| Method | Pooled ECA | Multi Exact | `fc_ni` | Abst F1 | Brier | LogLoss | Mean Cost | Unnec post-`y2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vcfe_v3_eig_calibrated` | `0.2817` | `0.2407` | `0.0000` | `0.3770` | `1.0201` | `4.8987` | `2.2929` | `0` |
| `vcfe_v3_vod_calibrated` | `0.2937` | `0.1667` | `0.0000` | `0.3655` | `0.9827` | `4.8260` | `2.3865` | `0` |
| `vcfe_v3_ec2_calibrated` | `0.2698` | `0.1667` | `0.0000` | `0.3711` | `1.0495` | `4.9657` | `2.1310` | `0` |

### Per-Mechanism ECA Breakdown (`dyn_rules` vs `eig_cal` vs `vod_cal` vs `lomo_vod`)

| Mechanism | `dynamic_rule_probes` | `eig_calibrated` | `vod_calibrated` | `LOMO vod_cal` | `vod_cal` Brier |
|---|---:|---:|---:|---:|---:|
| `v3_dev_stochastic_grad` | `0.4524` | `0.3810` | `0.3571` | `0.3810` | `0.9180` |
| `v3_dev_periodic_drift` | `0.5476` | `0.2619` | `0.2381` | `0.2381` | `1.0214` |
| `v3_dev_coupled_saddle` | `0.4286` | `0.3571` | `0.3333` | `0.3333` | `0.9855` |
| `v3_dev_heavy_tail_outlier` | `0.4048` | `0.4048` | `0.2857` | `0.2143` | `1.1165` |
| `v3_dev_sparse_block_stiff` | `0.4762` | `0.4762` | `0.4048` | `0.3571` | `0.9457` |
| `v3_dev_bounded_barrier` | `0.4286` | `0.2143` | `0.2143` | `0.2381` | `0.8560` |

## 3. Honest Scientific Interpretation (Including Negative Results)

1. **What worked:**
   - **True NI equivalence + `MI=0.0`** dropped conditional false confidence to `0/36` across every abstaining baseline and candidate, while `vcfe_v3_vod_calibrated_no_abstain` exposed the exact `36/36 = 1.0000` vs `36/252 = 0.1429` denominator distinction.
   - **Immediate stop on verified `y2=True`** eliminated **all** redundant post-`y2` probes (`0` vs `53` in frozen V2 and **`130`** in `vod_calibrated_no_immediate_stop`), cutting cost from `2.8016` → `2.3321` (`vod_cal`) / `2.1603` (`eig_cal`) / `2.0123` (`ec2_cal`).
   - **Calibrated likelihood (isolated via `vcfe_v3_eig_calibrated`)** dramatically improved proper scoring (`brier`: `1.0956 → 0.9457`, `log_loss`: `6.7016 → 4.6221`) and multi-cause accuracy (`0.1296 → 0.4630`, `+33.3` pts vs frozen V2), and even `vod_calibrated_no_abstain` beat rule baselines on `single_exact` (`0.4815` vs `0.4259`).
2. **Negative results (retained honestly, no spin):**
   - **Overall ECA LOST to rule baselines:** `posterior_free_dynamic_rules` and `dynamic_rule_probes` both achieved **`0.4563`**, ahead of `vcfe_v3_eig_calibrated` (`0.3492`), `vcfe_v3_vod_calibrated` (`0.3056`), and `vcfe_v3_ec2_calibrated` (`0.2817`).
   - **Root cause:** Fixing overconfident likelihoods spread true single-fault posteriors below the legacy fixed `tau_abstain = 0.55` threshold, causing aggressive false abstentions (`single_exact` dropped `0.4815 → 0.2099` when abstention turned on!).
   - **Partial-only LOMO transfer:** Holding out the target mechanism dropped `eig_calibrated` ECA (`0.3492 → 0.2817`), `multi_exact` (`0.4630 → 0.2407`), and `brier` (`0.9457 → 1.0201`), showing cross-mechanism transfer is not yet solved (especially on `v3_dev_heavy_tail_outlier` and `v3_dev_sparse_block_stiff`).
   - **No superiority claim** is supported on `DEV_EXPLORATORY_ONLY`, and **VCFE v3 is NOT ready to freeze for blind holdout**.

## 4. Next Development Priorities (Not Started Here)

- Calibrate the **abstention decision rule** (cost-aware risk/coverage / Bayes decision threshold, not hardcoded `tau=0.55`) strictly on calibration seeds before touching evaluation seeds.
- Expand distinct fault mechanisms (`G >= 20+`) to tighten family-cluster CIs and strengthen LOMO generalization.
- Keep `vcfe_v3` isolated from blind holdout until pre-holdout audit grants `GO`.
