# VCFE v3 Dev Iteration #2 — Preregistration Draft

**Status:** **`DRAFT — NOT FROZEN`** *(Development-only exploratory protocol; NO blind holdout created, sealed, or accessed.)*  
**Date:** 2026-12-21  
**Baseline Commit:** `eeda039140c222030b77bc8c1f5f169db0e443a2` (`research/aim-ultra-completion`)  
**Working Branch:** `research/vcfe-v3-dev-iteration-2`  
**Generator Version:** `vcfe-v3-dev-iter2-2.0.0`  
**Calibration Version:** `vcfe-v3-calib-1.0.0`  
**Immutable History Preserved:** VCFE v1 (`docs/research/vcfe_evidence/`), VCFE v2 (`docs/research/vcfe_v2_evidence/`, `4,487/4,487`), and original `docs/research/VCFE_V3_DEV_EXPLORATORY_REPORT.json` (`ea9a6bf989be418f654eb47c4297dfdc034335649dff8e1318678f5ea60fb7d3`).

---

## 1. Audited Observation Channel (FIX-001)

Every field exposed to candidate policies by `BlindCaseHandleV3`:

| Channel / Attribute | Exposed Fields | Non-Identifiability Guarantee |
|---|---|---|
| `handle.baseline_obs` *(deep copy)* | `initial_loss`, `final_loss`, `steps_executed`, `oscillation_count`, `diverged`, `reached_target`, `eval_discrepancy_detected`, `backend_discrepancy_detected`, `shift_detected` | Generated from symmetric `_canonical_ni_active_state(spec) = frozenset(sorted(gt | twin))` with CRN stream `obj.seed + 7919`. |
| `handle.execute_intervention(act)` *(deep copy)* | All 9 baseline fields + `incremental_positive`, `cost` | On NI cases, runs strictly from symmetric `_canonical_ni_active_state(spec)` with `reveal_backend=reveal_eval=reveal_shift=False` — never reads `gt` vs `twin`. |
| `handle.allowed_interventions` | 7 permitted action names (shuffled deterministically) | Exact balanced decoy masking across identifiable and NI cases guarantees `MI(blocked_set; is_ni) = 0.0` and `MI(len(allowed); is_ni) = 0.0`. |
| `handle.case_token`, `handle.remaining_budget()` | Opaque 16-hex SHA-256 token; integer budget `<= 4` | Contains no family, category, or ground-truth identifiers. |
| `repr(handle)`, error messages | `case_token`, `budget_left`, invalid action name | Zero leakage of `ground_truth_causes`, `twin_causes`, `family`, or `category`. |

**Verification Scope:** Both twin directions across all 6 mechanisms (12 NI cases in seed `3001`), baseline + uncached single-action equality + exhaustive enumeration of all `7 + 42 + 210 + 840 = 1,099` permitted action sequences up to `B=4` (`13,188` total exhaustive sequence checks).

---

## 2. Explicit Metric Definitions & Denominators (FIX-002)

- **False-confidence definition:** `false_conf_count` counts **all non-abstaining predictions on `non_identifiable` cases** regardless of confidence score. `false_conf_above_tau_count` separately counts non-abstaining NI predictions with `confidence >= 0.55`.
- `false_conf_overall_rate = false_conf_count / n_cases` (`null` if `n_cases == 0`).
- `false_conf_ni_rate = non_abstaining_ni_count / non_identifiable_case_count` (`null` if `non_identifiable_case_count == 0` — never `0.0`).
- `abstention_precision`, `abstention_recall`, `abstention_f1`: `null` whenever denominator is zero.
- **Proper probabilistic scoring:**
  - Posterior-based methods: `brier_proper` (one-hot ground truth over all 46 hypotheses, identifiable cases only, `brier_n` explicit), `log_loss` (`-log(max(1e-6, p_gt))`, identifiable cases only, `log_loss_n` explicit), `ece_top1` (10-bin ECE on top-1 confidence vs exact match on identifiable cases).
  - Posterior-free methods (`posterior_free_static_rules`, `posterior_free_dynamic_rules`): `brier_proper = null`, `log_loss = null`, `ece_top1 = null`, `brier_n = 0`, `log_loss_n = 0`.
- **Subgroup reporting:** Overall, by category (`single`, `multi`, `non_identifiable`), by mechanism (all 6), and by twin pair (both NI pairs).
- **Resampling uncertainty:** Mechanism-family cluster bootstrap (`B = 2,000` deterministic resamples over `G = 6` families; **explicit caveat:** `G = 6` provides coarse CI resolution only).

---

## 3. Mechanism-Aware Calibration Split & Isolation (FIX-003)

- **Disjoint calibration seeds:** `CALIBRATION_SEEDS_V3 = (4101, 4102, 4103)` (`3 × 72 = 216` identifiable cases; NI cases excluded from supervised fitting; `1,944` offline single-step intervention probes across all 9 actions).
- **Disjoint evaluation seeds:** `EVALUATION_SEEDS_V3 = (3001, 5201, 5202)` (`3 × 84 = 252` cases: `162` single, `54` multi, `36` NI). Compile-time asserted disjoint from calibration seeds. Zero parameter tuning on evaluation seeds.
- **Model structure:** Joint Bayesian belief `P(m, S)` initialized uniformly over latent mechanisms `P(m) = 1/|M|` (never reads hidden family identity!), combining noisy-OR factorized Bernoulli baseline likelihoods and Laplace-smoothed (`alpha = 1.0`) 4-outcome causal probe tables `P_m(y1, y2 | hit, rem_zero)`. Marginal posterior `P(S) = sum_m P(m, S)`.
- **Frozen artifact:** `CalibratedModelV3` is frozen and SHA-256-digested before constructing evaluation handles.
- **Isolation ablation:** `vcfe_v3_eig_calibrated` isolates calibrated likelihood from acquisition policy by pairing V3's calibrated joint belief with V2's exact 1-step Shannon EIG acquisition + immediate stopping.
- **Sensitivity analysis:** Leave-One-Mechanism-Family-Out (`LOMO`, 6 folds): fits on 5 mechanism families on calibration seeds and evaluates strictly on the held-out 6th family on evaluation seeds.

---

## 4. Planned Future Gate Before Any Blind Holdout

This document **remains `DRAFT — NOT FROZEN`**. Before generating, sealing, or executing any VCFE v3 blind holdout:
1. Review Iteration #2 empirical results honestly (including negative findings and LOMO transfer gaps).
2. Add genuinely unseen holdout fault mechanisms (distinct from all 6 dev mechanisms, v1, and v2) with independent mechanism-diversity audit `PASS`.
3. Freeze acquisition hyperparameters, baseline fairness rules, statistical endpoints, multiplicity adjustment, and family count `G` (target `G >= 20+` distinct mechanisms, not renamed formulas).
4. Obtain independent pre-holdout audit **`GO`** verdict (and disclose internal vs external **`Q-10`** review status).
