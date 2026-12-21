# VCFE v3 — Design Specification & Preregistration Draft

**Status:** **`DRAFT — NOT FROZEN` (NO blind holdout suite created, sealed, or accessed)**  
**Date:** 2026-12-21  
**Branch:** `research/aim-ultra-completion`  
**Immutable History Preserved:** VCFE v1 (`docs/research/vcfe_evidence/`) and VCFE v2 (`docs/research/vcfe_v2_evidence/`, `4,487/4,487` SHA-256) remain untouched.

## 1. Exact G25 Scientific Bottlenecks Targeted

From `docs/research/VCFE_V2_INDEPENDENT_REVIEW.md` (G25 `CONDITIONAL PASS`):
1. **Myopic 1-step Shannon EIG starvation:** `vcfe_v2_gde_eig` exhausted `B=4` on 28/28 `RS`, 23 `HP`, and 20 `AE` cases (driving `abst_conf ∈ [0.144, 0.220]` and under-coverage vs `dynamic_rule_probes`).
2. **Redundant post-`y2` confirmation probes:** `112` probes executed *after* `y2=True` because the stopping threshold required `max_p >= 0.96`.
3. **Hybrid baseline posterior sharing:** Both `static_rule_probes` and `dynamic_rule_probes` reused v2's exact 46-hypothesis GDE posterior.
4. **Insufficient mechanism diversity:** 28 holdout families mapped to 17 distinct smooth loss/gradient formulas sharing identical synthetic fault injection mechanisms.

## 2. Proposed VCFE v3 Innovations (Evaluated on `dev` Only Until Freeze)

### 2.1 Distinct Fault Mechanisms (`DEV_MECHANISMS_V3`, disjoint from v1 & v2)
- `v3_dev_stochastic_grad`: deterministic-seed minibatch-style additive gradient noise per step.
- `v3_dev_periodic_drift`: non-stationary sinusoidal target drift during optimization.
- `v3_dev_coupled_saddle`: non-convex bilinear saddle coupling with quadratic tether.
- `v3_dev_heavy_tail_outlier`: sparse heavy-tailed gradient impulse outliers.
- `v3_dev_sparse_block_stiff`: severe anisotropic block-sparse stiffness (`1:50` ratio).
- `v3_dev_bounded_barrier`: asymmetric soft logarithmic barrier wall.

*(Future blind holdout families — NOT created in code until pre-holdout audit GO — must introduce further distinct mechanisms, e.g., discontinuous hinge/kink dynamics, delayed feedback, adversarial label flips, correlated covariate drift, multiplicative noise, and mixed-integer discrete step traps.)*

### 2.2 New Baselines (Closing Posterior-Sharing Confound)
- `posterior_free_static_rules`: canonical action order, immediate stop on `y2=True`, rule-only diagnosis (`posterior_used=False`).
- `posterior_free_dynamic_rules`: telemetry-branching action order, immediate stop on `y2=True`, rule-only diagnosis (`posterior_used=False`).
- Retained comparators: `dynamic_rule_probes` (GDE-backed, v2's strongest baseline) and frozen `vcfe_v2_gde_eig` (unchanged v2 engine called read-only through identical handle).

### 2.3 Candidate Policies
- **`vcfe_v3_vod_lookahead`:** Cost-aware **Expected Value of Diagnosis** with bounded 2-step lookahead over top-`K=4` candidates (score = expected Bayes-risk reduction minus `λ·cost`, simulating next-step remediation belief transition) + **immediate stop on verified `y2=True`** when `y1` matches a causal hit (or `y2` resolves target!).
- **`vcfe_v3_ec2`:** **Equivalence-Class Cutting** utility (Golovin-Krause / EC2-inspired edge-cutting over distinct decision hypotheses so probability mass splitting *within* an equivalent diagnosis region isn't wasted) + cost adjustment + immediate stop on verified `y2=True`.
- **Mandatory Ablations:** `vcfe_v3_vod_no_lookahead`, `vcfe_v3_vod_no_immediate_stop`, `vcfe_v3_vod_no_abstain`.

## 3. Prerequisites Before Freezing Preregistration & Generating Blind Holdout

1. Phase A M1.1 forensic closure **PASS** (this commit).
2. Trust/custody spine qualified (verified `DatasetFingerprint` binding in `SealedHoldoutVault`, `WalEventLedger`, `CAS` `BLIND_HOLDOUT` block, `FailureAtlas`).
3. Generator-mechanism diversity audit **PASS** (distinct computational dynamics, not renamed smooth formulas).
4. Independent baseline fairness review (confirm posterior-free AND GDE-backed comparators share exact `B=4` budget).
5. Frozen acquisition policy + `λ`/`K`/`τ_abstain` hyperparameters (zero tuning post-freeze).
6. Independent pre-holdout audit **`GO`** verdict (and disclosure of internal vs `Q-10` external status).

## 4. Planned Confirmatory Endpoints (Draft — NOT Frozen)

- **Primary:** Family-level ECA, `multi_exact`, and proper Brier score vs **`dynamic_rule_probes`**, **`posterior_free_dynamic_rules`**, and frozen **`vcfe_v2_gde_eig`** under matched `B=4` intervention budget.
- **Efficiency:** Unnecessary post-`y2` probe rate (target `0.000` vs v2 `0.085`), mean probe count, mean probe cost.
- **Safety / Calibration:** `false_conf == 0.0` (or non-inferiority bound), `abst_f1`, `log_loss`, `ECEa`.
- **Inference:** Generator-family cluster bootstrap (10,000 resamples) + Monte Carlo sign-flip + Holm-Bonferroni correction (`m` fixed at freeze).

> **Honesty Guard:** No claim of VCFE v3 superiority over v2 or `dynamic_rule_probes` may be made from `DEV_EXPLORATORY_ONLY` runs. Only a frozen, independently audited blind holdout can substantiate superiority claims.
