# VCFE v2 — Method Research & Blind Benchmark Design (G20 / G21)

**Version:** `2.0.0` (DRAFT — awaits independent design review before G24 holdout opening)  
**Date:** 2026-12-19 (UTC+07:00)  
**Branch:** `research/vcfe-blind-v2`  
**Preregistration Companion:** `docs/research/VCFE_V2_PREREGISTRATION.md`  
**Supersedes (for new experiments ONLY):** `VCFE_BLIND_BENCHMARK_DESIGN.md` (`v1` remains frozen & untouched).

---

## 1. Method Comparison & Selection Rationale (G20)

| Candidate Method | Target Failure Mode | Theoretical Basis & Assumptions | Compute Cost | Limitations | Falsification Criterion | Decision |
|---|---|---|---|---|---|---|
| **Static rule probes** (v1 baseline) | Single-cause localization | Fixed probe sequence | \(O(B)\) rollouts | Zero adaptability; fails under shifted order | Loses to adaptive EIG under randomized menu | **Retain as baseline** |
| **Dynamic rule tree** (new strong baseline) | Symptom-mapped probing + residual retry | Hand-authored deterministic telemetry tree | \(O(B)\) rollouts | Brittle to confounders & multi-cause pairs | Loses to GDE-EIG on confounded & multi-cause sets | **Add as strong baseline** |
| **v1 `vcfe_mvi` (frozen)** | Single-cause greedy EIG | 9-singleton Bayes + `residual_p` heuristic | \(O(B \cdot K)\) | Zero multi-cause exact-set accuracy; `blocked_causes` cue; cross-belief entropy bug | Beaten by v2 GDE on multi-cause exact-set & proper Brier | **Retain frozen for direct A/B** |
| **Exact Subset Bayesian GDE + Adaptive Greedy EIG** | Multi-cause exact-set, calibration, abstention | **de Kleer & Williams (1987)** GDE over minimal diagnoses \(\mathcal{H}\) (`|S| <= 2`, \(|\mathcal{H}| = 46\)) + **Golovin & Krause (2011)** adaptive greedy Shannon EIG over 2-bit outcomes `(pos_signal, reached_target)` | 46 floats/step (<0.1 ms!) | Assumes `|S| <= 2` faults & conditionally independent likelihoods (`fpr`, `fnr`) | Fails to beat `vcfe_v1`, `dynamic_rule_probes`, or `vcfe_v2_gde_no_multi` on `dev`/holdout | **Selected primary candidate (`vcfe_v2_gde_eig`)** |
| **GDE + Cost-Normalized EIG (`eig_cost`)** | Heterogeneous probe cost | EIG divided by `cost(a)` | Same (`46` floats) | Can starve expensive high-value probes under integer slot budget `B` | Compare on `dev` strictly before freezing v2 | **Dev ablation candidate** |
| **GDE + Expected Value of Information (`voi`)** | Bayes-risk reduction | Expected drop in `1 - max_h P(h)` minus `λ·cost` | Same (`46` floats) | Myopic 1-step VOI can miss 2-step multi-cause disambiguation | Compare on `dev` strictly before freezing v2 | **Dev ablation candidate** |
| **Full Conformal Risk Control** (Angelopoulos et al. 2024) | Finite-sample set-coverage guarantee | Requires exchangeability across families | Low | Exchangeability breaks across unseen causal-generator families under shift | Defer until multi-family calibration cohort exists | **DEFER (documented assumption gap)** |

### Prior-Art Attribution
- **Model-based multiple-fault diagnosis & entropy testing:** de Kleer & Williams, *Artificial Intelligence* 32(1):97–130 (1987) — reused conceptually (`46`-subset joint posterior over singletons & pairs).
- **Adaptive greedy near-optimality:** Golovin & Krause, *JAIR* 42:427–486 (2011) — sequential EIG policy.
- **Strictly proper scoring rules:** Gneiting & Raftery, *JASA* 102(477):359–378 (2007) — multiclass simplex Brier & log loss.
- **Selective classification & risk-coverage:** Geifman & El-Yaniv, *NeurIPS* 2017 — selective risk & risk-coverage evaluation.
- **No false novelty claim:** VCFE v2 synthesizes established GDE + adaptive greedy EIG + proper scoring inside an isolated, replayable, blinded optimizer-diagnosis harness.

---

## 2. Exact Mathematical Specification of VCFE v2 (`vcfe_v2_gde_eig`)

1. **Hypothesis space \(\mathcal{H}\):**
   - If `baseline_obs["reached_target"]` is `True`: emit `("NO_FAULT",)` with `p({"NO_FAULT"}) = 1.0`, `0` probes.
   - Otherwise: \(\mathcal{H} = \{ \{c\} : c \in \mathcal{C} \} \cup \{ \{c_1, c_2\} : c_1 < c_2 \in \mathcal{C} \}\) (`K = 9`, `|H| = 9 + 36 = 45` fault hypotheses, plus `NO_FAULT` at `0.0`).
2. **Symptom-informed minimal-diagnosis prior (observable telemetry ONLY):**
   - Independent activation odds \(q_c(o_0) \in (0.01, 0.90)\) from `baseline_obs`: `steps_executed`, `diverged`, `oscillation_count`, `final_loss`, `initial_loss`, `relative_reduction`.
   - Singleton weight: \(P_0(\{c\}) \propto q_c(o_0)\). Pair weight: \(P_0(\{c_1, c_2\}) \propto \gamma_{\text{pair}} \cdot q_{c_1}(o_0) q_{c_2}(o_0)\) (parsimony factor \(\gamma_{\text{pair}} < 1\) chosen on `dev` ONLY!).
   - Normalize strictly over \(\mathcal{H}\) (`sum = 1.0`).
3. **2-bit joint causal likelihood \(P(y_1, y_2 \mid S, a_k, R)\):**
   - `y1 ∈ {0,1}`: mechanism `k` produced a positive causal signal (`eval_discrepancy`, `backend_discrepancy`, `shift_detected`, `reached_target`, or relative loss drop).
   - `y2 ∈ {0,1}`: `reached_target` after cumulative remediation \(R \cup \{k\}\) (when `y1=1`, `k` joins \(R\)).
   - Likelihood factors (`fnr = 0.05`, `fpr = 0.05`, `res_err = 0.03`):
     - If \(k \in S\): `P(y1=1)=0.95`, `P(y1=0)=0.05`; residual `rem = S \ (R ∪ {k})`, so `P(y2=1 | rem=∅)=0.97`, `P(y2=1 | rem≠∅)=0.03`.
     - If \(k \notin S\): `P(y1=0)=0.95`, `P(y1=1)=0.05`; `rem = S \ R`, `P(y2=1 | rem≠∅)=0.02`, `P(y2=1 | rem=∅)=0.97`.
   - **Key consequence:** Upon `(y1=1, y2=0)` (remedy helped, yet task STILL fails!), Bayes' rule **automatically** crushes singleton `{k}` by `(0.03/0.97)` and promotes every pair `{k, j}` containing `k` — zero ad-hoc `residual_p` hack, unified entropy across every probe!
4. **Action selection (`vcfe_v2_gde_eig`):**
   - Over untried `a_k ∈ allowed_interventions`, maximize exact 4-outcome expected entropy reduction:
     \[
     \text{EIG}(a_k) = H(P) - \sum_{(y_1, y_2) \in \{0,1\}^2} P(y_1, y_2 \mid a_k, R)\, H\!\big(P(\cdot \mid a_k, y_1, y_2, R)\big).
     \]
   - Break ties by `-INTERVENTION_COSTS[a_k]`, then deterministic action name (independent of menu order!).
5. **Stopping & principled abstention (ZERO `blocked_causes` shortcut!):**
   - Stop when `remaining_budget == 0` OR (`y2 == True` AND `max_S P(S) >= 0.96`).
   - Output `ABSTAIN` strictly iff `max_{S ∈ H} P(S) < τ_abstain` (pure posterior uncertainty — never inspects `len(blocked_causes)`!).
   - Proper probability simplex: emit `{tuple_key: p}` summing strictly to `1.0` over \(\mathcal{H}\) (with `abstain_prob = 1.0 - max_S P(S)` documented cleanly alongside `pred_set`).

---

## 3. Eliminating Every v1 Benchmark & Custody Defect (G21)

1. **Brand-new disjoint family splits (ZERO overlap with v1's 3 dev or 12 holdout families!):**
   - **`DEV_FAMILIES_V2` (`6` families — tuning/ablation permitted):**
     `v2_dev_quad_aniso`, `v2_dev_charbonnier`, `v2_dev_lse_smooth`, `v2_dev_cubic_mix`, `v2_dev_cos_bowl`, `v2_dev_exp_tilt`
   - **`HOLDOUT_FAMILIES_V2` (`28` brand-new unseen families — strictly sealed!):**
     `v2_ho_booth_coupled`, `v2_ho_matyas_tilt`, `v2_ho_zakharov_poly`, `v2_ho_dixon_price_mild`, `v2_ho_styblinski_convex`, `v2_ho_powell_block`, `v2_ho_sphere_skew`, `v2_ho_sum_powers`, `v2_ho_trid_chain`, `v2_ho_rotated_huber`, `v2_ho_pseudo_huber_asym`, `v2_ho_berhu_smooth`, `v2_ho_cauchy_robust`, `v2_ho_welsch_damp`, `v2_ho_tukey_mild`, `v2_ho_l1l2_elastic`, `v2_ho_cosh_valley`, `v2_ho_poly6_flat`, `v2_ho_arctan_sat`, `v2_ho_log_barrier_soft`, `v2_ho_band_hessian`, `v2_ho_toeplitz_corr`, `v2_ho_block_diag_stiff`, `v2_ho_rank1_ridge`, `v2_ho_harmonic_ripple`, `v2_ho_gaussian_well`, `v2_ho_biweight_reg`, `v2_ho_mish_quad`
   - **Cases per family:** `16` cases (`1` healthy, `9` single covering all mechanisms, `2` diverse randomized-style multi-cause pairs rotating across families, `2` confounded single-cause variants, `2` **true observation-and-intervention indistinguishable** `NON_IDENTIFIABLE` twins) → **`G = 28`, `N = 448` blind holdout cases** (exceeds every `power_analysis` floor of `13–25` families!).
2. **Eliminate `static_rule_probes` tuple-order shortcut:**
   - Shuffle `allowed_interventions` deterministically per case via salted SHA-256.
   - Rotate `MULTI_CAUSE` pairs across **multiple distinct pairs** (NOT always the same 2 templates!).
3. **Eliminate `NON_IDENTIFIABLE` shortcuts (both `blocked_causes` AND `baseline_obs`!):**
   - **Masked-decoy interventions:** Randomly omit 1 irrelevant (non-causal) intervention on selected `single` / `multi` / `healthy` cases too, so `len(blocked_causes) >= 1` cannot reveal `NON_IDENTIFIABLE`!
   - **Dual indistinguishability oracle check:** For every `NON_IDENTIFIABLE` twin pair, `oracle_v2` verifies:
     1. Baseline observations are indistinguishable across ALL observable fields (`|o_a - o_b| <= ε` for numeric metrics, exact equality for booleans/step counts!).
     2. Post-intervention outcomes match identically across **every** action in `allowed_interventions`!
   - **True dual-checked sensor-aliasing confounder model (`alias_baseline_override`):** Discloses honestly that NI twin pairs use an explicit stale/aliased sensor readout wrapper (NOT claiming identical physical gradient equations), matched with decoy aliased single-fault `BACKEND_DEFECT`/`EVALUATOR_VERIFIER_FAULT` cases so probe deltas alone cannot identify NI status. `oracle_v2` enforces full observable-dict equality (`initial_loss`, `final_loss`, `best_loss`, `relative_reduction`, `oscillation_count`, `steps_executed`, `diverged`, `reached_target`) across baseline AND every allowed intervention.
   - **Balanced `{ni_a, ni_b}` decoy masking (`C1` Round 2 fix):** *Every* case (`healthy`, `single`, `multi`, `non_identifiable`) drops either `ni_a` (`do_switch_reference_backend`, `do_independent_evaluator_check`) or `ni_b` (`do_recondition_features`, `do_upgrade_optimizer_family`, `do_tune_lr_sweep`) with exact `50/50` balance per family (and across every 6-family rotation cycle for `healthy`/`single`/`multi`/`NI`), giving `MI(blocked_set; is_ni) == 0.0`, `MI(len(blocked); is_ni) == 0.0`, and `MI(blocked_set; category) == 0.0` (on full cycles). Note the inherent mathematical boundary: required causal actions cannot be blocked on identifiable cases, so conditional `MI(blocked_set; cause)` remains non-zero structurally, while `vcfe_v2_gde_eig` never inspects `blocked_set` directly.
4. **Budget parity:** Primary budget **`B = 4`** interventions across all active methods (enough to reliably probe 2 simultaneous causes without relying on luck); secondary descriptive sensitivity check at `B = 3` only on `dev` (not repeated peeking on holdout!).
5. **Eleven fair methods (identical `BlindCaseHandle` & `B = 4`):**
   `random_prior`, `majority_prior`, `symptom_heuristic`, `static_rule_probes`, `dynamic_rule_probes`, `vcfe_v1_frozen`, `vcfe_v2_gde_rand`, `vcfe_v2_gde_no_abstain`, `vcfe_v2_gde_no_multi`, `vcfe_v2_gde_eig`, `oracle_upper_bound` *(privileged upper bound, NOT competitor)*.
6. **Persistent offline-replayable evidence (`docs/research/vcfe_v2_evidence/`):**
   - Persists `artifact_store/` (all 10 non-oracle method cert blobs, including synthetic `ERROR` fallback certs; stochastic `R=5` methods persist rep `0` as audit sample), `per_case_public_results.jsonl` (zero hidden labels), `per_family_scores.json`, `vcfe_v2_event_ledger.jsonl` + `.anchor.json`, `vault_custody_receipt.json` (copied hash-checked `.sealed_access.json` audit log; raw hidden blob kept out of public tree with SHA-256 recorded), `replay_manifest.json` (full Python/NumPy/env/salts/commit), **all LF-only (`newline="\n"`)**, and `SHA256SUMS.txt`.

## 4. Corrected Metric Definitions (Fixing All G18 Defects)

- **`exact_cause_accuracy` (ECA):** `I[pred_set == exp_set]` (sorted tuple; `("ABSTAIN",)` for `NI`).
- **`family_mean_eca`:** unweighted mean across all `G` family means.
- **`multi_cause_exact_set_accuracy`:** `I[pred_set == sorted(truth)]` strictly on `category == "multi"`.
- **`macro_f1_exact_set` & `balanced_acc_exact_set`:** computed over canonical **exact-set labels** (sorted tuple string; fixes v1 unsorted `[0]` bug so `oracle_upper_bound = 1.0000`!).
- **`brier_subset_proper`:** \(\sum_{h \in \mathcal{H}} (p(h) - \mathbb{I}[h = Y])^2\) over strict probability simplex (`sum(p) == 1.0`; `range [0, 2]`, `0.0` perfect!).
- **`log_loss_subset_proper`:** \(-\ln(\max(10^{-6}, p(Y)))\) on identifiable cases; on `NON_IDENTIFIABLE` twin pairs `{k1, k2}`, consistent soft target `{k1: 0.5, k2: 0.5}` cross-entropy \(-0.5\ln(\max(10^{-6}, p(k_1))) - 0.5\ln(\max(10^{-6}, p(k_2)))\) (unique global minimizer `(0.5, 0.5)`; irreducible `ln(2)` floor per NI case).
- **`brier_confidence_mse`:** `(conf - exact_ok)^2` (clearly renamed from v1 `brier_score`!).
- **`ece_10bin` & `ece_adaptive_10bin`:** fixed-width & equal-mass 10-bin ECE.
- **`false_confidence_rate`:** `mean(I[conf >= 0.80 and pred_set != exp_set])`.
- **`abstention_f1` / `precision` / `recall`:** on `category == "non_identifiable"`.
- **`mean_info_gain_per_cost`:** strictly `(H(P_0) - H(P_T)) / total_cost` over the **single unified posterior** `P` (`None` for `vcfe_v1_frozen`, which uses an incompatible 9-singleton entropy).
- **`unnecessary_probe_rate`:** probes executed on `healthy` cases OR after resolution (`y2 == True`) OR after `max_prob_before >= 0.75`, divided by eligible probes (`max_prob_before is not None`; `None` for `vcfe_v1_frozen`).
- **`mean_active_regret_vs_oracle`:** computed strictly for active-probing methods (not 0-probe guessers).
- **`peak_rss_os_mib`:** OS `peak_wset` (Windows) / `ru_maxrss` (POSIX) when available, else snapshot RSS clearly labeled.
