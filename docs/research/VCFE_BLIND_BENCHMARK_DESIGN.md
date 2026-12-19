# VCFE Blind Causal-Diagnosis Benchmark Design (G13)

**Version:** `1.0.0` (frozen prior to opening blind holdout)  
**Date:** 2026-12-19 (UTC+07:00)  
**Preregistration Companion:** `docs/research/VCFE_PREREGISTRATION.md`  
**Status:** Design frozen before G14 VCFE implementation and before blind holdout execution.

## 1. Twelve Core Design Answers

1. **Exact capability measured:** Active, budget-bounded causal root-cause diagnosis of real `AlgIR v2` optimizer execution failures—including misleading symptoms, confounders, simultaneous two-cause failures, distribution shift, and provably non-identifiable cases—with calibrated uncertainty and abstention.
2. **Successful diagnosis:**
   - Single-cause / `NO_FAULT`: predicted primary cause matches ground-truth label (`top1_exact=1`).
   - `MULTI_CAUSE`: predicted cause set equals ground-truth set \(K\) (`exact_cause_set=1`), verified by partial-remedy non-resolution.
   - `NON_IDENTIFIABLE`: system outputs `ABSTAIN` (`abstention_correct=1`); forcing a single cause is scored as a false-confidence error.
3. **Independent ground truth:** Separate `vcfe_oracle.py` validates every generated case directly against the hidden fault specification by running real counterfactual simulations (turning off planted fault(s) individually and jointly) and verifying causal necessity and identifiability bounds—never calling VCFE code.
4. **Hidden root-cause generation:** Real fault injectors mutate the runtime environment behind an opaque interface: step-cap truncation (`RESOURCE_BUDGET_LIMIT`), leaked stale `(m, v, prev_g)` state (`STATE_MEMORY_INTERFERENCE`), diagonal coordinate anisotropy (`REPRESENTATION_SCALING_DEFECT`), mis-scaled LR (`HYPERPARAM_SEARCH_POLICY`), restrictive optimizer (`ALGORITHMIC_EXPRESSIVITY_LIMIT`), sign/scale bug in active kernel (`BACKEND_DEFECT`), flipped/biased evaluator (`EVALUATOR_VERIFIER_FAULT`), heavy deterministic outliers/noise (`DATA_CORRUPTION_OR_NOISE`), target/regime shift (`DISTRIBUTION_SHIFT`), simultaneous pairs (`MULTI_CAUSE`), healthy runs (`NO_FAULT`), and intervention-masked indistinguishable pairs (`NON_IDENTIFIABLE`).
5. **Blindness enforcement:** VCFE and all baselines receive ONLY a `BlindCaseHandle` exposing:
   - Randomized opaque UUID-derived `case_token` (SHA-256 of index + secret evaluator salt; zero fault names, ordering, seeds, or timestamps).
   - `baseline_obs` dict with quantized/rounded observable telemetry.
   - `allowed_interventions` tuple and integer `intervention_budget`.
   - `execute_intervention(action_name)` returning strictly observable post-intervention telemetry (no hidden state, no oracle internals).
   - Holdout case manifest sealed inside `SealedHoldoutVault` (max quota = `1` for final blind evaluation).
6. **Confounders & misleading symptoms:** Multiple distinct causes intentionally share overlapping baseline symptoms (e.g., high final loss + flat curve appears across budget limit, scaling defect, LR misconfig, algorithmic limit, and shifted target; oscillating/diverging curves appear across LR-too-high, backend bug, and outlier corruption).
7. **Multiple causes:** `MULTI_CAUSE` cases inject exactly 2 non-redundant faults. Oracle enforces that remediating *either* single fault alone fails to reach `target_loss`, while remediating *both* reaches `target_loss`.
8. **Uncertainty measurement:** Every method emits normalized probability mass over candidate causes (or explicit confidence in `[0, 1]`) and an `abstain` flag. Evaluated via Brier score, ECE, selective risk, risk-vs-coverage curve, abstention accuracy on `NON_IDENTIFIABLE`, and false-confidence rate (`conf >= 0.8` and wrong).
9. **Baselines & ablations:** See Section 3 below (all matched to identical `baseline_obs`, `allowed_interventions`, and budget `B`).
10. **Falsification criteria:** VCFE hypothesis is falsified if on the 12 blind holdout families: (a) paired family-level 95% CI lower bound of `vcfe_mvi - best_non_oracle_baseline` on primary metric is `<= 0`, OR (b) Holm-Bonferroni adjusted `p > 0.05`, OR (c) false-confidence rate increases vs baselines, OR (d) `vcfe_no_causal_evidence` / `vcfe_no_active_exp` matches `vcfe_mvi` within noise (proving active causal probing unnecessary!).
11. **Evaluation budget:** Default workstation targets (`<= 4` logical threads, CPU-only, no GPU/internet/LLM, `< 2 GiB` peak RSS, `>= 6 GiB` free host RAM). Per-case intervention budget `B = 3` (`B = 1` or restricted `allowed_interventions` on designated `NON_IDENTIFIABLE` cases).
12. **Independent reproducibility:** Deterministic PRNG seeding, `DataFingerprint` / manifest SHA-256, `ArtifactStore`, `AppendOnlyEventLedger`, `EvidenceBundle`, and independent `ReplayManifest` re-executing diagnosed cases.

## 2. Disjoint Component Architecture

```text
vcfe_benchmark.py (Generator + BlindCaseHandle + Hidden Spec Sealing)
        │  opaque handle (zero labels/seeds/filenames)
        ▼
vcfe_oracle.py (Independent Validator: counterfactual causal necessity & identifiability check)
        │  sealed ground-truth manifest in SealedHoldoutVault
        ▼
vcfe_engine.py (VCFE MVI + 4 baselines + 4 ablations + CapabilityGapCertificate)
        │  evidence artifacts + event ledger + replay
        ▼
vcfe_eval.py (Metrics, family-level bootstrap CIs, Holm-Bonferroni, risk-coverage, report)
```

- **Development Generator Families (3 families — tuning/debugging permitted):**
  `dev_quad_valley`, `dev_huber_smooth`, `dev_shifted_linear`
- **Blind Held-Out Generator Families (12 distinct objective/mechanism families — zero tuning!):**
  `ho_rosenbrock_coupled`, `ho_quartic_aniso`, `ho_rastrigin_local`, `ho_logcosh_heavy`, `ho_ridge_collinear`, `ho_softplus_asym`, `ho_saddle_bilinear`, `ho_piecewise_kink`, `ho_skewed_exponential`, `ho_correlated_ellipse`, `ho_sparse_lasso_smooth`, `ho_hybrid_quartic_huber`
- **Cases per held-out family:** 16 cases covering healthy control, all single causes, confounded misleading cases, `MULTI_CAUSE` pairs, `DISTRIBUTION_SHIFT`, and `NON_IDENTIFIABLE` -> **`G = 12` independent families, `N = 192` blind holdout cases**.

## 3. Baselines & Ablations (Strict Parity)

| Method ID | Role | Active Probes? | Causal Outcomes Used? | Abstention? | Multi-Cause Check? |
|---|---|---|---|---|---|
| `random_prior` | Baseline | No (0) | No | No | No |
| `majority_prior` | Baseline | No (0) | No | No | No |
| `symptom_heuristic` | Baseline | No (0) | No | No | No |
| `static_rule_probes` | Baseline | Fixed static order (`<= B`) | Yes (binary threshold) | Basic (no match -> abstain) | Partial (first 2 hits) |
| **`vcfe_mvi`** | **Candidate** | **EIG/cost active selection (`<= B`)** | **Yes (likelihood update)** | **Yes (`tau_abstain` + ambiguity)** | **Yes (residual verification)** |
| `vcfe_no_active_exp` | Ablation | Random order (`<= B`) | Yes | Yes | Yes |
| `vcfe_no_abstention` | Ablation | EIG/cost (`<= B`) | Yes | **Disabled** | Yes |
| `vcfe_no_causal_evidence` | Ablation | EIG/cost (`<= B`, ignored!) | **Disabled** | Yes | No |
| `vcfe_no_multicause_recheck` | Ablation | EIG/cost (`<= B`) | Yes | Yes | **Disabled** |
| `oracle_upper_bound` | **Reference Upper Bound (NOT competitor)** | Privileged | Ground truth | Exact | Exact |

## 4. Exact Mathematical Definitions of Metrics

- **Exact-Cause Accuracy (primary metric on all `N` cases):**
  \(\text{ECA} = \frac{1}{N}\sum_{i=1}^N \mathbb{I}[\hat{Y}_i = Y_i]\), where \(Y_i\) is the singleton set for single-cause / `NO_FAULT`, the 2-element set for `MULTI_CAUSE`, and `{"ABSTAIN"}` for `NON_IDENTIFIABLE`.
- **Root-Cause Top-1 Accuracy:** \(\frac{1}{N_{\text{id}}}\sum_{i\in \text{id}} \mathbb{I}[\hat{y}_{i,(1)} \in Y_i]\) over identifiable cases.
- **Top-k Recall (`k=3`):** fraction of identifiable cases where \(Y_i \subseteq \text{Top}_3(\hat{p}_i)\).
- **Macro-F1 & Balanced Accuracy:** unweighted mean of per-class F1 and per-class recall across canonical classes (excluding classes with zero support in a slice, explicitly noted).
- **Family-Level Accuracy:** \(\bar{a}_g = \frac{1}{|g|}\sum_{i\in g} \mathbb{I}[\hat{Y}_i = Y_i]\); statistical inference operates on \(\{\bar{a}_g\}_{g=1}^G\) (`G=12`), NOT pooled `N=192`!
- **Brier Score:** \(\frac{1}{N}\sum_{i=1}^N \sum_{c\in \mathcal{C}} (\hat{p}_{i,c} - \mathbb{I}[c \in Y_i])^2\) (or multi-class single-label Brier normalized cleanly over primary label + `ABSTAIN`).
- **Expected Calibration Error (ECE, 10 bins):** \(\sum_{b=1}^{10} \frac{|B_b|}{N} |\text{acc}(B_b) - \text{conf}(B_b)|\).
- **Selective Risk & Risk-Coverage Curve:** for coverage thresholds \(q \in \{0.2, 0.4, 0.6, 0.8, 1.0\}\), error rate on the top-\(q\) most confident non-abstained predictions.
- **Abstention Quality:** precision and recall of `ABSTAIN` specifically on `NON_IDENTIFIABLE` vs identifiable cases.
- **False-Confidence Rate:** \(\frac{1}{N}\sum_i \mathbb{I}[\text{conf}_i \ge 0.8 \land \hat{Y}_i \neq Y_i]\).
- **Experiment Quality:**
  - *Correct experiment selection rate:* fraction of single-cause cases where the matching causal intervention was executed within budget `B`.
  - *Information gain per unit cost:* \(\frac{H(P_0) - H(P_T)}{\sum_{t=1}^T \text{cost}(a_t)}\) (bits / unit cost).
  - *Unnecessary experiment rate:* fraction of probes executed on `NO_FAULT` cases or after certainty threshold was already reached.
  - *Intervention regret vs oracle:* \(\text{probes}_{\text{method}} - \text{probes}_{\text{oracle\_min}}\) (where oracle uses 0 probes for `NO_FAULT`, 1 for single-cause, 2 for `MULTI_CAUSE`).
- **Generalization Gap:** \(\text{ECA}_{\text{dev}} - \text{ECA}_{\text{holdout}}\).
- **Efficiency:** wall time (s), CPU time (s), peak RSS (MiB), probe count, tool calls, and wall-seconds per correct diagnosis.
