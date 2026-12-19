# VCFE Blind Benchmark — Frozen Preregistration Protocol (G13)

**Protocol ID:** `vcfe-blind-prereg-v1`  
**Date Frozen:** 2026-12-19 (UTC+07:00)  
**Must be committed BEFORE opening the blind holdout (`G15`).**

## 1. Hypotheses

- **Primary Hypothesis (`H1`):** On `G = 12` unseen causal-generator families (`N = 192` blinded cases, intervention budget `B = 3`), `vcfe_mvi` achieves strictly higher family-level Exact-Cause Accuracy (`ECA`) than the strongest non-oracle baseline (`static_rule_probes`) and than `symptom_heuristic`, with paired family-level 95% bootstrap CI lower bound `> 0` and Holm-Bonferroni adjusted two-sided exact sign-flip `p <= 0.05`.
- **Ablation Hypotheses (`H2–H5`):**
  - `H2 (active selection)`: `vcfe_mvi` vs `vcfe_no_active_exp` improves `ECA` and/or reduces intervention regret under fixed `B = 3`.
  - `H3 (causal evidence)`: `vcfe_mvi` vs `vcfe_no_causal_evidence` strictly improves `ECA`.
  - `H4 (abstention)`: `vcfe_mvi` vs `vcfe_no_abstention` reduces false-confidence rate and improves `NON_IDENTIFIABLE` accuracy.
  - `H5 (multi-cause verification)`: `vcfe_mvi` vs `vcfe_no_multicause_recheck` improves exact-set accuracy on `MULTI_CAUSE` cases.

## 2. Primary & Secondary Metrics

- **Primary metric:** Family-level mean Exact-Cause Accuracy (`ECA`, higher is better; `delta_min = 0.05`).
- **Secondary metrics:** Top-1 accuracy (identifiable), Top-3 recall, Macro-F1, Balanced accuracy, Brier score, ECE (10 bins), false-confidence rate, abstention F1 on `NON_IDENTIFIABLE`, `MULTI_CAUSE` exact-set accuracy, correct experiment selection rate, mean info gain per cost, unnecessary probe rate, intervention regret vs oracle, dev-to-holdout generalization gap, wall time, CPU time, peak RSS.

## 3. Sample Size & Power Rationale

- Independent statistical unit = **generator family** (`G = 12` held-out families; `16` cases per family = `192` total cases).
- Using exact paired sign-flip test resolution: \(2 / 2^{12} = 0.000488 \ll 0.05\).
- Normal-approximation planning (`amde.research.statistics.power_analysis`): for minimum effect `0.10`, expected family-level SD `0.08`, two-sided `alpha=0.05`, target power `0.80`, recommended families `≈ 8` (`G = 12` exceeds this floor).
- Note: if observed family-level SD exceeds `0.12`, report actual power honestly and treat borderline differences as inconclusive rather than definitive.

## 4. Statistical Protocol

- **Paired unit:** Family-level mean difference \(d_g = \text{ECA}_{\text{vcfe}}(g) - \text{ECA}_{\text{comp}}(g)\) for \(g = 1, \dots, 12\).
- **Confidence intervals:** 95% cluster/family-level nonparametric bootstrap (`repetitions = 10,000`, `seed = 20261219`).
- **Hypothesis test:** Exact two-sided paired sign-flip test (`2^12 = 4,096` permutations via `amde.research.statistics.paired_sign_flip`).
- **Multiple-comparison correction:** Holm-Bonferroni across the prespecified primary family `{H1a: vs symptom_heuristic, H1b: vs static_rule_probes, H2: vs no_active_exp, H3: vs no_causal_evidence, H4: vs no_abstention, H5: vs no_multicause_recheck}` (`m = 6`, `alpha = 0.05`).
- **All-outcome accounting:** Every failed, errored, timed-out, or invalid case stays in the denominator as incorrect (`0.0`).
- **Exclusion criteria:** Only cases rejected by the independent oracle *prior* to scoring (e.g., failing counterfactual causal necessity or non-identifiability check) may be excluded, with exact counts logged. Zero post-hoc outcome-based exclusions permitted.
- **Stopping & anti-peeking rule:** Blind holdout is opened **once** via `SealedHoldoutVault(max_access_per_key=1)`. Do not tune VCFE thresholds, priors, or heuristics after inspecting holdout outcomes. Any subsequent tuned variant requires a new versioned holdout salt/suite and must be labeled separately.

## 5. Acceptance Thresholds (Frozen Before Opening Holdout)

1. Zero hidden-label/metadata leakage (verified by adversarial leakage tests).
2. Independent oracle validates 100% of scored cases (causal necessity verified; non-identifiable pairs verified indistinguishable).
3. `vcfe_mvi` beats `symptom_heuristic` AND `majority_prior` AND `random_prior` (Holm-adjusted `p <= 0.05`, family CI low `> 0.0`).
4. `vcfe_mvi` evaluated honestly against `static_rule_probes` (if `static_rule_probes` ties or wins, explicitly report that simpler rules match VCFE rather than claiming superiority!).
5. `vcfe_mvi` false-confidence rate `<= 0.15` on blind holdout.
6. Peak RSS `<= 2048 MiB`, global threads `<= 4`, zero network/GPU/LLM dependency.
7. Every certificate verified in `AppendOnlyEventLedger` and independently replayed with `VERIFIED_MATCH`.
