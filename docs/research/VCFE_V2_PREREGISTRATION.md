# VCFE v2 — Preregistration Protocol (G21)

**Protocol ID:** `vcfe-blind-prereg-v2`  
**Status:** **FROZEN** *(G23 Round 3 independent read-only pre-holdout audit `f4d0fa5d` returned `PASS` / `GO` on `b8bc3a3e754700cb1418b4176d3bff4d4b4552eb`, 0 CRITICAL/HIGH/MEDIUM open; hashed & committed BEFORE generating or opening the v2 blind holdout in G24!)*  
**Salt Policy:** Fresh externalized custodian salt supplied via `VCFE_V2_HOLDOUT_SALT` (>= 16 chars, never committed to git; SHA-256 recorded at runtime inside `replay_manifest.json`).  
**Evidence Namespace:** `docs/research/vcfe_v2_evidence/` (never touches `docs/research/vcfe_evidence/`).

---

## 1. Confirmatory Hypothesis Family (`m = 8`, Holm-Bonferroni, two-sided `α = 0.05`)

Every hypothesis tests its **exact matching endpoint** (fixing v1 H4/H5 mismatches and missing prior baselines!):

| ID | Comparison | Exact Family-Level Endpoint | Direction / Min Effect (`Δ_min`) | Statistical Test |
|---|---|---|---|---|
| **H1a** | `vcfe_v2_gde_eig` vs `random_prior` | Family-mean `ECA` | `> 0` (`Δ_min = 0.10`) | Paired cluster sign-flip (MC 100k, `G=28`) + 10k family bootstrap 95% CI |
| **H1b** | `vcfe_v2_gde_eig` vs `majority_prior` | Family-mean `ECA` | `> 0` (`Δ_min = 0.10`) | Same |
| **H1c** | `vcfe_v2_gde_eig` vs `symptom_heuristic` | Family-mean `ECA` | `> 0` (`Δ_min = 0.10`) | Same |
| **H1d** | `vcfe_v2_gde_eig` vs `static_rule_probes` | Family-mean `ECA` | `> 0` (`Δ_min = 0.08`) | Same |
| **H1e** | `vcfe_v2_gde_eig` vs `dynamic_rule_probes` | Family-mean `ECA` | `> 0` (`Δ_min = 0.08`) | Same |
| **H2** | `vcfe_v2_gde_eig` vs `vcfe_v2_gde_no_multi` | Family-mean **`multi_cause_exact_set_accuracy`** | `> 0` (`Δ_min = 0.25`) | Same (exact endpoint!) |
| **H3** | `vcfe_v2_gde_eig` vs `vcfe_v2_gde_rand` | Family-mean `ECA` | `> 0` (`Δ_min = 0.10`) | Same |
| **H4** | `vcfe_v2_gde_eig` vs `vcfe_v2_gde_no_abstain` | Family-mean **`abstention_f1`** | `> 0` (`Δ_min = 0.15`) | Same (exact endpoint!) |

### Secondary / Diagnostic Comparisons (Explicitly NOT Confirmatory)
- `vcfe_v2_gde_eig` vs `vcfe_v1_frozen` (overall `ECA`, `multi_cause_exact_set_accuracy`, `brier_subset_proper`, `false_confidence_rate`, `mean_probes_per_case`).
- `vcfe_v2_gde_eig` vs `vcfe_v2_gde_no_abstain` on `false_confidence_rate` (separate secondary endpoint).
- `vcfe_v2_gde_eig` vs `static_rule_probes` and `dynamic_rule_probes` on `brier_subset_proper`, `log_loss_subset_proper`, `ece_adaptive_10bin`, `risk_coverage_curve`.
- Leave-one-family-out sensitivity across all `28` holdout families (full per-family scores persisted!).
- Dev-to-holdout generalization gap across all 11 methods.

## 2. Sample Size & Power Rationale (`amde.research.statistics.power_analysis`)

Using Holm worst-case `α = 0.05 / 8 = 0.00625`, two-sided, `target_power = 0.80`:
- `ECA` vs strong rule baseline (`Δ = 0.08`, `SD = 0.11`, informed by v1 implied SD `0.111`): **`G = 25`** (`raw = 24.18`).
- `false_confidence_rate` (`Δ = 0.06`, `SD = 0.08`): **`G = 23`**.
- `brier_subset_proper` (`Δ = 0.10`, `SD = 0.12`): **`G = 19`**.
- `abstention_f1` (`Δ = 0.15`, `SD = 0.18`): **`G = 19`**.
- `multi_cause_exact_set_accuracy` (`Δ = 0.25`, `SD = 0.25`): **`G = 13`**.
- **Chosen holdout size:** **`G = 28` independent unseen causal-generator families** (`28 × 16 = 448` cases), clearing every power bound.
- **Test method disclosure:** For `G = 28 > 18`, `paired_sign_flip` uses **Monte Carlo paired sign-flip** (`repetitions = 100,000`, `seed = 20261220`, minimum attainable `p = 1/100001 ≈ 1e-5`), NOT exact `2^28` enumeration.

## 3. All-Outcome, Exclusion & Benchmark-Invalidation Rules

- **All-outcome accounting:** Any crash, timeout, exception, or malformed prediction in any method stays in the denominator as `0.0` (wrong) with explicit status logged.
- **Multi-seed stochastic evaluation:** `random_prior` and `vcfe_v2_gde_rand` averaged over `R = 5` fixed independent seeds per case/family (`seed_eca_sd` reported).
- **Proper scoring rules & NI floor:** Both `brier_subset_proper` and `log_loss_subset_proper` use soft target `{k1: 0.5, k2: 0.5}` on `NON_IDENTIFIABLE` twins (unique global minimizer `(0.5, 0.5)`; irreducible `log_loss` floor = `ln(2)` per NI case).
- **Minimum effect (`Δ_min`):** Reported explicitly alongside Holm-adjusted `p <= 0.05` and CI low `> 0.0` (`confirmed_with_min_effect`).
- **Pre-scoring oracle exclusions ONLY:** Only cases failing independent `oracle_v2` validation *before* any method runs (healthy fails, single fails necessity or full `incremental_positive` specificity, multi fails both-order sequential unlock / non-redundancy / allowed actions, or NI twin fails dual baseline+full-action indistinguishability) are excluded, with exact counts by family and cause logged.
- **Benchmark invalidation threshold:** If `> 5%` (`> 22 / 448`) of holdout cases are rejected by `oracle_v2`, OR any entire family loses `>= 4 / 16` cases, mark the holdout benchmark **`UNDERQUALIFIED_PILOT`** rather than a fully qualified confirmatory benchmark.
- **Stopping & anti-peeking rule:** Holdout sealed in `SealedHoldoutVault(max_access_per_key=1)` with durable custody receipt. Opened **once** as `VERIFIER`. Zero threshold tuning, prior edits, or re-runs allowed after opening.

## 4. Acceptance Criteria (Frozen Prior to G24 Holdout)

1. All G23 automated adversarial tests AND independent design review completed with **0 open CRITICAL/HIGH findings**.
2. Zero hidden-label, metadata, ordering, marginal `blocked_set` NI leakage (`MI(blocked_set; is_ni) = 0.0`, `MI(len(blocked); is_ni) = 0.0`, `MI(blocked_set; category) = 0.0` via exact 50/50 `{ni_a, ni_b}` masking), or `baseline_obs`-only NI separation. *(Inherent structural boundary disclosed: identifiable faults cannot block their required causal action, so conditional `MI(blocked_set; cause) > 0` and joint `(blocked_set, baseline_obs)` separation exist mathematically; `vcfe_v2_gde_eig` never inspects `blocked_set` directly.)*
3. `oracle_upper_bound` scores `1.0000` on `ECA`, `multi_cause_exact_set_accuracy`, `macro_f1_exact_set`, `balanced_acc_exact_set`, and `abstention_f1`.
4. Persisted `artifact_store/`, `.sealed_access.json` receipt, `per_family_scores.json`, `per_case_public_results.jsonl`, `vcfe_v2_event_ledger.jsonl` + anchor, LF-only `SHA256SUMS.txt`, and offline replay verifying **100% of stored blobs without re-running VCFE**.
5. Peak OS RSS `<= 2048 MiB`, global threads `<= 4`, zero GPU/network/LLM dependency.
6. Report every H1a–H4 verdict faithfully (including `INCONCLUSIVE` or `NOT SUPPORTED` if `dynamic_rule_probes` or `static_rule_probes` matches/beats `vcfe_v2_gde_eig`).
