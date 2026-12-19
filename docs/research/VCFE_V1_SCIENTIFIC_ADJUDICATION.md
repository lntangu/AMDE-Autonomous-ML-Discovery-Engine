# VCFE v1 Scientific Adjudication (G19)

**Date:** 2026-12-19 (UTC+07:00)  
**Historical Evidence:** `docs/research/vcfe_evidence/` (commit `879f98456914bb691ff4028d29f43d28d5db3e2c`, eval code `604804e97978981cf78812a4441db91cefe3661a`)  
**Companion Forensic Audit:** `docs/research/VCFE_V1_FORENSIC_AUDIT.md`  
**Preservation Guarantee:** Historical v1 evidence, preregistration, and SHA-256 manifest remain **completely untouched**. The v1 holdout was NOT reopened.

## 1. Per-Hypothesis Verdicts

> **Verdict Taxonomy:** `CONFIRMED` | `SUPPORTED BUT NOT CONFIRMATORY` | `INCONCLUSIVE` | `NOT SUPPORTED / CONTRADICTED`

| Hypothesis / Claim | Verdict | Preregistered Test & Result | Scientific Reasoning |
|---|---|---|---|
| **H1a:** `vcfe_mvi` > `symptom_heuristic` on family-mean `ECA` | **`CONFIRMED`** *(subject to G17 external audit)* | `+0.4278`, 95% CI `[+0.3720, +0.4738]`, exact `p=0.000488`, Holm `p=0.002930` | Large, consistent family-level effect (`12/12` positive direction implied by `p=2/4096`). Active causal probing decisively beats symptom-only guessing under confounded symptoms. |
| **H1b:** `vcfe_mvi` > `static_rule_probes` on family-mean `ECA` | **`INCONCLUSIVE`** | `+0.0771`, 95% CI `[+0.0111, +0.1371]`, exact `p=0.049316`, Holm `p=0.098633` | Fails `alpha=0.05` after Holm-Bonferroni (`m=6`). Also underpowered (`G=12` vs `≈26` required at `d=0.0771`, `sd≈0.111`, `α=0.00833`). Further, `static_rule_probes` exploited `ALL_INTERVENTIONS[0..1]` ordering on `MULTI_CAUSE` #1 (`0.4583` vs `0.0000`). |
| **Threshold #3 (priors):** `vcfe_mvi` > `majority_prior` & `random_prior` | **`SUPPORTED BUT NOT CONFIRMATORY`** | Exploratory point deltas: `+0.4173` (vs majority), `+0.4601` (vs random); CI/`p` omitted from `eval.py` | Both prior baselines were erroneously omitted from the confirmatory Holm family (`m=6` instead of `m=8`), so formal confirmatory rejection cannot be claimed from v1 artifacts. |
| **H2:** `vcfe_mvi` > `vcfe_no_active_exp` (active selection) | **`CONFIRMED`** *(subject to G17 external audit)* | `+0.2382`, 95% CI `[+0.1824, +0.2976]`, exact `p=0.000488`, Holm `p=0.002930` | Strong effect demonstrating Shannon-EIG active selection beats random probe order at equal budget (`B=3`). Note minor caveat: `vcfe_mvi` also ran slightly fewer mean probes (`2.21` vs `2.42`). |
| **H3:** `vcfe_mvi` > `vcfe_no_causal_evidence` (causal probing) | **`CONFIRMED`** *(subject to G17 external audit)* | `+0.4010`, 95% CI `[+0.3471, +0.4479]`, exact `p=0.000488`, Holm `p=0.002930` | Ignoring intervention outcomes collapses diagnosis to `0.1851`, proving causal intervention feedback drives accuracy. |
| **H4:** `vcfe_mvi` > `vcfe_no_abstention` (*"reduces false-confidence rate and improves `NON_IDENTIFIABLE` accuracy"*) | **`INCONCLUSIVE` / `ENDPOINT MISMATCH`** *(overall ECA `CONFIRMED`, false-confidence sub-claim **`NOT SUPPORTED / CONTRADICTED`**)* | Overall family `ECA`: `+0.1193`, Holm `p=0.002930`. **Actual `false_confidence_rate`: `0.071038` vs `0.071038` (`Δ=0.0000`)!** Descriptive `abstention_recall`: `1.000` vs `0.000` (not paired-tested). | `eval.py` tested overall `ECA` instead of the two preregistered endpoints. False confidence did NOT decline at all; `abstention_recall` benefited from the structural `len(blocked_causes) >= 2` rule. |
| **H5:** `vcfe_mvi` > `vcfe_no_multicause_recheck` (*"improves `MULTI_CAUSE` exact-set accuracy"*) | **`NOT SUPPORTED / CONTRADICTED`** | Overall `ECA`: `0.0000`, Holm `p=1.0`. Descriptive `multi_cause_exact_set_accuracy`: **`0.0000` vs `0.0000`**! | Zero multi-cause exact-set capability demonstrated at `B=3`. The observed false-confidence drop (`0.2240 -> 0.0710`) reflects the residual confidence cap (`<= 0.65`), not multi-cause discovery. |
| **Preregistered Threshold #2:** 100% oracle-valid holdout | **`NOT SUPPORTED / CONTRADICTED`** | `183/192` valid (`9` pre-scoring exclusions, `4.69%`) | Honestly recorded as `oracle_100pct_valid_holdout=false`. High-LR (`5`) and SGD (`2` + `2` twins) faults failed to break baseline on coupled/non-quadratic holdout families. |
| **Preregistered Threshold #5:** False-confidence rate `<= 0.15` | **`CONFIRMED`** *(descriptive threshold)* | `0.071038 <= 0.15` | Meets ceiling, though `static_rule_probes` achieved `0.0000` (by abstaining whenever no hit occurred and emitting `<= 0.95` only on hits). |
| **Preregistered Threshold #6 & #7:** Resource cap & replay/ledger | **`CONFIRMED`** *(with ephemeral-store caveat)* | `44.762 MiB <= 2048 MiB`, `183/183 VERIFIED_MATCH` during run, ledger `183` events valid | Storage limitation: certificate JSON blobs and vault state were written to ephemeral `TemporaryDirectory` paths and not persisted on disk. |

## 2. Corrected Metric Interpretations

- **`brier_score` (`0.1976`):** Binary confidence-vs-exact-match MSE, NOT multiclass Brier.
- **`brier_multiclass` (`0.5450`):** Non-simplex when abstained (`sum(p) <= 0.49`) and double-target (`sum(y) = 2`) on `MULTI_CAUSE`; compare cautiously and fix in v2.
- **`macro_f1` / `balanced_accuracy`:** Defective for `MULTI_CAUSE` due to unsorted `spec.ground_truth_causes[0]` in `eval.py:141` (even `oracle_upper_bound` scored `0.9515` / `0.9697`). Do NOT cite v1 `macro_f1` or `balanced_accuracy` as accurate.
- **`mean_info_gain_per_cost` (`0.0929` vs `0.9490`):** Defective cross-belief subtraction (`cur_p` vs `residual_p`). Do NOT compare across `vcfe_mvi` and `vcfe_no_multicause_recheck`.
- **`unnecessary_probe_rate` (`0.0000`):** Degenerate (all methods short-circuit `base["reached_target"]`).
- **`mean_intervention_regret_vs_oracle`:** Meaningful only for active probers (0-probe baselines show negative values `-0.9454`).

## 3. Benchmark Validity, Reproducibility & Reviewer Status

- **What v1 genuinely established:** Active, budget-bounded causal intervention probing (`vcfe_mvi`) **dramatically outperforms symptom-only guessing (`+0.428`), ignoring causal evidence (`+0.401`), and random probe ordering (`+0.238`)** across 12 unseen optimization objective families at `44.8 MiB` peak RSS with zero GPU/LLM/network.
- **What v1 did NOT establish:** Superiority over a strong fixed-order probe baseline (`H1b`), multi-cause diagnosis (`0.0000`), genuine non-identifiability free of `allowed_interventions` structural cues or `baseline_obs` divergence, proper simplex calibration, persistent offline replay, leave-one-family-out robustness, or external independent audit sign-off.
- **External Reviewer (G17):** Attempt 1 (`a33e96e4`) blocked with `PERMISSION_DENIED (code 403): Verify your account to continue`. Attempt 2 (`fdf9df0a`) status tracked in `docs/aim-ultra/STATUS.md` once returned. No self-audit is represented as independent review.

## 4. Scientific Requirements Carried Forward into VCFE v2 (G20–G21)

1. **Multi-cause capability:** Joint/factorized set inference over pairs & singletons with adaptive residual-aware acquisition — zero hardcoded cause pairs!
2. **Eliminate structural shortcuts:** Shuffle/randomize intervention order per case (eliminating `static_rule_probes` tuple-order luck); test true **baseline-observation-AND-intervention** non-identifiability (never leak `blocked_causes` as an easy abstention shortcut!).
3. **True endpoint alignment:** Separate confirmatory hypotheses for overall `ECA`, `MULTI_CAUSE` exact-set accuracy, `NON_IDENTIFIABLE` abstention F1, calibration (proper simplex multiclass Brier / log loss), and false-confidence rate, plus `majority_prior` and `random_prior` inside the confirmatory family.
4. **Statistical power:** Use `G >= 24`–`28` independent unseen causal-generator families (per `power_analysis` at `sd=0.11`, `d=0.08`, Holm worst-case `α`).
5. **Oracle qualification:** Calibrate fault severity strictly on `dev` families spanning broader non-quadratic objectives so holdout validity approaches 100% cleanly without concealing failures.
6. **Durable offline-replayable artifacts:** Persist `ArtifactStore` blobs, `.sealed_access.json` custody proof, per-case certificates, per-family scores, LF-only JSON/SHA256SUMS, and full env/salt metadata under `docs/research/vcfe_v2_evidence/` (never inside `vcfe_evidence/`).
