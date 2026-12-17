# GC2 Statistical Validity Report

**Date:** `2026-12-17`  
**Protocol:** `AMDE-GC2-ULTIMATE-001` (`Protocol 2.0.0`, `docs/championship/global-v2/08_STATISTICAL_ANALYSIS_PLAN.md`)  
**Implementation:** `src/amde/arena/gc2/statistics.py` (`compute_fixed_skill_score`, `compute_gc2_leaderboards_and_verdict`)  
**Verdict:** **`PASS (Option A Finite Benchmark-Suite Design)` / `NOT VERIFIED (Independent External Statistical Review)`**

---

## 1. Championship Question & Estimand Definition (Option A)

GC2 adopts **Option A — Finite Benchmark-Suite Championship** over the predeclared, frozen 62-task OpenML tabular benchmark suite (`32` Stage A screening datasets × `[101, 202]`, `30` strictly disjoint Stage B confirmatory datasets × `[303, 404]`):
- **Inference Unit:** One dataset-level score formed by averaging the 2 prescribed seeds within each dataset (`N_B = 30` independent units in Stage B; seeds are nested within datasets and never treated as independent units).
- **Explicit Scope Limitation:** All GC2 verdicts (`VERIFIED_WINNER`, `VERIFIED_TIE`, `INCONCLUSIVE`) describe entrant performance **on this exact predeclared 62-task OpenML suite**. GC2 does **not** claim general superiority across an unspecified universe of real-world datasets and does **not** claim a population-level 1% selection-error guarantee.

---

## 2. Scoring, Composite & Decision Alignment

| Component / Rule | Definition & Verification | Status |
|---|---|---|
| **Cohort-Independent Skill (`[-1, 1]`)** | Binary `roc_auc` vs `0.5`, `pr_auc` vs prevalence $\pi$, multiclass `neg_log_loss` vs Laplace-smoothed train prior, regression `norm_rmse_skill` vs train-mean dummy (`0.0` = naive baseline, `1.0` = oracle). Adding/removing entrants never alters another entrant's score. | `PASS` (`test_cohort_independence_of_scores_and_paired_differences`) |
| **Missing Probabilities** | Probabilistic tasks without finite aligned `y_proba` fail as `MISSING_PROBABILITIES` (`score=None`); never silently substituted with `balanced_accuracy`. | `PASS` (`test_metrics_scale_invariance_fixed_skill_and_no_probability_substitution`) |
| **Two-Part Failure Accounting** | Mean skill & paired tests use valid completed runs only (no arbitrary `-0.05` distortion in $d_z$); entrant failures (including `CANCELLED`) receive ordinal ranks strictly below all valid runs, lose pairwise in Bradley-Terry MLE, and reduce `completion_rate`. Infra faults (`4` contingency classes) do not penalize entrant reliability. | `PASS` (`test_two_part_failure_accounting_composite_completeness_and_six_verdicts`) |
| **5-Component Descriptive Composite** | `overall_complete_automl` (`0.45*PQ + 0.20*Gen + 0.15*Rel + 0.10*Rob + 0.10*CE`) requires all 5 components (`composite_score=None` if any missing; zero silent renormalization). Note: `PQ`, `Gen`, `Rob` span `[-1, 1]` while `Rel`, `CE` span `[0, 1]`. | `PASS` (documented as predeclared descriptive suite index; `composite_is_descriptive_index=True`) |
| **Primary Paired Inference & Estimand Alignment** | Stage B paired cluster sign-flip + Holm-Bonferroni (`alpha=0.05`), 2,000-rep dataset-clustered bootstrap CI, `ROPE=±0.01`, `min_rank_gap=0.25`, `paired_coverage >= 0.75`, `completion_delta >= -0.10`. Stage A/C/D alone fail closed to `INCOMPLETE`. If `overall_complete_automl` leader differs from Stage B `predictive_quality` leader, `estimand_divergence_warning` is emitted explicitly. | `PASS` (`test_stage_fail_closed_blocks_untagged_malformed_and_non_stage_b`) |
| **Power Profile (`scripts/gc2_power_simulation.py`)** | `30 × 2` yields `~0.86–0.93` unadjusted (`0.58–0.70` Holm-9) power at $d_z=0.65$ and `0.97–0.99` (`0.81–0.90` Holm-9) at $d_z=0.80$, strictly dominating `12 × 5` and `6 × 10` under the 600-run Stage B budget; `INCONCLUSIVE` is expected when $d_z \le 0.50$. | `PASS` (verified via `scripts/gc2_power_simulation.py`) |

---

## 3. Limitations & Independent Review Status

- **External Independent Statistical Signoff (`G13`):** `NOT VERIFIED`. Option A scoping and `estimand_divergence_warning` were verified locally by unit tests (`test_gc2_statistics_and_adaptive.py`, `7/7`), but formal external third-party statistical review on the final frozen candidate SHA has not been completed.
- **No Confirmatory Official Outcomes Observed:** `0` official Stage B runs have executed (`NOT RUN`).
