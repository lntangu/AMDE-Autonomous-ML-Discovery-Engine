# 08 — Pre-Registered Statistical Analysis Plan (SAP)

**Implementation:** `src/amde/arena/gc2/statistics.py` · **Power Verification:** `scripts/gc2_power_simulation.py`

## 0. Championship Estimand & Finite Benchmark-Suite Scope (Option A)
GC2 Protocol `2.0.0` is formally defined as a **finite benchmark-suite championship** over the predeclared, frozen 62-task OpenML tabular suite (`32` Stage A screening tasks + `30` strictly disjoint Stage B confirmatory tasks, each evaluated over fixed seeds `[101, 202]` and `[303, 404]`):
- **Inference Scope:** Winner/tie determinations (`VERIFIED_WINNER`, `VERIFIED_TIE`, `INCONCLUSIVE`) apply strictly to **performance on this exact predeclared 62-task benchmark suite** (`Stage B` 30-task paired comparisons as primary confirmatory target). GC2 does **not** claim general superiority over an unspecified population of real-world tabular tasks and does **not** claim a population-level 1% selection-error guarantee.
- **Primary Paired Target vs Descriptive Composite:** Paired Holm-Bonferroni sign-flip tests (`alpha = 0.05`, `ROPE = ±0.01`, `min_rank_gap = 0.25`, `paired_coverage >= 0.75`) operate strictly on Stage B `predictive_quality` fixed-baseline skill (`[-1.0, 1.0]`). The 5-component `overall_complete_automl` composite (`0.45 / 0.20 / 0.15 / 0.10 / 0.10`) is a **predeclared descriptive multi-criteria suite index** (where `predictive_quality`, `generalization`, and `robustness` lie in `[-1, 1]`, while `reliability` and `compute_efficiency` lie in `[0, 1]`); any divergence between the Stage B `predictive_quality` leader and `overall_complete_automl` composite leader is explicitly surfaced (`estimand_divergence_warning`) and never hidden.

## 1. Inference Unit, Seed Handling & Power Analysis (`30 datasets × 2 seeds`)
The independent statistical inference unit is the **dataset** (`N_B = 30`), **never** `dataset × seed`. Seeds (`[303, 404]`) are averaged within each dataset before hypothesis testing.

### Power Simulation & Empirical Sensitivity Analysis
Using exact non-central $t$ power (`scipy.stats.nct`) and 1,500-replicate Monte Carlo checks (`scripts/gc2_power_simulation.py`, $\alpha = 0.05$, Holm-Bonferroni worst-case $\alpha / 9 = 0.00556$ across $K=10$ systems):

| Design (`N × S = 60` runs/entrant) | $r = \sigma_{\text{seed}} / \sigma_{\text{ds}}$ | Power ($d_z=0.50$, unadj / Holm-9) | Power ($d_z=0.65$, unadj / Holm-9) | Power ($d_z=0.80$, unadj / Holm-9) |
|---|---:|---:|---:|---:|
| `N=30 × S=2` (Pre-registered Stage B) | `0.15` | `0.75 / 0.41` | `0.93 / 0.70` | `0.99 / 0.90` |
| `N=30 × S=2` (Pre-registered Stage B) | `0.30` | `0.74 / 0.39` | `0.92 / 0.68` | `0.99 / 0.89` |
| `N=30 × S=2` (Pre-registered Stage B) | `0.50` | `0.70 / 0.36` | `0.90 / 0.64` | `0.98 / 0.86` |
| `N=30 × S=2` (Empirical V2 ratio) | `0.65` | `0.66 / 0.31` | `0.86 / 0.58` | `0.97 / 0.81` |
| `N=12 × S=5` (Alternative) | `0.30` | `0.35 / 0.09` | `0.53 / 0.18` | `0.70 / 0.32` |
| `N=6 × S=10` (Alternative) | `0.30` | `0.17 / 0.03` | `0.25 / 0.05` | `0.36 / 0.08` |

Empirical measurement on V2 `official_automl_qual_v2/results.json` (`autogluon_tabular` vs `flaml_automl`, 8 datasets × 5 seeds) yielded between-dataset `SD = 0.3160` and within-dataset seed `SD = 0.2047` ($r = 0.648$). Under a fixed 600-run confirmatory budget, **`30 × 2` strictly dominates `12 × 5` and `6 × 10`**. Because `30 × 2` has `< 45%` Holm-9 power for moderate effects ($d_z \le 0.50$), the protocol explicitly separates clear superiority (`VERIFIED_WINNER`), practical equivalence (`VERIFIED_TIE`), and underpowered/mixed evidence (`INCONCLUSIVE`).

## 2. Cohort-Independent Fixed-Baseline Skill Transformations (Zero Competitor Min-Max)
Cohort min-max normalization is **forbidden** in official GC2 inference and scoring so adding or removing entrants never alters any other system's score or paired difference. Raw metrics remain permanently stored alongside fixed-reference skill scores in $[-1.0, 1.0]$ (`0.0` = naive baseline, `1.0` = oracle):

- **Binary `roc_auc`:** $\text{skill} = \operatorname{clip}(2 \cdot (\text{ROC\_AUC} - 0.5), -1, 1)$ against chance baseline `0.5`.
- **Binary `pr_auc`:** Piecewise skill vs test positive prevalence $\pi$: $(\text{PR\_AUC} - \pi)/(1-\pi)$ if $\ge \pi$, else $\operatorname{clip}((\text{PR\_AUC}-\pi)/\pi, -1, 0)$.
- **Multiclass `neg_log_loss`:** $\text{skill} = \operatorname{clip}(1 - L_{\text{model}} / \max(L_{\text{dummy}}, 10^{-12}), -1, 1)$ against the Laplace-smoothed training class-prior dummy model (or uniform $1/C$ fallback if `y_train` absent).
- **Regression `norm_rmse_skill`:** $\text{skill} = \operatorname{clip}(1 - \text{RMSE} / \max(\text{RMSE}_{\text{dummy}}, 10^{-12}), -1, 1)$ against training-mean predictor (`train_mean_dummy`).
- **Missing Probability Policy:** Probabilistic pre-registered tasks without valid `y_proba` fail with `MISSING_PROBABILITIES`; `balanced_accuracy` is never silently substituted.

## 3. Two-Part Failure Accounting, Fixed Composite & Verdict Rules
- **Part 1 — Predictive Quality (Valid Runs) & Anti-Survivorship:** Mean skill, clustered bootstrap CIs, and paired hypothesis tests are computed strictly over **valid completed runs** (no arbitrary `-0.05` distortion in $d_z$ or paired means). Entrant failures (`MODEL_FAILURE`, `TIMEOUT`, `BUDGET_OVERRUN`, `MISSING_PROBABILITIES`, `UNSUPPORTED_TASK`, `INSTALL_FAILURE`, `ENTRANT_OOM`, `INVALID_ARTIFACT`, `CANCELLED`) receive non-completion ordinal dataset ranks strictly below all valid entrants on that dataset and lose pairwise in Bradley-Terry MLE (`compute_bradley_terry_mle`).
- **Part 2 — Reliability & Infrastructure Separation:** `completion_rate = valid_runs / max(1, valid_runs + entrant_failures)`. Pre-registered contingency infrastructure failures (`WORKER_OOM_HOST`, `INFRA_CORRUPTION`, `ARTIFACT_TRANSFER_FAILURE`, `HARDWARE_INTERRUPT`) are tracked as `infra_invalid_runs` and never penalize entrant completion rate.
- **Zero-Disappearance Rule:** All eligible entrants remain visible across all 8 leaderboards even with zero runs or 100% failure rates.
- **Overall Complete AutoML Composite (`0.45 / 0.20 / 0.15 / 0.10 / 0.10`):** Requires all 5 components (`predictive_quality`, `generalization`, `reliability`, `robustness`, `compute_efficiency`). Missing any component leaves `composite_score = None` and `composite_status = "INCOMPLETE_COMPONENTS"` (never renormalized or substituted from predictive quality).
- **Verdicts (`compute_gc2_leaderboards_and_verdict`):** Only **Stage B confirmatory** runs may yield `VERIFIED_WINNER` (`p_adj <= 0.05`, `mean_diff >= 0.01`, `ci_low > 0`, `rank_gap >= 0.25`, `paired_coverage >= 0.75`, `completion_delta >= -0.10` across all qualified opponents) or `VERIFIED_TIE` (`95% CI` within `[-0.01, +0.01]`, `paired_coverage >= 0.75`, `rank_gap < 0.25`). Stage A screening, Stage C robustness, and Stage D clean-worker replay alone always return `INCOMPLETE` for official championship verdicts.
