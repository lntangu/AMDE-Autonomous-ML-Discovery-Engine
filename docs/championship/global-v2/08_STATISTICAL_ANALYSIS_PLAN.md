# 08 — Pre-Registered Statistical Analysis Plan (SAP)

**Implementation:** `src/amde/arena/gc2/statistics.py`

## 1. Inference Unit, Seed Handling & Power Analysis (`30 datasets × 2 seeds`)
The independent statistical inference unit is the **dataset** (`N_B = 30`), **never** `dataset × seed`. Seeds (`[303, 404]`) are averaged within each dataset before hypothesis testing.

### Power Simulation & Empirical Sensitivity Analysis
Using exact non-central $t$ power calculations (`scipy.stats.nct`, $\alpha = 0.05$, Holm-Bonferroni worst-case $\alpha / 9 = 0.00556$ across $K=10$ systems):

| Design (`N × S = 60` runs/entrant) | $r = \sigma_{\text{seed}} / \sigma_{\text{ds}}$ | Power ($d_z=0.50$, unadj / Holm-9) | Power ($d_z=0.65$, unadj / Holm-9) | Power ($d_z=0.80$, unadj / Holm-9) |
|---|---:|---:|---:|---:|
| `N=30 × S=2` (Pre-registered Stage B) | `0.15` | `0.75 / 0.41` | `0.93 / 0.70` | `0.99 / 0.90` |
| `N=30 × S=2` (Pre-registered Stage B) | `0.30` | `0.74 / 0.39` | `0.92 / 0.68` | `0.99 / 0.89` |
| `N=30 × S=2` (Pre-registered Stage B) | `0.50` | `0.70 / 0.36` | `0.90 / 0.64` | `0.98 / 0.86` |
| `N=12 × S=5` (Alternative) | `0.30` | `0.35 / 0.09` | `0.53 / 0.18` | — |
| `N=6 × S=10` (Alternative) | `0.30` | `0.17 / 0.03` | `0.25 / 0.05` | — |

Empirical measurement on V2 `official_automl_qual_v2/results.json` (`autogluon_tabular` vs `flaml_automl`, 8 datasets × 5 seeds) yielded between-dataset `SD = 0.3160` and within-dataset seed `SD = 0.2047` ($r = 0.648$). **Key conclusion:** Under a fixed 600-run confirmatory budget, **`30 × 2` dramatically outperforms `12 × 5` or `6 × 10`** because statistical degrees of freedom scale with $N$ datasets, not $S$ seeds. However, `30 × 2` still has `< 45%` Holm-9 power for moderate effects ($d_z \le 0.50$), meaning close contenders will honestly yield `INCONCLUSIVE` rather than a manufactured winner.

## 2. Task-Specific Metrics & Anti-Substitution Policy
- **Classification:** `roc_auc` (balanced binary), `pr_auc` (imbalanced binary), `neg_log_loss` (multiclass), plus diagnostic `brier_score`, `ece` (10-bin), `accuracy`, `balanced_accuracy`, `f1_macro`. Missing probabilities trigger `MISSING_PROBABILITIES` penalty floor—never silent `balanced_accuracy` substitution.
- **Regression:** Scale-invariant `norm_rmse_skill = clip(1.0 - rmse / max(rmse_dummy, 1e-12), -1.0, 1.0)` against train-mean baseline, alongside `rmse`, `mae`, `r2`.

## 3. Ranking, Failure Accounting, Multiple Testing & Verdict Rules
- **Failure Floor:** Failed/timed-out/overrun/cancelled runs receive `normalized_score = -0.05` (strictly below the valid `[0.0, 1.0]` range) in both rankings and paired hypothesis tests (preventing survival bias and preventing crashed entrants from tying lowest-scoring valid entrants).
- **Order-Invariant Ratings:** Bradley-Terry MLE (`compute_bradley_terry_mle`) replaces order-dependent sequential Elo.
- **Paired Inference & CIs:** Dataset-clustered bootstrap (`2,000` replicates), paired sign-flip + Wilcoxon diagnostic, and Holm-Bonferroni correction across all competitors vs leader.
- **Verdicts (`compute_gc2_leaderboards_and_verdict`):** `VERIFIED_WINNER` requires `p_adj <= 0.05`, `mean_diff >= 0.01` (ROPE), `ci_low > 0`, and `rank_gap >= 0.25`; `VERIFIED_TIE` requires the full 95% CI `[-rope_delta, +rope_delta]` and `rank_gap < 0.25`.
- **8 Leaderboards:** `predictive_quality`, `classification`, `regression`, `generalization`, `compute_efficiency`, `reliability`, `robustness`, `overall_complete_automl` (`0.45 / 0.20 / 0.15 / 0.10 / 0.10`).
