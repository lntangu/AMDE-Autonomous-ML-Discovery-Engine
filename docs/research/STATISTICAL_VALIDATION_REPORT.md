# AMDE V8 Statistical Validation Report — Regression Ensemble Weighting

Source data: [`evidence/regression_comparison.json`](../../evidence/regression_comparison.json) (cluster unit = mean RMSE across 5 seeds `[0, 1, 2, 3, 4]` per dataset).

## Experimental Design

- Strategies evaluated strictly out-of-sample (5-fold OOF inside `X_train` only; zero test leakage):
  - `best_single`: single lowest-OOF-RMSE base learner
  - `greedy_early`: legacy Caruana forward selection (`max_steps=20`, `early_stop=True`)
  - `greedy_50`: Caruana forward selection (`max_steps=50`, `early_stop=False`)
  - `simplex_fista`: exact Euclidean projection onto the probability simplex via scaled residual FISTA with adaptive gradient restart
- Corpora (`n=7` clusters total): `1` real offline dataset (`sklearn_diabetes_efron2004`, BSD-3-Clause) and `6` synthetic stress regimes (`friedman1`, `friedman2`, `friedman3`, `collinear_interaction`, `heteroscedastic_t4`, `piecewise_smooth`).

## Results (5-Seed Dataset-Cluster Means)

| Dataset | Origin | `best_single` | `greedy_early` | `greedy_50` | `simplex_fista` |
|---|---|---:|---:|---:|---:|
| `sklearn_diabetes_efron2004` | `real_stdlib` | `60.29439` | `57.96234` | `57.82628` | `57.83015` |
| `friedman1_n600` | `synthetic_stress` | `1.66759` | `1.64048` | `1.6397` | `1.63962` |
| `friedman2_n600` | `synthetic_stress` | `17.80519` | `17.80519` | `17.77092` | `17.76367` |
| `friedman3_n600` | `synthetic_stress` | `0.06897` | `0.06947` | `0.06926` | `0.06927` |
| `collinear_interaction_n500` | `synthetic_stress` | `0.91724` | `0.87698` | `0.87279` | `0.87257` |
| `heteroscedastic_t4_n500` | `synthetic_stress` | `1.9015` | `1.91189` | `1.91127` | `1.91213` |
| `piecewise_smooth_n500` | `synthetic_stress` | `0.59216` | `0.58942` | `0.58977` | `0.5897` |

## Paired Cluster-Level Inference vs `greedy_early`

- `greedy_50`: `6/7` cluster wins, mean RMSE delta `-0.025111`, exact two-sided sign-flip `p = 0.04688`.
- `simplex_fista`: `5/7` cluster wins, mean RMSE delta `-0.025523`, exact two-sided sign-flip `p = 0.10938`.

## Verdict

**`INCONCLUSIVE_UNDERPOWERED_FOR_DEFAULT_PROMOTION`**

Why:
1. Only `1` real dataset was evaluated offline (`6` are synthetic stress regimes).
2. `n=7` clusters is strictly below the mandatory `n >= 12` independent real-dataset confirmatory power floor required to survive Holm-Bonferroni (`m=5`, `alpha=0.05`).
3. `greedy_50` (`p = 0.04688` unadjusted) does not clear Holm-adjusted significance across multiple comparisons, and `simplex_fista` yields `p = 0.10938`.

Decision: keep `mode="greedy", early_stop=True` as the backwards-compatible default (accelerated `10.04×` with `0.0` parity diff), expose `mode="simplex"` and `early_stop=False` as opt-in, and gate default promotion on `OPT-08` (`n >= 12` real regression families).

## Historical 10×5 Real Reference (`evidence/classic_regression_ensemble_eval_v2_ra.json`)

Retained untouched: `amde_oof_caruana_full` mean rank `1.889`, `amde_oof_caruana_full_ra` `2.5` (`wins_5of5: 4`, `0` crashes/OOM/timeouts), `autogluon_tabular` `3.9`, `amde_oof_caruana_sklearn` `4.571`, `amde_oof_caruana_sklearn_ra` `6.4`.
