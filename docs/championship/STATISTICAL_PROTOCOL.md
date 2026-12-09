# AMDE Championship Arena — Statistical Protocol (`1.0.0`)

## 1. Per-Task Normalization & Missing/Failed Entrants
- Every classification task records `balanced_accuracy`, `roc_auc` (when probabilities are valid), `f1_macro`, `log_loss`, and bounded primary score.
- Every regression task records `rmse`, `mae`, `r2`, and bounded skill proxy; primary higher-is-better selection respects continuous scale.
- Within each track scope, task scores are min-max normalized across valid entrants into `normalized_score` in `[0, 1]` and `normalized_regret = 1 - normalized_score`.
- Entrants returning `status != "ok"` (failure, timeout, unsupported task, not installed) receive `normalized_score = 0.0`, rank at the bottom of that task, and increment `failure_count`. They are **never** silently excluded.

## 2. Aggregated Ranking Metrics
- **Primary Standings:** `mean_rank`, `median_rank`, mean/median raw and normalized scores, `mean_regret`, and `failure_count` across tasks.
- **Secondary Diagnostic:** Pairwise Win/Loss/Tie matrix and deterministic Elo rating (`compute_task_ranks_and_elo`). Elo is always clearly labeled secondary to multi-task mean rank.

## 3. Clustered Uncertainty & Paired Hypothesis Testing
To avoid pseudoreplication across repeated random seeds on the same dataset:
- Repeated seeds for the same `(entrant, task_id)` are clustered by `task_id`.
- Confidence intervals (`clustered_bootstrap_mean_ci`) resample task clusters with replacement (95% percentile CI over bootstrap replicates).
- Paired inference (`paired_cluster_comparison`) performs cluster-level paired sign-flip tests (`paired_sign_flip`) across task-cluster means against the designated reference entrant, followed by Holm-Bonferroni family-wise error adjustment (`adjust_holm`).
- **Minimum Seed Guard:** If `n_seeds < 2` or fewer than 2 matched task clusters exist, `significance_valid = False` and p-values are explicitly flagged invalid for inferential claims.
- Minimum required seed counts for official tiers: **>= 5 seeds** (`min_seeds_research`), **>= 10 seeds** (`min_seeds_final`).
