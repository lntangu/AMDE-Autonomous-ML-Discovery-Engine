# AMDE Championship Arena Report — `official_discovery_compute_qual_v2`

- **Protocol Version:** `1.0.0`
- **Championship:** `discovery`
- **Suite:** `full_v6`
- **Officiality:** `OFFICIAL_SANDBOXED`
- **Seeds:** `[11, 23, 37, 53, 71]`
- **Official Verdict:** `INCONCLUSIVE` — random_search_discovery has lower mean rank than amde_v6_full, but difference is not statistically significant at alpha=0.05 (mean_diff=+0.0180, p=0.3906, n_units=8).

- **Statistical Units:** `n_independent_units=8` (`ood_task`), `n_seeds=5`, `task_x_seed_observations=40`

## Overall Standings

| Rank | Entrant ID | Mean Rank | Median Rank | Win Rate | Elo (Secondary) | Failures | Holm p vs Ref |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `random_search_discovery` | 2.0000 | 2.0000 | 0.8000 | 1627.6000 | 0 | - |
| 2 | `amde_v6_full` | 2.8750 | 2.5000 | 0.6250 | 1563.5000 | 0 | - |
| 3 | `standard_gp_discovery` | 3.0000 | 2.5000 | 0.6000 | 1523.8000 | 0 | - |
| 4 | `amde_v6_no_motifs` | 3.5000 | 3.5000 | 0.5000 | 1501.7000 | 0 | - |
| 5 | `optuna_tpe_discovery` | 4.1250 | 5.0000 | 0.3750 | 1435.8000 | 0 | - |
| 6 | `regularized_evolution_discovery` | 5.5000 | 6.0000 | 0.1000 | 1347.6000 | 0 | - |

## Search Operator & Budget Telemetry

| Entrant ID | Mean Init Pop | Mean Generations | Mutations | Crossovers | Aging Evictions | Unique Evals | Overruns |
|---|---:|---:|---:|---:|---:|---:|---:|
| `amde_v6_full` | 24.0000 | 320.4000 | 1319 | 283 | 0 | 162.4000 | 0 |
| `amde_v6_no_motifs` | 24.0000 | 315.2000 | 1277 | 299 | 0 | 160.2000 | 0 |
| `optuna_tpe_discovery` | 0.0000 | 147.0000 | 0 | 0 | 0 | 147.0000 | 0 |
| `random_search_discovery` | 0.0000 | 0.0000 | 0 | 0 | 0 | 176.4000 | 0 |
| `regularized_evolution_discovery` | 8.0000 | 97.2000 | 585 | 0 | 486 | 105.2000 | 0 |
| `standard_gp_discovery` | 12.0000 | 121.6000 | 618 | 199 | 0 | 133.6000 | 0 |
