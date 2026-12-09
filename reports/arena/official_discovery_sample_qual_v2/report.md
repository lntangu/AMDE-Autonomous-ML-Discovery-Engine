# AMDE Championship Arena Report — `official_discovery_sample_qual_v2`

- **Protocol Version:** `1.0.0`
- **Championship:** `discovery`
- **Suite:** `full_v6`
- **Officiality:** `OFFICIAL_SANDBOXED`
- **Seeds:** `[11, 23, 37, 53, 71]`
- **Official Verdict:** `INCONCLUSIVE` — random_search_discovery has lower mean rank than amde_v6_full, but difference is not statistically significant at alpha=0.05 (mean_diff=+0.0040, p=0.8984, n_units=8).

- **Statistical Units:** `n_independent_units=8` (`ood_task`), `n_seeds=5`, `task_x_seed_observations=40`

## Overall Standings

| Rank | Entrant ID | Mean Rank | Median Rank | Win Rate | Elo (Secondary) | Failures | Holm p vs Ref |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `random_search_discovery` | 2.2500 | 1.5000 | 0.8214 | 1647.4000 | 0 | - |
| 2 | `amde_v6_full` | 2.6250 | 2.5000 | 0.7679 | 1637.9000 | 0 | - |
| 3 | `amde_v6_no_motifs` | 2.6250 | 2.5000 | 0.7679 | 1638.0000 | 0 | - |
| 4 | `standard_gp_discovery` | 4.3750 | 4.5000 | 0.5179 | 1509.4000 | 0 | - |
| 5 | `amde_v6_no_egraph` | 4.7500 | 4.5000 | 0.4643 | 1514.4000 | 0 | - |
| 6 | `optuna_tpe_discovery` | 5.1250 | 6.0000 | 0.4107 | 1426.5000 | 0 | - |
| 7 | `amde_v6_no_behavioral_dedup` | 7.0000 | 7.0000 | 0.1429 | 1318.7000 | 0 | - |
| 8 | `regularized_evolution_discovery` | 7.2500 | 8.0000 | 0.1071 | 1307.9000 | 0 | - |

## Search Operator & Budget Telemetry

| Entrant ID | Mean Init Pop | Mean Generations | Mutations | Crossovers | Aging Evictions | Unique Evals | Overruns |
|---|---:|---:|---:|---:|---:|---:|---:|
| `amde_v6_full` | 6.0000 | 65.8000 | 274 | 55 | 0 | 32.0000 | 0 |
| `amde_v6_no_behavioral_dedup` | 6.0000 | 36.2000 | 142 | 39 | 0 | 32.0000 | 0 |
| `amde_v6_no_egraph` | 6.0000 | 65.0000 | 271 | 54 | 0 | 32.0000 | 0 |
| `amde_v6_no_motifs` | 6.0000 | 65.6000 | 265 | 63 | 0 | 32.0000 | 0 |
| `optuna_tpe_discovery` | 0.0000 | 32.0000 | 0 | 0 | 0 | 32.0000 | 0 |
| `random_search_discovery` | 0.0000 | 0.0000 | 0 | 0 | 0 | 32.0000 | 0 |
| `regularized_evolution_discovery` | 8.0000 | 24.0000 | 158 | 0 | 80 | 32.0000 | 0 |
| `standard_gp_discovery` | 8.0000 | 24.0000 | 132 | 33 | 0 | 32.0000 | 0 |
