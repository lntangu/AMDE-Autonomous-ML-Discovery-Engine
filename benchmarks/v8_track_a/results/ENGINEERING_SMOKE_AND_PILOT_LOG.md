# Track-A Engineering Smoke & Pilot Log (NOT Performance Evidence)

> **Strictly separated from `full` (`31 × 3 = 93` folds/framework).** Neither `smoke` nor `pilot` is used in any quality claim, ranking, or hypothesis test.

## 1. Engineering `smoke` (`3` synthetic tasks, `15s` budget)
| Run ID | Frameworks | Result | Action / Fix |
|---|---|---|---|
| `52223819049` | All `10` | `6/10` passed `3/3 OK, cg=3/3` (`amde_v8_automl`, `amde_v7_1_1`, `autogluon_tabular`, `mljar_supervised`, `sklearn_rf`, `sklearn_hgb`) | `flaml`/`tpot` hit `sklearn 1.10+` removals; `lightautoml` pulled CUDA `torch`; `gama==23.0.0.post1` pins `scikit-learn<1.3,>=1.1.0` (`NOT_COMPATIBLE_WITH_PY312`) |
| `52224408105` | `flaml`, `tpot`, `lightautoml` | `flaml` **`3/3 OK, cg=3/3`** | `tpot` hit `pkg_resources` removal (`setuptools<81`); `lightautoml` hit `torch.jit.script` removal (`torch>=2.2,<2.7` CPU wheel) |
| `52224903605` | `tpot`, `lightautoml` | `lightautoml` **`3/3 OK, cg=3/3`** | `tpot` hit `TPOTEstimator` `search_space` requirement (`search_space="linear"`) |
| `52225467456` | `tpot` | `binary` + `multiclass` **`OK, cg=2/2`**; `regression` hit `45s` smoke grace (`max_time_mins>=0.5` forced `30s` eval) | Verified process-group kill & cgroup; proceeds cleanly under `full` (`60s + 30s` grace) |

## 2. Offline `--network=none` `pilot` (`4` smallest OpenML tasks: `wdbc`, `eucalyptus`, `boston`, `space_ga`, fold `0`, `30s`)
- Run `52224912821` (`7` frameworks: `amde_v8_automl`, `amde_v7_1_1`, `flaml`, `autogluon_tabular`, `mljar_supervised`, `sklearn_rf`, `sklearn_hgb`): **`28/28 OK`, `cgroup_ok=28/28`**, zero network errors.
- Run `52225477007` (`lightautoml`): **`4/4 OK`, `cgroup_ok=4/4`**, zero network errors.
- *(Total: `32/32 OK`, used strictly to validate offline OpenML cache & container limits prior to `full`.)*
