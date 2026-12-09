# Live 2026-12-08 Competitor Ecosystem & Runtime Audit

All external repository, license, and local package facts below were directly verified via live GitHub metadata checks and `importlib.metadata` inspection on **2026-12-08** (`AUDIT_DATE = "2026-12-08"`).

## 1. Local Environment Audit (Python 3.14.4)

| Package / Entrant Role | Runtime Status | Measured Version |
|---|---|---|
| `amde-automl` (v5 Classifier & v6 SE-QDM) | `VERIFIED_LOCAL` | `6.0.0b1` |
| `lightgbm` | `VERIFIED_LOCAL` | `4.7.0` |
| `xgboost` | `VERIFIED_LOCAL` | `2.1.4` |
| `catboost` | `VERIFIED_LOCAL` | `1.2.10` |
| `flaml` | `VERIFIED_LOCAL` | `2.8.0` |
| `optuna` | `VERIFIED_LOCAL` | `5.0.0` |
| `scikit-learn` / `numpy` / `scipy` / `pandas` | `VERIFIED_LOCAL` | `1.9.1` / `2.5.4` / `1.18.1` / `3.1.0` |
| `torch` | `VERIFIED_LOCAL` | `2.14.1+cpu` |
| `openml` / `pyyaml` | `VERIFIED_LOCAL` | `0.15.1` / `6.0.3` |
| `autogluon`, `auto-sklearn`, `h2o`, `tpot` | `NOT_INSTALLED` | — |
| `tabpfn`, `tabicl`, `openevolve` | `NOT_INSTALLED` | — |

## 2. Live Upstream GitHub & License Audit (`2026-12-08`)

### AutoML, Models & Foundation Models (Championship 01)
- `autogluon/autogluon` (`Apache-2.0`, 10,862 stars, pushed `2026-12-07`)
- `autogluon/tabarena` (`Apache-2.0`, 383 stars, pushed `2026-12-08`)
- `openml/automlbenchmark` (`MIT`, 471 stars, pushed `2026-11-23`)
- `microsoft/FLAML` (`MIT`, 4,431 stars, pushed `2026-12-07`)
- `PriorLabs/TabPFN` (`Apache-2.0` code + Prior Labs model weight terms, 8,610 stars, pushed `2026-12-07`)
- `soda-inria/tabicl` (`BSD-3-Clause`, 1,535 stars, pushed `2026-12-03`)
- `yandex-research/tabm` (`Apache-2.0`, 1,153 stars, pushed `2026-11-07`)
- `dholzmueller/pytabkit` (`Apache-2.0`, 410 stars, pushed `2026-11-01`)
- `microsoft/LightGBM` (`MIT`, 19,061 stars), `dmlc/xgboost` (`Apache-2.0`, 29,072 stars), `catboost/catboost` (`Apache-2.0`, 9,235 stars)
- Legacy compatibility entrants: `automl/auto-sklearn` (`BSD-3-Clause`, 8,148 stars), `EpistasisLab/tpot` (`LGPL-3.0`, 10,062 stars), `h2oai/h2o-3` (`Apache-2.0`, 7,533 stars)

### Algorithm Discovery Systems (Championship 02)
- `google-deepmind/funsearch` (`Apache-2.0`, 1,163 stars)
- `algorithmicsuperintelligence/openevolve` (`Apache-2.0`, 7,968 stars, pushed `2026-12-05`)
- `SakanaAI/ShinkaEvolve` (`Apache-2.0`, 1,584 stars, pushed `2026-12-07`)
- `inter-co/science-codeevolve` (`Apache-2.0`, 161 stars, pushed `2026-11-11`)
- `FeiLiu36/EoH` (`MIT`, 384 stars, pushed `2026-08-06`)
- `AlphaEvolve` (Google DeepMind proprietary, `arXiv 2025`, `PAPER_REFERENCE_ONLY` — zero automated execution claimed)

## 3. Single-Host Hardware Reference Note (`WINDOWS_P2000_LOCAL_REFERENCE`)
A user-supplied empirical hardware reference fixture (`results/arena/reference/windows_p2000_local_reference.json`, Intel Core i7-8850H, 32 GB RAM, NVIDIA Quadro P2000 4 GB VRAM, Windows, Python 3.14.7, PyTorch `2.14.1+cu126`) documents C99 vs CUDA crossover between `dim=131072` (`native_c` 8.782 ms vs `cuda` 10.537 ms) and `dim=196608..1048576` (`cuda` wins with `4.44e-16` max abs error). This is recorded strictly as `USER_SUPPLIED_LOCAL_REFERENCE_SINGLE_HOST`, never as a universal hardware threshold.
