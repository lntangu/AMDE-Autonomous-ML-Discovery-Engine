# AMDE Championship Arena — Competitor Readiness Matrix

- **Protocol Version:** `1.0.0`
- **Audit Date:** `2026-12-08`
- **Linux Host Probe:** WSL Ubuntu, Python `3.14.4` (`VERIFIED_LOCAL: 15`, `INCOMPATIBLE: 2`, `NOT_INSTALLED: 12`, `PAPER_REFERENCE_ONLY: 2`)
- **Windows Host Probe:** Windows 11, CPython `3.14.7`, Quadro P2000 4 GB CUDA (`VERIFIED_LOCAL: 17`, `INCOMPATIBLE: 0`, `NOT_INSTALLED: 12`, `PAPER_REFERENCE_ONLY: 2`)

## 1. Priority External Competitors & Current Qualification Gaps

| Priority Competitor | Category | License | Dev Host Status (Linux / Windows) | Official Qualification Blockers |
|---|---|---|---|---|
| **AutoGluon (`autogluon_tabular`)** | `complete_automl_system` | `Apache-2.0` | `NOT_INSTALLED` / `NOT_INSTALLED` | Heavy multi-framework stack (PyTorch/LightGBM/CatBoost/fastai) intentionally kept out of core dev env; run only inside dedicated isolated worker containers with pinned versions and matched CPU/GPU/RAM quotas. |
| **FLAML (`flaml_automl`)** | `complete_automl_system` | `MIT` | `INCOMPATIBLE` (`2.8.0` fails fresh WSL import: `libgomp.so.1` missing) / `VERIFIED_LOCAL` (`2.8.0`) | Runs locally on Windows 11 and works in environments with OpenMP (`libgomp.so.1`). Fresh Linux worker containers must explicitly install `libgomp1`. |
| **TabPFN v2 (`tabpfn_fm`)** | `tabular_foundation_model` | `Apache-2.0` (code; Prior Labs weight terms apply) | `NOT_INSTALLED` / `NOT_INSTALLED` | Requires dedicated GPU (`CUDA`) or bounded CPU env, pretrained checkpoint provenance pinning, weight-license compliance, and sample/feature ceiling (`<=10k` / track-specific) enforcement. |
| **TabICL (`tabicl_fm`)** | `tabular_foundation_model` | `BSD-3-Clause` (verify weight terms) | `NOT_INSTALLED` / `NOT_INSTALLED` | Pretrained weights and PyTorch CUDA environment must run inside isolated `tabular_foundation_model` container tracks separately from AutoML systems. |
| **OpenEvolve (`openevolve`)** | `discovery_system` (`llm_assisted_byom`) | `Apache-2.0` | `NOT_INSTALLED` / `NOT_INSTALLED` | Requires LLM provider endpoint, pinned prompt/token/cost cap ledger (`LLMCostRecord`), and sandboxed evaluator harness (`--network=none` after proxy-mediated LLM call accounting). |
| **ShinkaEvolve (`shinkaevolve`)** | `discovery_system` (`llm_assisted_byom`) | `Apache-2.0` | `NOT_INSTALLED` / `NOT_INSTALLED` | Requires external package installation in isolated container plus standardized LLM budget & token telemetry adapter. |
| **CodeEvolve (`codeevolve`)** | `discovery_system` (`llm_assisted_byom`) | `Apache-2.0` | `NOT_INSTALLED` / `NOT_INSTALLED` | Same isolation, token metering, and reproducibility constraints as OpenEvolve / ShinkaEvolve. |
| **AlphaEvolve (`alphaevolve_ref`)** | `discovery_system` (`llm_assisted_byom`) | `Proprietary / Reference Materials` | `PAPER_REFERENCE_ONLY` | Closed proprietary Google DeepMind system without reproducible public CLI execution; strictly excluded from measured head-to-head leaderboards. |
| **FunSearch (`funsearch`)** | `discovery_system` (`llm_assisted_byom`) | `Apache-2.0` | `PAPER_REFERENCE_ONLY` | Reference repository requires custom external LLM sampler infrastructure and prompt engineering not packaged as a standalone comparable CLI. |

---

## 2. Complete 31-Entrant Readiness Registry

All runs on the dev host are currently `SMOKE_NON_OFFICIAL` / `UNSANDBOXED_LOCAL_NON_OFFICIAL`. **Official comparison qualification** additionally requires execution inside the isolated [Official Sandboxed Runner](OFFICIAL_RUNNER_SPEC.md) with `RunOfficiality.OFFICIAL_SANDBOXED`.

### Championship 01 — AutoML & Tabular Entrants (`17` Entrants)

| Entrant ID | Registered Category | Installed Ver (Linux / Win) | License | Live Probe Status (Linux / Win) | Tested OS & Py Compat | Required Hardware & Key Dependencies | Eligible for Official Comparison Today? |
|---|---|---|---|---|---|---|---|
| `amde_v5_classifier` | `complete_automl_system` | `6.0.0b1` / `6.0.0b1` | `MIT` | `VERIFIED_LOCAL` / `VERIFIED_LOCAL` | Ubuntu 22.04, Windows, Py `3.10–3.14` | CPU; core `numpy`, `scipy`, `scikit-learn`, `pandas` (`classification` only) | Yes in smoke/local; needs official container run (`OFFICIAL_SANDBOXED`) |
| `flaml_automl` | `complete_automl_system` | `2.8.0` / `2.8.0` | `MIT` | `INCOMPATIBLE` (`libgomp.so.1`) / `VERIFIED_LOCAL` | Windows 11, Linux w/ `libgomp1`; Py `>=3.10` | CPU; `flaml>=2.1.0`, `libgomp1`, `lightgbm`/`xgboost` | Needs `libgomp1` Linux container image + `OFFICIAL_SANDBOXED` run |
| `autogluon_tabular` | `complete_automl_system` | `NOT_INSTALLED` | `Apache-2.0` | `NOT_INSTALLED` / `NOT_INSTALLED` | Linux/Windows Python `3.10–3.12` (3.14 wheel availability varies) | CPU or GPU; `autogluon.tabular` + isolated env | No — requires dedicated isolated container adapter |
| `auto_sklearn` | `complete_automl_system` | `NOT_INSTALLED` | `BSD-3-Clause` | `NOT_INSTALLED` / `NOT_INSTALLED` | Linux only; older Py `<=3.10` / SMAC/SWIG constraints | Linux CPU; `auto-sklearn` | No — legacy build constraints, requires dedicated legacy container |
| `h2o_automl` | `complete_automl_system` | `NOT_INSTALLED` | `Apache-2.0` | `NOT_INSTALLED` / `NOT_INSTALLED` | Linux/Windows; requires JVM (`>=8`/`11`) | CPU + JVM + RAM; `h2o` | No — requires JVM-enabled container |
| `tpot_automl` | `complete_automl_system` | `NOT_INSTALLED` | `LGPL-3.0` | `NOT_INSTALLED` / `NOT_INSTALLED` | Linux/Windows; Py `3.10–3.12` | CPU; `tpot`, `scikit-learn` | No — not installed; LGPL container isolation needed |
| `lightgbm_model` | `model_only` | `4.7.0` / `4.7.0` | `MIT` | `INCOMPATIBLE` (`libgomp.so.1`) / `VERIFIED_LOCAL` | Windows 11, Linux w/ `libgomp1`; Py `3.10–3.14` | CPU; `lightgbm>=4.0`, `libgomp1` | Needs `libgomp1` Linux container + `OFFICIAL_SANDBOXED` run |
| `xgboost_model` | `model_only` | `2.1.4` / `2.1.4` | `Apache-2.0` | `VERIFIED_LOCAL` / `VERIFIED_LOCAL` | Linux & Windows; Py `3.10–3.14` | CPU (GPU optional); `xgboost>=2.0.0` | Yes on CPU after official container execution |
| `catboost_model` | `model_only` | `1.2.10` / `1.2.10` | `Apache-2.0` | `VERIFIED_LOCAL` / `VERIFIED_LOCAL` | Linux & Windows; Py `3.10–3.14` | CPU (GPU optional); `catboost>=1.2.0` | Yes on CPU after official container execution |
| `random_forest_model` | `model_only` | `1.9.1` / `1.9.1` | `BSD-3-Clause` | `VERIFIED_LOCAL` / `VERIFIED_LOCAL` | Linux & Windows; Py `3.10–3.14` | CPU; `scikit-learn>=1.3` | Yes on CPU after official container execution |
| `extra_trees_model` | `model_only` | `1.9.1` / `1.9.1` | `BSD-3-Clause` | `VERIFIED_LOCAL` / `VERIFIED_LOCAL` | Linux & Windows; Py `3.10–3.14` | CPU; `scikit-learn>=1.3` | Yes on CPU after official container execution |
| `hist_gbdt_model` | `model_only` | `1.9.1` / `1.9.1` | `BSD-3-Clause` | `VERIFIED_LOCAL` / `VERIFIED_LOCAL` | Linux & Windows; Py `3.10–3.14` | CPU; `scikit-learn>=1.3` | Yes on CPU after official container execution |
| `mlp_sklearn_model` | `model_only` | `1.9.1` / `1.9.1` | `BSD-3-Clause` | `VERIFIED_LOCAL` / `VERIFIED_LOCAL` | Linux & Windows; Py `3.10–3.14` | CPU; `scikit-learn>=1.3` | Yes on CPU after official container execution |
| `tabm_model` | `model_only` | `NOT_INSTALLED` | `Apache-2.0` | `NOT_INSTALLED` / `NOT_INSTALLED` | Linux/Windows; PyTorch env | GPU strongly recommended (`supports_gpu=True`); `tabm`, `torch` | No — requires isolated PyTorch container |
| `realmlp_pytabkit` | `model_only` | `NOT_INSTALLED` | `Apache-2.0` | `NOT_INSTALLED` / `NOT_INSTALLED` | Linux/Windows; PyTorch env | GPU/CPU (`supports_gpu=True`); `pytabkit`, `torch` | No — requires isolated container |
| `tabpfn_fm` | `tabular_foundation_model` | `NOT_INSTALLED` | `Apache-2.0` + Weight Terms | `NOT_INSTALLED` / `NOT_INSTALLED` | Linux/Windows; PyTorch + CUDA preferred | GPU (`CUDA`, `>=4 GB` VRAM) or slower CPU; `tabpfn`, `torch` | No — requires weight provenance + separate FM track container |
| `tabicl_fm` | `tabular_foundation_model` | `NOT_INSTALLED` | `BSD-3-Clause` | `NOT_INSTALLED` / `NOT_INSTALLED` | Linux/Windows; PyTorch | GPU (`supports_gpu=True`); `tabicl`, `torch` | No — requires weight provenance + separate FM track container |

### Championship 02 — Autonomous Algorithm-Discovery Systems (`14` Entrants)

| Entrant ID | Discovery Category | Installed Ver (Linux / Win) | License | Live Probe Status (Linux / Win) | Tested OS & Py Compat | Required Hardware & Key Dependencies | Eligible for Official Comparison Today? |
|---|---|---|---|---|---|---|---|
| `amde_v6_full` | `model_free_non_llm` | `6.0.0b1` / `6.0.0b1` | `MIT` | `VERIFIED_LOCAL` / `VERIFIED_LOCAL` | Ubuntu, Windows; Py `3.10–3.14` | CPU (optional C99/CUDA acceleration); `numpy`, `scipy` | Needs `OFFICIAL_SANDBOXED` full `full_v6` multi-seed run |
| `amde_v6_no_motifs` | `model_free_non_llm` | `6.0.0b1` / `6.0.0b1` | `MIT` | `VERIFIED_LOCAL` / `VERIFIED_LOCAL` | Ubuntu, Windows; Py `3.10–3.14` | CPU; `numpy`, `scipy` | Internal ablation control (`OFFICIAL_SANDBOXED` pending) |
| `amde_v6_no_egraph` | `model_free_non_llm` | `6.0.0b1` / `6.0.0b1` | `MIT` | `VERIFIED_LOCAL` / `VERIFIED_LOCAL` | Ubuntu, Windows; Py `3.10–3.14` | CPU; `numpy`, `scipy` | Internal ablation control (`OFFICIAL_SANDBOXED` pending) |
| `amde_v6_no_behavioral_dedup` | `model_free_non_llm` | `6.0.0b1` / `6.0.0b1` | `MIT` | `VERIFIED_LOCAL` / `VERIFIED_LOCAL` | Ubuntu, Windows; Py `3.10–3.14` | CPU; `numpy`, `scipy` | Internal ablation control (`OFFICIAL_SANDBOXED` pending) |
| `random_search_discovery` | `model_free_non_llm` | `6.0.0b1` / `6.0.0b1` | `MIT` | `VERIFIED_LOCAL` / `VERIFIED_LOCAL` | Ubuntu, Windows; Py `3.10–3.14` | CPU; `numpy`, `scipy` | Yes as baseline (`OFFICIAL_SANDBOXED` pending) |
| `standard_gp_discovery` | `model_free_non_llm` | `6.0.0b1` / `6.0.0b1` | `MIT` | `VERIFIED_LOCAL` / `VERIFIED_LOCAL` | Ubuntu, Windows; Py `3.10–3.14` | CPU; `numpy`, `scipy` | Yes as baseline (`OFFICIAL_SANDBOXED` pending) |
| `regularized_evolution_discovery` | `model_free_non_llm` | `6.0.0b1` / `6.0.0b1` | `MIT` | `VERIFIED_LOCAL` / `VERIFIED_LOCAL` | Ubuntu, Windows; Py `3.10–3.14` | CPU; `numpy`, `scipy` | Yes as baseline (`OFFICIAL_SANDBOXED` pending) |
| `optuna_tpe_discovery` | `model_free_non_llm` | `5.0.0` / `5.0.0` | `MIT` | `VERIFIED_LOCAL` / `VERIFIED_LOCAL` | Ubuntu, Windows; Py `3.10–3.14` | CPU; `optuna>=3.6.0` | Yes after `full_v6` `OFFICIAL_SANDBOXED` multi-seed run |
| `openevolve` | `llm_assisted_byom` | `NOT_INSTALLED` | `Apache-2.0` | `NOT_INSTALLED` / `NOT_INSTALLED` | Isolated Linux/Win env | CPU + external LLM API endpoint + token ledger | No — not installed & needs standardized/BYOM LLM harness |
| `shinkaevolve` | `llm_assisted_byom` | `NOT_INSTALLED` | `Apache-2.0` | `NOT_INSTALLED` / `NOT_INSTALLED` | Isolated Linux/Win env | CPU + external LLM API endpoint + token ledger | No — not installed & needs LLM harness |
| `codeevolve` | `llm_assisted_byom` | `NOT_INSTALLED` | `Apache-2.0` | `NOT_INSTALLED` / `NOT_INSTALLED` | Isolated Linux/Win env | CPU + external LLM API endpoint + token ledger | No — not installed & needs LLM harness |
| `eoh` | `llm_assisted_byom` | `NOT_INSTALLED` | `MIT` | `NOT_INSTALLED` / `NOT_INSTALLED` | Isolated Linux/Win env | CPU + external LLM API endpoint + token ledger | No — not installed & needs LLM harness |
| `funsearch` | `llm_assisted_byom` | `None` | `Apache-2.0` | `PAPER_REFERENCE_ONLY` | Paper / repo reference | Custom external LLM sampler | **Excluded** from live leaderboard (`PAPER_REFERENCE_ONLY`) |
| `alphaevolve_ref` | `llm_assisted_byom` | `None` | `Proprietary` | `PAPER_REFERENCE_ONLY` | Proprietary / closed | Closed DeepMind infrastructure | **Excluded** from live leaderboard (`PAPER_REFERENCE_ONLY`) |
