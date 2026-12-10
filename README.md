# AMDE — Reproducible Tabular AutoML & Auditable Method Discovery

[![CI Matrix](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/workflows/ci.yml/badge.svg?branch=release-amde-automl)](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/workflows/ci.yml)
[![Release v6.0.0](https://img.shields.io/badge/release-v6.0.0%20Stable-10b981.svg)](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v6.0.0)
[![PyPI](https://img.shields.io/badge/pypi-amde--automl%206.0.0-blue.svg)](https://pypi.org/project/amde-automl/)
[![Python Versions](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](pyproject.toml)
[![Platforms](https://img.shields.io/badge/platforms-Ubuntu%20%7C%20Windows-lightgrey.svg)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**AMDE (`amde-automl==6.0.0` release / V7 dev branch)** is an open-source, MIT-licensed Python + optional Rust/WGPU toolkit for **reproducible tabular AutoML** (`AMDEClassifier` & `AMDERegressor`), **auditable discovery & HPO** (`amde.v6` / experimental `amde.v7` with zero CUDA dependencies), and **category-separated AutoML benchmarking** (`amde-arena`). It runs on standard CPUs (Linux & Windows, Python 3.10–3.14), requires zero external API keys, and logs runs into a SHA-256 hash-chained SQLite ledger (`EventLedger`, with standalone JSONL + HMAC bundle verification).

- **Public Web Portal (Cloudflare Pages PWA):** [amde-autonomous-ml-discovery-engine.pages.dev](https://amde-autonomous-ml-discovery-engine.pages.dev/) · [`web/README.md`](web/README.md)
- **GitHub Release & PyPI:** [Release `v6.0.0`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v6.0.0) · [PyPI `amde-automl`](https://pypi.org/project/amde-automl/)
- **Quickstarts & Notebooks:** [`examples/quickstart.py`](examples/quickstart.py) · [Getting Started (EN)](docs/GETTING_STARTED.md) · [Hướng dẫn Tiếng Việt](docs/GETTING_STARTED_VI.md) · [Colab Notebook (`PENDING` hosted run)](notebooks/AMDE_Colab_Quickstart.ipynb) · [Kaggle Notebook (`PENDING` hosted run)](notebooks/AMDE_Kaggle_Tabular_Quickstart.ipynb)
- **Honest Benchmarks & Audits:** [V7 Omega Benchmark & Prior Art](docs/v7/OMEGA_BENCHMARK_AND_PRIOR_ART_REPORT.md) · [Hash-Chained Ledger Architecture](docs/v7/HASH_CHAINED_LEDGER_TECHNICAL_ARTICLE.md) · [Benchmark Transparency Audit](docs/launch/BENCHMARK_TRANSPARENCY.md) · [Arena V2/V2.1 Results](docs/championship/RESULTS_INTERPRETATION.md)
- **Install & Troubleshooting:** [Installation Guide](docs/INSTALLATION.md) · [Documentation Index](docs/USER_GUIDE.md) · [FAQ](docs/FAQ.md) · [Contributing](CONTRIBUTING.md)

---

## 30-Second Quickstart

```bash
pip install amde-automl==6.0.0
# Or install directly from this branch for AMDERegressor & experimental V7 modules:
git clone https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine.git
cd AMDE-Autonomous-ML-Discovery-Engine && pip install -e ".[dev]"
```

```python
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split
from amde import AMDEClassifier, AMDERegressor

# Classification AutoML + Super Learner + EventLedger
Xc, yc = load_breast_cancer(return_X_y=True)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, stratify=yc, random_state=42)
clf = AMDEClassifier(time_budget=10, random_state=42, ledger_path="amde_clf.sqlite3")
clf.fit(Xc_tr, yc_tr)
print(f"Classifier Acc: {clf.score(Xc_te, yc_te):.4f} | Pareto: {len(clf.pareto_frontier_)}")

# Regression AutoML (supports negative-RMSE & R2 scoring)
Xr, yr = load_diabetes(return_X_y=True)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, random_state=42)
reg = AMDERegressor(time_budget=10, random_state=42, ledger_path="amde_reg.sqlite3")
reg.fit(Xr_tr, yr_tr)
print(f"Regressor R2: {reg.score(Xr_te, yr_te):.4f} | Pareto: {len(reg.pareto_frontier_)}")
```

Run the full 10-second verification script (covers Tabular AutoML + `EventLedger` SHA-256 verification + `amde.v6` Symbolic Discovery):

```bash
python examples/quickstart.py
```

---

## Subsystems

| Subsystem | Package / CLI | Status | What It Does |
|---|---|---|---|
| **Tabular AutoML (Super Learner)** | `amde.AMDEClassifier`, `amde.AMDERegressor`, `amde.AMDE4Engine`, `amde` / `amde2` | **Active** *(V7 branch adds `AMDERegressor`)* | Dynamic Stacking Ensemble across `LightGBM`, `XGBoost`, `CatBoost`, `RandomForest`, `HistGradientBoosting`/`GradientBoosting`, `MLP`, `Linear`, and `KernelSVC`, with training-only preprocessing, duplicate-aware splits, single-use `SealedHoldoutTest`, multi-objective `ParetoArchive` (loss, latency, RAM), and SQLite WAL `EventLedger` (+ offline JSONL/HMAC bundles). |
| **Native Discovery & ACR Runtime** | `amde.v7` (`AMDEV7DiscoveryEngine`, `AMDEComputeRuntime`), `rust/` | **Experimental Research** | CUDA-free Rust PyO3 `abi3-py310` bytecode VM (`ByteArray` zero-copy), runtime-dispatched AVX2+FMA/SSE4.2 + Rayon, `wgpu` (Vulkan/DX12/Metal) concurrent CPU+GPU, VoI selection, isolated `ADV_*` co-evolution, typed compositional motifs, and SHA-256 meta-policy ledger. |
| **Symbolic Method Discovery (V6)** | `amde.v6` (`SE_QDM_Engine`, `AlgIR`), `amde-v6` | **Experimental Baseline** | Pure-NumPy symbolic optimizer discovery using congruence-closure `EGraph` canonicalization, 3-trajectory `BehavioralProbe` filtering, 4D `BehavioralMAPElites`, wake-sleep `MotifLibrary`, and `ControlledMetaDiscovery` rollback gates. |
| **Championship Arena** | `amde.arena`, `amde-arena` | **Reproducible Harness** | Offline-containerizable (`Protocol 1.0.0`) competition platform with strict category separation (`complete_automl_system` vs `model_only`), frozen task hashes, Holm-adjusted paired tests, and SHA-256 verified result bundles. |

---

## Honest Empirical Standing & Known Limitations

We publish losing and inconclusive comparisons alongside wins ([V6/Arena audit](docs/launch/BENCHMARK_TRANSPARENCY.md) · [V7 Omega report](docs/v7/OMEGA_BENCHMARK_AND_PRIOR_ART_REPORT.md)):

- **AutoML Championship V2 (`official_automl_qual_v2`, 8 OpenML tasks, 5 seeds, 20s CPU sandbox):**  
  - *Complete AutoML Systems:* `autogluon_tabular` (`mean_rank=1.5714`, `40/40` ok) ranked #1, `flaml_automl` (`2.1429`, `40/40` ok) #2, `amde_v5_classifier` (`2.2857`, `30/40` ok — failed on the 2 regression tasks prior to `AMDERegressor`) #3. Paired IID verdict is **`INCONCLUSIVE`** (`p=0.1406`).  
  - *Model-Only Track (strictly separated):* `xgboost_model` (`2.4286`) led `catboost_model` (`3.2857`), **`INCONCLUSIVE`** (`p=0.9219`).
- **V7 Omega Single Pristine Confirmatory OOD Evaluation (`C1..C8`, `omega_confirmatory_v1.json`, 5 seeds):**  
  - *Throughput:* `V7_Omega_Compute` achieved **`246.06` evals/s** (`495` evals in `2.0117s`) vs `AMDE_V6_Full` (`4.98` evals/s, `10.6` evals) — a **`49.39x` compute-budget throughput gain** without CUDA.  
  - *Quality (`C1..C8`):* Under matched `eval_budget=60`, zero-prior `V7_Omega` reached `0.6910 ± 0.0126` (`13.8` AST nodes) vs `V7_Baseline` (`0.6838`), `AMDE_V6_Full` (`0.6405`), `Random` (`0.6706`), and `RegEvo_LionStyle` (`0.6373`), all Holm $p \ge 0.3125$ (`INCONCLUSIVE`). However, **`Optuna_TPE_Parametric` (`0.7127` / `0.7133`) and human `adam` (`0.7213`) still beat zero-prior `V7_Omega` (`0.6910`)**.
- **Discovery & Novelty V2 / V2.1 (`official_discovery_*_v2`, `official_novelty_qual_v2_1`):**  
  - On `fresh_referee_ood_v2`, human `baseline_adamw` (`0.7187`) and `baseline_adam` (`0.7177`) outperformed the top discovered V6 candidate (`0.6769`). **`0/105`** candidates have third-party independent runner verification.
- **Security & Workflow Scope:** `EventLedger` detects post-hoc SQLite/JSONL modifications relative to a saved head hash or HMAC key, **but** cannot prove host-OS isolation or detect undisclosed out-of-band scripts. `SealedHoldoutTest` and `ConfirmatoryOODGuard` are in-process Python workflow guards rather than adversarial OS/VM sandboxes.

---

## Documentation Map

| Guide | Purpose | Link |
|---|---|---|
| **Getting Started (5 Min)** | End-to-end walkthrough of Tabular AutoML, `EventLedger`, and `amde-v6` | [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md) |
| **Hướng dẫn Bắt đầu (Tiếng Việt)** | Tài liệu khởi chạy nhanh 5 phút bằng tiếng Việt | [`docs/GETTING_STARTED_VI.md`](docs/GETTING_STARTED_VI.md) |
| **Installation Guide** | Python 3.10–3.14, Linux/Windows, extras (`tabular`, `arena`, `v6-torch`), upgrades | [`docs/INSTALLATION.md`](docs/INSTALLATION.md) |
| **User Guide** | `AMDEClassifier`, `AMDE4Engine`, `SealedHoldoutTest`, `amde-v6`, `amde-arena` CLI | [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) |
| **Architecture Overview** | Unified map of V5 AutoML, V6 SE-QDM Discovery, Hardware Profile, and Arena | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| **Benchmark Transparency** | Audited ledger of all v4/v5/v6/Arena V1/V2/V2.1 results & reproduction steps | [`docs/launch/BENCHMARK_TRANSPARENCY.md`](docs/launch/BENCHMARK_TRANSPARENCY.md) |
| **Performance Profile** | Measured startup, hardware-detection optimization, and runtime profiling | [`docs/launch/PERFORMANCE_PROFILE.md`](docs/launch/PERFORMANCE_PROFILE.md) |
| **FAQ & Contributing** | Honest answers on comparisons/limits + dev & verification workflow | [`docs/FAQ.md`](docs/FAQ.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) |

---

## Citation

```bibtex
@software{lnta2026amde,
  author = {LNTA},
  title = {AMDE: Autonomous Machine Learning and Method Discovery Engine},
  year = {2026},
  url = {https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine},
  license = {MIT}
}
```
