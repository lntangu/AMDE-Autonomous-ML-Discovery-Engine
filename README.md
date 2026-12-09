# AMDE — Reproducible Tabular AutoML & Auditable Method Discovery

[![CI Matrix](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/workflows/ci.yml/badge.svg?branch=release-amde-automl)](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/workflows/ci.yml)
[![Release v6.0.0](https://img.shields.io/badge/release-v6.0.0%20Stable-10b981.svg)](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v6.0.0)
[![PyPI](https://img.shields.io/badge/pypi-amde--automl%206.0.0-blue.svg)](https://pypi.org/project/amde-automl/)
[![Python Versions](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](pyproject.toml)
[![Platforms](https://img.shields.io/badge/platforms-Ubuntu%20%7C%20Windows-lightgrey.svg)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**AMDE (`amde-automl==6.0.0`)** is an open-source, MIT-licensed Python toolkit for **reproducible tabular AutoML** (`AMDEClassifier`, Production track), **symbolic optimizer discovery** (`amde.v6`, Experimental research track), and **category-separated AutoML benchmarking** (`amde-arena`). It runs on standard CPUs (Linux & Windows, Python 3.10–3.14), requires zero external API keys, and logs every search evaluation into a SHA-256 hash-chained SQLite ledger.

- **Public Web Portal (Cloudflare Pages PWA):** [amde-autonomous-ml-discovery-engine.pages.dev](https://amde-autonomous-ml-discovery-engine.pages.dev/) · [`web/README.md`](web/README.md)
- **GitHub Release & PyPI:** [Release `v6.0.0`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v6.0.0) · [PyPI `amde-automl`](https://pypi.org/project/amde-automl/)
- **5-Minute Quickstart:** [`examples/quickstart.py`](examples/quickstart.py) · [Getting Started (EN)](docs/GETTING_STARTED.md) · [Hướng dẫn Tiếng Việt](docs/GETTING_STARTED_VI.md)
- **Honest Benchmarks & Arena Results:** [Benchmark Transparency Audit](docs/launch/BENCHMARK_TRANSPARENCY.md) · [Arena V2/V2.1 Results](docs/championship/RESULTS_INTERPRETATION.md)
- **Install & Troubleshooting:** [Installation Guide](docs/INSTALLATION.md) · [Documentation Index](docs/USER_GUIDE.md) · [FAQ](docs/FAQ.md) · [Contributing](CONTRIBUTING.md)

---

## 30-Second Quickstart

```bash
pip install amde-automl==6.0.0
# Or install directly from this repository for latest development features:
git clone https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine.git
cd AMDE-Autonomous-ML-Discovery-Engine && pip install -e ".[dev]"
```

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from amde import AMDEClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)

clf = AMDEClassifier(time_budget=10, random_state=42, ledger_path="amde_ledger.sqlite3")
clf.fit(X_train, y_train)
print(f"Test Accuracy: {clf.score(X_test, y_test):.4f} | Pareto models: {len(clf.pareto_frontier_)}")
```

Run the full 10-second verification script (covers Tabular AutoML + `EventLedger` SHA-256 verification + `amde.v6` Symbolic Discovery):

```bash
python examples/quickstart.py
```

---

## Three Modular Subsystems

| Subsystem | Package / CLI | Status | What It Does |
|---|---|---|---|
| **Tabular AutoML (Super Learner)** | `amde.AMDEClassifier`, `amde.AMDE4Engine`, `amde` / `amde2` | **Production Track** | Dynamic Stacking Ensemble across `LightGBM`, `XGBoost`, `CatBoost`, `RandomForest`, `HistGradientBoosting`/`GradientBoosting`, `MLP`, `Linear`, and `KernelSVC`, with training-only preprocessing, duplicate-aware splits, single-use `SealedHoldoutTest`, multi-objective `ParetoArchive` (loss, latency, RAM), and SQLite WAL `EventLedger`. |
| **Symbolic Method Discovery** | `amde.v6` (`SE_QDM_Engine`, `AlgIR`), `amde-v6` | **Experimental Research** | Pure-NumPy symbolic optimizer discovery using congruence-closure `EGraph` canonicalization, 3-trajectory `BehavioralProbe` filtering, 4D `BehavioralMAPElites`, wake-sleep `MotifLibrary`, and `ControlledMetaDiscovery` rollback gates. |
| **Championship Arena** | `amde.arena`, `amde-arena` | **Reproducible Harness** | Offline-containerizable (`Protocol 1.0.0`) competition platform with strict category separation (`complete_automl_system` vs `model_only`), frozen task hashes, Holm-adjusted paired tests, and SHA-256 verified result bundles. |

---

## Honest Empirical Standing & Known Limitations

We publish losing and inconclusive comparisons alongside wins ([full audit](docs/launch/BENCHMARK_TRANSPARENCY.md)):

- **AutoML Championship V2 (`official_automl_qual_v2`, 8 OpenML tasks, 5 seeds, 20s CPU sandbox):**  
  - *Complete AutoML Systems:* `autogluon_tabular` (`mean_rank=1.5714`, `40/40` ok) ranked #1, `flaml_automl` (`2.1429`, `40/40` ok) #2, `amde_v5_classifier` (`2.2857`, `30/40` ok — **25% failure rate on the 2 regression tasks because `AMDEClassifier` currently supports classification only**) #3. Paired IID verdict is **`INCONCLUSIVE`** (`p=0.1406`).  
  - *Model-Only Track (strictly separated):* `xgboost_model` (`2.4286`) led `catboost_model` (`3.2857`), **`INCONCLUSIVE`** (`p=0.9219`).
- **Discovery & Novelty V2 / V2.1 (`official_discovery_*_v2`, `official_novelty_qual_v2_1`):**  
  - `amde_v6_full` improved discovery median over `Random` at `budget=120` in local Campaign 2 (`0.6434` vs `0.5972`), but trailed `random_search_discovery` on Arena V2 `budget=32` / `15s` runs (**`INCONCLUSIVE`**, `p=0.8984` / `p=0.3906`).  
  - On the fresh unseen `fresh_referee_ood_v2` suite (8 tasks × 5 seeds), human baselines `baseline_adamw` (`0.7187`) and `baseline_adam` (`0.7177`) outperformed the top discovered candidate (`0.6769`, `CANDIDATE_NOVEL`). **`0/105`** candidates have third-party independent runner verification or signed human novelty certification (`INDEPENDENTLY_VALIDATED_NOVEL`).
- **Operational Scope:** `AMDEClassifier` currently handles **classification** (not regression). `SealedHoldoutTest` is an in-process workflow guard (not a VM sandbox), and local SQLite `EventLedger` files are tamper-evident rather than externally immutable.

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
