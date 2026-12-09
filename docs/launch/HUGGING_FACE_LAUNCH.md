# Hugging Face Launch & Static Space Plan

**Status:** `PREPARED — REQUIRES OWNER ACTION ON HUGGING FACE ACCOUNT`

---

## 1. Cost-Free Hugging Face Strategy

Consistent with AMDE's $0 infrastructure policy:
- **Zero Paid GPU Spaces:** Do NOT provision paid T4/A10G inference hardware.
- **Two Free Value-Add Surfaces:**
  1. **Hugging Face Community Blog / Article:** Cross-publish an adaptation of [`TECHNICAL_ARTICLE.md`](TECHNICAL_ARTICLE.md) linking to the repo, PyPI package, and transparent Arena V2/V2.1 benchmark tables.
  2. **Optional Free CPU Basic Gradio Space (`amde-quickstart-demo`, max 20s timeout):** If desired later, wrap ONLY bounded `AMDEClassifier(time_budget=8)` + `SE_QDM_Engine(budget=12)` over scikit-learn sample datasets (`load_breast_cancer`, `load_wine`, `load_iris`) with **no arbitrary user file upload / remote code execution**! Or host a free Static Space mirroring `web/` (`sdk: static`).

---

## 2. Hugging Face Community Post Draft

**Title:** *Auditable Tabular AutoML & Offline Method Discovery with AMDE V6 (MIT, CPU-Only)*

```markdown
We released **AMDE V6 (`amde-automl`)**, an open-source, MIT-licensed Python toolkit built for engineers and researchers who want auditable tabular AutoML and reproducible benchmark comparisons on standard CPUs.

### Key Components
- **`AMDEClassifier`:** Scikit-learn-compatible Super Learner (`LightGBM`, `XGBoost`, `CatBoost`, `RandomForest`, `HistGradientBoosting`, `MLP`, `Linear`, `KernelSVC`), duplicate-aware splitting, latency/memory/accuracy Pareto frontier, and SHA-256 SQLite WAL `EventLedger`.
- **`amde.v6` (`SE_QDM_Engine`):** Pure-NumPy symbolic optimizer discovery using congruence-closure `EGraph`, behavioral probing, 4D MAP-Elites, and rollback meta-discovery (`AlgIR`).
- **`amde-arena`:** Category-separated offline Docker benchmarking suite comparing complete AutoML frameworks strictly separately from single models, with Holm-adjusted statistics.

### Quickstart (Zero GPUs, Zero API Keys)
```bash
pip install amde-automl
python examples/quickstart.py
```

### Empirical Honesty First
AMDE does not claim universal superiority:
- In Arena V2 (`8` OpenML tasks, `20s` CPU sandbox), AutoGluon (`1.5714` rank) and FLAML (`2.1429`) ranked ahead of AMDE (`2.2857`, `INCONCLUSIVE`; `AMDEClassifier` currently supports classification only).
- In Arena V2.1, tuned `AdamW` (`0.7187`) and `Adam` (`0.7177`) still beat every discovered rule on fresh unseen OOD tasks (`0.6769`).

Links:
- Repository: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine
- Live Explorer & Arena Standings: https://amde-autonomous-ml-discovery-engine.pages.dev/
- Full Benchmark Audit: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/blob/release-amde-automl/docs/launch/BENCHMARK_TRANSPARENCY.md
```
