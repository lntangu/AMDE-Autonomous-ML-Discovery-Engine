# Reddit Community Launch Drafts

**Status:** `PREPARED — REQUIRES OWNER REVIEW & SUBREDDIT RULE CHECK BEFORE POSTING`

> **Reddit Compliance Reminder:**
> - **`r/MachineLearning`:** Strictly prohibits standalone promotional project posts on the main feed. Post **only** as a comment inside the pinned/periodic **`[D] Self-Promotion Thread`**!
> - **`r/Python`:** Welcomes genuine open-source Python libraries/tools if clearly explained, source-linked, value-focused, and compliant with Reddit's ~90/10 non-promotional participation norm.

---

## 1. `r/Python` Draft (Open-Source Showcase Post)

**Title:** `AMDE v6: MIT-licensed tabular AutoML classifier with SHA-256 SQLite audit ledger and PEP 562 fast startup (Python 3.10–3.14)`

**Body:**
```markdown
Hi r/Python,

I built **AMDE (`amde-automl`)**, an MIT-licensed Python package (`3.10–3.14`, Linux & Windows, CPU-friendly) combining a scikit-learn-compatible tabular AutoML classifier with tamper-evident SQLite provenance and an experimental symbolic optimizer discovery engine.

GitHub: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine  
PyPI: https://pypi.org/project/amde-automl/

### What's interesting from a Python engineering perspective
1. **Tamper-evident SQLite WAL `EventLedger`:** An async daemon writer logs every candidate evaluation and hashes sequential entries (`seq | prev_hash | event_id | experiment_id | payload | timestamp`) from `GENESIS`, with Windows file-lock/WAL close hardening so `TemporaryDirectory` cleanup doesn't hit `WinError 32`.
2. **PEP 562 Lazy Root Exports + Fast `nvidia-smi` Probing:** Profiling showed `HardwareProfile.detect()` was taking `~4.15s` on Windows and `~2.83s` on Linux because finding `nvidia-smi` triggered a cold `import torch`. Moving root exports to module `__getattr__` and probing `nvidia-smi` + `importlib.metadata.version("torch")` cut cold `import amde` from `~3.7s` to `~0.1s` and hardware detection to `~0.15s`.
3. **3-Line Tabular AutoML + Pareto Frontier:** `AMDEClassifier` searches LightGBM, XGBoost, CatBoost, tree ensembles, MLP, linear, and SVM pipelines with training-only preprocessing, duplicate-aware validation splits, and a Top-K `DynamicStackingEnsemble`.

### 10-Second Quickstart
```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from amde import AMDEClassifier

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)

clf = AMDEClassifier(time_budget=10, random_state=42, ledger_path="ledger.sqlite3")
clf.fit(X_tr, y_tr)
print(f"Acc: {clf.score(X_te, y_te):.4f} | Pareto models: {len(clf.pareto_frontier_)}")
```

Or run `python examples/quickstart.py`.

### Honest Boundaries
- `AMDEClassifier` currently supports **classification only** (regression is unsupported).
- We ran an offline Docker head-to-head benchmark (`amde-arena`): AutoGluon (`1.5714` rank) and FLAML (`2.1429`) ranked ahead of AMDE (`2.2857`, `INCONCLUSIVE` $p=0.1406$). Full raw bundles and `SHA256SUMS.txt` are in the repo.

Happy to answer questions about the SQLite WAL writer, PEP 562 lazy imports, or Windows CI fixes!
```

---

## 2. `r/MachineLearning` Comment Draft (ONLY for Pinned `[D] Self-Promotion Thread`)

> **Do NOT post this as a top-level thread on `r/MachineLearning`. Paste only as a comment inside the official `[D] Self-Promotion Thread`.**

```markdown
**[P] AMDE (`amde-automl`) — Reproducible Tabular AutoML, Pure-NumPy Symbolic Optimizer Discovery (`AlgIR` + E-Graph), and Open Category-Separated Championship Arena (MIT, $0 external APIs)**

- **Repo & Quickstart:** https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine (`python examples/quickstart.py` runs in ~10s on CPU)
- **Web Portal & Saved Explorer (Static PWA):** https://amde-autonomous-ml-discovery-engine.pages.dev/
- **What it includes:**
  1. `AMDEClassifier`: tabular Super Learner (LightGBM, XGBoost, CatBoost, sklearn), duplicate-aware train/val splits, Pareto (loss/latency/RAM) frontier, and SHA-256 SQLite WAL `EventLedger`.
  2. `amde.v6`: experimental offline SE-QDM symbolic optimizer discovery using congruence-closure `EGraph` deduplication, 3-trajectory behavioral probes, 4D MAP-Elites, and meta-policy rollback gates.
  3. `amde-arena`: offline-containerizable benchmarking framework separating complete systems vs standalone models with dataset-clustered Holm-adjusted tests.
- **Honest empirical findings (zero SOTA hype):** In our Arena V2/V2.1 qualification (`8` OpenML tasks, `8` OOD optimizer families), AutoGluon & FLAML led AMDE on AutoML IID (`INCONCLUSIVE`), `AMDEClassifier` is classification-only, and tuned `AdamW`/`Adam` still beat our top discovered `AlgIR` rules on fresh unseen OOD tasks (`0.7187` vs `0.6769`). All SHA-256 manifests and losing bundles are published in the repo for inspection.
```
