# AMDE V7.1.1 → V8.0.1 Migration Guide

Concise guide for upgrading from `amde-automl==7.1.1` to `amde-automl==8.0.1` (live on PyPI, TestPyPI, and GitHub Releases).

## 1. Key Differences at a Glance

| Area | V7.1.1 (`amde-automl==7.1.1`) | V8.0.1 (`amde-automl==8.0.1`) |
|---|---|---|
| Base dependencies | Heavy ML stack installed directly | Stdlib-first (`dependencies = []`); choose `[v8-classic]`, `[v8-aim]`, `[v8-full]`, or `[v7-compat]` |
| Distribution channel | PyPI + GitHub Releases | PyPI + TestPyPI + GitHub Releases (`v8.0.1`, run `52724228774`, PEP 740 attested) |
| Native extension | Optional `amde-v7-native==7.1.1` (Rust) | Pure-Python wheel (`python_fallback`); `amde-v7-native` is **V7.1.1-only** |
| Primary discovery engine | `AMDEClassifier` / `AMDERegressor` / `AMDE4Engine` | `AdaptiveDiscoveryEngine` + `DiscoveryPipeline` (`amde-v8`) |
| Package versions | `amde.__version__ == "7.1.1"` | `amde_v8.__version__ == "8.0.1"` AND `amde.__version__ == "7.1.1"` (compat preserved) |
| Audit & replay | SQLite `EventLedger` | Canonical `WalEventLedger`, `ArtifactRegistry`, `ExperimentStore`, `TaskReplaySpec` / `VerificationReceipt` |

## 2. Preserving Existing V7.1.1 Code (`AMDEClassifier` / `AMDERegressor`)

Install `[v7-compat]` to keep existing `from amde import AMDEClassifier, AMDERegressor` code running:

```bash
python -m pip install --upgrade pip
python -m pip install "amde-automl[v7-compat]==8.0.1"
```

*(Disclosed advisory status as of `2026-12-29`: `[v7-compat]` pulls `lightgbm==4.7.0` (`CVE-2026-92786`) and `pillow==13.0.0` (`CVE-2026-137940`). If you do not need GBDTs or `AMDEClassifier`, prefer `[v8-classic]`.)*

## 3. Adopting V8 `AdaptiveDiscoveryEngine` (Zero GBDT / Zero `pandas`)

Replace:
```python
from amde import AMDEClassifier
clf = AMDEClassifier(time_budget=15, random_state=42).fit(X_train, y_train)
```
with:
```python
from pathlib import Path
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine
rep = AdaptiveDiscoveryEngine(Path("./out_ws")).discover_tabular(
    X, y, task="classification", time_budget_s=15.0, seed=42
)
```

## 4. Breaking / Behavioral Notes & Deprecations

- **Do not expect `import amde_v8` to pull `numpy`/`sklearn`/`lightgbm` automatically** when installing bare `amde-automl` without extras.
- **Do not install `amde-v7-native` expecting V8 acceleration** — it only targets V7.1.1's `amde.v7` ACR bridge.
- **`AMDEClassifier` objectives:** Still `accuracy`, `balanced_accuracy`, and `macro_f1` only (`roc_auc`/`neg_log_loss` planned for V8.1.0).
- **Root manifest & paths:** Repository root was curated from `93` to `18` files in PR #76; historical docs/scripts moved to subdirectories tracked in `manifests/v7.5/V7_1_1_ROOT_RELOCATIONS.json` while `v7.1.1` tag and root `SHA256SUMS.txt` remain immutable.
- **Deprecated:** `kernel_ridge` genome alias (use `kernel_svc`) and `research/slm_deprecated/`.
- **Rollback:** `python -m pip uninstall -y amde-automl && python -m pip install "amde-automl==7.1.1"`.
