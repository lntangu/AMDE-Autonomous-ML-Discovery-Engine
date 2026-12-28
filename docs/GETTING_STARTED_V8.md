# Getting Started with AMDE V8.0.0 — Easy Install & Quick Start

- **Distribution:** `amde-automl==8.0.0` (stdlib-first core: `dependencies = []`)
- **Supported Python:** `3.10`, `3.11`, `3.12`, `3.13`, `3.14` (tested in CI on Linux, Windows, and macOS)
- **Historical Anchor:** `amde-automl==7.1.1` (Git tag `v7.1.1`, immutable `SHA256SUMS.txt`)

> **Important Edition & Security Note:** Core `amde-automl==8.0.0` and `[v8-classic]` / `[v8-aim]` install zero GBDT, Pillow, PyTorch, or GPU dependencies. Optional extras `[gbdt]` / `[v7-compat]` (`lightgbm==4.7.0`, `CVE-2026-92786`) and `[anmc-vision]` (`pillow==13.0.0`, `CVE-2026-137940`) currently have no upstream patch and remain explicit opt-in only. `anmc_mode="off"` is the default. **`medical_validity_status: NOT_ESTABLISHED`.**

---

## 1. Choose Your Edition

| Edition | Recommended Install Command | What You Get |
|---|---|---|
| **CLASSIC (CPU-first AutoML)** | `pip install "amde-automl[v8-classic]==8.0.0"` | `numpy`, `scikit-learn`, `psutil`; `amde-v8` CLI, `AdaptiveDiscoveryEngine`, SHA-256 WAL ledger, 6 Domain Packs; zero `amde.aim_ultra` or GBDT deps |
| **AIM Standalone (Discovery)** | `pip install "amde-automl[v8-aim]==8.0.0"` | `psutil`; scientific/algorithm discovery + lazy AMF `4.0.0` bridge; zero GBDT/GPU/LLM deps |
| **FULL Integrated** | `pip install "amde-automl[v8-full]==8.0.0"` | `numpy`, `scikit-learn`, `scipy`, `psutil`; unified V7.5/V8 discovery + optional specialist extras |
| **V7.1.1 Compatibility** | `pip install "amde-automl[v7-compat]==8.0.0"` | Adds `lightgbm`, `xgboost`, `catboost`, `pandas`, `matplotlib` for `AMDEClassifier` / `AMDERegressor` |

---

## 2. Clean Environment Setup (Always Upgrade `pip` First)

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "amde-automl[v8-classic]==8.0.0"
python -m pip check
```

> **Windows Troubleshooting:** If PowerShell blocks script activation, do NOT relax your execution policy—call the venv Python directly: `.\.venv\Scripts\python.exe -m pip install --upgrade pip`. On Windows Python 3.12.10, bundled `ensurepip` installs `pip 25.0.1`, which emits `WARNING: Error parsing dependencies of amde-automl: Invalid version: ''` during `pip check` against PEP 639 `Metadata-Version: 2.4`; upgrading to `pip>=26` resolves it cleanly (verified **7/7** cells passing on `pip 26.3.1`).
>
> **Version Identifiers:** Package metadata `amde-automl` and `amde_v8.__version__` are `"8.0.0"`; `amde.__version__` remains `"7.1.1"` for V7.1.1 compatibility.

### Linux / WSL2 / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "amde-automl[v8-classic]==8.0.0"
python -m pip check
```

---

## 3. Verify Your Installation

```bash
amde-v8 info --human
amde-v8 doctor
amde-v8 anmc status
```

Expected checks:
- `version`: `"8.0.0"`
- `heavy_ml_loaded`: `false` (zero eager `numpy`/`sklearn`/`torch` import overhead)
- `domain_pack_count`: `6`
- `anmc_mode`: `"off"` by default (`AMDE_ANMC_DISABLE=1` kill switch supported)

---

## 4. First Classification & Regression Run (Pure `[v8-classic]`, Zero GBDT)

```python
import tempfile
from pathlib import Path
from sklearn.datasets import load_diabetes, load_wine
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine

with tempfile.TemporaryDirectory() as td:
    ws = Path(td)
    X_c, y_c = load_wine(return_X_y=True)
    clf_rep = AdaptiveDiscoveryEngine(ws / "clf").discover_tabular(
        X_c, y_c, task="classification", time_budget_s=15.0, seed=42
    )
    print("Wine status:", clf_rep.verification_status, "oof_log_loss:", clf_rep.cv_summary.get("selected_oof_log_loss"))

    X_r, y_r = load_diabetes(return_X_y=True)
    reg_rep = AdaptiveDiscoveryEngine(ws / "reg").discover_tabular(
        X_r, y_r, task="regression", time_budget_s=15.0, seed=42
    )
    print("Diabetes status:", reg_rep.verification_status, "oof_rmse:", reg_rep.cv_summary.get("selected_oof_rmse"))
```

For standard scikit-learn `fit(X_train, y_train) -> predict/predict_proba(X_test)` tabular AutoML with GBDTs, install `[v7-compat]` and use `AMDEClassifier` / `AMDERegressor` (see [`GETTING_STARTED.md`](GETTING_STARTED.md)).

---

## 5. Run on Your Own CSV (Zero `pandas` Needed)

```bash
amde-v8 discover --csv my_data.csv --target label --task classification --out ./out_run --engine adaptive --time-budget-s 30
amde-v8 replay --ws ./out_run --bundle <report_artifact_sha256>
```

---

## 6. Clean Uninstall or Rollback to V7.1.1

```bash
python -m pip uninstall -y amde-automl
# Optional rollback to immutable V7.1.1:
python -m pip install "amde-automl==7.1.1"
```
