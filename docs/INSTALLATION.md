# AMDE Installation & Environment Guide

**Supported Python Versions:** `3.10`, `3.11`, `3.12`, `3.13`, `3.14`  
**Supported Platforms:** Ubuntu Linux (`22.04+`), WSL2 Linux, Windows (`10`, `11`, `Server 2022`), macOS (pure-Python/scientific wheels; not benchmarked on physical macOS hardware in CI)

---

## 1. Quick Installation (Clean Environment Recommended)

Always use a dedicated virtual environment so AMDE's gradient-boosting and scikit-learn dependencies do not conflict with system packages.

### Linux / macOS

```bash
python3 -m venv amde_env
source amde_env/bin/activate
python -m pip install --upgrade pip
pip install amde-automl
```

### Windows (PowerShell)

```powershell
python -m venv amde_env
.\amde_env\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install amde-automl
```

> **Core Dependencies Installed Automatically:** `numpy`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `pandas`, `matplotlib`, `psutil`. Zero JVM or external API keys required.

---

## 2. Optional Extras

Choose only the extras you need:

| Extra | Packages Added | Use Case |
|---|---|---|
| `[arena]` | `pyyaml`, `psutil`, `numpy`, `scipy`, `scikit-learn` | YAML validation & `amde-arena` CLI core |
| `[arena-automl]` | `flaml`, `openml`, `lightgbm`, `xgboost`, `catboost`, `pandas`, `pyyaml` | Running AutoML Arena comparisons |
| `[arena-discovery]` | `optuna`, `numpy`, `scipy`, `pyyaml` | Running Optuna TPE discovery baseline |
| `[v6-torch]` | `torch>=2.1` + NumPy/SciPy | Optional PyTorch MLP independent verifier in `amde.v6` |
| `[openml]` | `openml`, `pyarrow` | Fetching OpenML tabular tasks |
| `[all]` | `openml`, `pyarrow`, `optuna`, `flaml`, `xgboost`, `catboost`, `matplotlib`, `pandas`, `pyyaml` | Full local workbench |
| `[dev]` | `pytest`, `psutil`, `ruff`, `coverage`, `build`, `nbformat` | Running tests and building distributions |

Example:

```bash
pip install "amde-automl[arena]"
```

---

## 3. Source / Editable Installation (Current Repository)

To run directly from this repository (including the latest unreleased changes, quickstart, and test suite):

```bash
git clone https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine.git
cd AMDE-Autonomous-ML-Discovery-Engine
python -m pip install --upgrade pip
python -m pip install -e ".[dev,arena]"
```

---

## 4. Verify Your Installation

```bash
python -c "import amde; print('AMDE version:', amde.__version__)"
python examples/quickstart.py
```

And check CLI entrypoints:

```bash
amde-v6 --version
amde-arena --version
```

---

## 5. Upgrade & Rollback

Upgrade to the latest PyPI release:

```bash
pip install --upgrade amde-automl
```

Pin or roll back to the previous PyPI stable release (`5.0.1`) at any time:

```bash
pip install --force-reinstall "amde-automl==5.0.1"
```

---

## 6. Known Platform Notes

- **PyTorch CPU vs CUDA:** `amde.hardware.profile.HardwareProfile.detect()` probes GPU metadata cleanly via `nvidia-smi` without forcing an expensive `import torch` on CPU-only environments or `+cpu` PyTorch wheels. GPU acceleration is only needed for optional PyTorch verification workloads, not standard tabular AutoML (`AMDEClassifier`).
- **Windows File Locks:** `EventLedger` uses SQLite WAL mode with retry hardening (`robust_replace`). Always use `with EventLedger(path) as ledger:` or call `ledger.close()` before deleting temporary directories on Windows.
- **Docker Sandbox (`amde-arena`):** Running `amde-arena run` locally works without Docker (`LOCAL_DEVELOPMENT` / `SMOKE_NON_OFFICIAL`), whereas `OFFICIAL_SANDBOXED` qualification runs require an offline Linux container runtime (`--network=none`, `--read-only`).
