# AMDE Installation & Environment Guide

**Current Stable Release:** AMDE V7.1 Stable (`7.1.0`)
**Distributions:** `amde-automl==7.1.0` (core AutoML & CLI) and optional `amde-v7-native==7.1.0` (CUDA-free Rust/PyO3 native runtime)
**Supported Python Versions:** `3.10`, `3.11`, `3.12`, `3.13`, `3.14`
**Supported Platforms:** Windows (`10`, `11`, `Server 2022` — AMD64) and Linux (`Ubuntu 22.04+`, WSL2 — x86_64) for official release wheels; `macOS` pure-Python and Rust/C99 source paths are exercised in `v7-rust-acr.yml` CI without official combined macOS release wheel distribution

---

## 1. Quick Installation (Clean Environment Recommended)

Always use a dedicated virtual environment so AMDE's gradient-boosting and scikit-learn dependencies do not conflict with system packages. Normal `pip install` uses prebuilt release distributions without requiring Rust, Cargo, maturin, or a C compiler.

### Linux / WSL2 (and macOS source/pure-Python)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install amde-automl==7.1.0
# Optional CUDA-free Rust/PyO3 native extension (Linux x86_64 wheel):
python -m pip install amde-v7-native==7.1.0
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install amde-automl==7.1.0
# Optional CUDA-free Rust/PyO3 native extension (Windows AMD64 wheel):
python -m pip install amde-v7-native==7.1.0
```

> **Optional Native vs Pure-Python Fallback:** `amde-v7-native==7.1.0` is optional for tabular `AMDEClassifier` and `AMDERegressor` workflows. When `amde-v7-native` is not installed (or C99 native binaries are absent), `amde-automl==7.1.0` automatically runs its documented pure-Python fallback paths.
>
> **Core Dependencies Installed Automatically:** `numpy`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `pandas`, `matplotlib`, `psutil`. Zero JVM, CUDA toolkit, or external API keys required.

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
python -c "from amde import AMDEClassifier, AMDERegressor; print('Estimators: OK')"
python examples/quickstart.py
```

And check CLI entrypoints:

```bash
amde-v7 --version
amde-v7 info --json
amde-v6 --version
amde-arena --version
```

---

## 5. Upgrade & Rollback

Upgrade to the latest V7.1 Stable PyPI release:

```bash
python -m pip install --upgrade amde-automl==7.1.0
```

Pin or roll back to the previous V6 Stable PyPI release (`6.0.0`, preserved immutable) at any time:

```bash
python -m pip install --force-reinstall "amde-automl==6.0.0"
```

---

## 6. Known Platform Notes

- **PyTorch CPU vs CUDA & Optional `wgpu` Discovery:** `amde.hardware.profile.HardwareProfile.detect()` probes GPU metadata cleanly via `nvidia-smi` without forcing an expensive `import torch` on CPU-only environments or `+cpu` PyTorch wheels. The V7 native core (`amde-v7-native`) is strictly CUDA-free and runs on CPU; optional `wgpu` device discovery in `amde-v7 devices --json` is informational only and does not claim verified GPU execution. Standard tabular AutoML (`AMDEClassifier` and `AMDERegressor`) runs directly on CPU.
- **Windows File Locks:** `EventLedger` uses SQLite WAL mode with retry hardening (`robust_replace`). Always use `with EventLedger(path) as ledger:` or call `ledger.close()` before deleting temporary directories on Windows.
- **Docker Sandbox (`amde-arena`):** Running `amde-arena run` locally works without Docker (`LOCAL_DEVELOPMENT` / `SMOKE_NON_OFFICIAL`), whereas `OFFICIAL_SANDBOXED` qualification runs require an offline Linux container runtime (`--network=none`, `--read-only`).
