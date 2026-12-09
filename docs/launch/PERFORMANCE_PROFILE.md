# AMDE V6 — Startup, Hardware Detection & Runtime Performance Profile

**Date:** 2026-12-09  
**Hosts Measured:**
- **Windows 11 Workstation:** Intel Core i7-8850H (6 physical / 12 logical cores), 32,544 MiB RAM, NVIDIA Quadro P2000 (4,096 MiB VRAM, Compute Capability `6.1`), Python 3.14, PyTorch `2.14.1+cu126`
- **Ubuntu/WSL2 Linux Container:** 3 physical / 6 logical effective cores, 11,962 MiB RAM, Python 3.14.4, PyTorch `2.14.1+cpu`

---

## 1. Root Cause Bottlenecks Identified

1. **Cold `import torch` inside `HardwareProfile.detect()` (`src/amde/hardware/profile.py`):**  
   Whenever `nvidia-smi` existed on PATH (true on CUDA Windows workstations AND inside WSL2 `/dev/dxg`), `HardwareProfile.detect()` unconditionally executed `import torch` with zero process-level caching. That added `~2.83s` on Linux (loading `2.14.1+cpu` only to learn CUDA was false) and `~4.15s` on Windows inside `AMDE4Engine.__init__()`, stealing budget from short `time_budget=5` fits.
2. **Eager Heavy Imports at Root `import amde` (`src/amde/__init__.py`):**  
   Importing `amde` (even just reading `amde.__version__` in `amde-v6` or `amde-arena`) eagerly imported `amde.engine`, `amde.evaluation.pipeline`, `sklearn`, `scipy`, `numpy`, and submodules (~`3.2–4.1s` cold).

---

## 2. Implemented Optimizations (Zero Accuracy or Reproducibility Trade-off)

1. **`HardwareProfile.detect()` Fast Path & Process Cache (`src/amde/hardware/profile.py`):**
   - Added module-level `_CACHED_PROFILE` cache (`detect(cls, *, force_refresh: bool = False)` and `clear_cache()`).
   - If `"torch"` is already imported in `sys.modules`, queries `torch.cuda` directly (`< 1ms`).
   - Otherwise queries `nvidia-smi --query-gpu=name,memory.total,compute_cap` (`timeout=1.5s`, `CREATE_NO_WINDOW` on Windows) and checks `importlib.metadata.version("torch")`:
     - Skips `import torch` completely on `+cpu` PyTorch wheels.
     - On `+cu` wheels or `/dev/nvidia0` hosts with complete `nvidia-smi` telemetry, populates `HardwareProfile` directly (`gpu_name`, `gpu_total_memory_mb`, `gpu_compute_capability`, `has_tensor_cores = major >= 7`) without pulling multi-hundred-MB `torch` into RAM.
2. **PEP 562 Lazy Exports (`src/amde/__init__.py`):**
   - Replaced eager top-level imports with `_LAZY_EXPORTS` + `__getattr__()` and `__dir__()` while keeping `__version__`, `__author__`, `__email__`, `__role__`, and `__all__` static.

---

## 3. Measured Before vs. After Results

### Windows (Core i7-8850H + Quadro P2000, `torch 2.14.1+cu126`)

| Operation | Before Optimization | After Optimization | Speedup | Parity Check |
|---|---:|---:|---:|---|
| Cold `import amde` | `3.7838s` – `4.1244s` | **`0.1223s`** | **30.9x** | All 52 `__all__` exports resolve cleanly |
| Cold `HardwareProfile.detect()` | `4.1475s` | **`0.1522s`** (in-proc) | **27.3x** | `cuda=True`, `Quadro P2000`, `6.1`, `has_tensor_cores=False` |
| `AMDEClassifier(time_budget=5).fit()` (`breast_cancer[:400]`) | `5.7479s` (`acc=0.9645`) | **`4.5505s`** (`acc=0.9704`) | **1.26x** | Within 5s target budget; higher eval room |
| `examples/quickstart.py` end-to-end | N/A | **`8.37s`** | — | Breast Cancer `0.9650` acc / `0.9954` AUC + SE-QDM `0.8090` |

### Linux / WSL2 (Python 3.14.4, `torch 2.14.1+cpu`)

| Operation | Before Optimization | After Optimization | Speedup | Parity Check |
|---|---:|---:|---:|---|
| Cold `import amde` | `3.2322s` – `3.7118s` | **`0.0838s`** | **38.6x–44.3x** | `python -m unittest` passes 28/28 |
| Cold `HardwareProfile.detect()` | `2.8345s` | **`0.1406s`** (in-proc) | **20.2x** | `cuda=False`, cores `3/6` |
| `amde-v6 --version` | `4.9407s` | **`2.7718s`** | **1.78x** | Prints `amde-v6 <version>` |
| `AMDEClassifier(time_budget=5).fit()` (`breast_cancer[:400]`) | `4.2010s` (`acc=0.9645`) | **`3.4324s`** (`acc=0.9645`) | **1.22x** | Tighter search/fit latency |
| `examples/quickstart.py` end-to-end | N/A | **`8.54s`** | — | Breast Cancer `0.9720` acc / `0.9954` AUC + SE-QDM `0.8090` |

---

## 4. Remaining Measured Costs & Non-Optimized Areas (Honest Assessment)

- **`amde-v6` and `amde-arena` CLI subcommand startup (`~2.7s` / `~4.4s`):** Importing `numpy`, `scipy`, `pandas`, `scikit-learn`, and OpenML/YAML adapters dominates CLI startup when `amde-arena` or `amde-v6` initializes its parser. Left untouched where unit tests inspect subcommand module imports.
- **Scikit-Learn / GBDT Model Fitting & `MLPClassifier` Iterations:** Actual training of LightGBM/XGBoost/CatBoost/MLP pipelines dominates >85% of non-startup runtime during normal `time_budget >= 15s` AutoML runs, as expected.
- **SQLite WAL `EventLedger`:** Asynchronous background writer thread (`amde-ledger-writer`) avoids blocking main-thread search loops; explicit `close()` flushes cleanly in `< 0.02s`.
