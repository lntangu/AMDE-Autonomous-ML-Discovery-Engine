# AMDE 7.1.1 Classical ML Backend Capability & Parity Matrix (Deliverable 5)

**Version:** `7.1.1`
**Branch / Candidate SHA:** `stabilization/amde-v7.1.1` @ `ec8511d5132a15242add9f53ab856ccd276101f5`
**Machine-Readable Companion:** [`CLASSICAL_ML_BACKEND_MATRIX.json`](CLASSICAL_ML_BACKEND_MATRIX.json)

---

## 1. Granular Backend Capability Registry (`src/amde/models/capabilities.py`)

AMDE 7.1.1 introduces `BackendCapability` (`get_backend_capabilities()`), declaring explicit per-sub-family task support, dtype/NaN handling, CPU/GPU capability, installed version, and load diagnostics without swallowing import errors.

### 1.1 Linux & Windows Runtime Loading Notes (`src/amde/_native_runtime.py`)
- **Linux `libgomp.so.1` Auto-Preload:** `preload_lightgbm_runtime()` probes and preloads `libgomp.so.1` from installed `torch/lib` or `scikit_learn.libs` when system `/usr/lib*` lacks `libgomp.so.1`, **without importing `torch`** (`torch_imported_during_preload: false`).
  - On host system Python: `preload_error: null`, `lgbm_version: "4.7.0"` loaded cleanly.
  - **Clean Minimal Linux Venv Behavior:** In an isolated Linux venv lacking both system `libgomp1` and `torch`/`scikit_learn.libs` `libgomp.so.1`, LightGBM surfaces an explicit missing-`libgomp.so.1` error (and `AMDEClassifier`/`AMDERegressor` continues cleanly using `sklearn`/`xgboost`/`catboost`); when `torch` is installed in the venv (`Venv A`), `preload_lightgbm_runtime()` preloads `torch/lib/libgomp.so.1` without importing `torch` (`sys.modules` confirms `torch` not imported).
- **Windows DLL Loading Order:** On Windows AMD64 (`NOT VERIFIED` locally; CI workflows only), `xgboost`/`catboost`/`lightgbm` OpenMP/VC++ runtime DLLs depend on import/DLL-directory resolution order (`os.add_dll_directory` / package load order); importing `lightgbm`/`xgboost`/`catboost` before conflicting OpenMP runtimes avoids duplicate `libomp`/`vcomp` conflicts.

### 1.2 Backend Capability Table (Section 7 GPU Scale: CPU `L0` & Opt-In GPU `L4` / Integrated `L5–L6`)

> Note: Runtime `BackendCapability.execution_level` retains `"L0"`/`"L2"` strings for internal compatibility (`tests/unit/test_v7_1_1_parallel_and_budgets.py`); on the canonical Section 7 scale, verified `xgboost` & `catboost` CUDA model training corresponds to **L4** (and **L5/L6** when integrated into `AMDE4Engine`).

| Sub-Family | Canonical Family | Tasks | Multiclass | Single-Class | NaN | Categorical | CPU (Section 7 `L0`) | Opt-In GPU (`cuda_available=True`, Section 7) | Installed Version |
|---|---|---|---|---|---|---|---|---|---|
| `hist_gradient_boosting` | `tree_ensemble` | `classification`, `regression` | Yes | No | Yes | Yes | Yes | No (`L0`) | `sklearn 1.9.1` |
| `gradient_boosting` | `tree_ensemble` | `classification`, `regression` | Yes | No | No | No | Yes | No (`L0`) | `sklearn 1.9.1` |
| `random_forest` | `tree_ensemble` | `classification`, `regression` | Yes | No | No | No | Yes | No (`L0`) | `sklearn 1.9.1` |
| `linear` | `linear` | `classification`, `regression` | Yes | No | No | No | Yes | No (`L0`) | `sklearn 1.9.1` |
| `mlp` | `mlp` | `classification`, `regression` | Yes | No | No | No | Yes | No (`L0`) | `sklearn 1.9.1` |
| `kernel_svc` | `kernel_svc` | `classification`, `regression` | Yes | No | No | No | Yes | No (`L0`) | `sklearn 1.9.1` |
| `lgbm` | `lgbm` | `classification`, `regression` | Yes | No | Yes | Yes | Yes | No (`L0`) | `lightgbm 4.7.0` |
| `xgboost` | `xgboost` | `classification`, `regression` | Yes | No | Yes | Yes | Yes | Yes (**Section 7 `L4`**; runtime `"L2"`, `cuda:0` on `Quadro P2000` `sm_61`) | `xgboost 2.1.4` |
| `catboost` | `catboost` | `classification`, `regression` | Yes | No | Yes | Yes | Yes | Yes (**Section 7 `L4`**; runtime `"L2"`, `cuda:0` on `Quadro P2000` `sm_61`) | `catboost 1.2.10` |

---

## 2. Explicit Error Propagation & Numerical Conditioning

- **Search-Space Filtering vs Direct Execution Failure:** `SearchSpace` / `AMDE4Engine` skips backends marked `available=False`, while direct `StandardEvaluationPipeline.execute()` requests for an unavailable backend fail explicitly with `EvaluationResult(status="failed", error_message=...)` (verified with simulated missing `libgomp.so.1`: `status="failed"`, `error_message="Simulated missing libgomp.so.1"`).
- **Direct GPU Capability Enforcement (`BUG-CHAL-01` Fixed):** Calling `StandardEvaluationPipeline.execute()` with `device="gpu"` on `lgbm` fails explicitly with `"GPU execution requested (device='gpu'), but backend 'lgbm' does not have verified CUDA GPU support on this host."`, while `xgboost` executes on `cuda:0` (`gpu_backend_used=true`, `gpu_memory_mb=100.0`). Under `AMDE_DISABLE_GPU=1`, `probe_cuda_gpu_backends()` & `discover_backend_capabilities()` bypass stale caches immediately and `AMDE4Engine`/`AMDEClassifier`/`AMDERegressor` with `device="gpu"` raise `RuntimeError` explicitly without silent CPU fallback.
- **Extreme-Scale (`1e16`) Regression Conditioning (`src/amde/evaluation/pipeline.py`):**
  - `linear`: `status="completed"`, `r2=0.00206`, `error=null`
  - `mlp`: `status="completed"`, `r2=-0.05809`, `error=null`
  - `kernel_svc`: `status="completed"`, `r2=-0.71055`, `error=null`
  - Zero `-1e160` explosions.

---

## 3. OMEGA v3.1 Comparator Integration Evidence

Across all 39 runs in `benchmarks/OMEGA/v3.1/omega_v3_1_summary.json` (on candidate `ec8511d5`):
- `HistGradientBoosting`, `LightGBM 4.7.0`, `XGBoost 2.1.4`, and `CatBoost 1.2.10` executed with explicit status (`OK` / `FAILED` / `SKIPPED` / `TIMEOUT`) and exact error logging.
- `D13_ConstantTarget_Guard` explicitly logged `CatBoostError: All train targets are equal` (`cat_status="FAILED"`) instead of silently swallowing the exception.
- `S6_UltraWide_10k_x_2000` (`cols=1000` quick / `cols=2000` full) explicitly recorded `cat_status="SKIPPED"` (`PolicySkip: n_features > 600`) in quick mode and `BaselineHardTimeout: Exceeded 120.0s` (`TIMEOUT`) across all 4 comparators in the standalone full-dimension run.
