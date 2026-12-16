# AMDE V7.1 Stable (`7.1.1`) Release Notes

**Release Version:** `7.1.1`
**Release Type:** Production/Stable Patch Stabilization Release
**Baseline:** AMDE V7.1.0 (`v7.1.0`, preserved immutable) / V6 Stable (`v6.0.0`, preserved immutable)
**Official Portal:** <https://amde-autonomous-ml-discovery-engine.pages.dev/>
**PyPI:** <https://pypi.org/project/amde-automl/7.1.1/> · <https://pypi.org/project/amde-v7-native/7.1.1/>
**Maintainer:** LNTA (<dutubelnta@gmail.com>)

AMDE V7.1.1 (`7.1.1`) is a patch stabilization, reliability, polyglot performance, parallel-orchestration, and reproducibility release built on `7.1.0` (`stabilization/amde-v7.1.1`). It preserves full public API backward compatibility (`AMDEClassifier`, `AMDERegressor`, `AMDE4Engine`, `TabularPreprocessor`, and CLIs) while resolving the product defects surfaced in the OMEGA v3.0 audit without altering any historical `v7.1.0`, `v7.0.0a1`, or `v6.0.0` artifacts.

> **Qualification Status:** M1–M12 implementation, Challenger fixes (`BUG-CHAL-01..04`), Cargo `7.1.1` alignment, C99 ASan/UBSan checks, OMEGA v3.1 re-runs, clean venv + GC2 contract checks, and `SHA256SUMS.txt` verification are complete; see [`reports/v7_1_1/AMDE_7_1_1_QUALIFICATION_REPORT.md`](../../reports/v7_1_1/AMDE_7_1_1_QUALIFICATION_REPORT.md) for the authoritative qualification ledger.

---

## 1. Summary of Stabilization Fixes (`7.1.1`)

### 1.1 Core Estimators, Preprocessing & Numerical Reliability
- **OMEGA-03 Multiclass Alignment Fixed (`src/amde/wrapper.py`):** Replaced naive `[:, :k]` slicing/padding in `_FittedAMDEPipeline.predict_proba`, `DynamicStackingEnsemble`, and OOF stacking with strict `estimator.classes_` index scattering, added `.ravel()` 1D prediction enforcement, unwrapped `pareto_frontier_[0]` dict entries, and validated stacking against the best single base pipeline.
  - *Result:* `B2_Digits_10Class` recovered from `0.0182` to **`0.974824` Macro-F1**; `D11_RareMultiClass_15Classes` recovered from `0.0283` to **`0.462145` Macro-F1**.
- **OMEGA-02 Extreme Regression & Lifecycle Guards (`src/amde/wrapper.py`, `src/amde/preprocessing/tabular.py`, `src/amde/validation/split.py`):** Added float64/robust conditioning, catastrophic OOF exclusion, strict `DynamicStackingRegressor` positive-coefficient + validation improvement guards, constant-target deterministic predictors, opt-in `add_missing_indicators` on `TabularPreprocessor`, pandas 3.1 `StringDtype` safety, collision-free `uint64` NaN canonicalization without `1.23456789012345e300` sentinel (`BUG-CHAL-03`), repeated `.fit()` pre-fit error state preservation (`BUG-CHAL-04`), and full `scikit-learn` `check_estimator` compliance.
  - *Result:* `D06_ExtremeOutliers_1e16_Reg` recovered from `-2.944e164` to **`+0.968385` R²** (beating `best_base=0.900683`); `B4_Diabetes_Reg` improved to **`+0.459751` R²** (beating `best_base=0.445712`).

### 1.2 Classical ML Capabilities, Parallelism & Hard Budgets
- **Granular `BackendCapability` Registry (`src/amde/models/capabilities.py`, `src/amde/_native_runtime.py`):** Explicitly declares task, multiclass, NaN, categorical, CPU, and opt-in CUDA support across all 9 Classical ML sub-families (`hist_gradient_boosting`, `gradient_boosting`, `random_forest`, `linear`, `mlp`, `kernel_svc`, `lgbm`, `xgboost`, `catboost`), with Linux `libgomp.so.1` auto-preload (`lightgbm 4.7.0` loaded without importing `torch`) and strict `AMDE_DISABLE_GPU=1` enforcement when `device="gpu"` (`BUG-CHAL-01`).
- **True Candidate Concurrency, Closed-Loop Intelligence & Hard Preemption (`src/amde/engine.py`, `src/amde/evaluation/pipeline.py`, `src/amde/space/search_space.py`):** Added `n_jobs` candidate-level `spawn` concurrency with `timeout <= 2.5s` short-budget in-process guard, pipe-after-READY handshake & shared cleanup deadline (`BUG-CHAL-02`), `ThreadBudgetPolicy` nested thread caps, `psutil` RAM cap enforcement, forwarded `EvaluationResult.diagnostics`, removed the `timeout > 15s` isolation blind spot (`OMEGA-01`/`04`), and tuned short-budget reserves and GBDT/SVR warmup diversity (`OMEGA-05`).
  - *Result:* OMEGA v3.1 (`budget=12s`): `39/39` completed, `35/39` nominal `<=12.0s`, `38/39` qualified budget PASS (`HW_MATRIX mean_delta=+0.001989`, `7/8` wins/ties; `B5` 5-seed `mean=0.906876`, `std_pop=0.005108`); standalone full-dimension `S6_UltraWide_10k_x_2000` (`budget=15s`) completed in **`15.83s`** (`0.7795` Macro-F1).

### 1.3 Polyglot Native Runtime (`RustCore`/`PyO3`/`C99`) & Section 7 GPU Classification
- **Polyglot Subsystem Split:**
  - **Python:** Estimator APIs (`device="cpu"|"auto"|"gpu"|"hybrid"`, `n_jobs`), orchestration, Classical ML dispatch, SQLite WAL `EventLedger`.
  - **C99 (`_algir_native` PEP 3118 / `_algir_core` ctypes):** Array `sanitize_clip_f64` (`2.80x`–`4.62x` vs NumPy), register-VM execution with GIL release, and verified `-fsanitize=address,undefined` clean (`C99_ASAN_UBSAN_PASS`).
  - **Rust/PyO3 (`amde-v7-native==7.1.1`):** Workspace Cargo version aligned to `7.1.1` (`20/20` locked tests); parallel duplicate-row grouping (`2.69x`–`5.53x`, bit-for-bit parity), `AlgIR`, `EGraph`, and CUDA-free `ACR` (`py.detach` GIL release verified, `avx2+fma` SIMD, `llvmpipe` software adapter rejection).
- **Section 7 L0–L6 GPU Classification & Runtime Telemetry Mapping:**
  - Default `AMDEClassifier`/`AMDERegressor` (`device="cpu"`) is **Section 7 L0** (`No usable GPU backend`, zero mandatory CUDA).
  - Opt-in `device="gpu"` / `"hybrid"` / `"auto"` achieves **Section 7 L5/L6** integration via `xgboost` & `catboost` CUDA on `Quadro P2000` (`sm_61`) — with runtime `polyglot_telemetry["execution_level"]` retaining `"L0"`/`"L2"`/`"L4"` strings for backward compatibility — while **Hybrid CPU+GPU Concurrent Overlap** (`4999.05 ms` / `4395.73 ms` overlap across distinct OS PIDs) is tracked separately.
  - PyTorch `2.14.1+cu130` (**L4-capable** on `sm_75+`, `NOT VERIFIED` locally) detects `Quadro P2000` (`sm_61`, **L1**) and falls back cleanly to **L0** CPU (`max_abs_diff = 0.0`); `wgpu` ACR is **L3-capable** (CUDA-free GPU compute kernels, *not* L4) on physical Vulkan/WGPU hardware (`NOT VERIFIED` locally) and executes **L0** CPU SIMD fallback when only `llvmpipe` is present.

### 1.4 OMEGA v3.1 Reproducibility, Security & GC2 Compatibility
- Preserved `benchmarks/OMEGA/v3.0/*` byte-identical and introduced canonical `benchmarks/OMEGA/v3.1/run_omega_v3_1.py` (`provenance.json`, split SHA-256s, explicit comparator errors, honest `D13=1.0` output check).
- Hardened `ArtifactStore`, `CheckpointManager`, `Ledger`, `EventLedger`, and `provenance.py` against path/extension/symlink traversal, non-atomic exports, unbounded event caching, and object-pointer hashing.
- Verified AMDE-side GC2 adapter contracts (`holdout_size=0`, `budget_ledger_`, `ledger_sha256_`, `scoped_thread_limits(n)`) in clean isolated virtualenvs (without modifying `/home/lnta/gc2_envs`).

---

## 2. Installation & Truthful Support Matrix

```bash
python -m pip install --upgrade pip
python -m pip install amde-automl==7.1.1
# Optional CUDA-free Rust/PyO3 native runtime:
python -m pip install amde-v7-native==7.1.1
```

- **Linux x86_64 (`Ubuntu 22.04+`, WSL2):** CPython `3.12` & `3.14` locally verified (`3.10`–`3.14` in CI). Official `amde-automl` + `amde-v7-native` wheels.
- **Windows AMD64 (`10`, `11`, `Server 2022`):** CPython `3.10`–`3.14` via GitHub Actions CI/release workflows (`NOT VERIFIED` locally on this Linux host).
- **macOS:** Pure-Python/source CI (`v7-rust-acr.yml`) only (`Apple MPS` / `ARM NEON` `NOT VERIFIED` locally); no combined macOS release wheels published.
- **Qualification Reports:** See [`reports/v7_1_1/`](../../reports/v7_1_1/AMDE_7_1_1_QUALIFICATION_REPORT.md) and [`AMDE_7.1.0_RELEASE_NOTES.md`](AMDE_7.1.0_RELEASE_NOTES.md).
