# AMDE 7.1.1 Authoritative Release Qualification Report (Deliverable 1)

**Target Version:** `7.1.1` (Patch Stabilization Release)
**Repository:** `/home/lnta/teamwork_projects/amde_7_1_1`
**Branch / Baseline SHA:** `stabilization/amde-v7.1.1` @ `20aada9e491cbb28c97492c481b9b749451c75ae`
**Code Candidate Commit SHA:** `e065ec5bd97c15c53cc2d3147f9fbb9777624a8c` (prior M9–M11 SHA `ec8511d5132a15242add9f53ab856ccd276101f5`)
**Engineering Readiness Status:** **CANDIDATE READY FOR FINAL GATE 1 & GATE 2 RE-VERIFICATION** — all P0 (`3/3`), P1 (`12/12`, including `BUG-CHAL-01..04`), and P2 (`5/5`) items plus Gate 1/2 repairs on `e065ec5` (`SearchSpace.mutate_candidate`, `_UniformProbabilityMetaLearner.n_features_in_`, small-N `blocking_family` threshold, inlier-aware `AMDERegressor` OOF guard, Section 7 L0–L6 runtime labels, `setup.py`, legacy `7.1.0` test pins) are resolved; Cargo `7.1.1` (`20/20`), C99 ASan/UBSan (`C99_ASAN_UBSAN_PASS`), 6 `e065ec5` distributions (`twine check --strict`), clean venvs A (`20/20` `v7` native tests)/B/C + GC2 contract (`/home/lnta/gc2_envs` untouched), and `SHA256SUMS.txt` are verified. Final Gate 1 & Gate 2 re-verification runs on this updated commit.

---

## 1. Executive Summary (R1–R5)

| Requirement Area | Summary of Engineering Outcome | Deliverable Reference |
|---|---|---|
| **R1: Workspace Safety, Challenger Fixes & Convergence** | Preserved all protected immutable targets (`benchmarks/OMEGA/v3.0/*`, `AMDE_3.0_*`, `results/arena/official/*`, `reports/v7/omega_confirmatory_v1.json`, `omega_confirmatory_v2_frozen_lr.json`, `docs/releases/AMDE_7.1.0_RELEASE_NOTES.md`, `v6.0.0` / `v7.1.0` tags, `/home/lnta/gc2_envs`). Fixed `BUG-CHAL-01..04` (`AMDE_DISABLE_GPU=1` strict `device="gpu"` failure, short-timeout `use_parallel_pool` & pipe-after-READY handshake, `uint64` NaN canonicalization without `1.23456789012345e300` sentinel, repeated `.fit()` state preservation). Converged Cargo `7.1.1` & `SHA256SUMS.txt`. | [`CAPABILITY_INVENTORY.md`](CAPABILITY_INVENTORY.md), [`DEFECT_LEDGER.md`](DEFECT_LEDGER.md) |
| **R2: Core Estimators, Closed-Loop Intelligence & Stability** | Resolved OMEGA-03 multiclass collapse (`B2` `0.0182 -> 0.974824`, `D11` `0.0283 -> 0.462145`), OMEGA-02 outlier explosion (`D06` `-2.944e164 -> +0.968385` R², `B4` `-0.6652 -> +0.459751` R²), constant-target guards (`D13` `1.0`), full `sklearn` `check_estimator` compliance, and M10 H1–H3 closed-loop AutoML improvements (`HW_MATRIX mean_delta` `-0.050932 -> +0.001989`, `7/8` wins/ties; `B5` 5-seed `mean=0.906876`, `std_pop=0.005108`). | [`CORE_ESTIMATORS_AND_SKLEARN_REPORT.md`](CORE_ESTIMATORS_AND_SKLEARN_REPORT.md) |
| **R3: Classical ML & Parallel Orchestration** | Granular `BackendCapability` registry (9 sub-families), Linux `libgomp.so.1` auto-preload (`lightgbm 4.7.0` without importing `torch`, explicit error if absent), `n_jobs` candidate-level `spawn` concurrency with short-timeout guard, `ThreadBudgetPolicy`, `psutil` RAM cap enforcement, forwarded `EvaluationResult.diagnostics`, hard preemption (`38/39` qualified budget PASS, `35/39` nominal `<=12s`). | [`CLASSICAL_ML_BACKEND_MATRIX.md`](CLASSICAL_ML_BACKEND_MATRIX.md), [`PARALLEL_AND_BUDGET_EVIDENCE.json`](PARALLEL_AND_BUDGET_EVIDENCE.json) |
| **R4: Polyglot Native Runtime, Sanitizers & Section 7 L0–L6** | C99 `algir_core.c` passes `-fsanitize=address,undefined` (`C99_ASAN_UBSAN_PASS`); Cargo workspace `7.1.1` (`20/20` locked tests); PyO3 GIL release (`52` ticks); C99 `sanitize_clip_f64` (`2.80x`–`4.62x` vs NumPy) & Rust `duplicate_groups` (`2.69x`–`5.53x`, bit-for-bit parity) + `AlgIR` zero-copy (`114.9x` at `dim=4096`); Section 7 **L0–L6** alignment (**L0** default CPU, **L5/L6** opt-in `device="gpu"\|"hybrid"` on `Quadro P2000`, separate hybrid CPU+GPU overlap `4999.05 ms` / `4395.73 ms`, `NOT VERIFIED` for absent hardware/ISA). | [`NATIVE_RUNTIME_BENCHMARK.json`](NATIVE_RUNTIME_BENCHMARK.json), [`GPU_HYBRID_TELEMETRY.md`](GPU_HYBRID_TELEMETRY.md) |
| **R5: OMEGA v3.1, Packaging, Clean Venvs & GC2 Readiness** | Reproducible `benchmarks/OMEGA/v3.1/` (`39/39` completed, `38/39` pass at `budget=12s`, standalone full `S6` `10000x2000` `15.83s` `0.7795` Macro-F1); `6/6` distributions pass `twine check --strict`; clean Venv A (Py 3.14 + GC2 contract), Venv B (Py 3.12 full native `3/3`), Venv C (Py 3.14 pure-Python fallback) pass; `/home/lnta/gc2_envs` untouched. | [`OMEGA_V3_FORENSICS.md`](OMEGA_V3_FORENSICS.md), [`PACKAGING_AND_SUPPORT_MATRIX.md`](PACKAGING_AND_SUPPORT_MATRIX.md), [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) |

---

## 2. Polyglot Architecture & Subsystem-to-Language Responsibility Matrix (Section 7 L0–L6 Aligned)

AMDE 7.1.1 coordinates Python, C99, Rust/PyO3, and optional CUDA GBDT/PyTorch runtimes across clean ABI boundaries, with **every native/GPU path backed by an operational pure-Python/NumPy CPU fallback**:

| Subsystem | Primary Language / Runtime | Native / Accelerator Boundary | Fallback & Safety Guarantee |
|---|---|---|---|
| **Estimator APIs & Stacking (`AMDEClassifier`, `AMDERegressor`)** | Python (`src/amde/wrapper.py`) | Invokes `TabularPreprocessor`, `AMDE4Engine`, `duplicate_aware_train_val_split`, SQLite `EventLedger` | Pure Python/scikit-learn; `device="cpu"` (Section 7 **L0**) default, zero mandatory CUDA; pre-fit error preserves prior fitted state (`BUG-CHAL-04`). |
| **Preprocessing (`TabularPreprocessor`)** | Python + **C99** (`src/amde/preprocessing/tabular.py`, `algir_kernel.c` / `algir_core.c`) | `sanitize_clip_f64` via PEP 3118 `_algir_native` or ctypes `_algir_core` (`2.80x`–`4.62x` vs NumPy, `10k`–`10M` elems; `C99_ASAN_UBSAN_PASS`), opt-in `add_missing_indicators` | Automatic NumPy float64 conditioning fallback when C99 binaries are absent. |
| **Duplicate-Aware Splitting** | Python + **Rust/PyO3 + Rayon** (`src/amde/validation/split.py`, `rust/crates/amde_py/src/lib.rs`) | `rust_duplicate_groups_f64` / `rust_duplicate_groups_u64` (`2.69x`–`5.53x` vs Python, bit-for-bit `uint64` parity across `-0.0`/`+0.0` & all NaN patterns, `BUG-CHAL-03`) | Identical deterministic Python canonical row-hash fallback in `uint64` bit space. |
| **Candidate Search & Orchestration** | Python (`engine.py`, `pipeline.py`, `capabilities.py`, `_native_runtime.py`) | `spawn` pool (`n_jobs`, `timeout > 2.5s` pipe-after-READY handshake, `BUG-CHAL-02`), `ThreadBudgetPolicy`, `psutil` RSS cap, Linux `libgomp.so.1` preload, optional `device="gpu"\|"hybrid"` (`xgboost` / `catboost` CUDA Section 7 **L5/L6** + separate hybrid overlap) | Short-timeout (`<=2.5s`) bounded in-process search; explicit `RuntimeError` when `device="gpu"` + `AMDE_DISABLE_GPU=1` (`BUG-CHAL-01`); **L0** CPU fallback on `hybrid`/`auto`/`cpu`. |
| **Symbolic Discovery (`AlgIR` / `EGraph` / `ACR`)** | Python + **Rust/PyO3** (`amde_algir`, `amde_egraph`, `amde_acr`, `amde_py` `7.1.1`) + **C99** | `NativeAlgirProgram` (`py.detach` GIL release, `avx2+fma` SIMD, up to `114.9x` vs Python at `dim=4096`), `wgpu` (**L3-capable** CUDA-free GPU compute kernels on physical Vulkan/WGPU; rejects `llvmpipe` software adapters; `NOT VERIFIED` locally) | Pure-Python AST/NumPy VM + **L0** CPU SIMD fallback (`cuda_used=false`). |
| **AMDE2 Neural Trainer & V6 Tensor VM** | Python + **PyTorch** (`torch_trainer.py`, `v6/backends.py`) | **L4-capable** CUDA execution when kernel architecture is supported (`sm_75+` in `torch 2.14.1+cu130`, `NOT VERIFIED` locally) | Detects `sm_61` (**L1** device detected -> `cudaErrorNoKernelImageForDevice`), refuses silent misexecution, falls back to **L0** CPU / `compiled_numpy` (`max_abs_diff=0.0`). |
| **Persistence, Ledger & Provenance** | Python + SQLite WAL (`storage/*`, `event_ledger.py`, `provenance.py`) | Atomic temp+fsync+`robust_replace`, SHA-256 hash chain, containment path/symlink guards | Cross-platform Windows NTFS + Linux POSIX safe. |

---

## 3. OMEGA v3.1 Headline Results (`ec8511d5` Full Run + `e065ec5` Delta & Controlled Re-Checks)

- **Scope Note (`ec8511d5` -> `e065ec5`):** `benchmarks/OMEGA/v3.1/*` records the full 39-row run executed on `ec8511d5132a15242add9f53ab856ccd276101f5`. Code candidate `e065ec5bd97c15c53cc2d3147f9fbb9777624a8c` differs from `ec8511d5` only in `SearchSpace.mutate_candidate` (`search_space.py`), `_UniformProbabilityMetaLearner.n_features_in_` (`wrapper.py`), small-N `mlp`/`kernel_svc` `blocking_family` subprocess threshold (`pipeline.py`/`engine.py` via `search_space`/`wrapper`), inlier-aware `AMDERegressor` OOF guard (`wrapper.py`), Section 7 L0–L6 runtime labels (`hardware/profile.py`, `v6/hardware.py`, `v7/runtime.py`), `setup.py`, and test pins (`test_amde4_hardening_regressions.py`, `test_v5_1_1_ci_repair.py`, `test_v7_1_1_native_and_hardware.py`, `test_v7_discovery_and_packaging.py`, `test_web_data_integrity.py`, `verify_web_pwa.py`), with controlled dev re-checks on `e065ec5` measuring **`D06 = 0.9615`**, **`B5 = 0.9144`**, **`B4 = 0.4520`**, **`B6 = 0.9716`**.
- **M10 Closed-Loop Intelligence Summary (Dev Tasks Only, Zero GC2 Holdout Tuning):**
  - **Integrated:** H1 (opt-in `add_missing_indicators` on `TabularPreprocessor`, enabled in wrapper), H2 (short-budget reserve ratios, adaptive caps, `DynamicStackingRegressor` strict `sum(pos_coef)>1e-6` + `stack_r2 > best_refit_r2` guard), H3 (CatBoost/XGBoost/LGBM/SVR warmup diversity, `>=10`-class `>=100k`-cell isolation, backup-candidate fallback, `RobustScaler` guard).
  - **Reverted (Negative/Regression Guard):** Overly aggressive `0.60` reserve on `>=10`-class tasks and `linear(l2)` regression warmup.
- **39-Row Authoritative Suite (`benchmarks/OMEGA/v3.1/`, `--mode quick --budget 12 --scale-factor 0.5 --n-jobs 2`):**
  - `exec_completed = 39/39`, `exec_timeout = 0`, `exec_failed = 0`, **`nominal_budget_ok = 35/39` (`<= 12.0s`)**, **`qualified_budget_ok = 38/39` (`<= 15.3s`)**, **`quality_ok = 39/39`**, **`pass = 38/39`** (`S5_1M_x_50` took `15.7705s > 15.3s` and is reported honestly as `budget_ok=False, pass=False`).
  - `B1_BreastCancer_Bin`: **`0.971277`** (beats `best_base=0.961911`, `+0.009366`).
  - `B2_Digits_10Class`: **`0.974824`** Macro-F1 (v3.0: `0.0182`).
  - `B4_Diabetes_Reg`: **`+0.459751`** R² — beats `best_base=0.445712` (v3.0: `-0.6652`).
  - `B5_NonLinear_25k_Clf`: **`0.914396`**; `SEED_VARIANCE` (5 seeds `42, 7, 1337, 2026, 9999`): **`mean = 0.906876`, `std_pop = 0.005108`, `range = 0.013208`** (vs `mean=0.7629, std_pop=0.1191` pre-M10).
  - `B6_NonLinear_25k_Reg`: **`0.971642`** R² (beats `best_base=0.968703`).
  - `B7_MixedEnterprise_25k`: **`0.962000`** Macro-F1 (beats `best_base=0.955600`).
  - `D06_ExtremeOutliers_1e16_Reg`: **`+0.968385`** R² — beats `best_base=0.900683` (v3.0: `-2.944e164`).
  - `D11_RareMultiClass_15Classes`: **`0.462145`** Macro-F1 (v3.0: `0.0283`).
  - `D13_ConstantTarget_Guard`: **`1.0`** exact prediction match vs `3.5` in `0.0029s`, with `CatBoostError: All train targets are equal` logged explicitly.
  - `S6_UltraWide_10k_x_2000` (quick `5000x1000`): **`0.866984`** Macro-F1 in **`11.8081s`** (`nominal_budget_ok=True`).
  - `HW_MATRIX` (`n=8`): **`mean_delta = +0.001989`**, **`wins_or_ties = 7/8`** (`4/8` strict positive wins).
  - `PRODUCTION` checks: `all_passed = true` (`pickle`/`joblib` SHA-256 roundtrip exact, 8-thread safety exact, same-seed determinism exact, `batch32_p50_ms=1.898`).
- **Standalone Full-Dimension `S6_UltraWide_10k_x_2000` (`budget=15s`, `scale_factor=1.0`, `n_jobs=2`):**
  - `exec_status = COMPLETED`, `amde = 0.779499` Macro-F1, `amde_fit_s = 15.8318s` (`<= 18.75s` qualified budget, `pass = True`, `peak_rss_mb = 462.45`), while all 4 fixed baselines hit `BaselineHardTimeout: Exceeded 120.0s`.

---

## 4. Packaging, Clean Venv & GC2 Readiness Summary (`e065ec5`)

- **6/6 Release Candidate Distributions (`twine check --strict` PASS on `e065ec5`):** See [`PACKAGING_AND_SUPPORT_MATRIX.md`](PACKAGING_AND_SUPPORT_MATRIX.md) for exact byte sizes and SHA-256 digests (`amde_automl-7.1.1` cp312 wheel `b6c85337...`, py3-none-any wheel `d27f94ac...`, py3-none-linux_x86_64 wheel `4ec6b030...`, sdist `1a808dc9...`; `amde_v7_native-7.1.1` cp310-abi3 wheel `d4edc066...`, sdist `9dc07867...`).
- **Clean Venv A (Py 3.14, `20/20` `v7` native tests PASS vs host `~/.local` stale pre-`7.1.1` `_amde_v7_native`), Venv B (Py 3.12 full native `3/3`), Venv C (Py 3.14 pure-Python fallback):** All verified PASS, including AMDE-side GC2 contract (`holdout_size=0`, `budget_ledger_`, `ledger_sha256_`, `scoped_thread_limits(2)`). **`/home/lnta/gc2_envs` was NOT modified.**

---

## 5. Gate 1 & Gate 2 Verification Sign-Off Track

| Gate / Reviewer | Status | Scope |
|---|---|---|
| **Gate 1 (Critic / Challenger / Auditor)** | **PENDING FINAL RE-VERIFICATION ON UPDATED COMMIT** | Candidate `e065ec5` + updated M12 reports/manifest ready for final independent Gate 1 re-verification (`pytest tests/unit -q`, `verify_v7_1_public_surface.py`, `git diff --check`). |
| **Gate 2 (Release Audit & Final GO/NO-GO)** | **PENDING FINAL RE-VERIFICATION ON UPDATED COMMIT** | Final `SHA256SUMS.txt` regenerated cleanly and verified (`scripts/verify_manifest.py` + `test_manifest_completeness.py`), awaiting final Gate 2 sign-off on this updated commit. |

---

## 6. Index of All 15 Deliverables

1. `reports/v7_1_1/AMDE_7_1_1_QUALIFICATION_REPORT.md` (this report)
2. `reports/v7_1_1/DEFECT_LEDGER.md` & `reports/v7_1_1/DEFECT_LEDGER.json`
3. `reports/v7_1_1/CAPABILITY_INVENTORY.md`
4. `reports/v7_1_1/CORE_ESTIMATORS_AND_SKLEARN_REPORT.md`
5. `reports/v7_1_1/CLASSICAL_ML_BACKEND_MATRIX.md` & `reports/v7_1_1/CLASSICAL_ML_BACKEND_MATRIX.json`
6. `reports/v7_1_1/PARALLEL_AND_BUDGET_EVIDENCE.json`
7. `reports/v7_1_1/NATIVE_RUNTIME_BENCHMARK.json`
8. `reports/v7_1_1/GPU_HYBRID_TELEMETRY.md` & `reports/v7_1_1/GPU_HYBRID_TELEMETRY.json`
9. `reports/v7_1_1/OMEGA_V3_FORENSICS.md`
10. `benchmarks/OMEGA/v3.1/run_omega_v3_1.py`, `omega_v3_1_results.csv`, `omega_v3_1_summary.json`
11. `benchmarks/OMEGA/v3.1/provenance.json`
12. `reports/v7_1_1/PACKAGING_AND_SUPPORT_MATRIX.md`
13. `reports/v7_1_1/SECURITY_AUDIT.md`
14. `reports/v7_1_1/TIER_VERIFICATION_LOG.md`
15. `docs/releases/AMDE_7.1.1_RELEASE_NOTES.md`, `SHA256SUMS.txt`, `scripts/release/verify_v7_1_public_surface.py`
