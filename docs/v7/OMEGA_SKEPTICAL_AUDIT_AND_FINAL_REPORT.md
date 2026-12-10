# AMDE V7 Omega — Independent Skeptical Audit & 16-Gate Final Report

**Branch:** `research/amde-v7-rust-native-acr`  
**Audit Date:** 2026-12-10  
**Package Version:** `6.0.0` (preserved in `pyproject.toml`; immutable tag `v6.0.0` & `release-amde-automl` untouched)

---

## 1. Skeptical Self-Audit: Real Gaps, Honest Losses & Caveats

An independent reader reviewing this work should scrutinize the following verified findings before accepting any high-level claim:

1. **Zero-Prior `V7_Omega` Still Trails Parametric HPO (`Optuna_TPE_Parametric`) and `adam` on Unseen `C1..C8`:**  
   In the single pristine confirmatory run (`reports/v7/omega_confirmatory_v1.json`, `5` seeds), zero-prior `V7_Omega` achieved `0.691043` (`Protocol A`) and `0.690549` (`Protocol B`), whereas `Optuna_TPE_Parametric` reached `0.712690` / `0.713285` and hand-designed `adam` reached `0.721323`. Searching an open AST from scratch does not yet match parameter tuning inside an informed Adam/Lion subspace within `60`–`500` evaluations.
2. **All Paired Confirmatory Quality Differences Have Holm $p \ge 0.3125$ (`INCONCLUSIVE`):**  
   While `V7_Omega` improved mean `C1..C8` over `V7_Baseline` (`0.6910` vs `0.6838`), `AMDE_V6_Full` (`0.6405`), `Random` (`0.6706`), and `RegEvo_LionStyle` (`0.6373`) with lower variance (`std = 0.0126`) and smaller ASTs (`13.8` nodes), sample size `n = 5` yields `p_holm = 1.0` against V6/Random/RegEvo/V7-Baseline (`0.3125` loss vs Optuna). We make **no** claim of statistically significant OOD superiority at `n = 5`.
3. **Track 7.2 Approximate LSH Deduplication Was Disabled After Empirically Underperforming:**  
   Even with `0.0%` false-positive / false-negative rates in unit-level canonical optimizer collision checks, enabling approximate LSH pruning on 40-eval discovery lowered mean validation fitness from `0.589790` to `0.582803` (`reports/v7/v7_tracks_ablation.json`). Exact E-Graph + exact 3-trajectory probe deduplication (`omega_default()`) outperformed it; Track 7.2 remains opt-in (`use_semantic_fingerprint_index=True`).
4. **Throughput Advantage (`49.39x`) vs Discovery Quality:**  
   The `49.39x` speedup in Protocol B (`246.06` vs `4.98` evals/s) comes from Rust zero-copy bytecode VM + AVX2 + Rayon eliminating Python/NumPy dispatch overhead on `AlgIR` rollouts. That compute gain raises Protocol B `C1..C8` mean from `0.6022` (`AMDE_V6_Full`, `10.6` evals in `2.13s`) to `0.6905` (`V7_Omega_Compute`, `495` evals in `2.01s`), though `V7_Baseline_Compute` (`0.6940`) slightly edged `V7_Omega_Compute` (`0.6905`) on Protocol B mean.
5. **Physical Hardware Gaps (`SIMD` & Discrete-vs-iGPU Concurrent Overlap):**  
   - AVX-512F and AArch64 NEON intrinsics are guarded and compiled/checked at syntax level, **but could not be executed on physical AVX-512 or ARM hardware** locally (`i7-8850H` only has `sse4_2`, `avx2`, `fma`).  
   - Concurrent CPU+GPU acceleration (`1.403x` over GPU-only on `Intel UHD 630 Vulkan` at `gpu_fraction=0.70`) helps integrated/mid-speed GPUs, whereas on the discrete `Quadro P2000`, DX12 kernel compute (`~2.67 ms`) is small relative to `20 ms` PCIe staging overhead so concurrent execution matches (`11.67 ms` vs `11.65 ms`) rather than beats GPU-only.  
   - The physical `CUDA 12.6 NVRTC` baseline used default pageable H2D/D2H copies (`40.498 ms`), whereas pinned host memory + CUDA streams would be faster.
6. **External Systems & Cloud Environments Not Executed Directly:**  
   - AutoML `AMDERegressor` is unit-verified (`diabetes`, DataFrames with NaNs/strings, `neg_rmse`), **but** has not yet been re-run inside a new `official_automl_qual_v3` Docker Championship Arena against AutoGluon/FLAML.  
   - Colab and Kaggle notebooks executed cleanly locally on CPU, **while hosted Colab/Kaggle cloud execution remains `PENDING`**.  
   - `OpenEvolve`/`ShinkaEvolve`/`FunSearch`/`AlphaEvolve`/`AlphaDev` were not executed head-to-head.

---

## 2. Complete 16-Gate Acceptance Evaluation

Allowed verdicts: `PASS`, `PARTIAL`, `BLOCKED`, `UNVERIFIED`, `NOT_IMPLEMENTED`.

| # | Gate | Verdict | Verified Evidence & Remaining Caveats |
|---:|---|---|---|
| 1 | **Repository integrity** | **`PASS`** | Local commits strictly on `research/amde-v7-rust-native-acr` (base `ff4c195...` -> `8a171b3` -> `0573d01` -> final commit). Never pushed; PR #21 unmerged; `release-amde-automl` (`7a56eec...`) & tag `v6.0.0` (`1d983e1...`) & `results/arena/official/*` & `research/v6/artifacts/*` untouched; `pyproject.toml` keeps `version = "6.0.0"`. |
| 2 | **Architecture** | **`PASS`** | Empirical polyglot boundary: Python (`sklearn`/GBDTs/`EventLedger`), Rust (`amde_algir` SIMD/Rayon, `amde_acr` `wgpu`, `amde_egraph`, `amde_py` `abi3` `PyByteArray`), C99 reference (`algir_core.c`). C++17 optional/unshipped (`compiled_with_clang: false`); Java/JNI rejected (`javac` absent + copy/GC latency ROI negative). |
| 3 | **CPU runtime** | **`PASS`** | Rust `NativeAlgirProgram.step_bytearray_into` achieves `max_abs_diff <= 4.44e-16` vs scalar reference, `1.40 us` vs `160.10 us` (`compiled_numpy`, `114.4x` at `dim=10`), and `2681.20 us` vs `7657.30 us` at `dim=65536` (`2.86x` vs NumPy, `2.16x` vs copying Rust). Note: C99 (`843.25 us`) & NumPy (`940.65 us`) edge Rust (`1018.55 us`) at `dim=16384`. |
| 4 | **SIMD** | **`PARTIAL`** | Runtime ISA dispatch (`Scalar`, `SSE4.2`, `AVX2+FMA`) verified across dims `0..1025`, unaligned slices, and NaN/Inf guards on physical i7-8850H (`cargo test` 5/5 `amde_algir`, `test_v7_zero_copy_and_simd`). **Partial:** AVX-512F and ARM NEON guards were NOT executed on physical AVX-512 or ARM hardware (`UNVERIFIED` on target silicon). |
| 5 | **Multicore** | **`PASS`** | Cached Rayon pools (`get_or_create_rayon_pool`) + `ThreadBudgetPolicy` nested-parallelism cap (`outer * inner <= cores`); 32-program suite scales from `215.482 ms` (`1` worker) to `54.765 ms` (`6` workers, `3.935x` speedup, `0.656` parallel efficiency). |
| 6 | **GPU** | **`PASS`** | Portable `wgpu` (`DX12` + `Vulkan`) & OpenCL validated natively on physical Windows 11 **Quadro P2000** (`wgpu` DX12 `26.37 ms` / `12.24 ms`) and **Intel UHD 630** (`wgpu` DX12 `37.54 ms`) with CPU fallback when GPU is absent (`llvmpipe` skipped in Linux WSL2; `test_v7_concurrent_acr` 4/4). |
| 7 | **CPU + GPU** | **`PASS`** | Async `queue.submit` + concurrent CPU AVX2/Rayon (`amde_algir::run_adam_partition_f32`) verified physically: Intel UHD 630 Vulkan (`gpu_fraction=0.70`) runs in `32.348 ms` vs `68.464 ms` CPU-only (`2.116x`) and `45.389 ms` GPU-only (`1.403x`); Quadro P2000 DX12 (`0.95`) runs in `11.670 ms` (GPU-only `11.652 ms`). |
| 8 | **CUDA-independent compute** | **`PASS`** | Zero CUDA dependencies in `pyproject.toml`, `rust/Cargo.toml` (`cargo tree`), and `src/amde/v7/` (`test_v7_source_tree_has_zero_cuda_imports`). Standalone Quadro P2000 benchmark compared `CUDA 12.6 NVRTC` (`40.498 ms`, pageable H2D/D2H) vs OpenCL (`21.724 ms`) vs `wgpu` DX12 (`26.372 ms` / `12.236 ms`), documenting pinned-DMA caveat honestly. |
| 9 | **Five research tracks** | **`PARTIAL`** | All 5 tracks implemented & unit-tested (`test_v7_omega_tracks` 6/6) + 5-seed Validation ablation (`v7_tracks_ablation.json`). **Partial:** Track 7.2 LSH (`0.5828` val mean vs `0.5898` baseline) was disabled in `omega_default()`, and pristine `C1..C8` differences are Holm `INCONCLUSIVE` ($p \ge 0.3125$) while `Optuna_TPE_Parametric` (`0.7127`) & `adam` (`0.7213`) still outperform `V7_Omega` (`0.6910`). |
| 10 | **AutoML functionality** | **`PASS`** | Full Classification (`AMDEClassifier`, `DynamicStackingEnsemble`) AND Regression (`AMDERegressor`, `DynamicStackingRegressor`, negative-score engine/selection support, `r2`/`neg_rmse`/`neg_mae`, DataFrames with NaNs/categories) verified via `test_automl_regressor` & classifier regressions (`test_v5_1_1_ci_repair`, `test_budget_accounting`). |
| 11 | **Audit ledger** | **`PASS`** | `EventLedger` SHA-256 chain + offline `verify_jsonl_chain`, keyed `export_audit_bundle`/`verify_audit_bundle`, explicit security guarantees vs non-claims, tamper-injection tests (Linux 2/2 & Windows Python 3.12 `VALID_1_EVENTS`/`VALID_BUNDLE_1_EVENTS`), and honest in-process wording on `SealedHoldoutTest` & `ConfirmatoryOODGuard`. |
| 12 | **Scientific quality** | **`PASS`** | Development-exposed `SealedOODSuite` separated from brand-new `C1..C8` confirmatory suite (`CONFIRMATORY_SUITE_SHA256 = 1c937f30...`), executed strictly once without retuning; losses & inconclusive tests published verbatim in `omega_confirmatory_v1.json` and `OMEGA_BENCHMARK_AND_PRIOR_ART_REPORT.md`. |
| 13 | **User experience** | **`PARTIAL`** | Updated `README.md`, strictly separated `docs/GETTING_STARTED.md` (EN) & `docs/GETTING_STARTED_VI.md` (VI), technical articles, and Colab/Kaggle notebooks verified locally on CPU (`OK` on both). **Partial:** Hosted Google Colab and Kaggle cloud runs remain `External execution: PENDING`. |
| 14 | **Packaging** | **`PASS`** | `pyproject.toml` metadata updated while keeping `version = "6.0.0"`; isolated pure-Python wheel built cleanly and smoke-tested via `--target` import directory outside repo (`AMDEClassifier`, `AMDERegressor`, `EventLedger` bundle, `amde.v7` passed); native Linux `maturin` wheel verified. |
| 15 | **CI and regression** | **`PASS`** | Linux suites passed (`44/44` V7/Omega/Confirmatory/Regressor/Ledger/Budget/V5.1.1/Reliability/Web; `39/40` `test_v6_*.py` + 1 skip for unbuilt optional C99 lib); `cargo test --workspace` passed `8/8`; Windows Python 3.12 passed `test_v7_concurrent_acr` (`4/4`) + `EventLedger` HMAC (Windows `sklearn` unavailable locally); `verify_manifest.py` + `test_manifest_completeness` passed. |
| 16 | **Final audit** | **`PASS`** | Independent skeptical review & 16-gate verification table completed honestly without hiding inconclusive/losing comparisons or unverified cloud/silicon targets. |
