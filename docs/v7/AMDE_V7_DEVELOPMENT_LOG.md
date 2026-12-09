# AMDE 7.0 — Post-Reset Full-Scale Development Log

**Repository:** `lntangu/AMDE-Autonomous-ML-Discovery-Engine`
**Branch:** `research/amde-v7-rust-native-acr`
**Stable Base (`origin/release-amde-automl`):** `7a56eec699f39df98411dfa1992f1a80899d0e91`
**Immutable Tag (`v6.0.0^{}`):** `1d983e171d9c0ae370c55b45e099750871221e23`
**Stage B Start Time:** `2026-12-09 19:32:40 +07:00` (Asia/Ho_Chi_Minh)
**Quota Reset Status:** Model execution succeeded continuously after the 19:30 ICT reset window (exact account quota percentage is not exposed to the agent via a host API).

---

## Complete Commit & Research Ledger

| Commit | Summary | Measured Impact / Verification |
| :--- | :--- | :--- |
| `a704f54` | `docs(v7): add Phase 0 forensic bottleneck, CUDA, and baseline audit` | `cProfile` (`92.1%` in `step_pure_python` + Python task closures), 22-file CUDA audit, C99 vs NumPy vs Python table |
| `16e41a5` | `feat(v7): implement Rust-native AlgIR, E-Graph, ACR runtime, and PyO3 bindings` | 4-crate CUDA-free Rust workspace (`amde_algir`, `amde_egraph`, `amde_acr`, `amde_py`), zero CUDA crates in `cargo tree` |
| `2a5f360` | `feat(v7): add Python V7 ACR package, native fallback parity, and Windows GPU benchmark` | `src/amde/v7/*`, Windows physical GPU `acr_bench.exe` (Quadro P2000 DX12 `135.01x` / Vulkan `104.78x`, Intel UHD 630 DX12 `89.75x` / Vulkan `73.58x`, `cuda_used=false`), Draft PR #21 opened |
| `e235061` | `feat(v7): implement stability-regularized UCB surrogate discovery engine and Stage B checkpoint` | Initial `src/amde/v7/discovery.py`, CLI `discover`, prior-art doc, pre-reset audit & checkpoint |
| `b67c0f7` | `perf(v7): fuse Rust Rayon candidate screening, AST compiler, fast motif extraction, and multi-task UCB` | **Round 1** (`reports/v7/execution_benchmark.json`, `discovery_benchmark_round1.json`) falsified short-horizon ASHA (`0.665` vs `0.815`) and revealed `86.6%` Python `_propose_one` + `34.6%` `sleep_extract` bottlenecks; Rust AST compiler + fused Rayon screening + `_fast_sleep_extract` jumped throughput to `283–304 evals/s` (`~47x` V6), `35.9x–138.3x` fused suite speedup, `31.6x` cold import |
| `ddf9441` | `feat(v7): add zero-prior coupled state-consumer co-evolution and Rust-batched memetic constant refinement` | **Round 2** (`reports/v7/discovery_benchmark_round2.json`) confirmed `SIGNIFICANT_WIN` over V6 (`p_holm=0.0195`, `69.2x` TTQ), while Optuna 5.0 TPE exposed the 2-step dead-register evolutionary valley; added `_mutate_coupled_state` + logit-space `_propose_constant_perturbations` |
| `a5e42de` | `feat(v7): add MDL/Occam parsimony Pareto top-k selection, V7 parity/CUDA-free/fallback tests, and multi-OS CI` | **Round 3** (`reports/v7/discovery_benchmark_round3_final.json`) jumped Protocol A Sealed OOD to `0.8086` (`SIGNIFICANT_WIN` vs V6, RegEvo, Random; 5/5 vs Optuna); added 16 V7 unit tests (Linux 16/16 + Windows fallback 16/16), `.github/workflows/v7-rust-acr.yml`, fixed pure-Python fallback `time_budget_s` scaling bug caught on Windows |
| `39bea0f` | `feat(v7): scale MDL complexity penalty by search-budget regime (0.002 eval_budget / 0.025 compute_budget)` | **Round 4** (`reports/v7/discovery_benchmark_round4_final.json`) proved fixed `-0.030` helped Protocol B (5/5 vs Optuna, Val `0.6698`) but over-penalized 60-eval Protocol A (`0.7909`); unified via budget-scaled MDL (`0.002` / `0.025`) |
| *(Final commit)* | `docs(v7): finalize Round 5 confirmatory results, architecture report, and SHA256SUMS manifest` | **Round 5 Final (`reports/v7/discovery_benchmark_final.json`):** Protocol B `286.41 ev/s` (`47.76x` V6), **`75.71x` median TTQ (10/10)**, **Sealed OOD `0.8318 ± 0.0257` (median `0.8337`, 5/5 vs Optuna, `SIGNIFICANT_WIN` vs V6 & Random)**; Protocol A `0.8047` (median `0.8238`, `SIGNIFICANT_WIN` vs V6 & RegEvo, 5/5 vs Optuna); manifest verified, Draft PR #21 updated |

---

## Rejected Approaches (Evidence-Based)

1. **Short-horizon 2-rung ASHA (`asha_rung1_steps=25`) in `compute_budget`:** Rejected as default after Round 1 proved it degraded BOTH full-eval throughput (`45.2` vs `120.0 evals/s`) and Sealed OOD generalization (`0.6648 ± 0.2860` vs `0.8145 ± 0.0326`) by favoring unstable fast-starting rules. Retained only as an opt-in ablation flag (`use_asha_screening=False`).
2. **Rust single-step FFI at `dim >= 2048`:** Rejected for non-fused single-step calls after interleaved microbenchmarks proved `tobytes()` copying loses to NumPy at `dim = 4096` (`232.75 us` vs `262.25 us` / `dim = 65536` `5,673 us` vs `2,077 us`). ACR routes single-step `dim >= 2048` to `compiled_numpy`.
3. **Uniform aggressive complexity penalty (`-0.030`) across all budgets:** Rejected for low-budget `eval_budget=60` after Round 4 showed it suppressed coupled 2-register state structures prematurely (`0.8086 → 0.7909`); replaced by budget-scaled MDL (`0.002` eval_budget / `0.025` compute_budget).
4. **Software Vulkan/DX12 adapters (`llvmpipe`, `Microsoft Basic Render Driver`):** Explicitly excluded from GPU dispatch in `amde_acr` (`DiscreteGpu | IntegratedGpu` filter).
5. **Rewriting Tabular AutoML estimators (`xgboost`, `catboost`, `lightgbm`, `sklearn`) in Rust:** Rejected in Phase 0 as negative ROI (already optimized C/C++).
6. **`cubecl` (`0.11.4`) & OpenCL:** Deferred/rejected due to pre-1.0 churn, heavy CUDA/ROCm feature coupling, and weak cross-platform driver parity compared to `wgpu`.
