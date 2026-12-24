# AMDE Optimization Master Plan (Evidence-Driven)

## 1. Optimization Principles
Every optimization requires: reproducible baseline -> identified bottleneck -> minimal targeted change -> identical re-benchmark -> retain only if net improvement with zero correctness/security regression.

## 2. Completed Optimizations & Measured Impact
| Area | Bottleneck Identified | Change Applied | Verified Result |
|---|---|---|---|
| Native Rust Bridge (`SUB-003`) | Pure-Python/NumPy loop for AlgIR rollouts | `negotiate_backend("rust_native")` using `manylinux2014` AVX2+FMA wheel (`43b173fd...`) | `dim=4096, steps=500, n=5`: `87.58 ms` median vs `205.65 ms` `compiled_numpy` (**2.35x faster**) and `144.97 ms` `reference_numpy` (**1.66x faster**), `max_abs_err=2.66e-15`. |
| E-Graph Canonicalization (`SUB-002`) | Redundant AST nodes before execution | `canonicalize_program(..., use_egraph=True)` w/ `_native_egraph_is_sound()` guard | `bench_redundant_adam`: `24 -> 14` nodes (`5.02 ms` median); `egraph_only`: `24 -> 16` nodes (`1.48 ms` median). |
| AMF Runtime Integration (`AMF-001/002`) | Missing bounded runtime adapter | `AdvisoryModelAdapter` (`WAL` handoff + recursive claim stripping + strict JSON) | Overhead with `WalEventLedger(synchronous=FULL)`: **median `0.696 ms`**, `p95=0.953 ms` (`n=20`). |
| SLM R9 Training & Eval Pipeline (`MM-002/003`) | R8 `DataParallel` 2.2x VRAM skew (`[10.28, 4.68] GiB`), `batch_size=1` gen eval (~23 min/400 prompts), 3 KB AST cap (20 rows) | `scripts/aim_ultra/prepare_slm_v4_bundle.py` + `slm_r9_helpers.py`: single-GPU grad-accum / DDP, left-padded `batch_size=8` greedy eval, full-file AST mining | Corpus rows: **`20 -> 325` raw / `322` clean** (`0` overlaps after `CorpusBuilder` 8/13-gram decontamination; `0` secrets). *GPU speedup pending R9 execution post-R8.* |

## 3. Prioritized Next Optimizations (Not Yet Executed — No Fabricated Gains)
| Priority | Target | Evidence Trigger | Minimal Next Action | Expected Risk |
|---|---|---|---|---|
| P0 | Kaggle R9 `Qwen3-1.7B` training/eval | R8 `OUT[10]` `DataParallel` skew + `bs=1` eval (~46 min eval overhead) | Run `slm_v4_bundle` + `slm_r9_helpers.py` after R8 finishes & quota resets (`2026-12-26T00:00Z`) | Low (isolated kernel) |
| P1 | `_step_rust_native` single-step caller guard | Ad-hoc single-step benchmark measured `3,042.73 ms` (`0.05x` vs `compiled_numpy` `149.39 ms`) due to 9 `copyto` + wrapper overhead/step | Document/warn callers to prefer `negotiate_backend` / compiled rollout loop; benchmark cached pointer API in V8 | Low |
| P1 | Cold CLI import latency | Median `3,804.06 ms` (`3.68–3.98s`, Win Py3.12.10, zero `torch`) | Profile top-level imports (`numpy`, `scipy`, eager submodules) with `python -X importtime` before lazy-loading | Medium |
| P2 | `HybridSemanticMemoryIndex` query latency | `500`-doc query median `34.002 ms` (`p95=38.151 ms`) | Pre-normalize stacked dense embedding matrix (`N x dim` BLAS matvec) instead of per-doc Python loop | Low |
| P2 | `amde2.py` silent exception cleanup | `34` `except: pass` handlers | Schedule on V8 major branch (avoid breaking V7.1.1 `SHA256SUMS.txt` prematurely) | Low |
| P2 | Release CI triggers (`publish-pypi.yml`, `release-candidate-gate.cjs`) | Still pinned to `v6.*` / `v7.1.1` | Update only after `RELEASE_GO` and explicit owner approval | High if premature |
