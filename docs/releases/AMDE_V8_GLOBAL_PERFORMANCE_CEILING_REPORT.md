# AMDE V8 — Global Performance Ceiling Challenge & Integration Report (Phase K, Rounds 1–6)

- **Branch:** `feat/v8-aim-unified-integration-and-ceiling` (stacked on PR #58 `d9948ef13bbed1aeaf3d3591e9d5062c3707f94e`)
- **Evidence Artifacts:**
  - `evidence/phase_k_ceiling_challenge_v1.json` (initial baseline + Round 1, preserved untouched)
  - `evidence/phase_k_ceiling_challenge_v2.json` (Rounds 1–3, preserved untouched)
  - `evidence/phase_k_ceiling_challenge_v3.json` (Rounds 4a–4c, 5, 6 unprofiled apples-to-apples vs `da6d0d9`)
  - `evidence/aim_six_workload_benchmark_v1.json` (preserved untouched)
  - `evidence/aim_six_workload_benchmark_v2.json` (preserved untouched)
  - `evidence/aim_six_workload_benchmark_v3.json` (matched-budget W1, disclosed flip-rate W2, gap-aligned W3, block-Gram W4)
  - `evidence/aim_six_workload_benchmark_v3_reval.json` (clean immutable `bb588b4` revalidation: `git_dirty=false`, `w4_exact_match_vs_v3=true`, `95.68 s`, `W4=10.9 s`, `w5_leaked_failed_units=0`)
- **Ceiling Verdict:** **`NEAR_PARETO_FRONTIER_WITHIN_ENVELOPE`** (never claims `ABSOLUTE_GLOBAL_OPTIMUM` or global saturation across untested envelopes)
- **Release Readiness Status:** **`DEVELOPMENT_READY`** (PR #58 and PR #59 remain `OPEN`; not `RELEASED`)

## 1. Measurement Envelope

| Field | Value |
|---|---|
| Platform | `Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.43` |
| Python | `3.14.4` |
| Host Capacity | `6` vCPUs, `11Gi` RAM (`7.2Gi` available), `4.0Gi` swap (`0B` used) |
| Envelope | `WSL2_CPU_ONLY_WITH_DELEGATED_SYSTEMD_CGROUP_V2` |
| GPU / Windows Job Objects / macOS Hard Cap | `NOT_TESTED` / `NOT_IMPLEMENTED_OR_VERIFIED` / `UNSUPPORTED` |

All speedups use warm trials (`n=10` for Round 1, `n=15` for Rounds 2b & 3) after warm-up discard, reporting median, IQR, and 95% bootstrap CIs without profiler distortion.

## 2. Optimization Rounds Summary

| Round | Target Hot Path | Before (ms) | After (ms) | Speedup | Parity / Safety |
|---|---|---:|---:|---:|---|
| **Round 1** | `ResourceControllerV2.run_scoped_subprocess` (preflight removed; pre-exec limit validation) | `234.981` (`IQR 14.272`) | `180.331` (`IQR 4.235`) | **`1.303×`** (`-54.65 ms`) | Stronger: validates `memory.max`, `memory.swap.max`, `cpu.max > 0` before `os.execvp`; retains `systemctl show Result` |
| **Round 2a** | `online_conformal_calibrate` (O(n) doubled prefix sums + `randrange` parity, 2,000 steps) | `373.3–427.3` | `98.1–104.9` | **`3.56–4.21×`** | Exact `replay_trace_sha256`, coverage, Winkler, and CI parity |
| **Round 2b** | `online_conformal_calibrate` (C-level `random()*n` inside `_block_bootstrap_ci`, 2,000 steps) | `373.3–427.3` | `63.0–69.5` (`IQR 1.47–2.37`) | **`5.38–6.54×`** | Exact `replay_trace_sha256`, coverage, Winkler parity; CIs match within `≤0.002` MC error |
| **Round 3** | `AimWalEventLedger.verify_chain_streaming` (500 events, unprofiled apples-to-apples) | `27.438` (`IQR 1.738`) | `17.065` (`IQR 0.716`) | **`1.61×`** (`-10.37 ms`) | Exact `head_sha256` parity; forbidden-key & tamper detection preserved |

### Per-Policy Conformal Round-2b Breakdown (`n=15` warm trials, 500 origins × 4 horizons)

| Policy | Before (ms) | Round 2a (ms) | Round 2b (ms) | Total Speedup |
|---|---:|---:|---:|---:|
| `split_conformal` | `412.604` | `98.115` | `63.045` | **`6.54×`** |
| `rolling_conformal` | `427.304` | `103.848` | `67.428` | **`6.34×`** |
| `aci` | `392.547` | `104.883` | `67.248` | **`5.84×`** |
| `aci_scaled` | `373.325` | `104.771` | `69.452` | **`5.38×`** |

### Note on Profiling Discipline (Round 3)
`cProfile` initially reported `86.8 ms` for 500-event streaming verify due to Python callback overhead on `typing.Mapping` ABC checks. We replaced that with an unprofiled apples-to-apples subprocess comparison against `HEAD:src/amde/aim_ultra/{contracts,ledger_wal}.py`, establishing the true **`27.438 ms → 17.065 ms` (`1.61×`)** gain with non-overlapping 95% CIs (`[26.507, 28.141]` vs `[16.801, 17.517]`).

## 3. Six-Workload Benchmark v2 Highlights (`evidence/aim_six_workload_benchmark_v2.json`, `135.38 s`)

- **W1 (3-seed matched-budget AutoML):** AIM matched/beat `fixed_gbdt` and `random2` on `breast_cancer` (`0.9814`, `ll 0.0696`), `wine` (`0.9852`, `ll 0.0535`), `breast_cancer_nan5pct` (`0.9767`, `ll 0.0803`), `diabetes` (`RMSE 53.526` vs `59.593`), and `openml_space_ga_507` (`RMSE 0.1146`). Honest negative on `digits` 3-seed mean (`ll 0.1167` vs `fixed_lin 0.0963`, `fixed_gbdt 0.1060`).
- **W2 (12 noise runs, untouched clean test):** Zero harm on clean `0%`; `wine` wins/ties accuracy on all 5 noisy regimes (`+8.9 pp` at `15% sym` and `15% asym_next`). Mixed on `breast_cancer` (`+1.4 pp` at `15% sym`, `-0.7 pp` at `3%`, `25%`, `15% asym_next` though log-loss improved `0.4468` vs `0.4965` on `15% asym_next`).
- **W3 (chronological TS, block-bootstrap 95% CIs):** `dailybike` (`split_conformal`, `90.66%`), `realAdExchange3` (`split_conformal`, `75.29%`, delay `14` — honest negative), `SKdailyCOVID19` (`aci_scaled`, `85.71%` `[70.2, 97.6]` vs fixed split `35.71%` `[14.3, 54.8]`, non-overlapping CIs), `wingstop_stock_prices` (`aci`, `85.00%` `[76.1, 92.8]` vs fixed split `51.67%` `[38.9, 63.3]`, non-overlapping CIs). Post-Round-2b conformal evals ran in `3.41–6.98 ms`.
- **W4 (3-way matched nested inner 3-fold CV, full `sushi_full_5000`, `k=16`, L2 grid `[50, 200, 500, 1000, 3000]`):** `item_popularity = 0.609957`, `pointwise_ridge_global_nested = 0.627909` (`+0.017952`, CI `[0.015013, 0.020697]`), `aim_residual_nested = 0.628108` (`+0.018151` vs pop, CI `[0.015372, 0.020896]`; **`+0.000199` vs global, CI `[-0.000170, 0.000592]` → `COMPETITIVE_PARITY` vs global, `SUPERIOR` vs popularity**).
- **W5 (post-Round-1 cgroup v2: 64, 256, 512 MiB):** 8/8 exact attribution (`success`, `oom_killed`, `external_sigkill`, `timeout`, `nonzero_exit`, `exec_error`), `scope_verified=true`, `memory_limit_enforced=true`, `parent_survived=true`, **`leaked_failed_units = 0`**.
- **W6 (anti-cycling + crash containment + changed-condition recovery):** `t1_crash_contained_failures_recorded=3`; same-condition anti-cycling (`evals=1, skipped=2, score=0.91` vs `evals=2, skipped=0, score=None`); changed-condition reconsideration (`evals=1, skipped=0, reconsidered=1, score=0.95`).

## 4. Phase K Wave 2 Rounds 4–6 (`evidence/phase_k_ceiling_challenge_v3.json`, unprofiled vs `da6d0d9`, `OMP=OPENBLAS=MKL=1`)

| Round | Target Hot Path | Baseline (ms) | Optimized (ms) | Trials (`base`/`opt`) | Speedup | Parity / Correctness |
|---|---|---:|---:|---:|---:|---|
| **Round 4a** | `RegularizedItemResidualRanker.fit_block_gram` + `predict_block_gram` (`2667×16×10` sushi-scale) | `101.481` (`IQR 2.173`) | `1.295` (`IQR 0.577`) | `5 / 12` | **`78.38×`** | `max_abs_diff = 1.61e-15` (dense-free exact Gram) |
| **Round 4b** | `batch_ndcg_at_k` vs loop `ndcg_at_k` (`2000×10`) | `22.439` (`IQR 0.711`) | `1.184` (`IQR 0.028`) | `12 / 12` | **`18.95×`** | `max_abs_diff = 3.33e-16` (stable tie-breaking) |
| **Round 4c** | `bootstrap_query_ci` NumPy chunked vs stdlib (`2000×500`) | `330.038` (`IQR 2.503`) | `7.255` (`IQR 0.390`) | `10 / 12` | **`45.49×`** | CI `[0.7463, 0.7552]` vs `[0.7462, 0.7546]` |
| **Round 5a** | `harrell_c_index` Fenwick `O(n log n)` vs `O(n²)` (`n=500`) | `77.862` (`IQR 1.793`) | `1.673` (`IQR 0.059`) | `10 / 12` | **`46.53×`** | `abs_diff = 0.0` (100-trial tie-heavy fuzz = `0.0`) |
| **Round 5b** | `harrell_c_index` Fenwick (`n=1000`) | `299.776` (`IQR 2.889`) | `3.295` (`IQR 0.096`) | `10 / 12` | **`90.97×`** | `abs_diff = 0.0` |
| **Round 5c** | `harrell_c_index` Fenwick (`n=2000`) | `1276.749` (`IQR 43.347`) | `6.845` (`IQR 0.079`) | `5 / 12` | **`186.52×`** | `abs_diff = 0.0` |
| **Round 5d** | `uno_ipcw_c_index` (`n=1000`, includes left-continuous `G(t-)` fix) | `244.181` (`IQR 9.449`) | `5.376` (`IQR 0.120`) | `10 / 12` | **`45.42×`** | `0.498579 → 0.498680` (exact `G(t-)` fix) |
| **Round 6** | `online_conformal_calibrate` (`T=1000, H=7`, NumPy block boot + `heapq` + direct dicts) | `274.843` (`IQR 11.269`) | `138.508` (`IQR 3.441`) | `12 / 12` | **`1.98×`** | Exact `replay_trace_sha256` match (`79f63297...`) |

Correctness fuzz (100 tie-heavy random datasets + finite-difference `scipy.optimize.check_grad`): `max_km_err = 0.0`, `max_harrell_c_err = 0.0`, `max_uno_ipcw_err = 0.0`, `check_grad`: pairwise logistic (`6.05e-07`), Weibull AFT (`2.99e-08`), CoxPH (`6.81e-08`).

## 5. Six-Workload Benchmark v3 Highlights (`evidence/aim_six_workload_benchmark_v3.json`, `95.4 s`)

- **W1 (strictly matched budget `eval_budget_aim == eval_budget_random4 == 4`, 6 candidates, 3 seeds × 5 random draws):** AIM beats `random4` and `fixed_gbdt` on `breast_cancer` (`ll 0.0696` vs `0.0731`/`0.1018`), `digits` (`ll 0.0963` vs `0.1129`/`0.1060`), `breast_cancer_nan5pct` (`ll 0.0803` vs `0.0806`/`0.1215`), and `diabetes` (`RMSE 53.540` vs `53.568`/`59.593`). Honest negatives vs `random4`: `wine` (`ll 0.0512` vs `0.0497`, still beats `gbdt 0.0576`) and `openml_space_ga_507` (`RMSE 0.1212` vs `0.1167`/`0.1146`).
- **W2 (12 noise runs, disclosed actual overall & per-class flip rates):** Binary `asym_c0_to_c1_or_cyclic` explicitly reports `actual_overall_flip_rate=0.150235`, `actual_per_class_flip_rate={0: 0.402516, 1: 0.0}`; clean `0%` shows zero harm.
- **W3 (gap=1 horizon-aligned `forecast_*(tr, gap+H)[gap:gap+H]`):** `SKdailyCOVID19` (`aci_scaled 84.52%` vs fixed split `36.90%`, `2.72 ms`), `wingstop_stock_prices` (`aci 85.00%` vs fixed split `51.67%`, `4.33 ms`), `dailybike` (`90.66%`, `3.38 ms`), `realAdExchange3` (`76.44%`, `3.44 ms` — honest negative).
- **W4 (shuffled inner 3-fold nested CV on `sushi_full_5000`, `k=16`, block-Gram + `batch_ndcg_at_k` in **`10.98 s`**):** `item_popularity = 0.609957`, `pointwise_ridge_global = 0.627893` (`+0.017936` vs pop), `aim_residual_ps5 = 0.627432` (`+0.017475` vs pop; **`-0.000461` vs global, CI `[-0.000810, -0.000119]`**), `aim_residual_ps0 = 0.627532` (`+0.017575` vs pop; **`-0.000361` vs global, CI `[-0.000806, +0.000055]` → `COMPETITIVE_PARITY` / CI spans zero**). Removing `prior_shrink=5.0` narrows the gap to global ridge; both remain `SUPERIOR` to `ItemPopularityRanker`.
- **W5 (post-Round-1 cgroup v2: 64, 256, 512 MiB):** 8/8 exact attribution (`oom_killed=true` only on `oom_grandchild_64m`; `false` on `external_sigkill_64m`), `scope_verified=true`, `leaked_failed_units = 0`.
- **W6 (anti-cycling + crash containment + changed-condition recovery):** `failures_recorded=3`, same-condition anti-cycling (`evals=1, skipped=2, score=0.91`), changed-condition reconsideration (`evals=1, skipped=0, reconsidered=1, score=0.95`).

## 6. Rejected Optimizations & Remaining Bottlenecks

| Candidate | Finding | Disposition |
|---|---|---|
| Skip `systemctl show` on `rc == 0` | Saves `~33.1 ms` | **REJECTED** — breaks swallowed grandchild OOM attribution |
| `cold_import_aim_integration` (`~155 ms`) | Dominated by Python 3.14 stdlib `pathlib`/`dataclasses` (`~51 ms`), zero heavy ML imported | Accepted within envelope |
| Rust/NumPy conformal bootstrap kernel | Post-Round-2b is `63–69 ms` for 2,000 steps / `3.4–7.0 ms` on real W3 series | Defer until `>10^5` origins |
| Wheel-only `vendor/` (`784K`) | Optional read-only AGKTI knowledge pack (`--agkti <path>`) | Do not bloat minimal wheel |
| Unfixed upstream advisories | `lightgbm==4.7.0` (`CVE-2026-92786`), `pillow==13.0.0` (`CVE-2026-137940`), `paste==1.0.15` (`RUSTSEC-2024-0436` via legacy `metal 0.31.0`) | Live-verified on PyPI (`4.7.0` uploaded `2026-07-18` & `13.0.0` uploaded `2026-10-16` remain latest); tracked outside PR |
| `PlattCalibrator` (`method="newton"`) | Replaced fixed-step GD (`lr=0.1, steps=300`) default with Platt (1999) target-smoothed damped Newton + Armijo backtracking in overflow-safe standardized coordinates | Accepted: 5/5 wins on Log-Loss & Brier (`tiny_scale_0.05` LL `3.322→0.592`, `huge_scale_20_b15` LL `0.686→0.610`, `bc_linearsvc` LL `0.179→0.141`); zero `scipy` dep added |
| `A#3` Benchmark v3 impact | Wave 6 changed only `replay_contract`/verification wrappers & `PlattCalibrator` default — **none** of W1–W6 hot-path kernels (`fit_block_gram`, `batch_ndcg_at_k`, `harrell_c_index`, `uno_ipcw_c_index`, `online_conformal_calibrate`, `run_scoped_subprocess`) were modified | `v1`, `v2`, `v3`, and clean-`bb588b4` `v3_reval` remain valid and untouched |
| End-to-end product profile (`evidence/v8_product_e2e_profile.json`) | Wheel `1.38 MB` (`14 MB` unpacked), `cold_import_amde_v8=43.6 ms`, `cli_info=169.5 ms`, `cli_doctor=251.4 ms`, `cli_discover_bc200=758.7 ms`, `bundle_replay_verify=2.20 ms`, `adaptive_engine_bc300=2,929.5 ms`, `peak_rss=216.9 MB` | Recorded cleanly; no unnecessary micro-optimizations justified within envelope |

## 7. Ultimate Total Engineering Campaign — Round 1 → Round 4 (`evidence/v8_ultimate_campaign_profile.json`)

Measured against `351aa95` on the same WSL2 host (`6` vCPUs, Python `3.14.4`). `cProfile`-instrumented pairs (`profile_r1_hotspots.py`) are strictly separated from untimed multi-trial runs; earlier `840 MB` `ru_maxrss` came from parent-shell inheritance, so peak memory uses `/proc/self/status` `VmHWM`.

### A. Same-Script `cProfile` Apples-to-Apples (`351aa95` → post-Reviewer-I working tree)

| Workload | `351aa95` `cProfile` (ms) | Post-R4 `cProfile` (ms) | Change | Optimization + Safety Note |
|---|---:|---:|---:|---|
| `numerical_optimization` | `1,089.53` | **`633.84`** | **`1.72×` faster** | Inlined `math.isfinite`/`MAX_ABS_VALUE` + iterative `_validate_node_counted` in `amde_v75/ir.py` (`H-04` `-0.0` parity preserved) |
| `scientific_exp_4seeds` | `1,269.61` | **`700.34`** | **`1.81×` faster** | Same `amde_v75/ir.py` hot path |
| `adaptive_engine_bc300` | `3,544.41` | **`2,536.27`** (warm `2,133.94`) | **`1.40×` faster** | `StratifiedKFold` fast path when `unique_g == len(X_arr)` + NumPy row-hash fast path in `classic.py` |
| `survival_160` | `213.21` *(no receipt)* | **`199.19`** *(w/ receipt)* | **`1.07×` faster + receipt** | Vectorized Breslow `RegularizedCoxPH` + skip unused model in LOCO (while adding fresh canonical `amde.verification_receipt/1.0` replay) |
| `time_series_180` | `1,441.61` *(no receipt)* | **`1,406.17`** *(w/ receipt)* | **`1.03×` faster + receipt** | Added fresh raw-series `amde.verification_receipt/1.0` replay; `HGBR` dominates (`GBR` tested `961.9 ms` vs `HGBR` `945.6 ms`, so kept `HGBR`) |

### B. Clean Untimed Multi-Trial Profile (`evidence/v8_ultimate_campaign_profile.json`)

- **Peak RSS (`VmHWM`):** **`216.38 MB`**
- **Cold imports (7 trials):** `amde_v8` median **`46.1 ms`** (`IQR 1.80`), `replay_contract` median **`95.28 ms`** (`IQR 6.32`; down from `146.01 ms` on `351aa95` via lazy `importlib.metadata` — **`1.53×` faster**)
- **CLI (5 trials):** `info` **`163.46 ms`**, `doctor` **`234.38 ms`**
- **Untimed Domain Packs:** `tabular_ml` first `655.56 ms` / steady `65.74 ms` / replay `1.65 ms`; `adaptive_engine_bc300` first `1,126.52 ms` / warm `1,083.46 ms`; `numerical_optimization` `179.98 ms`; `scientific_experimentation` `165.66 ms`; `ranking_recommendation` `75.28 ms` (`VERIFIED`); `survival_analysis` `89.89 ms` (`VERIFIED`); `time_series_forecasting` `1,248.44 ms` (`VERIFIED`).

## 8. Round 2 Deep Optimization & Quiet-Host Profile (`evidence/v8_round2_performance_profile.json`)

Measured against immutable baseline **`c3cce5a9ff817372146240578076522b460832c0`** on the same quiet WSL2 host (`6` vCPUs, Python `3.14.4`). `cProfile` pairs are kept strictly separate from untimed 5-warm-trial medians (no `tracemalloc` or `cProfile`).

| Workload | Baseline `c3cce5a` (ms) | Post-R2 (ms) | Speedup | Optimization & Verification |
|---|---:|---:|---:|---|
| `ir_2000_steps_dim16` (untimed) | `174.42` | **`122.64`** (`IQR 17.07`) | **`1.422×`** | `CompiledIRProgram` flat post-order bytecode (`compile_program_ref`); **120/120 differential 0-ULP fuzz parity** + 20/20 exception parity |
| `numerical_optimization` (`cProfile`) | `644.54` | **`510.02`** | **`1.264×`** *(~`2.14×` vs `351aa95`)* | `algo_discovery.py` compiles once per landscape rollout instead of validating per step |
| `scientific_exp_4seeds` (`cProfile`) | `697.87` | **`570.07`** | **`1.224×`** *(~`2.23×` vs `351aa95`)* | Same compiled IR path |
| `time_series_180` (`cProfile` / untimed) | `1,444.93` *(R4 untimed `1,248.44`)* | **`1,376.64`** *(untimed `928.18`)* | **`1.05×` `cProfile`** *(`1.34×` untimed vs R4)* | Precomputed lag matrix, reusable `(1,lags)` buffer, `threadpool_limits(1, "openmp")` for `<1024` rows, `assume_finite=True` on finite-verified arrays (**0-ULP bitwise parity**) |
| `survival_160` (`cProfile`) | `181.92` | **`177.19`** | `1.027×` | Already near scipy L-BFGS-B floor |
| `adaptive_engine_bc300` (`cProfile` / untimed) | `2,081.44` | `2,418.03` *(untimed `1,147.52`)* | `NOISE_PARITY` (default `n_jobs=1`) | Default `n_jobs=1` already runs sklearn `SequentialBackend` (~`1.08–1.15 s` for 450 trees + screening + replay); `eff_n_jobs=1` protects `n_jobs>1` callers on `n*d<=200k`; `ndarray` leakage fast path + dataset node `status="OBSERVED"` |

- **Additional Round 2 untimed warm medians (5 trials):** `tabular_pipeline_warm=532.31 ms`, `bundle_replay_verify=1.61 ms`, `numerical_optimization=140.94 ms`, `scientific_exp_4seeds=150.96 ms`, `ranking_240=52.16 ms`, `survival_160=104.85 ms`, `resource_verify_enforcement=0.58 ms`, `VmHWM=223.17 MB`.
- **Correctness Note on Prior Profile:** `r2_baseline_c3cce5a.json` `untimed` rows included `tracemalloc` overhead (~2.5×); therefore Round 2 compares `cProfile`-to-`cProfile` and quiet untimed medians separately.

---

## Final Campaign Quiet-Host Profile (`evidence/v8_final_rc_profile.json`, Post-`915afba`)

Measured on Python `3.14.4` (`6` vCPUs, WSL2, 1 warmup + 5 warm trials, zero `cProfile`/`tracemalloc`):
- `cold_imports_ms`: `amde_v8=46.25 ms`, `amde_v75=42.07 ms`, `amde_v8.replay_contract=99.28 ms`
- `cli_ms`: `info=171.93 ms`, `doctor=249.0 ms`
- `tabular_pipeline_warm=506.84 ms` (R2 `532.31 ms`), `bundle_replay_verify=1.72 ms` (R2 `1.61 ms`)
- `adaptive_engine_bc300=1,217.93 ms` (R2 `1,147.52 ms`, IQR `87.14 ms`)
- `numerical_optimization=140.18 ms` (now includes canonical `amde.verification_receipt/1.0`, fresh `prefer_native=False` replay, multi-point landscape digest; R2 `140.94 ms`)
- `scientific_exp_4seeds=153.37 ms` (now includes canonical `amde.verification_receipt/1.0`, fail-closed identity/seeds/deltas, multi-point landscape digest; R2 `150.96 ms`)
- `ranking_240=68.52 ms` (R2 `52.16 ms`), `survival_160=111.48 ms` (R2 `104.85 ms`), `resource_verify_enforcement=0.55 ms`, `VmHWM=223.63 MB`
- **`time_series_180` OpenMP Hoist Fix:** `cProfile` revealed `threadpoolctl.threadpool_limits(limits=1, user_api="openmp")` was called `40` times per run (`49,995` `posix.stat` calls, `565 ms`). Hoisting it out of the per-origin loop in `src/amde_v8/time_series_pack.py` cut warm median from **`1,518.81 ms` → `1,173.51 ms`** (`-345 ms`, **`1.294×`**, `min=1,072.48 ms`, `0` verification regressions).

---

## Round 4 / Full-Spectrum Evolution Campaign Quiet-Host Profile (`evidence/v8_round4_performance_profile.json`)

Measured on Python `3.14.4` (`6` vCPUs, WSL2, `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`, 1 warmup + 5 warm trials, zero `cProfile`/`tracemalloc`):
- `cold_imports_ms`: `amde_v8=44.76 ms` (R3 `46.25`), `amde_v75=45.37 ms`, `amde_v8.execution_profiles=143.97 ms`, `amde_v8.distributed=170.92 ms` (zero eager heavy-ML imports)
- `cli_ms`: `info=142.88 ms` (R3 `171.93`), `doctor=239.24 ms` (R3 `249.00`), `distributed-status=378.70 ms`
- `untimed_warm_round4`: `tabular_pipeline_warm=549.87 ms` (R3 `506.84`), `bundle_replay_verify=1.59 ms` (R3 `1.72`), `adaptive_engine_bc300=2,369.95 ms` (R3 `1,217.93` — honest regression note: includes updated resource snapshot + knowledge atlas prior write/query + fresh replay overhead), `ranking_240=83.56 ms` (R3 `68.52`), `survival_160=98.90 ms` (R3 `111.48`), `time_series_180=1,121.90 ms` (R3 `1,173.51`), `resource_verify_enforcement=0.73 ms` (R3 `0.55`), `VmHWM=221.36 MB` (R3 `223.63`)
- **Runtime Profile Comparison (`governed_deterministic` vs opt-in `extreme_performance`, `include_optional_gbdt=False`, untouched 25% test split):**
  - `breast_cancer_569`: `governed` (`3,100.8 ms`, `acc=0.9860`, `ll=0.067295`, `brier=0.017647`, `ece=0.030459`) vs `extreme` (`2,586.9 ms`, `18` evolved features, `acc=0.9860`, `ll=0.064491` `-0.002804`, `brier=0.017802`, `ece=0.037886`, `stack_accepted=false`, both `VERIFIED`)
  - `nonlinear_interaction_400`: `governed` (`1,771.4 ms`, `acc=0.6900`, `ll=0.623833`, `brier=0.214040`, `ece=0.058000`) vs `extreme` (`2,336.3 ms`, `23` evolved features, **`acc=0.7500` `+6.0 pp`**, **`ll=0.562702` `-0.061131`**, **`brier=0.182651` `-0.031389`**, `ece=0.150541` calibration tradeoff, `stack_accepted=false`, both `VERIFIED`)

---

## Round 5 Hardening, O(N) WAL Scaling & Multi-Workload Profile Evaluation (`evidence/v8_round5_hardening_and_profiles.json`)

- **Distributed WAL Dedup Watermark (`src/amde_v8/distributed.py`):**
  - Before (`dbb8e8d`): `N=100` `5.81 ms/commit`, `N=300` `7.55 ms/commit` (`+30%` O(N²) full-scan drift).
  - After (incremental `dedup_meta` watermark + head continuity verification): `N=100` `4.977 ms/commit` (`noop=2.19 ms`, `rebuild=4.18 ms`), `N=300` `5.145 ms/commit` (`1.47×` faster, `noop=2.16 ms`, `rebuild=7.15 ms`), `N=1,000` **`4.923 ms/commit`** (`noop=2.02 ms`, `rebuild=17.18 ms`).
- **Adaptive Engine `BC300` Phase Attribution (default OMP):**
  - `unaccounted_ms` (resource snapshot + atlas + DQ + split checks + CAS/WAL): **`42.08 ms` (`2.0%`)** — Round 4 additions were NOT the regression driver.
  - Dominant cost: `hist_gbdt` (`547.97 ms` in OOF + `~548 ms` in fresh `replay_verify`). Hoisting `threadpool_limits(limits=1, user_api="openmp")` via `ExitStack` yields `median=2,442.59 ms` (range `2,228–2,607 ms`, `screen=268.12 ms`, `oof=1,296.94 ms`, `replay_verify=594.42 ms`, `VmHWM=224.22 MB`).
- **6-Workload `governed_deterministic` vs `extreme_performance` (default OMP, `include_optional_gbdt=False`, untouched 25% test split):**
  - `breast_cancer_569`: `governed` `ll=0.067295` vs `extreme` `ll=0.064491` (`acc=0.9860` tie, `stack_l1=0.0952 > 0.0795` rejected).
  - `wine_178_3class`: `governed` **`acc=1.000, ll=0.044139`** vs `extreme` `acc=0.9778, ll=0.062554` (`29` evolved features overfit `n=133` train; `stack_l1=0.0571 > 0.0447` rejected).
  - `nonlinear_interaction_400`: `governed` `acc=0.730, ll=0.592433` vs `extreme` `acc=0.690, ll=0.579916` (`stack_l1=0.5263 > 0.4970` rejected).
  - `high_dim_250x80` (`p/n=0.43`): `extreme` promoted nested stacking (`SELECTED_STACKED_ENSEMBLE`, `stack_l1=0.610866 < 0.614626`, `VERIFIED`, `acc=0.5714` vs `0.5556`) while `governed` won calibration/log-loss (`ll=0.637680` vs `0.711782`).
  - `noisy_300x10_flip25`: `extreme` improved `ll` (`0.605719 → 0.575351`) & `brier` (`0.207063 → 0.195837`), `acc` `0.7333 → 0.7200` (`stack_l1=0.6852 > 0.6624` rejected).
  - `nominal_cat_300` (4-level non-monotonic nominal col): adding `categorical_kinds={0: "nominal"}` cut `governed` `log_loss` **`0.487206 → 0.431380` (`-0.0558`)**, `brier` **`0.142530 → 0.126889`**, and `ece` **`0.210444 → 0.098192` (`>2×` better calibration!)**.
- **Survival 50-Seed Pure-Noise FWER (Bonferroni `alpha_adj=0.05/3` + Harrell `EPV >= 5.0`):** `n=24` → **`0/50` (`0.0%`)** false `PREDICTIVE_SIGNAL_ESTABLISHED`; `n=80` → **`1/50` (`2.0%`)**.
