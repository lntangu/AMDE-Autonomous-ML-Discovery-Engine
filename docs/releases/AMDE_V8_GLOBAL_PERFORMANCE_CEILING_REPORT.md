# AMDE V8 — Global Performance Ceiling Challenge & Integration Report (Phase K)

- **Branch:** `feat/v8-aim-unified-integration-and-ceiling` (stacked on PR #58 `d9948ef13bbed1aeaf3d3591e9d5062c3707f94e`)
- **Evidence Artifacts:**
  - `evidence/phase_k_ceiling_challenge_v1.json`
  - `evidence/aim_six_workload_benchmark_v1.json`
- **Ceiling Verdict:** **`NEAR_PARETO_FRONTIER_WITHIN_ENVELOPE`** (never claims `ABSOLUTE_GLOBAL_OPTIMUM`)
- **Release Readiness Status:** **`DEVELOPMENT_READY`** (PR #58 and stacked PR #59 remain `OPEN`; not `RELEASED`)

## 1. Measurement Envelope & Methodology

| Field | Value |
|---|---|
| Platform | `Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.43` |
| Python | `3.14.4` |
| CPUs | `6` |
| Envelope | `WSL2_CPU_ONLY_WITH_DELEGATED_SYSTEMD_CGROUP_V2` |
| GPU Tested | `false` |
| Trial Policy | `n = 10` warm trials + 1 discarded warm-up; median, IQR, p95, and 500-resample 95% bootstrap CI |

All timings are isolated CPU-only host measurements inside `/home/lnta/AMDE_UNIFICATION_ARCHIVE/work/amde_unified`. Throughput (`ms`, `ms/event`) is reported separately from predictive/discovery quality (`accuracy`, `log_loss`, `RMSE`, `coverage`, `Winkler`, `NDCG@5`).

## 2. Phase K Baseline Measurements (`evidence/phase_k_ceiling_challenge_v1.json`)

### 2.1 Startup, Import & Orchestration

| Benchmark | `n` | Median (ms) | IQR (ms) | p95 (ms) | 95% Bootstrap CI (ms) |
|---|---:|---:|---:|---:|---|
| `cold_import_amde_v8` | 10 | `47.800` | `2.164` | `49.623` | `[45.927, 49.531]` |
| `cli_amde_v8_info` | 10 | `153.361` | `18.505` | `162.910` | `[136.229, 160.979]` |
| `cold_import_aim_integration` | 10 | `162.123` | `6.748` | `168.592` | `[156.978, 166.295]` |
| `closed_loop_controller_10_cands` | 10 | `10.207` | `0.795` | `11.029` | `[9.885, 10.970]` |

Note: `cold_import_aim_integration` (`162.12 ms`) is `3.4×` slower than `cold_import_amde_v8` (`47.80 ms`) due to transitive import of `amde_v75` + `failure_frontier` + `world_model` modules (still zero eager heavy-ML imports). `ClosedLoopDomainDiscoveryController` adds only `~1.02 ms/candidate` of orchestration overhead.

### 2.2 WAL Ledger Durability (`synchronous=FULL`, 200 events)

| Ledger | Append Total (ms) | Append / Event (ms) | Streaming Verify (ms) | Chain Valid |
|---|---:|---:|---:|---|
| `amde_v75.ledger.WalEventLedger` | `48.75` | `0.244` | `1.25` | `true` (`200`) |
| `amde.aim_ultra.ledger_wal.WalEventLedger` | `28.60` | `0.143` | `9.76` | `true` |

### 2.3 Online Conformal Calibration (500 origins × 4 horizons = 2,000 steps, pure Python)

| Policy | Median (ms) | IQR (ms) | p95 (ms) | 95% Bootstrap CI (ms) |
|---|---:|---:|---:|---|
| `split_conformal` | `336.212` | `6.482` | `365.872` | `[331.681, 358.279]` |
| `aci_scaled` | `353.168` | `9.346` | `363.257` | `[348.070, 362.739]` |
| `aci` | `379.434` | `44.124` | `453.208` | `[343.233, 412.595]` |
| `rolling_conformal` | `385.847` | `20.488` | `441.103` | `[368.124, 415.768]` |

## 3. Round-1 Optimization: Single-Launch In-Cgroup Exec Trampoline

**Hypothesis:** `ResourceControllerV2.run_scoped_subprocess` in `src/amde_v75/resources.py` executed a redundant preflight `systemd-run --user --scope` probe before launching the real payload scope, even though the payload's own in-cgroup trampoline already read `/proc/self/cgroup` (`memory.max`, `memory.swap.max`, `cpu.max`) before `os.execvp`.

**Change Applied (`src/amde_v75/resources.py`):**
- Removed the redundant preflight `systemd-run` invocation.
- Strengthened the single-launch trampoline to validate `memory.max <= req_mem_bytes`, `memory.swap.max <= req_swap_bytes` (when exposed), and `cpu.max` (`quota > 0` and `period > 0` when `cpu_quota_pct` is set) **before** calling `os.execvp(cmd[0], cmd)` (exiting `126` with `AMDE_SCOPE_LIMIT_MISMATCH` if invalid).
- Preserved independent parent-side receipt re-verification, authoritative `systemctl --user show <unit> -p Result --value` attribution (`Result=oom-kill` vs `external_sigkill`), `OOMPolicy=kill`, and fail-closed `HardMemoryEnforcementUnavailableError` when `require_hard_limit=True`.
- Added safe fallback to unscoped `MONITORED` execution when `require_hard_limit=False` and `systemd-run` fails to create a scope before `target_cmd` ever executes (excluding OOM/timeout). Added regression test `test_resource_controller_v2_single_trampoline_scope_failure_fallback` in `tests/test_v75_foundation.py`.

**Measured Before / After (`n = 10` warm trials + 1 warmup, WSL2 delegated cgroup v2):**

| Variant | Median (ms) | IQR (ms) | p95 (ms) | 95% Bootstrap CI (ms) | Notes |
|---|---:|---:|---:|---|---|
| `direct_unscoped_baseline` | `44.389` | `1.049` | `46.847` | `[43.927, 45.926]` | Lower bound (no cgroup v2 containment) |
| `before_double_systemd_run` | `234.981` | `14.272` | `268.179` | `[229.421, 258.594]` | Preflight + payload scopes |
| `prototype_single_no_systemctl_show` | `147.252` | `38.416` | `194.904` | `[127.370, 173.987]` | Prototype omitting `systemctl show` |
| **`after_round1_resource_controller_v2`** | **`180.331`** | **`4.235`** | **`187.869`** | **`[177.821, 186.256]`** | **Production API with full `Result=oom-kill` query** |

- **Verified production speedup:** **`1.303×`** (**`-54.65 ms`** saved per scoped subprocess call; non-overlapping 95% bootstrap CIs `[229.421, 258.594]` vs `[177.821, 186.256]`).
- **Jitter reduction:** IQR dropped from `14.272 ms` to `4.235 ms` (`3.37×` tighter).
- **Explicit Pareto trade-off:** The `~33.1 ms` gap between the `147.25 ms` prototype and `180.33 ms` production API is the exact cost of querying `systemctl --user show <unit> -p Result --value`. That query was intentionally **retained** (rejected optimization: skipping `systemctl show` when `returncode == 0`) because a parent process can swallow a grandchild OOM kill and still exit `0`.

## 4. Summary of Six-Workload AIM Closed-Loop Benchmark (`evidence/aim_six_workload_benchmark_v1.json`)

Executed end-to-end in `42.38 s` across 6 workloads using `src/amde_v8/aim_integration.py`:
- **`W1_automl_discovery`** (6 datasets, `evals_used=4` each): AIM matched or beat fixed `hist_gbdt`/`hist_gbdt_reg` on all 6 (`breast_cancer` `0.9860` vs `0.9650`, `breast_cancer_nan5pct` `0.9650` vs `0.9580`, `diabetes` RMSE `53.318` vs `57.240`; tied on `wine` `1.0000`, `digits` `0.9600`, `openml_space_ga_507` `0.1134`).
- **`W2_noisy_label_discovery`**: Clean untouched test accuracy vs fixed standard baseline: `breast_cancer` 3% (`0.9441` vs `0.9580`, honest `-1.4 pp`), `breast_cancer` 15% (`0.9580` vs `0.9301`, `+2.8 pp`), `wine` 3% (`1.0000` vs `0.9556`, `+4.4 pp`), `wine` 15% (`1.0000` vs `0.9333`, `+6.7 pp`).
- **`W3_nonstationary_timeseries`** (policy chosen on validation half, scored on untouched future test half): `dailybike` (`split_conformal`, `90.66%`), `realAdExchange3` (`split_conformal`, `75.29%` — honest negative under late spike), `SKdailyCOVID19` (`aci_scaled`, `85.71%` vs `35.71%` fixed split, Winkler `314.89` vs `411.33`), `wingstop_stock_prices` (`aci`, `85.00%` vs `51.67%` fixed split, Winkler `44.93` vs `66.40`).
- **`W4_ranking_nested_cv_sushi_5000`** (nested inner 3-fold CV on full 5,000-user SUSHI dataset): `chosen_l2_per_outer_fold = [200, 3000, 1000, 1000, 3000]`, `item_popularity = 0.609957`, `pointwise_ridge_global = 0.627855`, `aim_nested_residual = 0.627351` (`+0.017394` vs popularity, 95% user-level CI `[0.014722, 0.020094]`).
- **`W5_resource_constrained_cgroup_v2`**: `ok_64m` (`success`, `162.51 ms`), `oom_grandchild_64m` (`oom_killed=true`, `Result=oom-kill`, `329.94 ms`), `external_sigkill_64m` (`external_sigkill`, `oom_killed=false`, `Result=success`, `160.80 ms`), `ok_256m_ml` (`success`, `331.55 ms`); all `scope_verified=true`, `memory_limit_enforced=true`, `parent_survived=true`. *(Note: W5 was recorded prior to Round-1 optimization.)*
- **`W6_failure_driven_strategy_revision`**: With `FailureFrontier` anti-cycling: `evals_used=1`, `redundant_skipped=2`, `best_score=0.91`. Without anti-cycling: `evals_used=2`, `redundant_skipped=0`, `best_score=null`.

## 5. Known Bottlenecks, Rejected Optimizations & Unexplored Envelope

| Area | Observation | Disposition |
|---|---|---|
| Skipping `systemctl show` on `rc == 0` | Saves `~33 ms` (`180.33 → 147.25 ms`) | **REJECTED** — breaks swallowed grandchild OOM attribution |
| Wheel-only `agkti_package_verified: false` | `vendor/` is `784K` and sits outside `src/` wheel `package-data` | Documented packaging gap; do not silently inflate minimal wheel without explicit decision |
| `cold_import_aim_integration` (`162.12 ms`) | Transitive pure-Python imports (zero heavy ML) | Future lazy-submodule import opportunity |
| Pure-Python ACI loop (`336–386 ms` / 2,000 steps) | Negligible vs model fitting; bottleneck only at `>10^5` origins | Future Rust/NumPy vectorization candidate |
| SQLite `synchronous=FULL` (`0.143–0.244 ms/event`) | Bound by WSL2 fsync durability | Retained intentionally for tamper-evident durability |
| GPU/CUDA, Windows Job Objects, macOS hard RAM caps | Untested or unsupported in this envelope | Explicitly out of scope for this WSL2 CPU-only report |
| Pre-existing advisories | `lightgbm==4.7.0` (`CVE-2026-92786`), `pillow==13.0.0` (`CVE-2026-137940`), `paste==1.0.15` (`RUSTSEC-2024-0436` in `rust/Cargo.lock`) | Unfixed upstream; tracked outside this PR |

## 6. Ceiling Verdict

**`NEAR_PARETO_FRONTIER_WITHIN_ENVELOPE`**. Within the WSL2 CPU-only delegated cgroup v2 envelope, the single-launch trampoline removes the dominant avoidable overhead in scoped subprocess containment (`1.303×` faster, `3.37×` lower IQR, stronger pre-exec checks) without weakening OOM or durability guarantees. Remaining costs are dominated by OS/systemd IPC (`~136 ms` over unscoped launch), fsync durability, and unvectorized pure-Python loops.
