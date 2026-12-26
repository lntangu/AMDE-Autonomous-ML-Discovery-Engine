# AMDE V8 — Global Performance Ceiling Challenge & Integration Report (Phase K, Rounds 1–3)

- **Branch:** `feat/v8-aim-unified-integration-and-ceiling` (stacked on PR #58 `d9948ef13bbed1aeaf3d3591e9d5062c3707f94e`)
- **Evidence Artifacts:**
  - `evidence/phase_k_ceiling_challenge_v1.json` (initial baseline + Round 1, preserved untouched)
  - `evidence/phase_k_ceiling_challenge_v2.json` (Rounds 1–3 consolidated)
  - `evidence/aim_six_workload_benchmark_v1.json` (preserved untouched)
  - `evidence/aim_six_workload_benchmark_v2.json` (strengthened scientific controls)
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

## 4. Rejected Optimizations & Remaining Bottlenecks

| Candidate | Finding | Disposition |
|---|---|---|
| Skip `systemctl show` on `rc == 0` | Saves `~33.1 ms` | **REJECTED** — breaks swallowed grandchild OOM attribution |
| `cold_import_aim_integration` (`~155 ms`) | Dominated by Python 3.14 stdlib `pathlib`/`dataclasses` (`~51 ms`), zero heavy ML imported | Accepted within envelope |
| Rust/NumPy conformal bootstrap kernel | Post-Round-2b is `63–69 ms` for 2,000 steps / `3.4–7.0 ms` on real W3 series | Defer until `>10^5` origins |
| Wheel-only `vendor/` (`784K`) | Optional read-only AGKTI knowledge pack (`--agkti <path>`) | Do not bloat minimal wheel |
| Unfixed upstream advisories | `lightgbm==4.7.0` (`CVE-2026-92786`), `pillow==13.0.0` (`CVE-2026-137940`), `paste==1.0.15` (`RUSTSEC-2024-0436` via legacy `metal 0.31.0`) | Live-verified on PyPI (`4.7.0` & `13.0.0` remain latest); tracked outside PR |
