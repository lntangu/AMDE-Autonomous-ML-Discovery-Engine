# AMDE V8 Systematic Optimization Benchmark Report

Source data: [`evidence/optimization_benchmark_results.json`](../../evidence/optimization_benchmark_results.json), [`evidence/performance_baseline.json`](../../evidence/performance_baseline.json), [`evidence/resource_efficiency_report.json`](../../evidence/resource_efficiency_report.json), [`evidence/modality_evaluation_matrix.json`](../../evidence/modality_evaluation_matrix.json).

Reproducer:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  python3 scripts/run_systematic_opt_benchmarks.py
```

## Controlled Environment

- Base commit: `401b9c295adfe183be282a89f404955398db412d` (prior baseline snapshot `eb01ab09a7aefd5664f9b9332e576d0fa0df4d5d`)
- Host: `Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.43`, Python `3.14.4`, `6` vCPUs, `OMP=OPENBLAS=MKL=1`
- GPU detected: `Quadro P2000, 4096 MiB, 3964 MiB` (CPU-first defaults preserved; neural GPU paths optional)
- `systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0`: `available`

## Interleaved Before/After Results (Final Code Post-Reviewer-U Hardening)

| Workload | Baseline Median (ms) | Candidate Median (ms) | Candidate 95% Boot CI (ms) | Speedup | Parity / Correctness |
|---|---:|---:|---:|---:|---|
| Audio `n=10000` (10 interleaved warm trials) | `60.0295` (pure-Python DFT) | `3.19` (lazy `numpy.fft.rfft`, C float guard) | `[3.0624, 3.2996]` | `18.82×` | dual-tone max abs diff `3.081e-15` |
| Audio `n=16000` (10 interleaved warm trials) | `96.314` (pure-Python DFT) | `4.9224` (lazy `numpy.fft.rfft`, C float guard) | `[4.8297, 5.0211]` | `19.57×` | dual-tone max abs diff `2.998e-15` |
| Caruana solver `(5000, 8), steps=50` (10 interleaved warm trials) | `156.1119` (pure-Python) | `15.5488` (vectorized greedy + exact-type guard) | `[14.7854, 17.1837]` | `10.04×` | max abs diff `0.0` |
| Caruana FISTA simplex `(5000, 8)` (10 warm trials) | `156.1119` (pure-Python) | `10.234` (scaled residual + adaptive restart) | `[10.0852, 10.3302]` | `15.25×` | convex projection onto simplex |
| Distributed WAL `N=200` (5 trials) | `922.8944` (`4.6145 ms/commit` single) | `258.2719` (`1.2914 ms/commit` batch) | `[244.6121, 297.774]` | `3.57×` | `synchronous=FULL`, LRU 16, chunked dedup, `SYNCED` |
| Distributed WAL `N=1000` (3 trials) | `4881.8395` (`4.8818 ms/commit` single) | `1241.4234` (`1.2414 ms/commit` batch) | `[1238.5478, 1425.4842]` | `3.93×` | `synchronous=FULL`, LRU 16, chunked dedup, `SYNCED` |
| 4D feature extract `12×4×4×4` (10 warm trials) | `0.838` (`eb01ab0` prior smaller descriptor) | `2.4427` (hardened 24-dim `_ScaledAcc` descriptor) | `[2.4029, 2.6338]` | not directly comparable (richer & overflow-safe) | `1e-320..1e308` safe; zero unbounded flatten |

Prior baseline note (`eb01ab0` single-commit `N=200`): `1012.192 ms` vs post-`pathlib`-cache single-commit `922.8944 ms` (~8.8% single-commit reduction; `3.92×` combined with `commit_worker_results_batch`).

Audio extreme-value parity note (Reviewer U empirical verification): sine parity at `1e-320` is `4.324e-14`; `1e307`/`1e308` parity is `<= 4.721e-317`; pure DC at `1e-320..1e-100` is `1.827e-12` (zero `RuntimeWarning`, zero `inf`/`nan`, full unit-norm).

## Peak RSS (`VmHWM`) and cgroup-v2 `2 GiB` Zero-Swap Enforcement

| Subprocess Workload | `cgroup 2G / swap=0` | `returncode` | Elapsed (ms) | Peak RSS `VmHWM` (MiB) | Verification |
|---|---:|---:|---:|---:|---|
| `audio_16k_rfft` | `false` | `0` | `209.49` | `30.12` | ok |
| `distributed_1000_batch_commit` | `false` | `0` | `1508.96` | `28.83` | `verify_ok: true` |
| `spatiotemporal_4d_stream_and_classify` | `false` | `0` | `2037.65` | `195.05` | `accuracy: 1.0` (synthetic smoke) |
| `diabetes_tabular_discovery_cgroup_2g` | `true` | `0` | `3625.58` | `211.93` | `VERIFIED`, `COOPERATIVE_BOUNDARY_CHECKS` |

## Caveats

- Modality evaluations for audio, 3D, 4D, and cross-modal dropout are synthetic smoke checks unless labeled `real_stdlib`; `medical_validity_status` remains `NOT_ESTABLISHED`.
- 4D classification in-process replay sets `verified_independently: false` and `in_process_replay_verified: true` honestly (not subprocess-isolated).
- Distributed WAL benchmarks are single-node local SQLite only (not multi-node cluster qualification).
- Cooperative wall-clock timeouts (`timeout_enforcement: COOPERATIVE_BOUNDARY_CHECKS`) cannot forcibly preempt blocking native estimator fits.
- `forecast_4d_energy_causal` rounds displayed `rmse_damped_trend` / `rmse_naive_persistence` to 6 decimals (so `1e-200` ramps display `0.0` without error/overflow).
