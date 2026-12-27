# AMDE V8 Systematic Optimization Benchmark Report

Source data: [`evidence/optimization_benchmark_results.json`](../../evidence/optimization_benchmark_results.json), [`evidence/performance_baseline.json`](../../evidence/performance_baseline.json), [`evidence/resource_efficiency_report.json`](../../evidence/resource_efficiency_report.json), [`evidence/modality_evaluation_matrix.json`](../../evidence/modality_evaluation_matrix.json).

Reproducer:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  python3 scripts/run_systematic_opt_benchmarks.py
```

## Controlled Environment

- Base commit: `eb01ab09a7aefd5664f9b9332e576d0fa0df4d5d`
- Host: `Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.43`, Python `3.14.4`, `6` vCPUs, `OMP=OPENBLAS=MKL=1`
- GPU detected: `Quadro P2000, 4096 MiB, 3883 MiB` (CPU-first defaults preserved; neural GPU paths optional)
- `systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0`: `available`

## Interleaved Before/After Results (Final Code Post-Reviewer-T Fixes)

| Workload | Baseline Median (ms) | Candidate Median (ms) | Candidate 95% Boot CI (ms) | Speedup | Parity / Correctness |
|---|---:|---:|---:|---:|---|
| Audio `n=10000` (10 interleaved warm trials) | `60.7654` (pure-Python DFT) | `3.5845` (lazy `numpy.fft.rfft`, no full copy) | `[3.5257, 3.6289]` | `16.95×` | max abs diff `3.084e-15` |
| Audio `n=16000` (10 interleaved warm trials) | `96.7996` (pure-Python DFT) | `5.7488` (lazy `numpy.fft.rfft`, no full copy) | `[5.6631, 5.8617]` | `16.84×` | max abs diff `2.998e-15` |
| Caruana solver `(5000, 8), steps=50` (10 interleaved warm trials) | `149.5228` (pure-Python) | `14.4789` (vectorized greedy + exact-type guard) | `[14.4031, 14.5336]` | `10.33×` | max abs diff `0.0` |
| Caruana FISTA simplex `(5000, 8)` (10 warm trials) | `149.5228` (pure-Python) | `10.3887` (scaled residual + adaptive restart) | `[9.6829, 21.6184]` | `14.39×` | convex projection onto simplex |
| Distributed WAL `N=200` (5 trials) | `936.0771` (`4.6804 ms/commit` single) | `253.834` (`1.2692 ms/commit` batch) | `[244.9989, 281.2543]` | `3.69×` | `synchronous=FULL`, LRU 16, chunked dedup, `SYNCED` |
| Distributed WAL `N=1000` (3 trials) | `5049.9122` (`5.0499 ms/commit` single) | `1267.2639` (`1.2673 ms/commit` batch) | `[1223.742, 1307.0833]` | `3.98×` | `synchronous=FULL`, LRU 16, chunked dedup, `SYNCED` |
| 4D feature extract `12×4×4×4` (10 warm trials) | `0.838` (`eb01ab0` prior baseline) | `5.9613` (`min 1.5016`, `iqr 4.5363`) | `[1.5476, 6.1084]` | slower (wider variance) | richer 24-dim anisotropic streaming + strict scalar guard |

Prior baseline note (`eb01ab0` single-commit `N=200`): `1012.192 ms` vs post-`pathlib`-cache single-commit `936.0771 ms` (~7.5% single-commit reduction; `3.99×` combined with `commit_worker_results_batch`). Note the wide CI `[1.5476, 6.1084]` on the 10-trial 4D microbenchmark (`min 1.5016 ms`), reflecting bimodal host scheduling variance plus the added 24-dim anisotropic gradient computation and strict scalar validation.

## Peak RSS (`VmHWM`) and cgroup-v2 `2 GiB` Zero-Swap Enforcement

| Subprocess Workload | `cgroup 2G / swap=0` | `returncode` | Elapsed (ms) | Peak RSS `VmHWM` (MiB) | Verification |
|---|---:|---:|---:|---:|---|
| `audio_16k_rfft` | `false` | `0` | `209.3` | `30.12` | ok |
| `distributed_1000_batch_commit` | `false` | `0` | `1473.54` | `28.89` | `verify_ok: true` |
| `spatiotemporal_4d_stream_and_classify` | `false` | `0` | `2013.68` | `194.91` | `accuracy: 1.0` (synthetic smoke) |
| `diabetes_tabular_discovery_cgroup_2g` | `true` | `0` | `3349.76` | `212.07` | `VERIFIED`, `COOPERATIVE_BOUNDARY_CHECKS` |

## Caveats

- Modality evaluations for audio, 3D, 4D, and cross-modal dropout are synthetic smoke checks unless labeled `real_stdlib`; `medical_validity_status` remains `NOT_ESTABLISHED`.
- 4D classification in-process replay sets `verified_independently: false` and `in_process_replay_verified: true` honestly (not subprocess-isolated).
- Distributed WAL benchmarks are single-node local SQLite only (not multi-node cluster qualification).
- Cooperative wall-clock timeouts (`timeout_enforcement: COOPERATIVE_BOUNDARY_CHECKS`) cannot forcibly preempt blocking native estimator fits.
