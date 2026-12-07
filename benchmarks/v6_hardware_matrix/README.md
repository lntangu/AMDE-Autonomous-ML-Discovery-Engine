# AMDE v6 Cross-Hardware Benchmark Matrix

Reproducible benchmark suite validating adaptive backend dispatch, kernel crossover points, low-resource stability, multi-core GIL-free scaling, and hardware-tier scheduling for AMDE v6.

## Running

```bash
python3 benchmarks/v6_hardware_matrix/run_hardware_benchmark.py
```

Outputs verified structured JSON to `benchmarks/v6_hardware_matrix/results/host_benchmark_results.json`, separating:

1. **`kernel_sweep_verified_host`**: Direct measurements on live hardware (`dim` 8 to 65536 across `adam`, `lion`, `rmsprop`) comparing `reference_ast`, `pure_python`, `compiled_numpy`, `native_c`, and `adaptive_auto`.
2. **`end_to_end_se_qdm_budget40_seed11`**: Matched-budget (`budget=40`, `seed=11`) `SE_QDM_Engine` workflows comparing live host measurements with OS affinity-constrained runs (`2-core` low-resource and `4-core` balanced emulations).
3. **`batch_scaling_dim1024_16cand`**: Multi-thread candidate batch evaluation over `1, 2, 4, max_cores` workers.
4. **`simulated_tier_dispatch_matrix`**: Explicitly labeled (`is_simulated=True`) planner verification across Tier 0–4, ARM64, macOS MPS, and CUDA GPU specifications.
