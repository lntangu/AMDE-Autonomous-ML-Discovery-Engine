# AMDE Championship Arena — Reproducibility & Bundle Integrity (`1.0.0`)

## 1. Immutable Write-Once Run Bundles
Every championship execution writes a write-once bundle directory (`write_immutable_run_bundle`):
- Attempting to overwrite an existing `run_id` directory raises `ImmutabilityViolationError`.
- Required bundle files verified by `amde-arena verify --run-dir <path>`:
  1. `manifest.json` — protocol version, officiality, suite, seeds, entrant list, dependency versions, `result_hash`.
  2. `results.json` — full structured results encoded strictly in RFC 8259 JSON (`allow_nan=False`).
  3. `results.csv` — flattened tabular rows for reproducible external inspection.
  4. `hardware.json` — CPU count, platform, RAM, GPU detection, BLAS thread caps, native C backend probe, exact package versions.
  5. `evaluation.log` — ordered execution trace.
  6. `SHA256SUMS.txt` — SHA-256 digests of every bundle artifact.

## 2. Independent Verification & Artifact Reproduction
Verify any run bundle:

```bash
amde-arena verify --run-dir results/arena/community/smoke_automl_v1 --json
```

Deterministically re-execute any emitted or submitted candidate artifact twice under fixed seeds and verify hash parity:

```bash
amde-arena reproduce --artifact results/arena/community/smoke_discovery_v1 --suite smoke --json
```

## 3. Cross-Platform Calibration & Hardware Notes
- Hardware crossover thresholds (`SMALL_VEC_PY_CROSSOVER_DIM`, `LARGE_VEC_NUMPY_CROSSOVER_DIM`, `GPU_MIN_DIM`) depend on host CPU cache, native C toolchain availability, and PCIe transfer overhead.
- Do not hardcode one machine's crossover profile as a universal truth. Run local host calibration instead:

```bash
amde-arena calibrate-planner --trials 3 --steps 20 --include-reference --json
```

- **Windows PowerShell note:** Always invoke `python` explicitly with UTF-8 output if redirecting JSON (`$env:PYTHONUTF8=1`) and use single-threaded BLAS (`$env:OPENBLAS_NUM_THREADS=1; $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1`) during matched timing comparisons.
- **Native C vs. CUDA Reference Disclosure:** On `WINDOWS_P2000_LOCAL_REFERENCE` (Intel i7-8850H + NVIDIA Quadro P2000 4 GB VRAM, PyTorch `2.14.1+cu126`), empirical measurements show Native C outperforming CUDA up to ~131K dimensions before CUDA wins from ~196K–1M dimensions with `4.44e-16` max abs difference. That machine profile is stored in `results/arena/reference/windows_p2000_local_reference.json` strictly as `USER_SUPPLIED_LOCAL_REFERENCE_SINGLE_HOST`.
