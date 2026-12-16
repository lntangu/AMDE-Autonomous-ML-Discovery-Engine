# AMDE 7.1.1 Tier 1–5 Verification & Regression Test Evidence (Deliverable 14)

**Version:** `7.1.1` · **Branch / Candidate SHA:** `stabilization/amde-v7.1.1` @ `4eadededb1a5fb0e5d3572f075e6f8a28bcd0625` (prior `e065ec5bd97c15c53cc2d3147f9fbb9777624a8c` / `ec8511d5132a15242add9f53ab856ccd276101f5`, baseline `20aada9e491cbb28c97492c481b9b749451c75ae`)
**Verification Status:** **M9–M12, `e065ec5` & `4eadede` REPAIRS VERIFIED — FINAL GATE 1 & GATE 2 RE-VERIFICATION RUNS ON THIS UPDATED COMMIT**

---

## Tier 1 — Syntax, Static Gates, Rust & C99 Native Tooling

| Check | Command | Result |
|---|---|---|
| C99 Syntax & Strict Warnings | `gcc -std=c99 -Wall -Wextra -c src/amde/v6/_native/algir_core.c -o /tmp/amde_m5_c_check.o` | **PASS** (exit `0`, 0 errors/warnings) |
| C99 ASan + UBSan Harness (M11) | `gcc -std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined -g ... algir_core.c -lm -o /tmp/amde_c99_san_test` | **PASS** (`C99_ASAN_UBSAN_PASS`: `amde_algir_step`, `amde_algir_instr_bytes`, `amde_algir_double_align`, bounds/NaN/Inf edge cases) |
| Rust Workspace Unit Tests (M11) | `cargo test --manifest-path rust/Cargo.toml --locked -j 3` | **PASS** (`20/20` passed at workspace version `7.1.1`) |
| Public Release Surface Gate | `python3 scripts/release/verify_v7_1_public_surface.py` | **PASS** (`32 active surfaces checked`, `allowlist=13 prefixes`) |
| Static Web PWA Gate | `python3 scripts/v6/verify_web_pwa.py` | **PASS** (`19 routes HTTP 200`, `287.8 KiB` display bundle) |
| Release Candidate JS Gate | `node --test .github/scripts/release-candidate-gate.test.cjs` | **PASS** (`10/10`) |
| Git Whitespace & Diff Hygiene | `git diff --check` | **PASS** (`0` issues) |

---

## Tier 2 — Core Estimator, Challenger & Scikit-Learn Compliance Tests

| Suite | Command / Environment | Result |
|---|---|---|
| `tests/unit/test_v7_1_1_challenger_regressions.py` | `PYTHONPATH=src python3 -m unittest ... -v` | **PASS** (`BUG-CHAL-01..04`: strict `device="gpu"` + `AMDE_DISABLE_GPU=1`, short-timeout `AMDE4Engine`, `uint64` NaN vs `1.23456789012345e300` parity, repeated `.fit()` state preservation) |
| `tests/unit/test_v7_1_1_estimator_contracts.py` | `PYTHONPATH=src python3 -m unittest ... -v` (`scikit-learn 1.9.1`, Python `3.14.4`) | **PASS** (full `check_estimator` for `AMDEClassifier` & `AMDERegressor`, `B2`, `D11`, `D06`, constant targets, NaN/Inf rejection, `clone`/`Pipeline`/`cross_val_score`, determinism) |
| `tests/unit/test_v7_1_public_surface.py` | `PYTHONPATH=src python3 -m unittest ... -v` | **PASS** (`3/3` passed) |

---

## Tier 3 — Parallelism, Budgets & Native/Hardware Tests (Section 7 L0–L6 Aligned)

| Suite | Command / Environment | Result |
|---|---|---|
| `tests/unit/test_v7_1_1_parallel_and_budgets.py` | `PYTHONPATH=src python3 -m unittest ... -v` | **PASS** (`6/6` passed: `BackendCapability` 9 sub-families, concurrent worker PIDs + phase timings, hybrid CPU+GPU + no-GPU fallback, `ThreadBudgetPolicy` nested cap, ultra-wide hard wallclock, explicit unavailable backend failure) |
| `tests/unit/test_v7_1_1_native_and_hardware.py` | `PYTHONPATH=src python3 -m unittest ... -v` | **PASS** (`17/17` across native suites in Python `3.12` `Venv B` with `0` skips, `c99_provider=c99_pep3118`, `c99_sanitize_calls=32`; `5 passed, 1 skipped` on system Python `3.14` lacking `Python.h`) |
| Polyglot & Section 7 GPU Probes | `GPU_HYBRID_TELEMETRY.json`, `NATIVE_RUNTIME_BENCHMARK.json`, `PARALLEL_AND_BUDGET_EVIDENCE.json` | **PASS** (**L0** default CPU; **L5/L6** opt-in GPU on `Quadro P2000` + separate `4999.05 ms` / `4395.73 ms` hybrid CPU+GPU overlap; `py.detach` GIL release `52` ticks; C99 `2.80x`–`4.62x`; Rust dup groups `2.69x`–`5.53x`; absent ISA/hardware marked `NOT VERIFIED`) |

---

## Tier 4 — OMEGA v3.1 & Provenance Contract

| Suite / Run | Command / Environment | Result |
|---|---|---|
| `benchmarks/OMEGA/v3.1/run_omega_v3_1.py` (Main 39-Row on `ec8511d5` + `e065ec5` Dev Re-Checks) | `--mode quick --budget 12 --scale-factor 0.5 --n-jobs 2` (`ec8511d5`); controlled dev re-checks on `e065ec5` | **39/39 completed**, `35/39` nominal `<= 12.0s`, `38/39` qualified `<= 15.3s`, `39/39` quality, `38/39` pass (`S5_1M_x_50` `15.7705s` logged honestly as `budget_ok=False, pass=False`), `HW_MATRIX mean_delta=+0.001989` (`7/8` wins/ties). Controlled dev re-checks on `e065ec5`: `D06=0.9615`, `B5=0.9144`, `B4=0.4520`, `B6=0.9716`. |
| Standalone Full `S6_UltraWide_10k_x_2000` (M12 Re-Run on `ec8511d5`) | `--mode full --tracks SCALING_LADDER --datasets S6_UltraWide_10k_x_2000 --scale-factor 1.0 --budget 15 --n-jobs 2` | **PASS** (`0.779499` Macro-F1, `fit_s=15.8318s <= 18.75s`, `peak_rss_mb=462.45`, all 4 baselines `BaselineHardTimeout: Exceeded 120.0s`) |
| `tests/unit/test_v7_1_1_omega_and_packaging.py` | `PYTHONPATH=src python3 -m unittest ... -v` | **PASS** (`3/3`: `test_omega_v3_0_artifacts_remain_immutable`, `test_package_metadata_and_runtime_version_are_consistent`, `test_omega_v3_1_runner_and_provenance_contract` — schema keys `dataset_and_split_hashes` & `reconstructable_command` aligned) |

---

## Tier 5 — Packaging, Manifest, Clean Venvs & GC2 Contract Verification

| Check | Result |
|---|---|
| `amde_automl-7.1.1` (`cp312` wheel `dc72ffee...`, `py3-none-any` `3f0be828...`, `py3-none-linux_x86_64` `e6ccb982...`, `tar.gz` `30690707...`) + `amde_v7_native-7.1.1` (`cp310-abi3` `d4edc066...`, `tar.gz` `9dc07867...`) built from `4eadede` | **PASS** (`6/6` passed `twine check --strict`; exact sizes & SHA-256 digests in `PACKAGING_AND_SUPPORT_MATRIX.md`) |
| Venv A (Py `3.14.4`: combined native + Rust + GC2 contract) | **PASS** (`20/20` `v7` native tests PASS + `test_arena_core.py` `5/5` with `pyyaml` in isolated `Venv A` vs stale pre-`7.1.1` `_amde_v7_native` in host `~/.local`; GC2 contract `holdout_size=0`, `budget_ledger_`, `ledger_sha256_`, `scoped_thread_limits(2)`, mixed DataFrame non-mutation, `lightgbm` via `torch/lib/libgomp.so.1` preload without importing `torch`; `/home/lnta/gc2_envs` untouched) |
| Venv B (Py `3.12`: full C99 `_algir_native` + `_algir_core.so` + `_amde_v7_native`) | **PASS** (`17/17` native tests PASS, `0` skipped, `c99_provider=c99_pep3118`, `c99_sanitize_calls=32` after `4eadede` tuple-unpacking repair) |
| Venv C (Py `3.14.4`: `AMDE_DISABLE_NATIVE_BUILD=1` `py3-none-any.whl` + `sdist`) | **PASS** (`0` native binaries, full pure-Python fallback) |
| `SHA256SUMS.txt` (`scripts/generate_manifest.py`, `scripts/verify_manifest.py`, `tests/unit/test_manifest_completeness.py`) | **PASS** (regenerated & verified on updated M12 report commit; final Gate 1 & Gate 2 re-verification runs on this updated commit) |
