# AMDE V7.0 Alpha — Frozen Acceptance Contract & Phase 0 Inventory

**Repository:** `lntangu/AMDE-Autonomous-ML-Discovery-Engine`
**Active V7 Branch:** `research/amde-v7-rust-native-acr`
**Protected V6 Baseline:** `release-amde-automl` (`7a56eec699f39df98411dfa1992f1a80899d0e91`), tag `v6.0.0` (`1d983e171d9c0ae370c55b45e099750871221e23`)
**V7 Starting Remote HEAD:** `1109cf81184489835daaae2819a337579a4b3b6c`
**Contract Status:** **FROZEN BEFORE RECONSTRUCTION CODE CHANGES** (weights and denominators must not be altered post-freeze)

---

## 1. Phase 0 Initial Repository State & Dirty Reconciliation Record

Before integrating any fixes on `research/amde-v7-rust-native-acr` at `1109cf81184489835daaae2819a337579a4b3b6c`:
1. `PERSISTENT_DEADLINE_TEST_RESULTS.json` was locally modified (`V6-F02` side effect from running `tests/integration/test_amde2_runtime.py` on `2026-12-10T10:50:26Z`).
2. `SHA256SUMS.txt` and `tests/unit/test_v7_discovery_and_packaging.py` contained staged reverts of the `1109cf8` budget-envelope tweak.
3. `docs/v7/INDEPENDENT_RED_TEAM_REPORT.md` existed untracked (verified byte-identical to `fix/amde-v7-alpha-redteam` commit `cd75b54`).
4. Separate worktree `AMDE_V7_REDTEAM_REMEDIATION` (`fix/amde-v7-alpha-redteam`) held 9 unpushed local remediation commits (`cd75b54..d8844e9`).
5. Draft PR `#21` (`release-amde-automl <- research/amde-v7-rust-native-acr`) remained open/draft at `1109cf8118` with a stale PR body citing `ff4c195` and `1171/1171` manifest entries.
6. Local manifest check `python3.14 scripts/verify_manifest.py` verified **1198/1198 PASS** on restored `1109cf8`.

---

## 2. Subsystem Map & Dependency Graph

```text
  [pyproject.toml / MANIFEST.in / amde.data.*]
                     |
                     v
  +----------------------------------------------------------+
  | Core AutoML & Estimators (src/amde/)                     |
  |  wrapper.py (AMDEClassifier, AMDERegressor)              |
  |    -> preprocessing/tabular.py (TabularPreprocessor)     |
  |    -> engine.py -> evaluation/{pipeline.py, sealed.py}   |
  |    -> validation/split.py -> baselines/ & models/        |
  |    -> ledger/event_ledger.py & hardware/                 |
  +----------------------------------------------------------+
          |                             |
          v                             v
  +-------------------------------+  +-------------------------------+
  | Runtime & Guardians (runtime/)|  | Method Discovery & Math VM    |
  |  amde2.py (Guardian, locks)   |  |  v6/ir.py, backends.py, cli   |
  |  resources.py, provenance.py  |  |  v6/_native/algir_{core,kern} |
  +-------------------------------+  +-------------------------------+
                                                |
                                                v
  +------------------------------------------------------------------+
  | AMDE V7 Polyglot Discovery & Compute Runtime                     |
  |  Python: src/amde/v7/{__init__,native,runtime,discovery,cli,...} |
  |  Rust/PyO3: amde_py -> amde_acr (CPU+optional wgpu) + amde_algir |
  |             + amde_egraph (saturation canonicalizer)             |
  +------------------------------------------------------------------+
```

---

## 3. Classification of Alpha Scope vs Deferred Post-Alpha Research

- **A. Mandatory Alpha Functionality:** Unified `7.0.0a1` V7 package + CLI (`amde`, `amde-v6`, `amde-v7`), CUDA-free CPU-first Rust/PyO3 runtime (`amde_algir`, `amde_egraph`, `amde_acr`, `amde_py`) with verified Python fallback parity, `AMDEClassifier` & `AMDERegressor`, `TabularPreprocessor`, Resource Intelligence (`amde2.Guardian`, resource budgets/caps), and V6 discovery/evaluation compatibility.
- **B. Mandatory Alpha Reliability & Compatibility:** Eliminating `CRIT-01..03`, `HIGH-01..07`, `MED-01..05`, `LOW-01`, and applicable V6 defects (`V6-F01`..`V6-F12`) inside V7 while keeping `release-amde-automl` / `v6.0.0` / official historical artifacts immutable.
- **C. Mandatory Testing & Reproducibility:** Isolated temp-dir test outputs, manifest verification before & after tests, fail-closed native CI requirements, clean warning hygiene without suppression hacks, honest scientific/benchmark reporting.
- **D. Mandatory Packaging & Release Integrity:** Self-contained wheels/sdists runnable outside checkout, clean version consistency (`7.0.0a1`), updated Draft PR #21 metadata and remote GitHub CI results.
- **E. Deferred Post-Alpha Research (NOT in 100-point denominator):** `AVX-512F` and physical `AArch64` NEON hardware silicon certification beyond macOS/x86 CI, hosted Google Colab / Kaggle cloud execution runs, `AMDERegressor` `official_automl_qual_v3` Docker Arena leaderboard campaign, powered (`n >= 12`) scientific discovery superiority claims, arbitrary WGSL shader compilation for `AlgIR`, and multi-axis N-D spatiotemporal tensor kernels beyond 1D/2D `AlgIR`.

---

## 4. Ten Hard Release-Qualification Gates

1. No known unresolved critical native safety defect (`CRIT-02`, Rust panics/UB).
2. No known unresolved high-severity data corruption or integrity defect (`TabularPreprocessor`, leakage, metric confusion).
3. No broken mandatory public API (`AMDEClassifier`, `AMDERegressor`, `TabularPreprocessor`, `amde.v7.*`, `amde-v7`, `amde`, `amde-v6`).
4. No failed mandatory acceptance test.
5. No unexplained release-manifest mismatch (`SHA256SUMS.txt`).
6. No silent data leakage (duplicate-aware splits, sealed holdout isolation, zero OOD contamination).
7. No destructive test side effects on historical evidence.
8. No false compatibility, cross-platform, or scientific superiority claims.
9. V6 stable branch (`release-amde-automl`), tag `v6.0.0`, and official Arena/Omega artifacts remain unchanged.
10. No essential uncommitted code remains outside the V7 submission.

---

## 5. Frozen 100-Point Weighted Alpha Acceptance Matrix

| ID | Area / Acceptance Criterion | Wt | Source Location | Test Location | Verification Command | Expected Result | Status |
|---|---|---:|---|---|---|---|---|
| **A1** | **Core V7 architecture and native integration** | **18** | | | | | |
| A1.1 | `amde_algir` bytecode compiler/VM & `NativeTaskSpec` validate bounds/arity/types with zero panics or Stacked Borrows UB | 4 | `rust/crates/amde_algir/src/lib.rs` | `tests/unit/test_v7_native_task_validation.py`, `cargo test` | `cargo test -j 3 -p amde_algir` + pytest | All valid & malformed bytecode/task checks pass cleanly | PENDING |
| A1.2 | `amde_egraph` enforces arity, depth, e-node caps, `IRType::Vec` extraction safety & exact zero/one semantics | 4 | `rust/crates/amde_egraph/src/lib.rs` | `tests/unit/test_v7_egraph_hardening.py`, `cargo test` | `cargo test -j 3 -p amde_egraph` + pytest | Equivalence/soundness & resource-limit tests pass | PENDING |
| A1.3 | `amde_py` wraps all PyO3 entrypoints in `guard_panic`, exposes zero-copy alignment telemetry, & accurately documents GIL semantics | 4 | `rust/crates/amde_py/src/lib.rs`, `src/amde/v7/native.py` | `tests/unit/test_v7_zero_copy_and_simd.py` | `pytest tests/unit/test_v7_zero_copy_and_simd.py` | Native zero-copy/fallback telemetry & parity pass | PENDING |
| A1.4 | `amde_acr` CPU-first dispatch & CUDA-free invariant enforced; CPU+GPU benchmarks use fair multi-trial AVX2+Rayon baselines | 3 | `rust/crates/amde_acr/src/lib.rs`, `src/amde/v7/runtime.py` | `tests/unit/test_v7_acr_and_cuda_free.py`, `cargo test` | `cargo test -j 3 -p amde_acr --no-default-features` + pytest | Zero CUDA deps, fair benchmark method, error bounds pass | PENDING |
| A1.5 | Python/Rust fallback parity & end-to-end `NativeAlgirRunner` integration in V7 discovery | 3 | `src/amde/v7/discovery.py`, `src/amde/v7/native.py` | `tests/unit/test_v7_rust_parity.py`, `tests/unit/test_v7_omega_tracks.py` | `pytest tests/unit/test_v7_rust_parity.py tests/unit/test_v7_omega_tracks.py` | Bit-close numerical parity (`atol<=1e-12`) across native & fallback | PENDING |
| **A2** | **Functional completeness and public APIs** | **16** | | | | | |
| A2.1 | `AMDEClassifier` & `AMDERegressor` synchronize `set_params()` aliases cleanly and preserve verbatim `__init__` attrs (`clone()` parity) | 4 | `src/amde/wrapper.py` | `tests/unit/test_v7_estimator_contracts.py` | `pytest tests/unit/test_v7_estimator_contracts.py` | All sklearn param, clone, conflicting-alias tests pass | PENDING |
| A2.2 | Regression targets, metrics, prediction shapes & `SealedHoldoutTest` / `create_sealed_holdout` work end-to-end | 4 | `src/amde/wrapper.py`, `src/amde/evaluation/sealed.py`, `src/amde/engine.py` | `tests/unit/test_automl_regressor.py`, `tests/unit/test_ledger_and_holdout_governance.py` | `pytest tests/unit/test_automl_regressor.py tests/unit/test_ledger_and_holdout_governance.py` | All classification/regression & holdout tests pass | PENDING |
| A2.3 | scikit-learn >=1.3–1.10+ (`LogisticRegression` `C`/`alpha`) & warning compatibility without silent masking | 4 | `src/amde/evaluation/pipeline.py`, `src/amde/discovery/evaluator.py`, `src/amde/wrapper.py` | `tests/unit/test_v7_estimator_contracts.py`, `tests/unit/test_v5_1_1_ci_repair.py` | `pytest tests/unit/test_v5_1_1_ci_repair.py` | Regularization parity & warning-free supported path | PENDING |
| A2.4 | `holdout_data_` deprecation tests migrated to public `evaluate_holdout()` / sealed API while preserving honest backward compat | 4 | `src/amde/wrapper.py`, `tests/unit/test_amde_classifier_wrapper.py` | `tests/unit/test_amde_classifier_wrapper.py` | `pytest tests/unit/test_amde_classifier_wrapper.py` | Sealed evaluation & explicit deprecation contract pass | PENDING |
| **A3** | **Classification, regression and preprocessing** | **12** | | | | | |
| A3.1 | `AMDEClassifier.fit()` rejects continuous targets (`type_of_target`) & uses duplicate-aware holdout splitting | 3 | `src/amde/wrapper.py` | `tests/unit/test_v7_estimator_contracts.py` | `pytest tests/unit/test_v7_estimator_contracts.py` | Continuous target rejected; zero duplicate leakage | PENDING |
| A3.2 | `TabularPreprocessor` validates `DataFrame<->ndarray` schema consistency in all 4 combinations (no bypass on `ndarray`-fit->`df`-transform) | 3 | `src/amde/preprocessing/tabular.py` | `tests/unit/test_v7_estimator_contracts.py`, `tests/unit/test_tabular_preprocessing.py` | `pytest tests/unit/test_v7_estimator_contracts.py tests/unit/test_tabular_preprocessing.py` | All schema mismatches raise `ValueError`; valid OHE/imputation pass | PENDING |
| A3.3 | `n_features_in_` vs `feature_names_in_` & `n_encoded_features_` remain consistent across DataFrame/ndarray refits | 3 | `src/amde/wrapper.py` | `tests/unit/test_v7_estimator_contracts.py` | `pytest tests/unit/test_v7_estimator_contracts.py` | Refits clear stale `feature_names_in_` and preserve contracts | PENDING |
| A3.4 | Constant features (`SelectKBest`), class imbalance `<5` (`StratifiedGroupKFold`), & SciPy moment cancellation (`V6-F10`/`V6-F11`) handled cleanly | 3 | `src/amde/evaluation/pipeline.py`, `src/amde/wrapper.py`, `src/amde/validation/split.py`, `src/amde/examples/real_world_demo.py` | `tests/unit/test_amde4_benchmark_stats.py`, `tests/unit/test_v7_estimator_contracts.py` | `pytest tests/unit/test_amde4_benchmark_stats.py` | Finite feature selection, guarded small-class splits, safe stats | PENDING |
| **A4** | **Native memory safety and reliability** | **14** | | | | | |
| A4.1 | C99 `algir_core.c` & `algir_kernel.c` enforce register states, bounds, `OP_CONST` scalar rule, & zero stack/heap disclosure (`NEW-01`) | 4 | `src/amde/v6/_native/algir_core.c`, `algir_kernel.c` | `tests/unit/test_v7_c99_buffer_safety.py` | `AMDE_REQUIRE_C99_NATIVE=1 python3.12 -m unittest tests.unit.test_v7_c99_buffer_safety` | 14/14 pass, 0 skipped, ASan/UBSan clean | PENDING |
| A4.2 | Portable `AMDE_DOUBLE_ALIGN` enforced in both `algir_kernel.c` and raw `amde_algir_step` (`void *` ABI) + strict `NULL+0` removal (`NEW-02`, `NEW-2ND-04`) | 3 | `src/amde/v6/_native/algir_core.c`, `algir_kernel.c`, `src/amde/v6/backends.py` | `tests/unit/test_v7_c99_buffer_safety.py` | ASan/UBSan harness (`-O0/-O1/-O2`) + live CPython UBSan | Misaligned buffers return `-1` / `ValueError`, 0 UBSan aborts | PENDING |
| A4.3 | PEP 3118 `Py_buffer` acquire/release exact-once symmetry & fail-closed cross-OS C tracker (`NEW-05`, `NEW-2ND-01`) | 3 | `src/amde/v6/_native/algir_kernel.c`, `tests/unit/test_v7_c99_buffer_safety.py` | `tests/unit/test_v7_c99_buffer_safety.py` | C `PyBufferProcs` tracker + negative fail-closed check | `(1,1,0)` counts verified; missing compiler fails under `AMDE_REQUIRE_C99_NATIVE=1` | PENDING |
| A4.4 | Subprocess crash-containment provenance & 9-baseline 1D/2D parity across `cpython_ext`, `ctypes_cdll`, `compiled_numpy` (`NEW-03`, `NEW-2ND-02`, `NEW-2ND-03`) | 2 | `src/amde/v6/backends.py`, `tests/unit/test_v7_c99_buffer_safety.py` | `tests/unit/test_v7_c99_buffer_safety.py` | Wheel & source subprocess provenance tests | All 9 baselines × 1D/2D match `atol<=1e-12` | PENDING |
| A4.5 | Strict `-std=c99 -Wall -Wextra -Werror -pedantic` compiler hygiene on both C files | 2 | `src/amde/v6/_native/algir_core.c`, `algir_kernel.c` | C compiler check | `cc -O2 -std=c99 -Wall -Wextra -Werror -pedantic ...` | 0 warnings, 0 errors | PENDING |
| **A5** | **Resource Intelligence and orchestration** | **9** | | | | | |
| A5.1 | Guardian orphan recovery (`amde2.py`), Windows 8.3 root resolution, readiness poll & SQLite WAL cleanup (`V6-F03`) | 3 | `src/amde/runtime/amde2.py` | `tests/integration/test_final_acceptance_closure.py` | `pytest tests/integration/test_final_acceptance_closure.py` | Paths A, B, C & SQLite WAL post-kill pass | PENDING |
| A5.2 | Memory, CPU thread & disk resource enforcement without `<5 GB` `/tmp` false stalls (`MED-03`) | 3 | `src/amde/runtime/resources.py`, `src/amde/v7/runtime.py`, `tests/support.py` | `tests/unit/test_campaign.py`, `tests/unit/test_v7_concurrent_acr.py` | `pytest tests/unit/test_campaign.py tests/unit/test_v7_concurrent_acr.py` | Resource caps & env-var restoration pass cleanly | PENDING |
| A5.3 | Time-budget enforcement respects envelope in both V5 engine and V7 discovery (`MED-01`) | 3 | `src/amde/v7/discovery.py`, `src/amde/wrapper.py` | `tests/unit/test_v7_discovery_and_packaging.py` | `pytest tests/unit/test_v7_discovery_and_packaging.py` | Tight budget bound & deadline ledger pass | PENDING |
| **A6** | **Discovery and optimization** | **9** | | | | | |
| A6.1 | `AMDEV7DiscoveryEngine` deterministic seed reproducibility, budget accounting & Pareto dominance integrity | 3 | `src/amde/v7/discovery.py` | `tests/unit/test_v7_discovery_and_packaging.py`, `tests/unit/test_v7_confirmatory_suite.py` | `pytest tests/unit/test_v7_discovery_and_packaging.py tests/unit/test_v7_confirmatory_suite.py` | Deterministic search & valid Pareto archive verified | PENDING |
| A6.2 | Fair benchmark & confirmatory evaluation protocols (`run_v7_omega_confirmatory.py`, `benchmark_polyglot_and_scaling.py` — no selector/speed bias or fake C++17 claims) | 3 | `scripts/v7/run_v7_omega_confirmatory.py`, `scripts/v7/run_v7_benchmarks.py`, `scripts/v7/benchmark_polyglot_and_scaling.py` | Audit + dry-run script verification | Dry-run / unit checks | Symmetric selector & honest reporting verified | PENDING |
| A6.3 | Scientific integrity & doc reconciliation (`OOD1..OOD8` vs `C1..C8`, retracted CRIT-03 claims, accurate SHAs) | 3 | `docs/v7/AMDE_V7_ARCHITECTURE_AND_RESULTS.md`, `OMEGA_SKEPTICAL_AUDIT_AND_FINAL_REPORT.md` | Doc/code consistency audit | `scripts/verify_manifest.py` + audit | Zero false scientific superiority or stale metric claims | PENDING |
| **A7** | **Audit, provenance and evidence integrity** | **8** | | | | | |
| A7.1 | Integration tests default to isolated temp dirs — running full suite twice causes zero mutation of tracked evidence (`V6-F02`, `MED-02`) | 3 | `tests/integration/{test_final_acceptance_closure,test_amde2_runtime,test_hard_deadline_integration}.py` | Repeated integration runs | Run tests twice + `git status` + `verify_manifest.py` | 0 dirty tracked evidence files across 2 runs | PENDING |
| A7.2 | Provenance collector honestly classifies Git checkout, editable install, installed wheel, archive without `.git`, & missing git (`V6-F04`) | 3 | `src/amde/runtime/provenance.py` | `tests/unit/test_provenance_integrity.py` | `pytest tests/unit/test_provenance_integrity.py` | All 5 environment provenance modes verified | PENDING |
| A7.3 | Complete `SHA256SUMS.txt` manifest matches 100% of non-self git-tracked files & `test_manifest_completeness.py` passes | 2 | `SHA256SUMS.txt`, `scripts/verify_manifest.py` | `tests/unit/test_manifest_completeness.py` | `python3.14 scripts/verify_manifest.py` | `PASS` with 0 missing / 0 mismatched digests | PENDING |
| **A8** | **Testing and cross-platform verification** | **8** | | | | | |
| A8.1 | Full repo unit suite passes on Linux (`545+` tests) without script return-None pytest warnings (`V6-F09`) | 3 | `pyproject.toml`, `scripts/test_windows_native_qualification.py`, `scripts/validate_controller_properties.py` | `pytest` | `pytest` on full `tests/unit` | 0 failures, 0 `PytestReturnNotNoneWarning` | PENDING |
| A8.2 | Full integration test suite + `scripts/run_integration_tests.py` coverage verified cleanly without permanent repo mutation (`MED-01`) | 3 | `scripts/run_integration_tests.py`, `tests/integration/` | `tests/integration/*.py` | Run integration suite | All applicable integration tests pass cleanly | PENDING |
| A8.3 | Cross-platform GitHub Actions workflows (`.github/workflows/ci.yml` & `v7-rust-acr.yml`) configured, pushed & executed on Ubuntu/Windows/macOS | 2 | `.github/workflows/{ci,v7-rust-acr}.yml` | GitHub Actions remote runs | Remote `check-runs` on final HEAD SHA | Green remote CI or explicit honest remote status recorded | PENDING |
| **A9** | **Packaging, CLI and documentation** | **6** | | | | | |
| A9.1 | Version `7.0.0a1` consistent across `pyproject.toml`, `amde.__version__`, `amde.v7.__version__`, `amde_py`, CLI banners & wheel/sdist contain resources & `rust/` (`V6-F05`, `V7-F04`) | 3 | `pyproject.toml`, `src/amde/data/*`, `MANIFEST.in` | `tests/unit/test_v7_discovery_and_packaging.py`, clean venv smoke | `python3.14 -m build` + clean venv outside repo | `amde`, `amde-v6`, `amde-v7`, `amde2`, `sdist` build pass outside checkout | PENDING |
| A9.2 | Notebooks & examples: invalid `\D` escape fixed (`V6-F08`), optional `optuna` preflight & dependency contract documented (`V6-F01`), no stray CWD pollution | 3 | `notebooks/AMDE_Real_World_Demo.ipynb`, `scripts/generate_colab_notebook.py`, `scripts/test_execute_notebook.py`, `README.md` | `scripts/test_execute_notebook.py` (in temp dir) | `pytest`/`python scripts/test_execute_notebook.py` | 0 `SyntaxWarning`, clean preflight, notebook runs cleanly | PENDING |
| | **TOTAL WEIGHTED ACCEPTANCE SCORE** | **100** | | | | | |
