# AMDE V8 FULL — Qualification Report (Stages I–IV Checkpoint)

- **Repository:** `lntangu/AMDE-Autonomous-ML-Discovery-Engine`
- **Starting `main`:** `986802839d7cc08c99aef0f00de1a98ba5379928` (`51892484780` `AMDE CI` **`12/12 PASS`**, `51892484639` `V7.5/V8` **`5/5 PASS`** incl. macOS)
- **Active Branch:** `develop` (fast-forwarded from `3658521` to `9868028` before Stage II–IV edits)
- **Profile Decisions (No GA tags, no PyPI upload):**
  - **Classic:** Private RC `GO_WITH_LIMITATIONS` / Public GA **`NO_GO`** (CVE scan + signing + external competitor run pending)
  - **AIM:** Private RC `GO_WITH_LIMITATIONS` / Public GA **`NO_GO`** (`VOI` uncalibrated, World Model multi-domain calibration pending)
  - **FULL:** Private RC `GO_WITH_LIMITATIONS` / Public GA **`NO_GO`** (optional pretrained neural backbones deferred, hard OS RAM limit unavailable unprivileged)

## Measured Stage II Optimizations (`evidence/stage2_performance_comparison.json`)
- `cold_import_capability_registry_ms`: `214.03 → 146.64 ms` (**`1.46×`** faster)
- `cold_cli_capabilities_ms`: `253.26 → 193.42 ms` (**`1.31×`** faster)
- `nd_2mb_stats_ms`: `144.57 → 94.83 ms` (**`1.52×`** faster via `array('d')` + `mmap` + Chan parallel Welford merge)
- `audio_50_dft_ms`: `96.52 → 43.28 ms` (**`2.23×`** faster via cached DFT twiddles + `sum(map(mul, ...))`)
- Unchanged/noisy micro-metrics reported honestly: `cold_import_amde_v8_ms` `42.65 → 43.74 ms`, `cold_cli_unified_status_ms` `244.73 → 285.25 ms`, `nd_2mb_write_ms` `59.62 → 57.51 ms`, `text_200_tfidf_ms` `9.51 → 9.86 ms`.

## Stage III Additions
- `src/amde_v8/calibration.py`: Brier, log-loss, ECE, train-only `PlattCalibrator`, temperature scaling, PSI & exact two-sample KS drift.
- `src/amde_v8/symbolic_regression.py`: AST-free symbolic equation discovery with complexity-vs-RMSE Pareto & held-out R² gate.
- `src/amde_v8/modalities/optional_providers.py`: Lazy `PIL`, `networkx`, and CPU-only `torch` linear projection adapters.
- `src/amde_v8/algorithm_ecosystem.py`: `run_voting_ensemble_eval` (soft-voting/averaging CPU ensembles).
- `src/amde_v8/sdk.py`: Completed all 5 protocols (`AlgorithmProvider`, `ModelProvider`, `ModalityProvider`, `DomainPackProvider`, `ExecutionBackend`).
- `src/amde_v8/adaptive_compute.py`: Closed RC1 `memory.max > configured_limit_mb` enforcement edge case without modifying V7.5.
- `src/amde_v8/nd_data.py`: Reconciled `MODALITY_SPECS` labels to `CPU_BASELINE_IMPLEMENTED_NEURAL_OPTIONAL`.

## Security & Supply-Chain (`evidence/amde_v8_security_audit.json`, `evidence/amde_v8_sbom.json`)
- Deterministic scanner wired into `.github/workflows/v8-unified-platform.yml`: **`PASS`**, `0` AST unsafe calls, `0` secrets, `44` CycloneDX SBOM components.
- External CVE scanners (`pip-audit`, `cargo-audit`): honestly marked **`TOOL_NOT_INSTALLED_CVE_SCAN_PENDING`**.
- Signing status: **`UNSIGNED_SHA256_VERIFIED_ONLY`**.
