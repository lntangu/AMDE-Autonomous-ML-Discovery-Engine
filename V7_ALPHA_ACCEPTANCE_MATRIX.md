# AMDE V7 Alpha Acceptance Matrix

> **Historical snapshot (2026-12-11).** This document records the pre-publication candidate state. Its original NO-GO verdict and interim score are preserved as historical evidence; see the post-release reconciliation at the end for the 2026-12-12 merge and Alpha publication. This does not mean V7 is Stable or that all research limitations are resolved.


Updated: 2026-12-11
Candidate: 7.0.0a1
Repository state: second pushed candidate `14434d6e593445815ad9b7e612cfca00603d66e0`. Main AMDE CI passed on push/PR, while native CI failed on Linux because invalid adapter-index validation was masked by the no-GPU response. A local Rust fix and deterministic regression are now in the worktree and still require an exact-SHA native rerun.
Decision: **V7_ALPHA_NOT_QUALIFIED**
Interim evidence score: **74/100**. This score reflects the passing main cross-platform matrix and partial native matrix; the Linux native failure keeps the hard gate open, so this is not a qualification verdict.

At exact SHA `14434d6`, `AMDE CI` push run 48794016396 and PR run 48794024518 passed all 10 Ubuntu/Windows Python 3.10–3.14 cells. Each cell reported 598 unit tests with 0 failures/errors, 29–34 skips, and integration 15/15. The clean wheel and notebook smoke checks passed. Native CI passed all Windows and macOS Python 3.10–3.14 jobs, including the 82-test V7 modules and 39-test V6 C99 regression suite; its five Linux native jobs failed one shared adapter-index test. The fix is locally covered by a Rust test (1 passed), but the Python native test could not run locally because no compiled `_amde_v7_native` extension is installed. Any unresolved hard gate keeps release NO-GO. Prior local full-suite results remain dirty-snapshot evidence only.

Release automation update: `.github/workflows/publish-v7-alpha.yml` is prepared and passed local YAML/job-graph/embedded-Python checks plus `actionlint` 1.7.12, but has not been dispatched and earns no packaging qualification credit. PyPI currently lists `amde-automl` 6.0.0; `amde-v7-native` returned HTTP 404 in the prior check, so project/Trusted Publisher setup remains open. Cloudflare's exact-candidate Preview check passed, but the preview still served the V6.0.0 static site. Production Pages remains on V6.0.0. The next exact-SHA native rerun, candidate artifacts, and V7-specific Preview remain open. Decision remains **V7_ALPHA_NOT_QUALIFIED**.

Exact-SHA CI update: the first candidate `2b4c3ca` failed on manifest bytes and native CI setup; those defects are fixed and verified at `14434d6`. At `14434d6`, the main workflow passed on push and PR, including its manifest gate. The native workflow passed Windows and macOS but failed its five Linux jobs because `run_gpu_benchmark` returned a no-adapter message before rejecting an explicit out-of-range `adapter_index`. The local Rust fix is pending a new exact-SHA native rerun. Full logs, hashes, counts, and the preserved failure trace are in `V7_ENGINEERING_EXECUTION_STATE.md`.

## Weighted score

| Category | Weight | Earned | Basis |
|---|---:|---:|---|
| Architecture and algorithm correctness | 20 | 16 | AlgIR validation, float64/signed-zero E-Graph regressions, Rust parity, and ACR local checks pass; broad randomized and cross-platform semantics remain open. |
| ML functionality and preprocessing | 15 | 14 | Classifier/regressor unit tests, estimator contracts, and a clean-install quickstart pass; dependency matrix and broader leakage review remain open. |
| Rust/PyO3/C99 | 15 | 12 | Rust extension, C99 extension/fallback, native boundaries, and local parity tests pass; sanitizer and platform ABI evidence are missing. |
| Reliability and Resource Intelligence | 10 | 8 | Exact-SHA integration gate passes; memory limits are advisory and broader Resource Intelligence behavior remains to be independently qualified. |
| Audit and reproducibility | 10 | 6 | Provenance and exact-SHA manifest gate pass; persistent evidence immutability and zero-mutation qualification remain open. |
| API, CLI, and packaging | 10 | 5 | Historical dirty-snapshot installs, native module paths, CLI entry points, and pip checks passed. Those root wheel/sdist artifacts are stale against current source (197 packaged Python files vs 198 current; missing `_native_runtime.py`); exact-candidate rebuild remains open. |
| CI and qualification | 10 | 5 | The exact-SHA main platform matrix and integration gate pass; native Windows/macOS matrix passes, while all five native Linux cells expose the adapter-index defect. |
| Scientific integrity | 5 | 4 | Historical results are labelled correctly; there is no V7 comparative benchmark and no performance claim is made. |
| Documentation and release readiness | 5 | 4 | README, comparison, installation, limitations, architecture, and roadmap are present or updated; exact-candidate CI/artifact reconciliation remains. |
| **Total** | **100** | **74** | **Interim evidence only; the Linux native hard gate remains failed/open.** |

## Criterion evidence

### Architecture and algorithm correctness — 16/20

| ID | Objective pass condition | Evidence | Result |
|---|---|---|---|
| A1 | Reject malformed AlgIR arity, types, bytecode, and invalid native sizes; preserve reference behavior. | Rust workspace: 19 tests passed; native-backed full suite and Rust parity tests passed. | PASS locally |
| A2 | Python/Rust E-Graph preserves float64 constants, signed zero, clipping, and grouping semantics. | `tests/unit/test_v7_egraph_semantics.py` and Rust E-Graph tests; full unit suite passes. | PASS locally; broader differential testing open |
| A3 | ACR reports CPU/GPU capability and routing without misrepresenting advisory memory values. | `amde-v7 info --json` and dispatch smoke; CUDA false; memory limit documented advisory. | PASS locally with limitation |
| A4 | Extraction and cost decisions are bounded and semantically valid across supported platforms. | Existing extraction and unit coverage; no broad randomized or platform matrix evidence. | PARTIAL |

### ML functionality and preprocessing — 14/15

| ID | Objective pass condition | Evidence | Result |
|---|---|---|---|
| M1 | Classifier and regressor fit, predict, score, clone, and expose stable estimator contracts. | Full isolated suite; README quickstart run on breast-cancer and diabetes toy datasets. | PASS locally |
| M2 | Preprocessing fits training data only and enforces schema/order contracts. | Estimator and categorical preprocessing modules in the full suite; notebook split-before-fit fix. | PASS locally |
| M3 | Holdout, leakage, and statistical edge cases are covered. | Full unit suite and sealed holdout regressions; broader dependency/data matrix remains open. | PARTIAL |

### Rust, PyO3, and C99 — 12/15

| ID | Objective pass condition | Evidence | Result |
|---|---|---|---|
| N1 | Rust crates validate types/limits and preserve Python/reference behavior. | Workspace test result: 19 passed; native Rust reported AVX2+FMA in installed test runs. | PASS locally |
| N2 | PyO3 rejects malformed payloads and loads from the combined installed distribution. | Boundary/parity tests and clean install; module path is inside isolated site-packages. | PASS locally |
| N3 | Strict C99 buffer/ABI and portable shared-library fallback pass. | Historical strict C99 module: 14/14; current isolated full suite passes; direct extension and ctypes DLL paths verified inside wheel and sdist environments. | PASS locally; sanitizer/platform checks open |

### Reliability and Resource Intelligence — 8/10

| ID | Objective pass condition | Evidence | Result |
|---|---|---|---|
| R1 | Integration gate completes without timeout and runtime reporting matches behavior. | Integration gate: 15/15, zero timeouts; CLI reports `cuda_used=false`. | PASS, historical local run |
| R2 | Guardian recovery and WAL lifecycle are covered without claiming hard containment. | Guardian/runtime tests included in full suite; memory budgets explicitly advisory. | PASS locally with limits |

### Audit and reproducibility — 8/10

| ID | Objective pass condition | Evidence | Result |
|---|---|---|---|
| P1 | Provenance is truthful on Git success, missing Git metadata, and Git execution failure. | Targeted regression 1/1; provenance module 9/9; production returns unavailable provenance on failed Git execution. | PASS locally |
| P2 | Manifest and persistent evidence remain intact across qualification. | Current verifier passes 1,227/1,227 and manifest module 6/6; notebook 11 code cells and prior tracked-tree hash check passed. Broad protected-evidence comparison on the exact candidate remains open. | PARTIAL |

### API, CLI, and packaging — 5/10

| ID | Objective pass condition | Evidence | Result |
|---|---|---|---|
| K1 | Public API and CLI import, version/help/info/devices/dispatch entry points work in the isolated install. | Both Python APIs and CLI entry points exercised through the installed distribution metadata. | PASS locally |
| K2 | Wheel builds, passes strict Twine validation, installs with declared dependencies, and loads native modules. | Historical Windows/Python 3.14 wheel passed those checks, but it contains 197 Python files and omits the current `_native_runtime.py` (198 files now). | PARTIAL; rebuild and clean-install exact candidate |
| K3 | Sdist independently builds/installs with declared dependencies and works after installation. | Historical Windows/Python 3.14 sdist passed isolated build/install and smoke checks, but it omits the current `_native_runtime.py`. | PARTIAL; rebuild and clean-install exact candidate |

### CI and qualification — 4/10

| ID | Objective pass condition | Evidence | Result |
|---|---|---|---|
| C1 | Required CI and test matrix is configured. | `.github/workflows/ci.yml` lists Ubuntu/Windows and Python 3.10–3.14; `v7-rust-acr.yml` lists Ubuntu/Windows/macOS and Python 3.10–3.14. | CONFIGURED |
| C2 | Integration and native tests run on current candidate. | Local integration and native-backed tests pass; PR remote head remains at 1109cf8. | PARTIAL |
| C3 | Required jobs pass on the exact candidate SHA across declared platforms. | No current-HEAD push or CI result. | OPEN |

### Scientific integrity — 4/5

| ID | Objective pass condition | Evidence | Result |
|---|---|---|---|
| S1 | Public text makes no unsupported performance, superiority, or SOTA claims. | README and benchmark report label historical evidence and state no V7 comparative result. | PASS |
| S2 | Any current V7 benchmark has a frozen fair protocol and raw evidence. | No current-candidate benchmark exists; none is claimed. | NOT APPLICABLE to current claims; future evidence deferred |

### Documentation and release readiness — 4/5

| ID | Objective pass condition | Evidence | Result |
|---|---|---|---|
| D1 | README and V6/V7 comparison match actual implementation and test evidence. | README quickstart run; comparison cites inspected V6 branch/source and current V7 evidence. | PASS locally; exact-SHA review pending |
| D2 | Release notes, limitations, install steps, artifact manifest, and roadmap are consistent. | Post-README artifact filenames/sizes/hashes and local installation results are recorded; final committed-candidate build remains. | PARTIAL |

### Focused follow-up checks after the recorded weighted assessment

| Requirement | Current evidence | Result and remaining blocker |
|---|---|---|
| Windows LightGBM/OpenMP import-order safety | `tests/unit/test_windows_lightgbm_runtime_order.py`; `tests/unit/test_amde4_sota_upgrades.py`; `tests/unit/test_categorical_preprocessing.py` | Local Windows: 3 import-order tests and 26 affected ML tests passed. AMDE fails closed when sklearn's bundled OpenMP DLL is already loaded before AMDE can verify order. Exact-candidate cross-platform CI remains open. |
| Manifest Git inventory failure handling | `tests/unit/test_manifest_completeness.py`; `scripts/verify_manifest.py` | Local working tree: malformed Git environment and mocked Git failure regressions 2/2; manifest module 6/6; current verifier 1,227/1,227. Exact-candidate CI remains open. |

## Historical skip dispositions

The three skips in the earlier 589-pass full run were caused by an incorrect working directory, not missing V7 coverage:

1. `test_amde4_benchmark_stats.py:92` could not find a canonical summary file.
2. `test_amde4_benchmark_stats.py:147` could not find canonical summaries.
3. `test_manifest_completeness.py:73` ran outside a Git repository.

From the repository root, both benchmark fixture checks passed and the manifest module passed 4/4. The fixture is historical AMDE 4.0 digits data (20 rows; 4 methods × 5 seeds), not a V7 performance result.

The latest isolated full run's 17 skips are optional PyTorch cases: 10 in `test_quantum.py`, 4 in `test_quantum_profiles.py`, 2 in `test_trainer.py`, and 1 in `test_v6_foundation.py`. PyTorch is an optional dependency; no skipped case was converted to a pass.

## Hard gates

| Gate | Status | Required evidence/action |
|---|---|---|
| Zero unresolved P0/P1 defects in declared Alpha scope | OPEN | V7-F01 through V7-F08 original definitions remain unrecovered; reconcile all known V6/V7 findings and complete review. |
| Core semantic correctness | PASS locally / exact candidate pending | Run required checks on the reviewed, committed candidate and CI matrix. |
| Classification and Regression | PASS locally / matrix pending | Current full suite and quickstart pass locally; cover declared Python/dependency matrix. |
| Native safety | PARTIAL | Local Rust/PyO3/C99 checks pass; sanitizer or equivalent and platform-specific native checks remain. |
| Windows LightGBM load order | PASS LOCALLY WITH LIMITATION | Fresh-child tests verify the supported AMDE-first path and fail-closed rejection when safe order cannot be established; all declared platform/Python jobs remain required. |
| Clean package installation | PARTIAL for historical dirty snapshot / final candidate pending | Recorded artifacts omit current `_native_runtime.py`; rebuild wheel, sdist, and Rust wheel from the reviewed candidate SHA and reinstall from isolated environments. |
| Manifest integrity | PASS locally for the current dirty inventory | Latest `python scripts/verify_manifest.py`: 1,227/1,227; manifest test module: 6 passed. The staged comparison and backlog are included; untracked handoff, installer, and SECS files remain outside the Git-tracked inventory. Exact-candidate recheck remains required. |
| Persistent evidence immutability | PARTIAL | Notebook tracked-tree check passes historically; verify all protected evidence against pre-qualification hashes and preserve logs. |
| Required CI qualification | OPEN | Push exact candidate branch and require all PR jobs to pass; preserve PR #21 Draft. |
| PyPI publication readiness | BLOCKED ON EXTERNAL SETUP | `amde-automl` currently resolves to 6.0.0; `amde-v7-native` returns HTTP 404. Register the native project and both Trusted Publishers/OIDC environments before an approved tag-triggered publish. |
| Cloudflare Pages release | OPEN | Production currently serves the V6.0.0 page (HTTP 200). Configure and verify a V7 Preview deployment first; preserve production until the candidate is qualified and deployment is explicitly approved. |
| No unsupported public claims | PASS | Keep historical and local-only claims labelled; no V7 performance superiority claim. |
| README and comparison accuracy | PASS locally | Recheck against final committed source and actual final CI/artifact results. |

Alpha remains **NOT QUALIFIED**. Do not tag, merge, publish, or state that mandatory gates passed until every OPEN/PARTIAL hard gate is closed on the exact candidate SHA.


## Post-release reconciliation — 2026-12-12

This section records the final publication state and supersedes only the pre-release *NO-GO* decision above. The earlier candidate failures and interim score remain valid historical records for 2026-12-11; they are not a current statement that no Alpha was released.

- PR [#21](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/21) was merged on 2026-12-12.
- Merged release-branch commit: `9340a38d588914171a86f7b437abdaae40192453`.
- Final feature candidate recorded in PR #21: `bea5b9bfbdfae9ad20d2f90ac4275990f5c7c535`.
- Exact-candidate AMDE CI passed on push and pull-request runs: [48928507626](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48928507626) and [48928512240](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48928512240), each reported as 12/12 passed in the merged PR record.
- Exact-candidate Rust and CUDA-free ACR CI passed on push and pull-request runs: [48928507666](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48928507666) and [48928512175](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48928512175), each reported as 16/16 passed in the merged PR record.
- The Alpha release packaging workflow completed with 19 passed and 3 tag-gated jobs skipped. The release record documents clean combined Python/native wheel and source-distribution installation checks and checksum verification.
- GitHub pre-release tag `v7.0.0a1` was published on 2026-12-12: <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v7.0.0a1>.

This reconciliation confirms that the Alpha publication gates recorded in PR #21 were completed. It does **not** make V7 Stable, establish V7-vs-V6 superiority, or close later-discovered scientific limitations such as the OOD learning-rate selection issue documented in the public release notes and V7.1 remediation requirements.
