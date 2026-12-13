# AMDE V7 Alpha Qualification Report

> **Historical snapshot (2026-12-11).** This document records the pre-publication candidate state. Its original NO-GO verdict and interim score are preserved as historical evidence; see the post-release reconciliation at the end for the 2026-12-12 merge and Alpha publication. This does not mean V7 is Stable or that all research limitations are resolved.


Updated: 2026-12-11
Verdict: **V7_ALPHA_NOT_QUALIFIED**
Target: 7.0.0a1
This report records local evidence and remaining gates. It is not an independent audit.

## Latest exact-SHA qualification update — 2026-12-11

- Second candidate: `14434d6e593445815ad9b7e612cfca00603d66e0`; PR #21 remains OPEN/Draft. `AMDE CI` passed on push run [48794016396](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48794016396) and PR run [48794024518](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48794024518). All 10 Ubuntu/Windows CPython 3.10–3.14 cells passed: each reported 598 unit tests, 0 failures/errors, 29–34 skips, and integration 15/15; wheel and notebook smoke checks passed.
- Native CI failed on push run [48794016418](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48794016418) and PR run [48794024618](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48794024618). Native Windows and macOS jobs passed on Python 3.10–3.14, including the 82-test V7 native modules and 39-test V6 C99 regression suites (with the documented PEP 688 skip where applicable). All five Linux Python versions failed one existing regression: an explicitly invalid `adapter_index` was masked by the no-adapter response. Full logs and exact SHA-256 values are recorded in `V7_ENGINEERING_EXECUTION_STATE.md` and the preserved `%TEMP%` logs.
- Root cause was fixed locally in `rust/crates/amde_acr/src/lib.rs`: validate the requested index against the adapter count before returning the no-adapter response. The deterministic Rust regression passed **1/1**, and `cargo fmt --all -- --check` passed. The local Python native test was skipped because `_amde_v7_native` is not installed in this checkout; the code fix remains **not fully verified** until a new exact-SHA Linux native-wheel CI run passes.
- At this exact SHA, the first-candidate manifest newline, missing-pandas, and Windows MSVC-linker problems are resolved: the main CI manifest gate passes, all main CI cells pass, and Windows/macOS PyO3 wheel jobs pass. This does not clear the native Linux regression or qualify the release.
- No release tag, merge, PyPI upload, GitHub release, or production site deployment occurred. Cloudflare’s candidate Preview check succeeded but the preview served the unchanged V6.0.0 static site; production remains V6.0.0. Decision remains **V7_ALPHA_NOT_QUALIFIED**.

## First candidate and repository state (historical)

- Repository: C:\Users\Admin\Downloads\AMDE_Autonomous_ML_Discovery_Engine
- Branch: research/amde-v7-rust-native-acr
- First qualification candidate HEAD: `2b4c3cab372690f1d751b97b434212201ffbf227` (`prepare(v7): form alpha qualification candidate`). It is pushed; local and remote V7 branch matched this SHA before the follow-up fixes.
- PR #21 is OPEN and Draft at candidate SHA `2b4c3cab372690f1d751b97b434212201ffbf227`.
- Candidate CI runs 48790387907/48790400823 (AMDE CI) and 48790387920/48790401050 (native CI) failed. Failures are documented below; no passing exact-SHA qualification exists.
- The first candidate has no qualified release artifacts. No final tag, package registry upload, GitHub release, or production deployment was made.
- No tag, merge, package registry upload, or GitHub release was made.

## First exact-SHA CI results

| Workflow | Exact-SHA result | Root cause and evidence |
|---|---|---|
| AMDE CI | Failed on push run [48790387907](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48790387907) and PR run [48790400823](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48790400823). | All 10 unit/integration matrix jobs stopped at `sha256_manifest` after compileall. `V7_ALPHA_ACCEPTANCE_MATRIX.md` and `V7_ENGINEERING_EXECUTION_STATE.md` had mixed local newline bytes recorded in the manifest, unlike canonical LF Git blobs. The wheel installation and notebook smoke jobs passed; full unit/integration tests did not run on these matrix jobs. Complete logs are preserved at `%TEMP%\amde_v7_candidate_ci_failed_2b4c3ca.log` (SHA-256 `E7EBD192D9667DA15CBCC455419E275B4C568016D557CC49AFD3F49D64F6570A`). |
| AMDE V7 Rust & CUDA-Free ACR CI | Failed on push run [48790387920](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48790387920) and PR run [48790401050](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48790401050). | Linux/macOS V7 unit collection stopped with `ModuleNotFoundError: No module named 'pandas'` because the workflow installs with `--no-deps` but omitted pandas. Windows PyO3 wheels failed because Bash selected Git's `/usr/bin/link` instead of MSVC `link.exe`, which reported `extra operand '<...>.o'`. Rust unit, CPU-only and no-CUDA steps passed on jobs that reached them. Full logs are `%TEMP%\amde_v7_candidate_native_failed_2b4c3ca.log` (SHA-256 `F127E179F62DF6FCC50AB42E37923649A0DB0906881D6423952888683DD630CA`) and `%TEMP%\amde_v7_candidate_native_pr_failed_2b4c3ca.log` (`1E540297FF57E453616976EA9963F73BBE0C296C1396856A46D136491554C16C`). |

Follow-up fixes in the working tree update the two manifest rows to canonical LF Git-blob hashes, add pandas to native test setup, and pin Cargo's Windows linker. Local manifest module passed 6/6, the verifier passed 1,227/1,227, and actionlint 1.7.12 passed for the updated native workflow. The pandas and Windows linker corrections remain unverified until exact-SHA CI passes.

## Current local verification

| Check | Result | Evidence and limitation |
|---|---|---|
| Latest corrected current-source native-backed full unit suite | **581 passed, 17 skipped, 0 failed, 2 warnings, 66 subtests** in 351.07s | Windows CPython 3.14.7; Rust/PyO3 and C99 loaded. All 17 skips are optional PyTorch checks (10 quantum, 4 quantum profiles, 2 trainer, 1 V6 foundation). All 198 current Python files in the test overlay match the worktree; Rust/Cargo build snapshot source and C99 sources were hash-compared to the worktree. Dirty snapshot only, not a final candidate commit. Log `C:\Users\Admin\AppData\Local\Temp\amde_v7_final_native_unit_guarded_20261211.log`; SHA-256 `9FFFBCD80D16E66E0764CA0D901CBFBAB7B21B70704F951B798408C21589852C`. |
| Corrected process-isolation runner regression | **7 passed** in 7.49s | Guarded temporary launcher; prevents recursive Windows spawn re-entry. Log `C:\Users\Admin\AppData\Local\Temp\amde_v7_final_isolation_guarded_20261211.log`; SHA-256 `2C701B44128B5355D56728E4DDA1832F62490D1EA8EB66EB3032A8F9A94B14D7`. |
| Corrected process-isolation runner regression | **7 passed** in 7.49s | Guarded temporary launcher; prevents recursive Windows spawn re-entry. Log `C:\Users\Admin\AppData\Local\Temp\amde_v7_final_isolation_guarded_20261211.log`; SHA-256 `2C701B44128B5355D56728E4DDA1832F62490D1EA8EB66EB3032A8F9A94B14D7`. |
| Invalid full-suite launcher attempt | **565 passed, 17 skipped, 16 failed** in 206.23s | Excluded from product evidence: the temporary runner lacked a `__main__` guard, so Windows spawn children recursively invoked pytest and triggered process timeouts. Complete trace: `C:\Users\Admin\AppData\Local\Temp\amde_v7_final_native_unit_20261211.log`; SHA-256 `494EFDB6C672840F79054C4CFFC5E65ABF52DB35D1ECCF487469CE85E7387020`. Corrected process-isolation module passed 7/7 before the successful full run. |
| Earlier full native-backed repository-root suite | **593 passed, 0 skipped, 0 failed, 2 warnings, 78 subtests** in 626.75s | Exit 0; Rust and C99 loaded; 197/197 source Python files matched imported package. Log: \x60evidence/handoff_logs/run_full_unit_tests_repo_root_checkpoint.log\x60. |
| Integration gate | **15/15 passed, zero timeouts** | Historical local run; not repeated after documentation-only changes. |
| Provenance target | **1/1 passed** | Uses an isolated temporary Git repository and clean Git subprocess environment. |
| Provenance module | **9/9 passed** | Production reports provenance unavailable if Git metadata or Git execution is unavailable. |
| Provenance plus manifest modules | **13/13 passed** | Local working-tree run. |
| Manifest module | **6/6 passed** | Final dirty-worktree run after release-report edits; paired verifier result 1,227/1,227. Exact-candidate rerun remains required. |
| Rust workspace | **19 passed** | ACR, AlgIR, and E-Graph; historical local Windows run. |
| Strict C99 tests | **14/14 passed** | Historical local Windows/MSVC run; current full suite also passed C99 module tests. |
| PyO3 boundary/parity | **Focused boundary and parity checks passed** | Actual installed extension loaded; no sanitizer or full cross-platform evidence. |
| Notebook | **11 code cells passed** | Prior run; tracked-tree hash unchanged. Single-seed demo, not benchmark evidence. |
| README quickstart | **Passed** | Classifier and regressor fit/predict/score using local breast-cancer and diabetes toy datasets. Shapes: 143 and 111. No performance claim. |
| README CLI examples | **Passed** | Version/help/info/devices/dispatch/discover help and amde doctor JSON through installed entry points. |
| Manifest verifier | **1,227/1,227 PASS** | Final dirty-worktree check after individually updating changed tracked entries; combined output path is in `V7_ENGINEERING_EXECUTION_STATE.md`. Untracked files remain outside the Git-tracked manifest inventory. |

The two warnings in the latest isolated suite are DeprecationWarnings in the holdout leakage test for reading holdout_data_; the warning recommends evaluate_holdout(). They were not suppressed.

## Full-suite failures and skip dispositions

### Initial dependency-isolated wheel suite

The initial run reported **574 passed, 2 failed, 17 skipped, 2 warnings, 66 subtests**. Both failures were individually reproduced and traced to runner environment setup:

1. ArenaCoreTests.test_submission_validation_examples_and_malformed_rejection failed because PyYAML was not installed in the isolated environment; its error requested amde-automl[arena]. Installing the declared PyYAML arena dependency fixed it.
2. TestV7C99BufferSafety.test_cross_version_c_buffer_release_symmetry failed because the child test process lacked setuptools and the MSVC developer environment; the full error reports setuptools unavailable and msvc cl.exe unavailable. Installing setuptools and starting from Visual Studio 2022 VsDevCmd fixed it.

Both targeted tests then passed individually; the subsequent full isolated suite passed 576 with the 17 optional skips. Full traces: \x60evidence/handoff_logs/run_full_unit_tests_dependency_isolated_artifacts_initial.log\x60. Corrected targeted output: \x60evidence/handoff_logs/run_packaging_targeted_env_fixed.log\x60.

### Earlier provenance and working-directory outcomes

- An earlier full run reported 589 passed, 1 failed, and 3 skipped. The failure was the provenance test inheriting malformed Git environment injection. The test now uses a temporary isolated Git repo and clean subprocess environment; targeted and module tests pass.
- Complete preserved provenance-failure trace, including `fatal: missing config value GIT_CONFIG_VALUE_0` and the resulting `AssertionError`, is in `evidence/handoff_logs/run_full_unit_tests_diag_guarded.log` (test `test_environment_fingerprint_modes`). The targeted correction output is in `run_provenance_target_checkpoint.log` (1 passed) and `run_provenance_manifest_modules_checkpoint.log` (13 passed).
- The three old skips were two benchmark fixture checks and one manifest check run outside the repository root. From the repository root the benchmark checks pass and the manifest module passes 4/4. Historical fixture data is 20 rows, 4 methods × 5 seeds; it is AMDE 4.0 data, not V7 performance evidence.
- A later 589-pass run had two manifest assertion failures before four individually reviewed manifest entries were corrected. A subsequent root run passed 593/0/0.
- The latest isolated suite's 17 skips are optional PyTorch tests: 10 in test_quantum.py, 4 in test_quantum_profiles.py, 2 in test_trainer.py, and 1 in test_v6_foundation.py. They were not converted to passes.

## Packaging evidence

A temporary 220-file snapshot was built after the README rewrite from the dirty tracked working tree. Latest artifacts are recorded with sizes and SHA-256 in \x60V7_ALPHA_ARTIFACT_MANIFEST.md\x60.

- Python wheel and sdist build succeeded; Twine strict passed.
- The Python wheel was installed into a dependency-isolated Windows/Python 3.14 target; pip check passed.
- The sdist built in isolation, installed into a separate target, and pip check passed.
- In both targets, the Python package, Rust/PyO3 module, C99 extension, and portable _algir_core.dll ctypes fallback were verified inside the target environment.
- Public API and CLI entry points passed runtime smoke checks.
- The historical wheel's 197 packaged Python files matched its 197-file source snapshot. Current `src/amde` has 198 Python files; direct archive inspection confirmed the historical wheel and sdist omit `src/amde/_native_runtime.py`. These artifacts are stale and must be rebuilt from the candidate.
- Full unit tests were not repeated after README-only changes; the implementation source was unchanged. These are still dirty-working-tree artifacts, not final exact-commit release assets.

The temporary verification venvs no longer contain Scripts/python.exe. Their pyvenv.cfg files specify include-system-site-packages = false. Packaging/runtime checks used the base interpreter with -S and only the relevant environment site-packages paths inserted. The full suite ran before its launcher disappeared.

## Manifest, evidence, and science

- At the earlier documentation checkpoint, only seven expected tracked-document hashes were changed; the verifier passed 1,222/1,222 and the module 4/4. The comparison and backlog were subsequently staged and included in the current 1,227-entry inventory above.
- The historical benchmark fixture is checksum-backed AMDE 4.0 digits data; it does not establish V7 candidate performance.
- No V7 comparative benchmark has been run. No superiority, SOTA, or universal speedup is claimed.
- Notebook previously completed 11 code cells and showed no tracked-tree mutation. Recheck protected evidence for the exact final candidate and preserve historical evidence hashes.
- No independent Claude review report was available. An external review bundle exists but is a prior snapshot.

## Remaining hard gates

1. Reconcile all defect severity/scope; V7-F01 through V7-F08 definitions remain UNDEFINED.
2. Review complete staged, unstaged, and untracked diffs; preserve the unrelated untracked installer.
3. Complete native sanitizer or equivalent memory-safety qualification.
4. Verify protected persistent evidence against pre-qualification hashes.
5. Build Python wheel, sdist, and Rust/PyO3 wheel from a reviewed, committed exact candidate SHA and re-install in fresh isolated environments.
6. Push the candidate and pass all required CI jobs on exact SHA: Ubuntu/Windows package CI and Ubuntu/Windows/macOS Rust-native CI, with Python 3.10–3.14. The combined Alpha package target is Linux/Windows; macOS is not a supported Alpha installation target.
7. Update PR #21 evidence while keeping it Draft.
8. Do not tag, merge, publish, or claim Alpha qualification until every hard gate passes.

The release verdict remains **V7_ALPHA_NOT_QUALIFIED**.

## Focused follow-up after the recorded full run

The older 577-pass native-backed run predates the provenance, manifest, and LightGBM follow-up edits and is superseded by the corrected current-source full run above. The latest run remains dirty-worktree evidence, not exact-candidate CI. The focused Windows results are: LightGBM import-order module **3 passed**; affected LightGBM/ML modules **26 passed**; manifest module **6 passed**; manifest verifier **1,227/1,227**. The LightGBM guard fails closed with `EvaluationError` when the sklearn bundled OpenMP DLL is present before AMDE can verify the order. The invalid temporary-runner attempt and corrected full-run logs are stored outside the repository with hashes recorded above; they are local evidence, not immutable release artifacts. Exact-candidate CI, cross-platform CI, clean final artifacts, and execution of the release workflow remain open.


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
