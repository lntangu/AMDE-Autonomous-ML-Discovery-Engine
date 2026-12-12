# CURRENT AUTHORITATIVE EXECUTION CHECKPOINT — 2026-12-11

## Latest exact-SHA CI and ACR correction — 2026-12-11

- Repository: `C:\Users\Admin\Downloads\AMDE_Autonomous_ML_Discovery_Engine`; branch `research/amde-v7-rust-native-acr`; base candidate HEAD and remote tip for the CI summarized here: `14434d6e593445815ad9b7e612cfca00603d66e0`. PR #21 is OPEN/Draft. The reviewed logical change has six staged tracked paths: Rust ACR source, four qualification documents, and individually updated manifest rows computed from the staged Git-blob bytes. The manifest module passed **6/6** in 4.05 s and the verifier passed **1,227/1,227**. Logs: `%TEMP%\amde_v7_manifest_acr_fix_20261211.log` (SHA-256 `8A537063C80D5026ADD21F7B77174EF2895B892903BD8E9EC7544EDC94350C10`) and `%TEMP%\amde_v7_manifest_verify_acr_fix_20261211.log` (`A6E42BBFF359FFB22AFD78F91BD97FC1A9A9D8BBBCAA624F3D9A376A7C56AC24`). Five existing untracked paths remain preserved and excluded; `V7_FINAL_HANDOFF_REPORT.md` has a continuation note and remains untracked.
- Exact-SHA `AMDE CI` passed on push run [48794016396](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48794016396) and PR run [48794024518](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48794024518). All 10 Ubuntu/Windows × Python 3.10–3.14 cells passed. Each cell reported 598 unit tests, 0 failures/errors, 29–34 documented skips, and integration gate 15/15 with 0 failures. The clean wheel smoke, notebook headless smoke, and fallback smoke checks passed. Logs: `%TEMP%\amde_v7_ci_14434_push.log` (SHA-256 `30669F00279DF6C3C55CE4C8F946A529A9619B3AB15EDB8EFB8EC2476475DC1A`) and `%TEMP%\amde_v7_ci_14434_pr.log` (`C82A5966A8B1AAEFF84B62EEE3C4691F3F2E899DABD7822F477D624C031B4328`).
- Exact-SHA native workflow failed on push run [48794016418](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48794016418) and PR run [48794024618](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48794024618). In both runs, all five Ubuntu/Python 3.10–3.14 native-wheel V7 test jobs failed only at `test_gpu_benchmark_invalid_inputs_return_typed_errors_without_panic`: with zero adapters, the Rust API returned `No Vulkan/DX12/Metal wgpu adapters detected on host` instead of the requested invalid-index error. Representative full trace is in `%TEMP%\amde_v7_native_14434_push.log` (SHA-256 `E78A0EEC5A7A86EFA6E6AD78180157630B550D6CC3835A03DF5142C2B5B1A9EE`) and `%TEMP%\amde_v7_native_14434_pr.log` (`2A31C4C6288997A614CD359B98DD51C582AA93C13F6ECAC9A213BA9AD2A81DF5`). The five macOS and five Windows native Python 3.10–3.14 jobs passed; Windows wheel builds verified the explicit MSVC linker, and Linux/macOS test setup imported pandas successfully. Each successful native V7 run reported 81–82 passed and, where applicable, 1 PEP 688 skip; the V6 C99 regression suites reported 39 passed, 1 PEP 688 skip.
- Root cause is confirmed in `rust/crates/amde_acr/src/lib.rs`: `run_gpu_benchmark` checked `adapters.is_empty()` before validating an explicitly requested `adapter_index`. The fix now validates the requested index against the enumerated count first and retains the no-adapter message when no index was requested. A deterministic Rust regression covers `Some(10_000)` with 0 adapters, no explicit index with 0 adapters, and a valid index. Focused Rust test: **1 passed, 0 failed**; `cargo fmt --manifest-path rust/Cargo.toml --all -- --check` passed. Log: `%TEMP%\amde_v7_adapter_validation_cargo_test.log` (SHA-256 `51F6B9D46224EBC1C9920FE37686B48FF3A5569C1320EE7D0817AABA48B23A31`). The targeted local Python regression was **skipped** because this checkout has no built `_amde_v7_native` extension; it is not counted as a pass. Native-wheel CI must verify the updated production path.
- The prior candidate’s manifest, dependency, and Windows linker defects are resolved on `14434d6`: the main CI manifest gate passes, all 10 main matrix cells and native Windows/macOS wheel jobs pass, and the original failure traces are retained below. The Linux adapter-index regression is fixed locally but remains unverified until the next pushed exact-SHA native matrix.
- No tag, merge, PyPI publication, GitHub release, or production website deployment occurred. The candidate Cloudflare check passed for `14434d6`, but its Preview still served the V6.0.0 static site; production also remains V6.0.0. Release packaging workflow has not been dispatched. Alpha remains **NOT QUALIFIED**.
- Next: inspect the exact staged six-path diff, commit this logical ACR correction and evidence update, and push the resulting candidate. Require passing push and PR workflows, especially the Linux native Python 3.10–3.14 tests on that exact SHA. Then verify a V7-specific website Preview, dispatch build-only packaging for the passing SHA, and complete isolated wheel/sdist installs before any publication step.

## Exact-SHA CI result — first candidate 2b4c3ca — 2026-12-11

- Candidate commit: `2b4c3cab372690f1d751b97b434212201ffbf227` (`prepare(v7): form alpha qualification candidate`). It was pushed to `research/amde-v7-rust-native-acr`; the remote branch matched this SHA. PR #21 remains OPEN/Draft. Five untracked paths are preserved and excluded from the candidate. No release tag, merge, package publication, or website deployment occurred.
- `AMDE CI` failed on push run [48790387907](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48790387907) and PR run [48790400823](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48790400823). The 10 Python/OS matrix jobs stopped at the manifest gate after compileall. Both candidate doc checksums differed from the checked-out Git blobs: `V7_ALPHA_ACCEPTANCE_MATRIX.md` expected `0132d04d...` and actual was `a7e1e396...`; `V7_ENGINEERING_EXECUTION_STATE.md` expected `80548f2c...` and actual was `791fffd8...`. Root cause: locally mixed CRLF/LF bytes were hashed instead of canonical LF Git blobs. Wheel installation and notebook smoke jobs passed; the full unit/integration suite did not run in these matrix jobs.
- `AMDE V7 Rust & CUDA-Free ACR CI` failed on push run [48790387920](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48790387920) and PR run [48790401050](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48790401050). Rust unit tests, CPU-only checks, zero-CUDA dependency checks, C99 extension builds, and the Python fallback smoke passed in jobs that reached those steps. Linux/macOS native-wheel jobs then failed during test collection because the workflow installs with `--no-deps` but omitted pandas (`ModuleNotFoundError: No module named 'pandas'`). Windows PyO3 wheel builds failed because `shell: bash` selected Git for Windows `/usr/bin/link` rather than MSVC `link.exe`; the linker reported `extra operand '<...>.o'`. Full CI logs: `%TEMP%\amde_v7_candidate_ci_failed_2b4c3ca.log` (SHA-256 `E7EBD192D9667DA15CBCC455419E275B4C568016D557CC49AFD3F49D64F6570A`), `%TEMP%\amde_v7_candidate_native_failed_2b4c3ca.log` (`F127E179F62DF6FCC50AB42E37923649A0DB0906881D6423952888683DD630CA`), and `%TEMP%\amde_v7_candidate_native_pr_failed_2b4c3ca.log` (`1E540297FF57E453616976EA9963F73BBE0C296C1396856A46D136491554C16C`).
- Follow-up workflow fixes are in the working tree: pandas is included in the native test dependency install, Cargo is pinned to the Windows MSVC linker, and the two manifest entries now match canonical LF Git-blob hashes. Local follow-up checks passed: manifest module **6/6**, verifier **1,227/1,227**, and `actionlint` 1.7.12 passed for `v7-rust-acr.yml`. Logs: `%TEMP%\amde_v7_manifest_followup_20261211.log` (SHA-256 `3d75b9a5a5e6f16e10c30b30e20b4d0222c937162305d2e9ca9ac591891f6429`) and `%TEMP%\amde_v7_manifest_verifier_followup_20261211.log` (SHA-256 `a6e42bbff359ffb22afd78f91bd97fc1a9a9d8bbbcaa624f3d9a376a7c56ac24`). The Windows linker and pandas fixes have not run on GitHub; a second candidate's exact-SHA CI remains the decisive verification.
- The previous local native-backed run remains dirty-worktree evidence only: 581 passed, 17 optional PyTorch skips, 0 failed, 2 warnings, 66 subtests on Windows CPython 3.14.7. It does not replace the failed candidate CI. Verdict remains `V7_ALPHA_NOT_QUALIFIED`.

## Historical pre-candidate checkpoint (superseded below)

## Latest state correction — 2026-12-11

- Exact repository: `C:\Users\Admin\Downloads\AMDE_Autonomous_ML_Discovery_Engine`; branch `research/amde-v7-rust-native-acr`; HEAD `0bc8f82b9e56cf6da1106bd4dc205f6810b0b77b`; upstream `origin/research/amde-v7-rust-native-acr` at `1109cf81184489835daaae2819a337579a4b3b6c` (11 ahead, 0 behind). PR #21 remains OPEN/Draft at the remote SHA. No tag, merge, publication, or deployment has occurred.
- At this correction point, 62 intended tracked paths are staged, `V7_ENGINEERING_EXECUTION_STATE.md` has an additional unstaged correction, and five untracked files are preserved: the two SECS roadmap files, `Croli-Setup-0.0.22-x64.exe`, `V7_ALPHA_FINAL_QUOTA_HANDOFF.md`, and `V7_FINAL_HANDOFF_REPORT.md`. The installer and SECS files are excluded from the Alpha candidate. No active AMDE test/build process was found.
- Latest corrected dirty-worktree native-backed unit run: **581 passed, 17 skipped, 0 failed, 2 warnings, 66 subtests** on Windows CPython 3.14.7; Rust/PyO3 and C99 were loaded. This is not exact-commit qualification. Log: `C:\Users\Admin\AppData\Local\Temp\amde_v7_final_native_unit_guarded_20261211.log`; SHA-256 `9FFFBCD80D16E66E0764CA0D901CBFBAB7B21B70704F951B798408C21589852C`. The 17 skips are optional PyTorch checks: 10 quantum, 4 quantum_profiles, 2 trainer, and 1 v6_foundation.
- The failed **565 passed, 17 skipped, 16 failed, 2 warnings** full-run attempt is invalid harness evidence: its Windows launcher lacked a `__main__` guard and recursively spawned pytest. It is retained for traceability, not counted as a product failure. Corrected process-isolation tests passed 7/7; the log and hash are recorded below.
- The focused manifest rerun initially exposed one stale digest: `V7_ALPHA_ACCEPTANCE_MATRIX.md` expected `82b620ed32c0a31aaa5607729cb20c6bf94727911c9e5c1035ed18f9073e2ca1`, actual `0132d04d752c5c3568e37ca0fbec3ec898c618451dab0732f8136af7ae6a0a7f`. The first module run was **4 passed, 2 failed** and the verifier reported the same single mismatch; the malformed inherited Git-config and nonzero Git inventory failure regressions passed. The failure log is `C:\Users\Admin\AppData\Local\Temp\amde_v7_manifest_final_20261211.log` (SHA-256 `a1af3cc20cefd771ffccf0d6786a8325008182fcc2acb40f3c2a298a7fe595bc`); verifier log SHA-256 `804f7edf8cabf102e08a4d248505b1a8939618489414e96be5cf84c2e4974c79`. The cause was an outdated matrix digest, not a Git inventory failure. Only the acceptance-matrix manifest row was corrected individually. The final focused rerun passed **6/6 in 3.73 s** (`C:\Users\Admin\AppData\Local\Temp\amde_v7_manifest_matrix_corrected_20261211.log`, SHA-256 `15d8ae76f618be456e2b307b42dc3123831ca8a83c667024d6147bb8a083b596`); standalone verifier passed **1,227/1,227** (`C:\Users\Admin\AppData\Local\Temp\amde_v7_manifest_verifier_matrix_corrected_20261211.log`, SHA-256 `a6e42bbff359ffb22afd78f91bd97fc1a9a9d8bbbcaa624f3d9a376a7c56ac24`). The initial failure and corrected pass are preserved as separate outputs; the former identifies the one stale row and the latter verifies the individually corrected manifest entry.
- Release blockers remain: exact-SHA CI and native artifact builds/installations have not run; prior wheel/sdist are stale and omit `_native_runtime.py`; PyPI native project `amde-v7-native` currently returns 404 and needs Trusted Publisher setup; Cloudflare Preview is not configured/deployed; evidence immutability, full supported Python/OS qualification, and final independent diff review remain open. Production Pages still serves V6.0.0 and is intentionally untouched. Verdict: `V7_ALPHA_NOT_QUALIFIED`.
- No source or test changes are authorized by this status correction; it records the current candidate and outstanding gates. Keep PR #21 Draft. The five untracked paths remain untouched.

## Release execution update — 2026-12-11

- Current source identity is still branch `research/amde-v7-rust-native-acr`, HEAD `0bc8f82b9e56cf6da1106bd4dc205f6810b0b77b`; remote branch remains `1109cf81184489835daaae2819a337579a4b3b6c`, local ahead 11 and behind 0. PR #21 was checked with GitHub CLI: OPEN, Draft, base `release-amde-automl`, remote head `1109cf81184489835daaae2819a337579a4b3b6c`.
- Added and staged `.github/workflows/publish-v7-alpha.yml`. The V7 tag workflow requires successful exact-SHA push runs of `ci.yml` and `v7-rust-acr.yml`, checks the source manifest, builds C99 Python wheels for Linux x86_64 and Windows AMD64 on CPython 3.10–3.14, builds Rust/PyO3 abi3 wheels and both sdists, checks installed native paths, estimator cloning and CLI version/help/info commands, and records artifact hashes/source identity. PyPI publication uses OIDC and is tag-only; a GitHub release draft is prepared only after both package uploads succeed. Existing generic PyPI workflows are now restricted to V6 tags, so a V7 tag cannot enter the old pure-Python/native-disabled path.
- This workflow is **prepared, not executed**. Local static validation parsed YAML and seven embedded Python blocks, checked the job graph and release guards, and `actionlint` 1.7.12 passed for the V7 workflow and both legacy PyPI workflows after the CLI smoke additions. No GitHub Actions build or publish run has exercised it. PyPI Trusted Publisher setup for the native distribution and Cloudflare Pages Preview remain external gates.
- After staging the V6/V7 comparison and improvement backlog and updating the final release notes, `tests/unit/test_manifest_completeness.py` passed **6/6** and `python scripts/verify_manifest.py` passed **1,227/1,227**. The combined output is `C:\Users\Admin\AppData\Local\Temp\amde_v7_final_manifest_pre_candidate_20261211.log`. This is a dirty-worktree check, not candidate-commit qualification.
- Corrected current-source native-backed full unit run: **581 passed, 17 skipped, 0 failed, 2 warnings, 66 subtests**, 351.07 s. The 17 skips are all explicitly optional PyTorch checks (10 `test_quantum.py`, 4 `test_quantum_profiles.py`, 2 `test_trainer.py`, 1 `test_v6_foundation.py`). Rust/PyO3 and C99 loaded; 198/198 Python source files in the tested overlay match the worktree, the 12 Rust/Cargo source and manifest files in the prior native build snapshot match the worktree, and both C99 C sources match the built-extension snapshot. Log: `C:\Users\Admin\AppData\Local\Temp\amde_v7_final_native_unit_guarded_20261211.log`; SHA-256 `9FFFBCD80D16E66E0764CA0D901CBFBAB7B21B70704F951B798408C21589852C`. This is a dirty-worktree test, not exact-commit qualification.
- A preceding invalid full attempt reported **565 passed, 17 skipped, 16 failed, 2 warnings, 66 subtests** in 206.23s. The temporary Python launcher omitted the `if __name__ == "__main__"` guard, so Windows spawn children re-imported it and recursively invoked pytest; the failures are harness/process-isolation timeouts, not product evidence. The complete log is `C:\Users\Admin\AppData\Local\Temp\amde_v7_final_native_unit_20261211.log`, SHA-256 `494EFDB6C672840F79054C4CFFC5E65ABF52DB35D1ECCF487469CE85E7387020`. The corrected runner's process-isolation module passed **7/7**; log `C:\Users\Admin\AppData\Local\Temp\amde_v7_final_isolation_guarded_20261211.log`, SHA-256 `2C701B44128B5355D56728E4DDA1832F62490D1EA8EB66EB3032A8F9A94B14D7`.
- The latest remote successful CI push runs remain on SHA `1109cf81184489835daaae2819a337579a4b3b6c` (CI run `48507477394`, native run `48507477371`), not local HEAD. Live PyPI API check: `amde-automl` is at `6.0.0`; `amde-v7-native` returns HTTP 404 and needs project/Trusted Publisher setup before publication. The current production Pages site returned HTTP 200 with title `AMDE v6.0.0 — Reproducible AutoML & Method Discovery`; it remains V6 and was not changed. No V7 Preview deployment or Cloudflare Pages delivery workflow is configured in the repository.
- No active AMDE test/build process was found. No source code, release tag, package, GitHub release, or website was changed in this continuation. Existing source changes remain uncommitted and require full diff review before candidate formation.

### Complete staged candidate status snapshot (pre-commit)

The following is the exact `git status --short --branch` output after all intended tracked changes were staged and before candidate commit. Five unrelated or handoff files remain untracked and preserved:

```text
## research/amde-v7-rust-native-acr...origin/research/amde-v7-rust-native-acr [ahead 11]
M  .github/workflows/ci.yml
M  .github/workflows/publish-pypi.yml
M  .github/workflows/publish-testpypi.yml
A  .github/workflows/publish-v7-alpha.yml
M  .github/workflows/v7-rust-acr.yml
A  AMDE_V6_VS_V7_FEATURE_COMPARISON.md
A  AMDE_V7_ALPHA_RELEASE_NOTES.md
M  README.md
M  SHA256SUMS.txt
A  V7_ALPHA_ACCEPTANCE_MATRIX.md
A  V7_ALPHA_ARCHITECTURE.md
A  V7_ALPHA_ARTIFACT_MANIFEST.md
A  V7_ALPHA_BENCHMARK_REPORT.md
A  V7_ALPHA_DEFECT_LEDGER.md
A  V7_ALPHA_IMPROVEMENT_BACKLOG.md
A  V7_ALPHA_INSTALLATION.md
A  V7_ALPHA_KNOWN_LIMITATIONS.md
A  V7_ALPHA_QUALIFICATION_REPORT.md
A  V7_ENGINEERING_EXECUTION_STATE.md
A  V7_FINAL_ROADMAP.md
A  V7_PRODUCT_SPECIFICATION_AND_TRACEABILITY.md
M  notebooks/AMDE_Real_World_Demo.ipynb
M  pyproject.toml
M  rust/crates/amde_acr/src/lib.rs
M  rust/crates/amde_algir/src/lib.rs
M  rust/crates/amde_egraph/src/lib.rs
M  rust/crates/amde_py/pyproject.toml
M  rust/crates/amde_py/src/lib.rs
M  scripts/test_execute_notebook.py
A  src/amde/_native_runtime.py
M  src/amde/core/contracts.py
M  src/amde/discovery/evaluator.py
M  src/amde/engine.py
M  src/amde/evaluation/pipeline.py
M  src/amde/evaluation/sealed.py
M  src/amde/examples/real_world_demo.py
M  src/amde/fidelity/policy.py
M  src/amde/preprocessing/tabular.py
M  src/amde/runtime/provenance.py
M  src/amde/v6/backends.py
M  src/amde/v6/egraph.py
M  src/amde/v6/ir.py
M  src/amde/v6/operators.py
M  src/amde/v6/verifier.py
M  src/amde/v7/behavioral_fingerprint.py
M  src/amde/v7/cli.py
M  src/amde/v7/runtime.py
M  src/amde/validation/split.py
M  src/amde/wrapper.py
M  tests/unit/test_amde3_discovery.py
M  tests/unit/test_amde4_sota_upgrades.py
M  tests/unit/test_categorical_preprocessing.py
M  tests/unit/test_manifest_completeness.py
M  tests/unit/test_provenance_integrity.py
M  tests/unit/test_runtime_monitoring.py
M  tests/unit/test_v6_foundation.py
M  tests/unit/test_v7_acr_and_cuda_free.py
M  tests/unit/test_v7_c99_buffer_safety.py
A  tests/unit/test_v7_egraph_semantics.py
M  tests/unit/test_v7_estimator_contracts.py
M  tests/unit/test_v7_rust_parity.py
A  tests/unit/test_windows_lightgbm_runtime_order.py
?? AMDE_SECS_Technology_Landscape_Roadmap_V1.docx
?? AMDE_SECS_Technology_Landscape_Roadmap_V1.md
?? Croli-Setup-0.0.22-x64.exe
?? V7_ALPHA_FINAL_QUOTA_HANDOFF.md
?? V7_FINAL_HANDOFF_REPORT.md
```

The candidate worktree has 62 staged paths, no unstaged paths, and 5 untracked paths. Preserve all. The installer and the two SECS roadmap files are unrelated or unexplained in this Alpha task and remain untouched.

## Focused release work resumed after quota handoff

- Repository remains on `research/amde-v7-rust-native-acr`, HEAD `0bc8f82b9e56cf6da1106bd4dc205f6810b0b77b`; the local branch remains 11 commits ahead of `origin` at `1109cf81184489835daaae2819a337579a4b3b6c`. No commit or remote write was made.
- At the prior checkpoint, the manifest regression fix passed malformed-Git-config and mocked nonzero-exit tests 2/2, the module 6/6, and the verifier 1,224/1,224. The latest complete staged inventory above verifies at 1,227/1,227.
- LightGBM helper now records a verified safe import order and rejects the residual case where sklearn's bundled `vcomp140.dll` is already visible before AMDE can verify order. Fresh-process import-order tests passed 3/3; affected ML modules passed 26/26 on Windows. Logs and SHA-256 values are in `%TEMP%\amde_v7_lightgbm_resume`.
- Manifest entries were updated individually, not regenerated wholesale. The earlier 1,224- and 1,225-entry checkpoints are superseded by the current verified 1,227-entry inventory above.
- At that earlier checkpoint, these focused changes had not yet been covered by a full-suite run. The subsequent corrected current-source run is recorded at the top of this document: 581 passed, 17 optional PyTorch skips, 0 failures. It remains dirty-worktree evidence, not exact-candidate qualification.
- No AMDE test/build process is active. PR #21 remains Draft at remote SHA `1109cf81184489835daaae2819a337579a4b3b6c`. The V7 publication workflow is prepared but not executed; exact-candidate CI and final artifacts remain unresolved.

This checkpoint supersedes older state statements below. It records the actual repository snapshot recovered for the final hardening/release-preparation task. No implementation process is active. No files, commits, staging boundaries, or evidence have been discarded.

## Repository identity and Git state

- Root: `C:\Users\Admin\Downloads\AMDE_Autonomous_ML_Discovery_Engine`
- Branch: `research/amde-v7-rust-native-acr`
- HEAD: `0bc8f82b9e56cf6da1106bd4dc205f6810b0b77b`
- Starting HEAD for this continuation: same `0bc8f82b9e56cf6da1106bd4dc205f6810b0b77b`; no commits were created in this continuation.
- Remote V7 branch: `origin/research/amde-v7-rust-native-acr` at `1109cf81184489835daaae2819a337579a4b3b6c`; local branch is 11 commits ahead, 0 behind.
- PR #21: OPEN, Draft, base `release-amde-automl`, head `1109cf81184489835daaae2819a337579a4b3b6c`. PR does not include current local commits or working-tree changes.
- No tag, merge, push, package publication, or GitHub release was made. No active AMDE pytest/build process was found.
- Recent local commits: `2f1b40f`, `4d2545e`, `1fa475d`, `39f7478`, `2826a1a`, `ec92027`, `b159290`, `b7ea94e`, `96d0d42`, `a7cab8c`, `0bc8f82` (all are already present in local history; do not cherry-pick again).
- Independent `git cherry -v origin/research/amde-v7-rust-native-acr HEAD` returned `+` for all 11. These commits exist in local history but their patches are not integrated into the remote branch or PR #21. Do not treat them as remotely integrated.

### Earlier handoff porcelain inventory — superseded by the current snapshot above

Staged paths (52):

```text
.github/workflows/ci.yml
.github/workflows/v7-rust-acr.yml
AMDE_V7_ALPHA_RELEASE_NOTES.md
SHA256SUMS.txt
V7_ALPHA_ACCEPTANCE_MATRIX.md
V7_ALPHA_ARCHITECTURE.md
V7_ALPHA_ARTIFACT_MANIFEST.md
V7_ALPHA_BENCHMARK_REPORT.md
V7_ALPHA_DEFECT_LEDGER.md
V7_ALPHA_INSTALLATION.md
V7_ALPHA_KNOWN_LIMITATIONS.md
V7_ALPHA_QUALIFICATION_REPORT.md
V7_ENGINEERING_EXECUTION_STATE.md
V7_FINAL_ROADMAP.md
V7_PRODUCT_SPECIFICATION_AND_TRACEABILITY.md
notebooks/AMDE_Real_World_Demo.ipynb
pyproject.toml
rust/crates/amde_acr/src/lib.rs
rust/crates/amde_algir/src/lib.rs
rust/crates/amde_egraph/src/lib.rs
rust/crates/amde_py/pyproject.toml
rust/crates/amde_py/src/lib.rs
scripts/test_execute_notebook.py
src/amde/core/contracts.py
src/amde/discovery/evaluator.py
src/amde/engine.py
src/amde/evaluation/pipeline.py
src/amde/evaluation/sealed.py
src/amde/examples/real_world_demo.py
src/amde/fidelity/policy.py
src/amde/preprocessing/tabular.py
src/amde/runtime/provenance.py
src/amde/v6/backends.py
src/amde/v6/egraph.py
src/amde/v6/ir.py
src/amde/v6/operators.py
src/amde/v6/verifier.py
src/amde/v7/behavioral_fingerprint.py
src/amde/v7/cli.py
src/amde/v7/runtime.py
src/amde/validation/split.py
src/amde/wrapper.py
tests/unit/test_amde3_discovery.py
tests/unit/test_categorical_preprocessing.py
tests/unit/test_provenance_integrity.py
tests/unit/test_runtime_monitoring.py
tests/unit/test_v6_foundation.py
tests/unit/test_v7_acr_and_cuda_free.py
tests/unit/test_v7_c99_buffer_safety.py
tests/unit/test_v7_egraph_semantics.py
tests/unit/test_v7_estimator_contracts.py
tests/unit/test_v7_rust_parity.py
```

Historical pre-resume unstaged modifications (9; superseded by the current all-staged candidate set): `README.md`, `SHA256SUMS.txt`, `V7_ALPHA_ACCEPTANCE_MATRIX.md`, `V7_ALPHA_ARTIFACT_MANIFEST.md`, `V7_ALPHA_DEFECT_LEDGER.md`, `V7_ALPHA_INSTALLATION.md`, `V7_ALPHA_QUALIFICATION_REPORT.md`, `V7_ENGINEERING_EXECUTION_STATE.md`, `tests/unit/test_provenance_integrity.py`.

Historical pre-resume untracked paths (4; superseded by the current five-path state): `AMDE_V6_VS_V7_FEATURE_COMPARISON.md`, `Croli-Setup-0.0.22-x64.exe` (unexplained; preserve and exclude from packaging), `V7_ALPHA_IMPROVEMENT_BACKLOG.md`, `V7_FINAL_HANDOFF_REPORT.md`. The comparison and backlog are now staged as intended release documentation; preserve the installer, SECS roadmaps, and handoff files without including them in the package.

All 62 intended tracked changes are staged and no tracked changes are unstaged. Key AlgIR/E-Graph, estimator, provenance, manifest, LightGBM, native packaging, and release-workflow changes were reviewed against their focused regressions and full-suite evidence; `git diff --check` and the added-line secret-pattern scan passed. The complete independent candidate review and exact-SHA CI remain open. The five unrelated/handoff files are not staged.

## Current verification evidence

| Scope | Exact result | Evidence |
|---|---|---|
| Current-source native-backed full unit suite | 581 passed, 17 skipped, 0 failed, 2 warnings, 66 subtests; 351.07 s; exit 0 | Current Python source overlay and matched native build source snapshots; log `C:\Users\Admin\AppData\Local\Temp\amde_v7_final_native_unit_guarded_20261211.log`, SHA-256 `9FFFBCD80D16E66E0764CA0D901CBFBAB7B21B70704F951B798408C21589852C`; dirty snapshot, not exact candidate |
| Corrected Windows process-isolation runner | 7 passed; 7.49 s; exit 0 | Guarded temporary launcher; log `C:\Users\Admin\AppData\Local\Temp\amde_v7_final_isolation_guarded_20261211.log`, SHA-256 `2C701B44128B5355D56728E4DDA1832F62490D1EA8EB66EB3032A8F9A94B14D7` |
| Earlier preserved native-backed full unit suite | 577 passed, 18 skipped, 0 failed, 2 warnings, 66 subtests; 351.73 s; exit 0 | `evidence/handoff_logs/run_full_unit_native_overlay_after_lightgbm_fix_verified_manifest.log`; SHA-256 `B142042C4C64BA9D1FF716F492D0840E8CF4547661A37F9DFE1A71AC0859727D`; superseded by the current-source run above |
| Earlier repository-root native-backed full suite | 593 passed, 0 skipped, 0 failed, 2 warnings, 78 subtests; 626.75 s; exit 0 | `evidence/handoff_logs/run_full_unit_tests_repo_root_checkpoint.log`; SHA-256 `d732c8d6b8d0fe6d1f089642f1ccab32db1105f7f0fe9d64bfc37d02c042bfa7` |
| Integration gate | 15/15 passed, no timeouts | Historical local log/evidence; not rerun after documentation changes |
| Provenance | Target 1/1; module 9/9; provenance+manifest 13/13 | Isolated temp Git repository and clean Git subprocess environment; production reports unavailable provenance honestly when Git is unavailable/fails |
| Rust workspace | 19 passed | Historical local Windows run |
| Strict C99 | 14/14 passed | Historical local MSVC run |
| PyO3 | Focused malformed-input/boundary and parity checks passed; native module imported with runtime capability `avx2+fma` | Current native-backed suite and packaging installation logs; exact Rust-extension path was not captured in the summarized install logs |
| Manifest | PASS for the current dirty inventory | Changed tracked hashes were updated individually; `python scripts/verify_manifest.py`: 1,227/1,227; `python -m pytest -q tests/unit/test_manifest_completeness.py`: 6 passed. The two staged release docs are included. This is not exact-commit qualification. |
| README | Classifier/regressor quickstart and CLI examples passed | `readme_quickstart_final.log` SHA `fd10cb7feae0fce0e95757fea22cfe618ae737ba82e421be5a54f91eddb5a1e6`; CLI log SHA `80479495cbca6d8fd6d925b0160c73ff9b55bbbc545de78daec0cb2f22850f69` |
| Notebook | 11 code cells passed; prior tracked-tree hash unchanged | Historical notebook evidence; broad persistent-evidence immutability still needs a final candidate comparison |

For the earlier 576-pass suite, its 17 skips were identified as optional PyTorch tests (10 in `test_quantum.py`, 4 in `test_quantum_profiles.py`, 2 in `test_trainer.py`, and 1 in `test_v6_foundation.py`). The superseded 577-pass log had 18 skips and did not record one reason. The latest corrected current-source run has 17 skips and explicitly attributes all to the same optional PyTorch checks. The earlier three working-directory skips were dispositioned: both historical benchmark fixture checks pass at the repository root and manifest module passed 4/4. The benchmark fixtures are historical AMDE 4.0 digits evidence (20 rows, 4 methods × 5 seeds), not V7 performance results.

The earlier isolated full run had 574 passed, 2 failed, 17 skipped, 2 warnings, 66 subtests. One Arena failure was a missing declared PyYAML extra; one C99 child test lacked setuptools and an MSVC developer environment. Both targeted checks passed after environment correction, and the later full run passed 576. Full traceback log: `evidence/handoff_logs/run_full_unit_tests_dependency_isolated_artifacts_initial.log`; corrected targeted log: `evidence/handoff_logs/run_packaging_targeted_env_fixed.log`.

The older 589-pass run's provenance error was `fatal: missing config value GIT_CONFIG_VALUE_0` caused by inherited malformed Git configuration injected into the test subprocess. The regression now uses an isolated temporary repository and sanitized Git environment. The production path does not invent metadata; unavailable Git metadata/execution remains unavailable. A later manifest mismatch was fixed through reviewed entries. Historical traces are retained under `evidence/handoff_logs/`.

Exact preserved failure trace reference: `evidence/handoff_logs/run_full_unit_tests_diag_guarded.log` (the failing `test_environment_fingerprint_modes`, Git stderr, and resulting assertion). Corrected target/module outputs: `run_provenance_target_checkpoint.log` (1 passed) and `run_provenance_manifest_modules_checkpoint.log` (13 passed).

## Current package evidence (dirty source snapshot, not release artifacts)

Build root: `C:\Users\Admin\AppData\Local\Temp\amde_v7_alpha_current_rebuild_585083bfb2cb448cbf2f817c0ebc18b1`. Post-README artifact files and hashes were verified on disk:

| File | Bytes | SHA-256 | Local result |
|---|---:|---|---|
| `amde_automl-7.0.0a1-cp314-cp314-win_amd64.whl` | 661,207 | `46179dfd3d0a04e6c5dcb7bfbdbd8ccec27a7ba8cb632e5a5c054e301a27e022` | Twine strict, isolated target install, pip check, API/CLI and native smoke passed |
| `amde_automl-7.0.0a1.tar.gz` | 575,221 | `651779ce1766396ccd4e26e6d0e899d23e0a273cd7cc56791bfc23125b395922` | Isolated sdist build/install, pip check, API/CLI and native smoke passed |
| `amde_v7_native-7.0.0a1-cp310-abi3-win_amd64.whl` | 2,378,813 | `ce35d0398459ba45df2c24c5d94c1cefed4f169a87245b611256fbacca3d2cd0` | Imported with both Python artifacts; Windows x64 only |

Python wheel C99 extension path and portable `_algir_core.dll` path are recorded in the install logs under the isolated target. Rust reports native availability and `avx2+fma`; exact extension filename/path is not preserved in the summarized log. Wheel/sdist are dirty-working-tree builds, not exact-commit assets. No artifact is approved for publication.

## Open gates and exact next actions

1. Commit the staged 62-path tracked candidate as a non-release preparation commit, explicitly excluding the five untracked files. Keep PR #21 Draft and push only after the final path review.
2. Resolve V7-F01–V7-F08 from primary records or keep them UNDEFINED; reconcile known legacy findings. No independent Claude review report is available.
3. Complete exact-candidate persistent-evidence immutability review and native sanitizer/equivalent qualification.
4. After exact-SHA CI passes, dispatch the V7 build-only release workflow; inspect and install Python wheel/sdist and Rust wheel artifacts from that SHA in fresh isolated environments.
5. Keep PR #21 Draft. Do not merge, tag, publish a release, or claim Alpha qualification until every mandatory gate passes.

No new feature work, broad suite, benchmark, commit, push, tag, merge, or release has been performed in this final-state review. Current decision remains **V7_ALPHA_NOT_QUALIFIED**.

---

# QUALIFICATION CONTINUATION — historical checkpoint notes

The emergency checkpoint was resumed after the user requested continuation of the engineering mission. The test/build work below occurred after that checkpoint; no Git history or staging state was rewritten.

- Current repository: C:\Users\Admin\Downloads\AMDE_Autonomous_ML_Discovery_Engine
- Branch/HEAD unchanged: research/amde-v7-rust-native-acr / 0bc8f82b9e56cf6da1106bd4dc205f6810b0b77b
- Latest full native-backed unit run from repository root: 593 passed, 0 failed, 0 skipped, 2 warnings, 78 subtests, 626.75 seconds. Exit 0.
- Run used Python 3.14. Rust NATIVE_AVAILABLE=True (avx2+fma); C99 extension loaded from the native validation package.
- All 197 Python files under src/amde matched byte-for-byte with the package copy imported by the full test run.
- Targeted provenance regression: 1 passed. Provenance plus manifest modules: 13 passed.
- scripts/verify_manifest.py: PASS, 1222/1222 SHA-256 entries after targeted updates to four intentionally changed files; no full manifest regeneration.
- Latest log: evidence/handoff_logs/run_full_unit_tests_repo_root_checkpoint.log; SHA256 d732c8d6b8d0fe6d1f089642f1ccab32db1105f7f0fe9d64bfc37d02c042bfa7.
- The two benchmark reconciliation tests now pass from repository root. Canonical tracked data has 20 rows across four methods and five seeds and matching report/checksums, but it is historical AMDE 4.0 digits evidence, not a benchmark run tied to current V7 HEAD. Current-candidate comparative performance claims remain unsupported.
- Prior integration 15/15, Rust workspace 19/19, C99 14/14, notebook 11/11 remain historical evidence; not rerun in this continuation.
- Packaging artifacts remain stale against current source. Exact-SHA cross-platform CI and native sanitizer gates are not established.
- External read-only review bundle was created at C:\Users\Admin\Downloads\AMDE_V7_ALPHA_REVIEW_BUNDLE.zip; SHA256 13b8e8be2b2687340fd6452ac075ed6f46778f5778af3df1b9a736a9e6b79e0d. Independent review itself is pending.

The preceding emergency checkpoint text is retained as historical state. The current acceptance matrix and defect ledger addenda supersede its earlier unit-failure, manifest-failure, and empty-fixture dispositions. Alpha remains NOT QUALIFIED.

## Next action

Rebuild root wheel and sdist from the current intended source only after reviewing packaging configuration and candidate content; clean-install and verify them. Then complete exact-SHA CI/platform gates, sanitizer disposition, remaining acceptance criteria, final manifest and independent review. Do not rewrite README or V6-vs-V7 comparison before mandatory qualification passes. Keep PR #21 Draft; no merge or release until every mandatory gate passes.
---

# EMERGENCY CHECKPOINT ADDENDUM — 2026-12-11

Status: CHECKPOINT ONLY; Alpha is not qualified. No tests, builds, benchmarks, implementation, commit, reset, cleanup, or GitHub write was performed for this checkpoint.

- Root: C:\Users\Admin\Downloads\AMDE_Autonomous_ML_Discovery_Engine
- Branch: research/amde-v7-rust-native-acr
- HEAD: 0bc8f82b9e56cf6da1106bd4dc205f6810b0b77b
- Remote last observed: origin/research/amde-v7-rust-native-acr at 1109cf81184489835daaae2819a337579a4b3b6c; local 11 ahead, 0 behind.
- PR #21 last observed open, Draft, base release-amde-automl. Not modified.
- Last process inspection found no matching session test/build process.
- No checkpoint commit made. Original staging split preserved.

Complete status before logs/report were added:
M  .github/workflows/ci.yml
M  .github/workflows/v7-rust-acr.yml
A  AMDE_V7_ALPHA_RELEASE_NOTES.md
M  SHA256SUMS.txt
A  V7_ALPHA_ACCEPTANCE_MATRIX.md
A  V7_ALPHA_ARCHITECTURE.md
A  V7_ALPHA_ARTIFACT_MANIFEST.md
A  V7_ALPHA_BENCHMARK_REPORT.md
A  V7_ALPHA_DEFECT_LEDGER.md
A  V7_ALPHA_INSTALLATION.md
A  V7_ALPHA_KNOWN_LIMITATIONS.md
A  V7_ALPHA_QUALIFICATION_REPORT.md
A  V7_ENGINEERING_EXECUTION_STATE.md
A  V7_FINAL_ROADMAP.md
A  V7_PRODUCT_SPECIFICATION_AND_TRACEABILITY.md
M  notebooks/AMDE_Real_World_Demo.ipynb
M  pyproject.toml
M  rust/crates/amde_acr/src/lib.rs
M  rust/crates/amde_algir/src/lib.rs
M  rust/crates/amde_egraph/src/lib.rs
M  rust/crates/amde_py/pyproject.toml
M  rust/crates/amde_py/src/lib.rs
M  scripts/test_execute_notebook.py
M  src/amde/core/contracts.py
M  src/amde/discovery/evaluator.py
M  src/amde/engine.py
M  src/amde/evaluation/pipeline.py
M  src/amde/evaluation/sealed.py
M  src/amde/examples/real_world_demo.py
M  src/amde/fidelity/policy.py
M  src/amde/preprocessing/tabular.py
M  src/amde/runtime/provenance.py
M  src/amde/v6/backends.py
M  src/amde/v6/egraph.py
M  src/amde/v6/ir.py
M  src/amde/v6/operators.py
M  src/amde/v6/verifier.py
M  src/amde/v7/behavioral_fingerprint.py
M  src/amde/v7/cli.py
M  src/amde/v7/runtime.py
M  src/amde/validation/split.py
M  src/amde/wrapper.py
M  tests/unit/test_amde3_discovery.py
M  tests/unit/test_categorical_preprocessing.py
MM tests/unit/test_provenance_integrity.py
M  tests/unit/test_runtime_monitoring.py
M  tests/unit/test_v6_foundation.py
M  tests/unit/test_v7_acr_and_cuda_free.py
M  tests/unit/test_v7_c99_buffer_safety.py
A  tests/unit/test_v7_egraph_semantics.py
M  tests/unit/test_v7_estimator_contracts.py
M  tests/unit/test_v7_rust_parity.py

Initial count: 52 staged paths; tests/unit/test_provenance_integrity.py also modified unstaged; no untracked files. This checkpoint adds two evidence logs and V7_FINAL_HANDOFF_REPORT.md. Three staged handoff additions now have unstaged checkpoint addenda. All other paths preserved.

Latest suite 589 passed, 2 failed, 2 skipped, 2 warnings, 78 subtests, exit 1; both failures are manifest assertions. Logs are under evidence/handoff_logs. Manifest expected digest d205f9028e7c5d4bfc45c199975b4e2ba7cac3b018967202babfbefe149e34be for tests/unit/test_provenance_integrity.py; current file digest at inspection 241ebacde394ffdc1c7f06b72565f0b2a4aea422ceb666721b65f8669346ce51. No manifest regeneration.

---

# AMDE V7 Engineering Execution State

Updated: 2026-12-11 09:52 Asia/Saigon<br>
Status: **ACTIVE — core repairs underway; Alpha not qualified**

## Repository and remote state

- Repository root: `C:\Users\Admin\Downloads\AMDE_Autonomous_ML_Discovery_Engine`
- Origin: `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine.git`
- Branch: `research/amde-v7-rust-native-acr`
- HEAD at recovery: `0bc8f82b9e56cf6da1106bd4dc205f6810b0b77b`
- `origin/research/amde-v7-rust-native-acr`: `1109cf81184489835daaae2819a337579a4b3b6c`
- Local history: 11 commits ahead, 0 behind origin at recovery.
- Historical note, superseded by the current verification above: a prior checkpoint described nine remediation commits as patch-equivalent. The current `git cherry` comparison against origin shows all 11 current local commits as unique (`+`); none are remotely integrated.
- PR #21 is OPEN and Draft, base `release-amde-automl`, remote head `1109cf81184489835daaae2819a337579a4b3b6c`. No push or PR edit has been made in this execution.
- PR checks reported successful by the read-only GitHub inspection belong to SHA `1109cf8`, not the local commits or current worktree.
- No V6 release branch, tag, or historical artifact has been modified. No tag, merge, package publication, or GitHub release has been created.

## Recovered state

- The checkout is the intended repository and V7 development branch.
- At recovery, 10 tracked files were modified, with no staged or untracked files. These edits were preserved and reviewed; they were not treated as disposable.
- The interrupted task IDs `task-544`, `task-551`, `task-560`, `task-568`, `task-572`, `task-603`, and `task-607` were not found in the repository. Their status remains UNKNOWN unless source state or verifiable output establishes otherwise.
- Existing ignored build/cache/evidence-like files were left untouched. No broad cleanup was run.
- `V7_ALPHA_ACCEPTANCE_MATRIX.md` exists at `docs/v7/V7_ALPHA_ACCEPTANCE_MATRIX.md`; its criteria are still PENDING and its baseline is historical, so it is not current-candidate qualification evidence.
- V7-F01 through V7-F08 definitions were not found. Each is recorded as undefined in the traceability and defect documents rather than reconstructed by guesswork.

## Completed in this execution

1. Verified Git identity, branch, HEAD, origin, history, worktree state, reflog, branch divergence, PR #21 metadata, and remediation patch equivalence.
2. Captured a focused dirty-worktree test baseline. Before repair, `python -m pytest -q tests/unit/test_v7_estimator_contracts.py` reported 1 failed, 12 passed; the failure exposed an alias-constructor compatibility regression in the in-progress edits.
3. Repaired the alias fallback, missing estimator convergence finalizer, unconstructed MLP evaluator model, and silent acceptance of extra DataFrame columns. Added regressions.
4. Added bounded native task-step validation and malformed AlgIR arity/type checks before compilation.
5. Removed E-Graph constant quantization and approximate identity checks in the Rust E-Graph and Python fallback; added near-zero and near-one preservation regressions.
6. Created this execution state, the initial defect ledger, and the V7 product traceability map.
7. Audited E-Graph rewrites against float64 runtime operations. Removed reassociation, the clipped-square square-root rewrite, and `lerp(x, x, w)` folding from both implementations; added Python runtime-result and Rust shape regressions.
8. Corrected explicit missing-root provenance classification and added coverage. Removed project-wide warning suppression from the real-world example and notebook.
9. Repaired notebook source selection, optional Optuna preflight, invalid MathText escape, train-only preprocessing, silent synthetic-data fallback, and fixed-name artifact writes. The notebook runner now isolates OpenML cache and output files in a temporary directory.

## Verification evidence

Environment: Windows PowerShell; Python 3.14.7; scikit-learn 1.9.1; NumPy 2.5.5; SciPy 1.18.1; pandas 3.1.1; rustc 1.100.1; Cargo 1.100.1.

Commands run on the current worktree:

| Command | Result |
|---|---|
| `python -m pytest -q tests/unit/test_v7_estimator_contracts.py tests/unit/test_amde3_discovery.py` | PASS — 30 passed, 10 subtests passed (before E-Graph regression was added) |
| `python -m pytest -q tests/unit/test_v7_egraph_semantics.py tests/unit/test_v7_estimator_contracts.py tests/unit/test_amde3_discovery.py` | PASS — 31 passed, 12 subtests passed |
| `cargo test --manifest-path rust/Cargo.toml -p amde_algir` | PASS — 9 unit tests; 0 doc tests |
| `cargo test --manifest-path rust/Cargo.toml -p amde_egraph` | PASS — 3 unit tests; 0 doc tests (after float-sensitive rewrite regressions) |
| `cargo fmt --manifest-path rust/Cargo.toml -- --check` | PASS after formatting the previously unformatted E-Graph file |
| `python -m pytest -q tests/unit/test_v7_egraph_semantics.py` | PASS — 2 passed, 5 subtests passed |
| `python -m pytest -q tests/unit/test_v6_foundation.py -k egraph` | PASS — 3 passed, 21 deselected |
| `python -m pytest -q tests/unit/test_provenance_integrity.py` | PASS — 9 passed |
| Notebook JSON plus Python code-cell compile with `SyntaxWarning` treated as error | PASS — 25 cells parsed; 11 code cells compiled. `nbformat` is unavailable in this environment. |
| `python -W error::SyntaxWarning scripts/test_execute_notebook.py` | PASS — 11/11 code cells; Adult OpenML ID 1590/version 2; 2,000 rows (1,200/400/400 split); temp CSV/JSON sidecar hashes verified; no warnings in the final run. Single-seed demo only, not benchmark evidence. |
| Notebook tracked-tree immutability wrapper around the same command | PASS — tracked manifest SHA-256 `65a01d1b52f03b73d0e0274f77ac3a016dfd524026639fec856769b3aac153f2` before and after; no tracked changes or new untracked files. |
| `git diff --check` | PASS |

The first combined E-Graph/foundation run had 24 passes and 2 failures: a test used an unsupported AlgIR variable and an existing test expected the now-removed floating-point `lerp(a, a, w)` fold. Both test issues were corrected; the focused reruns above pass. The first notebook attempt exposed that scikit-learn does not allow both `data_id` and `version`; the code now uses the documented `name`/`version` form and validates returned OpenML ID. Full notebook execution and a tracked-tree immutability check now pass. The broader full-suite/manifest qualification remains incomplete. No wheel/sdist clean-install, full Rust workspace, sanitizer, final-SHA CI, or full support-matrix check has completed.

## Current worktree changes

Uncommitted changes include the 10 recovered in-progress files plus repairs and tests in:

- `rust/crates/amde_algir/src/lib.rs`
- `rust/crates/amde_egraph/src/lib.rs`
- `src/amde/v6/egraph.py` (shared Python fallback used by V7 when the native extension is unavailable)
- `tests/unit/test_amde3_discovery.py`
- `tests/unit/test_v7_estimator_contracts.py`
- `tests/unit/test_v7_egraph_semantics.py`
- `tests/unit/test_v6_foundation.py`
- `tests/unit/test_provenance_integrity.py`
- `notebooks/AMDE_Real_World_Demo.ipynb`
- `scripts/test_execute_notebook.py`
- `src/amde/runtime/provenance.py`
- `src/amde/examples/real_world_demo.py`
- This execution state and the accompanying V7 specification/defect ledger.

Nothing is staged, committed, or pushed. Preserve all unrelated or unexplained files. The current V7 changes in `src/amde/v6/egraph.py` exist only on this V7 branch; the stable V6 branch remains untouched.

## Open defects and blockers

- Python/Rust native JSON E-Graph entrypoints still need a complete malformed-graph boundary audit.
- E-Graph rewrite audit has found and removed three unsound rules; remaining rules still need a complete adversarial review, including signed-zero and type-boundary cases.
- ACR `memory_limit_mb` is reported but not enforced by `dispatch`; document it as advisory or implement actual enforcement before describing it as a hard limit.
- Explicit nonexistent provenance roots now classify as unknown; broader archive, unrelated-parent, and installed-wheel modes need full verification.
- Notebook now pins Adult OpenML ID 1590/version 2, fits preprocessing on training rows only, fails instead of substituting synthetic data, and writes outputs to unique temp folders. The final local run and tracked-tree immutability check pass. Colab still uses the remote development branch until an exact verified commit is available.
- Global warning suppression has been removed; the full notebook run produced no warnings. The standalone example still needs execution and warning classification.
- Python 3.13/3.14 are advertised but absent from the current CI matrices; freeze support only after qualification.
- The full V6-F01–F12 disposition and V7-F01–F08 recovery are incomplete.
- Required packaging, qualification, release, known-limitations, architecture, artifact-manifest, improvement-backlog, and final-roadmap documents remain to be completed.
- Existing Alpha acceptance criteria are PENDING and refer to historical evidence. Required platforms and exact-SHA checks remain unpassed.

## Running work

- No command session or test process is currently running.
- Read-only subagent investigations have completed; no subagent edited the repository.

## Next deterministic action

Continue with raw native JSON and bytecode validation, resolve ACR resource-limit semantics, run Guardian/evidence isolation checks, finish dependency/version/docs work, and update the acceptance matrix from exact results. Recheck the complete worktree before any commit or push.
