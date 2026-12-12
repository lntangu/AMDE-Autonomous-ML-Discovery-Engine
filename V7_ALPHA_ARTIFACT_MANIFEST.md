# AMDE V7 Alpha Artifact Manifest

Updated: 2026-12-11
Release status: **NOT PUBLISHED**
Alpha status: **NOT QUALIFIED**
Expected distribution version: 7.0.0a1

## Source identity

- Repository: C:\Users\Admin\Downloads\AMDE_Autonomous_ML_Discovery_Engine
- Branch: research/amde-v7-rust-native-acr
- Git HEAD: 0bc8f82b9e56cf6da1106bd4dc205f6810b0b77b
- Historical Python package source snapshot: 220 tracked files copied after the README rewrite; it predates the latest native-runtime source addition.
- The checkout was dirty; this is not a build from HEAD alone or a final committed candidate.
- The V6/V7 comparison and improvement backlog are now tracked as release documentation. They were not included in the historical 220-file package-source snapshot and are not Python package build inputs. The package README itself is current.
- No artifact below is approved for public release.

## Latest local artifacts

All artifacts reside outside the repository at:
C:\Users\Admin\AppData\Local\Temp\amde_v7_alpha_current_rebuild_585083bfb2cb448cbf2f817c0ebc18b1

| Artifact | Size | SHA-256 | Build and install disposition |
|---|---:|---|---|
| amde_automl-7.0.0a1-cp314-cp314-win_amd64.whl | 661,207 bytes | 46179dfd3d0a04e6c5dcb7bfbdbd8ccec27a7ba8cb632e5a5c054e301a27e022 | Built after README rewrite. Twine strict passed. Installed into the dependency-isolated Windows/Python 3.14 site-packages target; pip check passed. Public API, CLI, Rust/PyO3, C99 extension, and portable C99 DLL loaded from the target. |
| amde_automl-7.0.0a1.tar.gz | 575,221 bytes | 651779ce1766396ccd4e26e6d0e899d23e0a273cd7cc56791bfc23125b395922 | Built after README rewrite. Twine strict passed. Clean build isolation succeeded. Installed into a separate site-packages target using an environment with system site packages disabled; pip check passed. Python API, CLI, Rust/PyO3, C99 extension, and portable C99 DLL loaded from the target. |
| amde_v7_native-7.0.0a1-cp310-abi3-win_amd64.whl | 2,378,813 bytes | ce35d0398459ba45df2c24c5d94c1cefed4f169a87245b611256fbacca3d2cd0 | Separate Rust/PyO3 build from the same source snapshot's Rust/Python code. Installed with both Python artifacts. Local Windows x64 only. |

The historical Python wheel contained all 197 Python files in its source snapshot, the CPython C99 extension, and `_algir_core.dll`. The historical sdist contained 197 Python source files, `pyproject.toml`, and Rust/PyO3 source. Current `src/amde` contains 198 Python files; inspection confirmed both listed root artifacts omit `src/amde/_native_runtime.py` and are stale against the current worktree. Twine and prior clean-install checks validate those historical snapshots only. Rebuild from the reviewed candidate SHA.

The latest corrected current-source native-backed unit suite reported 581 passed, 17 skipped (all optional PyTorch), 0 failed, 2 warnings, and 66 subtests on Windows CPython 3.14.7. Rust/PyO3 and C99 loaded; the 198-file source overlay matched the worktree. The complete log and SHA-256 are recorded in `V7_ALPHA_QUALIFICATION_REPORT.md`. It is dirty-source evidence, not installed-wheel or exact-candidate qualification. The prior log did not change during this continuation; no additional full suite was run.

## Preserved qualification logs

- Python build: `evidence/handoff_logs/packaging_build_python_distributions_after_docs.log`; SHA-256 ad9b1ae543b3a744e4d0e2bb19f3c8b3b9a44f97cac183a5c40751b98481c123.
- Twine strict: `evidence/handoff_logs/packaging_twine_check_after_docs.log`; SHA-256 f4c6798cd18df95e87881574c3a890cdba363d1add746d9d62dc838eee271687.
- Wheel install/runtime: `evidence/handoff_logs/packaging_install_wheel_after_docs.log`; SHA-256 308291bd36b023535d6ccf68f34b4d9280a8db5d1c299070b02b006154cabf13.
- Sdist install/runtime: `evidence/handoff_logs/packaging_install_sdist_after_docs.log`; SHA-256 c37d21a1bc706fdefa3ac386d7b3072684114e3685edbd8242435d4d7dbc6619.
- Full dependency-isolated wheel suite: `evidence/handoff_logs/run_full_unit_dependency_isolated_artifacts_final.log`; SHA-256 d5434a4690ee1b31dbf5e762a0cdaf9e6bc5788582c3dec6f97d47f11117c318.
- README quickstart: `evidence/handoff_logs/readme_quickstart_final.log`; SHA-256 fd10cb7feae0fce0e95757fea22cfe618ae737ba82e421be5a54f91eddb5a1e6.
- README CLI checks: `evidence/handoff_logs/readme_cli_examples_final.log`; SHA-256 80479495cbca6d8fd6d925b0160c73ff9b55bbbc545de78daec0cb2f22850f69.

The venvs' pyvenv.cfg files specify include-system-site-packages = false. Their Scripts/python.exe launchers were absent during post-documentation checks. Verification used the base interpreter with -S and only the relevant isolated site-packages inserted; global site-packages were not present on sys.path. For the sdist, build isolation installed declared build requirements before building its wheel. These checks establish isolation from system site-packages but were not performed through the missing venv launcher.

At the earlier checkpoint, the V6/V7 comparison and improvement backlog were untracked and therefore outside the generated inventory. They are now tracked and included. Previous checks identified six and then seven expected documentation mismatches; those were resolved before the current 1,227-entry verification. No other mismatch was reported.

Historical checkpoints passed **1,222/1,222**, then **1,224/1,224** and **1,225/1,225** as tracked inputs were added. After staging the comparison/backlog and updating the final release reports, the dirty-worktree manifest module passed **6/6** and verifier passed **1,227/1,227**. Combined output: `C:\Users\Admin\AppData\Local\Temp\amde_v7_final_manifest_pre_candidate_20261211.log`. Untracked handoff, installer, and SECS files remain outside the tracked-file generator.

## Final-candidate artifacts

**Pending.** After source and documentation changes are finalized, reviewed, and committed:

1. Build Python wheel, sdist, and Rust/PyO3 wheel from the exact candidate commit.
2. Run strict Twine validation and inspect archives.
3. Install wheel and sdist separately in new no-system-site-packages environments.
4. Verify distribution metadata, public API, CLI, Rust/PyO3, C99 extension, portable C99 fallback, pip check, and error behavior.
5. Record exact build SHA, filenames, byte sizes, checksums, commands, environment, and test outputs.
6. Verify SHA256SUMS.txt after changing only reviewed expected entries.

No PyPI upload, GitHub tag, or prerelease has occurred.

## Release workflow follow-up — 2026-12-11

The tracked `SHA256SUMS.txt` inventory contains 1,227 entries and passes after the final release-report edits and individually updated changed-file hashes. The new workflow passed local `actionlint` validation only; no GitHub workflow run or final-candidate distribution has been produced. Historical wheel/sdist hashes above are stale against the current source, are not release artifacts, and do not qualify HEAD `0bc8f82b9e56cf6da1106bd4dc205f6810b0b77b`.
