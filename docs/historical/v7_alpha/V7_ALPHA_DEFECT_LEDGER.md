# CURRENT DEFECT DISPOSITIONS — 2026-12-11

This section is the current source of truth and supersedes older checkpoint tables below. Historical entries are retained to preserve the sequence of findings; do not use their old unresolved states as current status.

## Latest exact-SHA CI dispositions — candidate 14434d6 — 2026-12-11

| Finding | Severity | Current disposition | Evidence and remaining limitation |
|---|---|---|---|
| Manifest CRLF/LF mismatch from the first candidate | P1 release integrity | FIXED AND VERIFIED ON EXACT SHA `14434d6` | `AMDE CI` push and PR runs 48794016396 and 48794024518 passed their manifest gates and all 10 Ubuntu/Windows CPython 3.10–3.14 matrix cells. Push log SHA-256: `30669F00279DF6C3C55CE4C8F946A529A9619B3AB15EDB8EFB8EC2476475DC1A`; PR log: `C82A5966A8B1AAEFF84B62EEE3C4691F3F2E899DABD7822F477D624C031B4328`. |
| Missing pandas in the native CI `--no-deps` test environment | P2 CI correctness | FIXED AND VERIFIED ON EXACT SHA `14434d6` | Linux, Windows, and macOS native-wheel jobs all built and collected V7 tests; Linux proceeded to the adapter-index assertion, while Windows/macOS passed their V7 and V6 C99 suites. |
| Git Bash `link.exe` shadowing MSVC linker | P1 Windows packaging | FIXED AND VERIFIED ON EXACT SHA `14434d6` | Native PyO3 wheels built and native V7/V6 tests passed on Windows for CPython 3.10–3.14. The workflow records and passes the explicit MSVC linker path. |
| GPU benchmark validates adapter absence before a requested index | P2 native API validation | FIXED LOCALLY; NOT FULLY VERIFIED | At `14434d6`, five Linux native-wheel jobs failed the existing regression because `adapter_index=10000` returned `No Vulkan/DX12/Metal wgpu adapters detected on host`. `run_gpu_benchmark` now validates the explicit index against adapter count before the no-adapter fallback; an explicit index on a zero-adapter host returns `adapter_index 10000 is out of range (0 adapters detected)`, while an omitted index retains the truthful no-adapter message. New deterministic Rust regression passed 1/1 locally; native Python test was skipped locally because the extension is not built. Exact-SHA Linux native CI remains required. Full push/PR log hashes: `E78A0EEC5A7A86EFA6E6AD78180157630B550D6CC3835A03DF5142C2B5B1A9EE` and `2A31C4C6288997A614CD359B98DD51C582AA93C13F6ECAC9A213BA9AD2A81DF5`. |

## First exact-SHA candidate CI findings

| Finding | Severity | Current disposition | Evidence and remaining limitation |
|---|---|---|---|
| Cross-platform manifest rows for two Markdown files used mixed local newline bytes | P1 release integrity | FIXED AND VERIFIED ON EXACT SHA `14434d6` | Candidate `2b4c3ca` failed `sha256_manifest` on all Python/OS jobs. The rows now hash canonical Git-blob bytes; exact-SHA `AMDE CI` push and PR runs passed all matrix cells and manifest gates. No wholesale regeneration. |
| V7 native test environment omitted pandas | P2 CI correctness | FIXED AND VERIFIED ON EXACT SHA `14434d6` | Native Linux, Windows, and macOS jobs built wheels and collected the V7 suite. The remaining Linux failure is the adapter-index defect recorded above. |
| Windows PyO3 CI resolved Git Bash `/usr/bin/link` instead of MSVC `link.exe` | P1 Windows packaging | FIXED AND VERIFIED ON EXACT SHA `14434d6` | Windows PyO3 wheel builds and V7 tests passed on Python 3.10–3.14 with Cargo pinned to the MSVC linker path. |

| Finding | Severity | Current disposition | Evidence and remaining limitation |
|---|---|---|---|
| Malformed inherited Git configuration in provenance test | P1 test isolation | FIXED AND VERIFIED | Test now uses an isolated temporary Git repository and clean Git subprocess environment. Targeted provenance 1/1; module 9/9; combined provenance/manifest 13/13. Production reports unavailable provenance when Git metadata or Git execution is unavailable. |
| Manifest test swallowed Git inventory errors as skips | P1 evidence integrity | FIXED AND VERIFIED LOCALLY | `git ls-files` now runs without inherited `GIT_*` overrides, and a nonzero result raises `RuntimeError`; only an absent Git executable is skipped. Malformed-config and nonzero-exit regressions: 2 passed; manifest module: 6 passed; current verifier: 1,227/1,227. Current-candidate CI remains open. |
| Windows LightGBM/OpenMP load order | P1 Windows compatibility | FIXED AND VERIFIED WITH A DISCLOSED LIMITATION | AMDE-first LightGBM load and the sklearn-runtime-first/pre-imported-LightGBM case are covered in fresh subprocesses. The latter now fails closed with `EvaluationError` if AMDE cannot establish safe DLL order. Target module: 3 passed; affected ML modules: 26 passed on local Windows. The broader OS/Python matrix is still unverified. |
| Initial dependency-isolated full-suite failures | P1 qualification harness | FIXED AND VERIFIED | PyYAML was missing from the environment despite the test requiring the arena extra; the C99 child test lacked setuptools/MSVC developer environment. Both targeted tests passed after correcting the environment; subsequent full run passed 576 with 17 optional PyTorch skips. Full initial traces are preserved in \x60evidence/handoff_logs/run_full_unit_tests_dependency_isolated_artifacts_initial.log\x60. |
| Full native-backed unit suite | P1 qualification gate | PASSED ON DIRTY CURRENT SOURCE SNAPSHOT; EXACT CANDIDATE OPEN | Corrected guarded runner: 581 passed, 17 skipped, 0 failed, 2 warnings, 66 subtests on Windows CPython 3.14.7; all skips explicitly optional PyTorch. Rust/PyO3 and C99 loaded and Python source overlay matched 198/198 files. Log SHA-256 `9FFFBCD80D16E66E0764CA0D901CBFBAB7B21B70704F951B798408C21589852C`. Exact-commit CI and cross-platform matrix remain open. The preceding 16-failure run was a temporary launcher defect (missing multiprocessing main guard), not product evidence; its trace hash is `494EFDB6C672840F79054C4CFFC5E65ABF52DB35D1ECCF487469CE85E7387020`. |
| Three old skips caused by incorrect working directory | P2 evidence classification | FIXED AND VERIFIED | Two historical benchmark fixture tests and one manifest test now run from repository root. Benchmark fixture checks and manifest module (4/4) pass. Historical fixture is not V7 performance evidence. |
| Manifest after reviewed working-tree changes | P1 release integrity | FIXED AND VERIFIED LOCALLY; EXACT CANDIDATE OPEN | After the final release-report edits, the manifest module passed 6/6 and the verifier passed 1,227/1,227; combined log is recorded in the execution state. Candidate commit/CI remains open. |
| Wheel/sdist packaging | P1 release gate | HISTORICAL ARTIFACTS STALE AGAINST CURRENT WORKTREE; CANDIDATE BUILD OPEN | Earlier Python wheel/sdist passed Twine, isolated install, CLI, native loading, and pip checks, but both contain 197 Python files and omit current `src/amde/_native_runtime.py` (198 source files now). Rebuild all distributions from the reviewed candidate SHA and repeat clean installs. |
| V7 PyPI workflow would have used the V6 pure-Python/native-disabled pipeline | P1 release integrity | MITIGATED IN WORKING TREE; NOT FULLY VERIFIED | Legacy PyPI workflows now accept V6 tags only. New `publish-v7-alpha.yml` requires passing exact-SHA CI, verifies the source manifest, builds C99 Linux/Windows Python wheels and Rust abi3 wheels plus sdists, smoke-installs the distributions, records hashes, uses OIDC, and prepares a GitHub draft. Local static checks passed; no GitHub run has exercised it. PyPI Trusted Publisher registrations and Pages Preview remain unresolved. |
| Exact-SHA CI and supported platform matrix | P1 release gate | PARTIALLY VERIFIED; NEXT CANDIDATE REQUIRED | At `14434d6`, push and PR AMDE CI passed all 10 Ubuntu/Windows Python 3.10–3.14 cells (598 unit tests and 15/15 integration checks per cell). Native Windows and macOS wheels/tests passed all 10 cells, but native Linux failed the same adapter-index test on all five Python versions. The working-tree fix requires a new commit and exact-SHA native rerun. |
| Native sanitizer or equivalent dynamic memory-safety run | P2 native qualification | UNRESOLVED / NOT RUN | Rust, PyO3, strict C99, FFI boundary, and portable fallback tests pass locally; no sanitizer evidence exists. |
| Persistent evidence immutability | P1 evidence gate | PARTIAL | Notebook run completed 11 code cells and its prior tracked-tree hash was unchanged. Broader protected-evidence snapshot must be rechecked on the final candidate. |
| Current V7 comparative performance evidence | P2 scientific claims | NOT AVAILABLE; NO CLAIM MADE | Historical digits fixtures are AMDE 4.0 data (20 rows, four methods, five seeds). They do not measure the current V7 candidate. README and benchmark report make no superiority claim. |
| V7-F01 through V7-F08 original findings | Unknown | UNDEFINED | Original descriptions were not recovered. Do not infer severity or disposition. |
| V6-F07 dependency compatibility | P1 compatibility | UNRESOLVED | Local tests use Python 3.14.7/current dependency versions; the declared Python/scikit-learn range has not been qualified. |
| Alpha release qualification | Release gate | UNRESOLVED / NO-GO | Exact candidate CI, final artifacts, manifest after docs, evidence immutability, and native sanitizer disposition remain open. |

# QUALIFICATION CONTINUATION DISPOSITIONS — 2026-12-11

This addendum supersedes conflicting emergency-checkpoint dispositions below; it records only new verified evidence and corrections.

| Finding | Severity | Current disposition | Evidence / remaining limitation |
|---|---|---|---|
| Malformed inherited Git config in provenance test | P1 test/environment | FIXED AND VERIFIED | Isolated provenance target 1/1; latest provenance+manifest module run 13/13; production still reports Git metadata unavailable on Git failure. |
| Provenance/acceptance/ledger/state manifest hashes | P1 qualification issue | FIXED AND VERIFIED | Four intentional entries were updated individually; manifest verifier passes 1222/1222. No wholesale regeneration. |
| Full native-backed unit suite | P1 qualification gate | FIXED AND VERIFIED for current local candidate state | 593 passed, 0 failed, 0 skipped, 2 warnings, 78 subtests; native Rust and C99 loaded; 197/197 Python source files match imported package copy. |
| Benchmark fixture emptiness claim | P2 evidence classification | CORRECTED | Canonical files are non-empty, checksum-backed, and contain 20 rows for 4 methods × 5 seeds. They are historical AMDE 4.0 digits evidence, not exact-HEAD V7 performance evidence. |
| Current V7 comparative benchmark | P1 scientific/release claim gate | UNRESOLVED | No benchmark run tied to current V7 candidate SHA; existing V7 benchmark report appropriately makes no performance superiority claim. |
| Root wheel/sdist freshness | P1 packaging gate | UNRESOLVED | Prior artifacts contain stale behavioral_fingerprint.py compared with current source; rebuild and clean-install required. |
| Exact-SHA cross-platform CI | P1 release gate | NOT VERIFIED | Local Windows evidence does not prove Linux/macOS and supported Python matrix. |
| Native sanitizer gate | P2 | NOT TESTED / DEFERRED | No sanitizer instrumentation evidence. |
| V7-F01 through V7-F08 original meanings | Unknown | UNDEFINED | Definitions not recovered; do not infer. |
| Alpha qualification | Release gate | UNRESOLVED / NO-GO | Packaging, platform matrix, exact-candidate benchmark claim policy, and remaining acceptance gates are open. |

---

# EMERGENCY DEFECT DISPOSITION ADDENDUM — 2026-12-11

Evidence-only checkpoint; no fresh defect audit or test run.

| Finding | Severity | Disposition | Evidence and remaining work |
|---|---|---|---|
| Malformed inherited Git config in provenance subprocess | P1 test/environment | FIXED AND VERIFIED for isolated test | Parent had injected Git config variables with malformed indexed values; isolated target 1/1 and module 9/9 passed. Production reports metadata unavailable on Git failure. |
| Provenance file manifest mismatch | P1 release blocker | UNRESOLVED | Latest full suite had two manifest failures. Expected d205f902...; current file digest 241ebacd.... Review and resolve; no blind regeneration. |
| Empty benchmark seed fixtures | P2 evidence blocker | UNRESOLVED | Root-level tests pass using empty CSV and {} JSON; no benchmark evidence. |
| Wheel/sdist stale against source | P1 release blocker | FIXED BUT NOT FULLY VERIFIED; current artifacts stale | Prior clean install passed, but root artifacts contain older behavioral_fingerprint.py. Rebuild and clean-install after source freeze. |
| Exact-SHA cross-platform CI | P1 release gate | NOT VERIFIED | Windows-local evidence does not prove required platform matrix. |
| Native sanitizer gate | P2 | DEFERRED / NOT TESTED | No sanitizer evidence recorded. |
| V7-F01 through V7-F08 original meanings | Unknown | UNDEFINED | Do not infer unrecovered descriptions. |
| Alpha qualification | Release gate | UNRESOLVED / NO-GO | Latest suite failed; manifest, packaging, benchmark and platform gates remain. |

Existing ledger retained below. Do not infer additional findings from this checkpoint.
---

# AMDE V7 Alpha Defect Ledger

Updated: 2026-12-11 09:52 Asia/Saigon<br>
Qualification status: **OPEN — release candidate not qualified**

Disposition terms follow the engineering directive. `FIXED AND VERIFIED` applies only to the stated regression and commands, not to broader Alpha qualification.

## Current V7 findings

| ID | Severity | Component | Root cause / evidence | Disposition and verification | Remaining limitation |
|---|---|---|---|---|---|
| V7-A-001 | P1 | Rust native task execution | `NativeTaskSpec::validate()` allowed arbitrary step counts; rollout allocates `steps + 1` history and iterates synchronously. | FIXED AND VERIFIED: reject zero and >1,000,000 steps; `cargo test --manifest-path rust/Cargo.toml -p amde_algir` (9 passed). | The step ceiling is not yet a complete dimension-weighted compute-budget model. |
| V7-A-002 | P1 | AlgIR Rust compiler / PyO3 boundary | `compile_ir_node()` previously accepted malformed arity and trusted declared node type, allowing missing args to read register 0. | FIXED AND VERIFIED for `CompiledProgram::from_ir_program`: recursive arity/type/shape bounds and tests; native crate suite 9 passed. | Audit raw E-Graph JSON endpoints and bytecode validation separately. |
| V7-A-003 | P1 | Rust and Python E-Graph | Constant quantization to 12 decimal places and `1e-12` identity predicates could merge semantically distinct constants. | FIXED AND VERIFIED for near-zero/near-one cases: Python E-Graph tests 2 passed + 5 subtests; Rust E-Graph crate 3 passed. | Raw invalid-graph rejection remains under review. |
| V7-A-004 | P1 | Classifier/regressor finalization | Recovered dirty edits invoked undefined `_finalize_convergence_diagnostics()` before closing the engine. | FIXED AND VERIFIED with completed-fit regression for both estimators; focused Python suites passed. | Broader fit paths, fallbacks, warnings, serialization, and full suites remain unqualified. |
| V7-A-005 | P1 | Multi-fidelity MLP evaluation | Recovered dirty edit called `.fit()` while `trained_model` was still `None`; MLP candidates always failed. | FIXED AND VERIFIED: instantiate classifier/regressor before fit; MLP evaluator regression passes. | Other model-family diagnostics and actual memory telemetry need audit. |
| V7-A-006 | P1 | Tabular preprocessing schema | Transform aligned fit-time columns but silently discarded extra columns. | FIXED AND VERIFIED: reject extras; focused contract tests pass. | Duplicate labels, DataFrame/array transitions, serialization, and high-cardinality cases need broader coverage. |
| V7-A-007 | P1 | sklearn parameter aliases | In-progress constructor edits stopped preserving the legacy fallback for `time_budget_s` and `random_state`; existing focused test failed. | FIXED AND VERIFIED: constructor compatibility restored while retaining `clone()` contract; focused suite passes. | Supported sklearn version matrix is incomplete. |
| V7-A-008 | P1 | Native IR canonicalization | Native JSON E-Graph entrypoints parse `AlgIRProgramJson`; malformed arity/type and unbounded request limits could reach canonicalization. | FIXED AND VERIFIED: Rust program/limit validators and PyO3 regressions reject malformed arity, `max_iters=65`, and `max_eclasses=4097`; Rust tests and actual-extension test pass. | Other malformed payload combinations and sanitizer coverage remain open. |
| V7-A-009 | P2 | ACR resource accounting | `memory_limit_mb` is copied into `AcrDecision`; dispatch does not enforce actual memory usage. | DEFERRED WITH JUSTIFICATION: API/CLI/help label the value advisory, and dispatch reports `memory_limit_enforced: false`. | Do not use it as a hard cap; enforcement requires a separate process-memory policy and platform review. |
| V7-A-010 | P2 | Environment provenance | Explicit non-Git paths could be classified as `source_archive` without verifying the path or archive markers. | FIXED AND VERIFIED for nonexistent explicit roots: `python -m pytest -q tests/unit/test_provenance_integrity.py` (9 passed). | Existing empty directories, unrelated parents, and installed-wheel modes need broader checks. |
| V7-A-011 | P2 | Notebook reproducibility | Notebook had an invalid `\D` escape, optional Optuna had no local install instruction, and Colab used absent `release-amde-final`. | FIXED AND VERIFIED for local execution: 11/11 cells pass under `-W error::SyntaxWarning`; local `.[benchmark]` preflight is documented; OpenML Adult ID 1590/version 2 is pinned. | Colab still needs exact-SHA pinning after a verified commit is pushed; hosted execution is unverified. |
| V7-A-012 | P2 | Warning hygiene | `real_world_demo.py` suppressed every warning; the notebook suppressed convergence, user, and runtime warnings. | FIXED AND VERIFIED for the notebook run: removed broad filters; test run is warning-free with headless plot closure. | Standalone example execution and warning classification remain pending. |
| V7-A-013 | P1 | Platform support | Metadata advertises Python 3.10–3.14; actual compatibility is environment-dependent. | PARTIAL: both workflows now include Python 3.10–3.14, but current-SHA jobs have not yet run. | Local Python 3.14 Windows tests do not qualify all 15 OS/Python combinations. |
| V7-A-014 | P1 | Python/Rust E-Graph semantics | Reassociation changes finite-precision results; `sqrt_abs(square(x))` ignored clipping; `lerp(x, x, w)` can round differently from `x`. | FIXED AND VERIFIED: removed unsafe grouping, clipping, and same-value `lerp` rewrites in both engines; focused Python/V6 and Rust tests pass. | Differential testing beyond covered inputs and supported-platform runs remain open. |
| V7-A-017 | P1 | Python/Rust E-Graph signed-zero and IEEE semantics | `+0` and `-0` constants shared canonical identity, and rewrites for `x + 0`, `x * 0`, `x - x`, `0 - x`, and `lerp` endpoints could change signed-zero or infinity/NaN results. | FIXED AND VERIFIED: preserve signed-zero constants through IR serialization/evaluation and remove unsafe identities in both engines; Python/V6, Rust, and rebuilt PyO3 regressions cover these edges. | Broader randomized differential and sanitizer coverage remain open. |
| V7-A-015 | P1 | Notebook holdout integrity | Imputation and one-hot encoding were fitted on the full 2,000-row sample before train/validation/test partitioning, leaking holdout feature information; download failure silently changed the dataset to synthetic data. | FIXED AND VERIFIED in the executed notebook: split first, fit `ColumnTransformer` only on training rows, and fail closed on download errors; OpenML source is pinned to ID 1590/version 2. | The single-seed demo is not benchmark evidence; broader leakage paths remain under review. |
| V7-A-016 | P2 | Notebook artifact isolation | Notebook wrote fixed artifact names into the current working directory, allowing overwrites and tracked-tree pollution. | FIXED AND VERIFIED: unique temp output/cache directories; notebook run and before/after tracked-tree SHA-256 check pass with no file changes. | Colab artifact download workflow needs a final UX check. |

## V6 regression findings

| ID | Classification | Current disposition | Evidence / remaining work |
|---|---|---|---|
| V6-F01 | Optional dependency / notebook | FIXED AND VERIFIED | Notebook documents and preflights `python -m pip install -e ".[benchmark]"`; local notebook run passes with the optional comparator installed. Clean-environment missing-extra path is not separately tested. |
| V6-F02 | Test isolation / evidence integrity | PARTIAL | Notebook outputs and OpenML cache are isolated under a temporary directory; one tracked-tree snapshot before/after completed with identical SHA-256 and no new untracked files. Broader test suite twice-run isolation remains pending. |
| V6-F03 | Reliability / Windows test harness | PARTIAL | Guardian readiness polling and SQLite cleanup changes are present; run current Guardian A/B/C and WAL tests on Windows. |
| V6-F04 | Provenance | FIXED AND VERIFIED | Explicit nonexistent roots now report unknown source origin; provenance integrity tests pass (9). Existing empty-directory/archive modes still need broader review. |
| V6-F05 | Version identity / CI | PARTIAL | Root and V7 package versions, CLI, and workflow matrices align on 7.0.0a1 / Python 3.10–3.14; final artifact metadata and exact-SHA CI remain pending. |
| V6-F06 | ML convergence / warnings | PARTIAL | Fit finalization and constant-feature/statistics guards have focused regressions; full warning classification and supported-version testing remain open. |
| V6-F07 | Dependency compatibility | UNRESOLVED | Current environment is sklearn 1.9.1; declared lower/upper range and semantic parity are not matrix-tested. |
| V6-F08 | Notebook warning | FIXED AND VERIFIED | Replaced the invalid escape with a raw f-string and ran all 11 code cells under `-W error::SyntaxWarning`; no syntax warning occurred. Saved stale outputs were cleared after source changes; the prior notebook blob remains in Git history. |
| V6-F09 | Test implementation | PARTIAL | Read-only AST inspection found no pytest test returning a value; full warning count remains unverified. |
| V6-F10 | Statistical precision | PARTIAL | Paired-statistics guard and zero-variance regression are present; broader cancellation and confidence-interval behavior still needs review. |
| V6-F11 | Degenerate features / imbalance | PARTIAL | Constant-feature handling has code changes; regression suite for constants and skewed labels remains incomplete. |
| V6-F12 | Holdout / leakage | PARTIAL | Duplicate-aware splits and sealed evaluation APIs exist; audit all public paths and verify leakage boundaries. |

## Historical V7 identifiers

The directive references `V7-F01` through `V7-F08`, but their original definitions were not recovered in repository files, current branch history, or the available reports. Each is therefore **UNDEFINED — ORIGINAL FINDING NOT RECOVERED**. No descriptions or outcomes are inferred.

## Qualification-wide open items

- The frozen Phase 0 matrix remains under `docs/v7/`; the active 100-point release matrix is at the repository root. Full suite, clean wheel/sdist install, final manifest, repeated-run immutability, sanitizer, and exact-current-SHA CI evidence remain pending.
- The current exact SHA must be pushed and its required CI results recorded before any Alpha qualification claim.
