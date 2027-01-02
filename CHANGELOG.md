## 8.0.2 — 2026-12-31 (Release Candidate Prepared — Not Yet Published on PyPI)

> **Status:** Source prepared and versioned at `8.0.2` on `main` (includes PR #80 `TD-001..TD-005`, PR #81 optional local-first ACTN, and ACTN rerun-budget alignment). **Not yet tagged (`v8.0.2`) or published on PyPI** — live PyPI latest remains `amde-automl==8.0.1` until owner publication approval. See [`docs/releases/AMDE_V8_0_2_RELEASE_NOTES.md`](docs/releases/AMDE_V8_0_2_RELEASE_NOTES.md).

- **CLI entry point (`TD-001`):** Added `src/amde_v8/__main__.py` so `python -m amde_v8` matches `amde-v8` (`--help`, `info`, exit code `2` on invalid arguments, `heavy_ml_loaded=False`).
- **Native ROC AUC reporting (`TD-002`):** Added `test_metrics["roc_auc"]` to `AdaptiveDiscoveryEngine.discover_tabular()` classification reports (binary, multiclass OvR macro, explicit `None` when test fold lacks ≥2 classes; omitted on regression).
- **Regression MLP stability (`TD-003`):** Wrapped `MLPRegressor` in `TransformedTargetRegressor(StandardScaler())` inside `StandardEvaluationPipeline` (fixes unscaled `sgd_momentum lr=0.01` non-finite failures) and unwrapped `regressor_` for `n_iter_` / `max_iter` / parameter-count diagnostics.
- **Metadata & docs (`TD-004`, `TD-005`):** Synchronized `src/amde_v8/profiles.py` optional-dependency metadata with `pyproject.toml`; clarified `PlattCalibrator` docstring to match its logit/probability contract.
- **Optional local-first ACTN (`amde_actn` `0.1.0`, PR #81 + budget fix):** Added optional `actn = []` extra and `amde-actn` CLI (`python -m amde_actn`) for local offline Quick Test (`8` checks), `7` deterministic synthetic benchmark suites (`benchmark_suite_version = "1.0.0"`, `CC0-1.0` in-memory — not external AMLB/TabArena validation), JSON report schema `v1.0.0` (with duplicate `task_id` quarantine and safe ancestor symlink checks), privacy sanitization & explicit opt-in local export (`--preview`, `--confirm-local-export`), independent `verify-rerun` verification, static browser inspector (`web/actn.html`, basic structure check only), and EN/VI guides. No account registration, no automatic upload, no deployed coordinator, no arbitrary remote code execution, and no distributed training.
- **ACTN rerun-budget alignment & completeness guard:** Persisted `reproducibility_metadata.time_budget_s` in generated reports (optional in schema `v1.0.0` for legacy compatibility), updated `report verify-rerun` to default `--time-budget-s` to `None` so it automatically inherits the report's recorded budget (falling back to `DEFAULT_QUICK_TEST_BUDGET_S = 12.0s` for legacy `quick_test` reports and `DEFAULT_TASK_TIME_BUDGET_S = 10.0s` otherwise while preserving explicit user overrides), recorded `time_budget_s` in `export-repro`, and refused `REPRODUCED` whenever either claimed or rerun execution is incomplete (`PARTIAL_BUDGET_EXHAUSTED` / `INCOMPLETE`).
- **Test portability & cross-platform CI (internal):** Added `tests/_symlink_support.py` (mandatory on POSIX, capability-aware on Windows), split 12 non-V7.1.1 symlink assertions (leaving V7.1.1-locked `tests/unit/test_v7_1_1_challenger_regressions.py` untouched), guarded `tests/test_v8_neural_providers.py` against legacy `torchvision<0.16`, split torch-only AIM G-22 corpus check, and added `.github/workflows/v8-0-2-cross-platform.yml` (`ubuntu-latest` `3.10`/`3.12`/`3.14`, `macos-latest` `3.12`, `windows-latest` `3.12`; `0` symlink skips).
- **Compatibility & disclosures:** Preserves `amde.__version__ == "7.1.1"`, stdlib-first `dependencies = []`, AMDE Core independence from ACTN, and V7.1.1 root `SHA256SUMS.txt` byte-for-byte. `medical_validity_status: NOT_ESTABLISHED`; `VOI: INSUFFICIENT_EVIDENCE_UNCALIBRATED`.

## 8.0.1 — 2026-12-29 (Published on GitHub Releases `v8.0.1`, TestPyPI & Production PyPI `2026-12-30`)

> **Status:** **LIVE on [PyPI](https://pypi.org/project/amde-automl/8.0.1/)** (run [`52724228774`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52724228774), PEP 740 attested), [TestPyPI](https://test.pypi.org/project/amde-automl/8.0.1/) (run [`52722783458`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52722783458)), and [`releases/tag/v8.0.1`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v8.0.1) (`20` assets, run `52457935997`, wheel SHA-256 `53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501`, `KEYLESS_SIGSTORE_OIDC_VERIFIED` `5/5`, unsigned Git tag). See [`docs/product/RELEASE_STATUS.md`](docs/product/RELEASE_STATUS.md), [`docs/security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md`](docs/security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md), and [`docs/releases/AMDE_V8_0_1_RELEASE_NOTES.md`](docs/releases/AMDE_V8_0_1_RELEASE_NOTES.md).

- **Core & Reliability (`PATCH_FIX`):** Imported missing `EvaluationError` in `AMDE4Engine.evaluate_sealed_holdout()`, added `OSError` pipe guards on worker `recv()` / dead-worker `poll()` reads, added canonical-hash tie-breaking in `EliteArchive` and `ParetoArchive`, added `verification_source` to `AimUltraGaAdapter`, and added `tests/unit/test_v801_hardening.py` (including fixed-budget `n_jobs=1,2` repeatability and `EGADAController` duration-jitter regression documenting `V8.1.0` work).
- **Packaging (`PATCH_PACKAGING`):** Wrapped `_build_portable_c_shared_lib()` in `setup.py` `OptionalBuildExt.run()` for compiler-less Windows fallback; aligned `src/amde_v8/profiles.py` to `amde-automl` / `[v8-classic]`, `[v8-aim]`, `[v8-full]` and transitive `scipy`; updated `domain_manifest.json` compatibility floors to `>=8.0.0`; bumped root `pyproject.toml` and `amde_v8.__version__` to `8.0.1` (`amde.__version__` preserved at `7.1.1`); fixed stale `Documentation` URL in `pyproject.toml`.
- **Security & Supply Chain (`PATCH_SECURITY`):** Eliminated TOCTOU in `validate_onnx_artifact_safe()` using a single `O_NOFOLLOW` fd + `onnx.load_model_from_string()`; upgraded `scripts/security_supply_chain_audit.py` with clean CycloneDX 1.5 SBOM generation (`metadata.tools`, root wheel SHA-256 `hashes`, `dependencies` graph, `--exclude-build-tools`, opt-in `--include-cargo-lock`) and live `--pip-audit-json`/`--cargo-audit-json` gating; added SHA-pinned `.github/workflows/release-v8.yml` covering all release assets.
- **Documentation (`DOCUMENTATION`):** Rewrote `README.md` with V7.1.1/V7.5/V8 comparison, architecture diagram, live `39`-capability status table, prominent post-audit Track-A summary, and separate head-to-head scorecard; updated `docs/GETTING_STARTED_V8.md` and `docs/releases/REPOSITORY_LAYOUT_AND_ARCHIVE_INDEX.md` with verified in-repo ZIP hashes.

## Unreleased — AMDE V7.5 / AIM ULTRA Integration Candidate (`amde/v7.5-foundation`, Draft PR #44)

> **Status:** `SOFTWARE_READY=YES`, `QUAL003_HOST_REPLAY_VERIFIED=YES`, `QUAL003_VERIFIED=YES`, `QUAL003_EXTERNAL_OPERATOR_RECEIPT=VALID` (receipt `b094f147...`, `clears_full_q10=true`), `AIM_ULTRA_GO=YES` (GitHub GA tag `aim-ultra-ga-20261224`, `make_latest=false`; `v7.1.1` remains Latest stable; PR `#44` remains unmerged; PyPI not published; separate V7.5 greenfield workstream not declared complete). Package distribution version intentionally remains `7.1.1`.

- **AIM ULTRA subsystem & core independence:** CPU-first offline core with `WalEventLedger`, `ResourceControllerV2`, `IndependentVerificationAuthority`, compositional DSE/Challenger/World-Model/Portfolio tracks, and provider-neutral AMF; dedicated SLM permanently removed (`DEPRECATED_BY_PRODUCT_DECISION`, isolated in `research/slm_deprecated/` with `8/8` verified SHA-256 hashes).
- **Startup & retrieval optimizations:** Lazy CLI imports (`cli_import` `3,662.79 -> 382.01 ms`, RSS `122.96 -> 27.07 MiB`) and vectorized BLAS matvec + top-k serialization (`41.24 -> 5.22 ms` median, bit-identical top-5).
- **Dual-anchor PR-merge-aware provenance & CI:** Added `scripts/aim_ultra/verify_v7_5_provenance.py` (`branch`, `pr-merge`, `post-merge`, `release-tag` modes) preserving immutable `v7.1.1` root manifest (`aedc09d1...`) alongside `origin/release-amde-automl` target anchor (`808a3e84...`); exact-path `compileall` exception + `PyCF_ALLOW_TOP_LEVEL_AWAIT` + pinned SHA-256 gate for the 3 frozen Antigravity `run_workflow` scripts under `scripts/quota_ops/workflows/`; strict RFC 8259 `QUAL-003` receipt validator (`validate_qual003_receipt.py`) and cloud-VM host replay workflow.
- **Release safety:** `publish-pypi.yml` requires explicit `publish_to_pypi: true` opt-in on `workflow_dispatch` (default build/test only) and never triggers on `v7.*`/`v8.*`/`aim-ultra*` tags; `release-candidate-gate.cjs` adds `v7.5` policy requiring AIM ULTRA workflows and `qual003ExternalVerified === true` without weakening `v7.1.1`.

## 7.1.0 — 2026-12-14 (Stable Release)

### Runtime Reliability, Scientific Integrity & Stable Packaging
- **Guardian & Manager Hard-Deadline Enforcement (`src/amde/runtime/amde2.py`, `tests/unit/test_amde2_runtime.py`):** Recalculates remaining monotonic deadline time after synchronous monitoring and state-writing operations across Guardian (adopted-Manager and child-Manager branches) and `AMDE2Manager.run()`, preventing expired boundaries from sleeping through a default 2-second interval. Preserves cooperative `STOP` handling, Manager shutdown grace periods, lock release, Job Object cleanup, descendant reaping, and original SLAs (`<= 1.0s` trigger, `<= 2.0s` termination, `<= 3.0s` integration overshoot / `<= 2.0s` acceptance closure).
- **Fault-Path Backoff & Rate-Limited Logging (`src/amde/runtime/amde2.py`):** Replaced zero-sleep busy retries on expired-deadline monitoring/handler exceptions with bounded monotonic backoff (`0.05s`..`0.50s`, reset on recovery) and initial retry log suppression to prevent CPU/fsync/log storms during transient or persistent faults.
- **Windows Path C & SQLite Cleanup (`tests/integration/test_final_acceptance_closure.py`):** Fixed Windows launcher vs interpreter child PID resolution for Path C supervision verification and closed SQLite cursors prior to temporary directory removal while retaining full post-kill WAL integrity checks.
- **OOD Learning-Rate Leakage Fix (`src/amde/v7/discovery.py`, `scripts/v7/run_v7_benchmarks.py`, `scripts/v7/run_v7_omega_confirmatory.py`, `src/amde/arena/championships/discovery.py`):** Freezes `frozen_lr` from validation (`validation_best_lr`, or discovery `best_eval["best_lr"]` when validation tasks are omitted) and enforces `fixed_lr=frozen_lr` on sealed/confirmatory OOD evaluation for all methods and all 9 human reference baselines across both Python and Rust evaluation paths. Generates `reports/v7/omega_confirmatory_v2_frozen_lr.json` superseding `omega_confirmatory_v1.json`, and tags Arena Protocol 1.0.0 with `ood_lr_protocol = "legacy_arena_v1_grid_sweep"`.
- **Manager & Guardian Fail-Closed Hardening (`src/amde/runtime/amde2.py`):** Made `AMDE2Manager._begin_shutdown()` failure-atomic with rollback and bounded escalation, added explicit hard-deadline worker termination retries checking `success=False`/live PIDs before `"stopped"`, and synchronized `Guardian` `needs_attention` persistence with identity-verified PID resolution.
- **7.1.0 Stable Conversion & Documentation (`pyproject.toml`, `rust/crates/amde_py/pyproject.toml`, `README.md`, `rust/crates/amde_py/README.md`, `docs/GETTING_STARTED_VI.md`, `docs/CITATION.cff`, `docs/releases/AMDE_7.1.0_RELEASE_NOTES.md`):** Updated distribution versions (`amde-automl==7.1.0`, `amde-v7-native==7.1.0`), classifier `Development Status :: 5 - Production/Stable`, PyPI long descriptions, citation metadata, `.github/` CI & candidate-gate workflows, and regenerated `SHA256SUMS.txt`.

## 6.0.0 — 2026-12-09 (Stable Release)

### Engineering & Onboarding
- **Fast Startup & Non-Blocking Hardware Probe (`src/amde/__init__.py`, `src/amde/hardware/profile.py`):** Added PEP 562 lazy root attribute resolution (`>30x` faster cold `import amde`) and process-cached `nvidia-smi` fast-path GPU probing (`>20x` faster cold `HardwareProfile.detect()`), eliminating unnecessary `4.15s` Windows / `2.83s` Linux cold `torch` imports during short CPU fits.
- **Release Workflow Fix (`.github/workflows/publish-pypi.yml`):** Added `[arena]` (`PyYAML`) extra to PyPI release workflow test installation so Arena unit suites pass during tagged releases.
- **Budget & Regression Fixes (`src/amde/wrapper.py`, `tests/unit/test_v5_1_1_ci_repair.py`):** Telescoping phase boundaries in `AMDEClassifier.fit()` including `engine_.close()` finalization, plus zero-convergence-warning conditioning in controlled stacking activation tests.
- **Documentation & Quickstart:** Added unified 10-second `examples/quickstart.py`, `docs/GETTING_STARTED.md`, `docs/GETTING_STARTED_VI.md`, `docs/ARCHITECTURE.md`, `docs/FAQ.md`, `CONTRIBUTING.md`, updated `docs/INSTALLATION.md` / `docs/USER_GUIDE.md` / `README.md`, and audit reports under `docs/launch/`.

### Championship Arena (`amde-arena`, Protocol 1.0.0)
- Implemented 3 separated championships (AutoML, Discovery, Novelty & Generalization) with CLI entrypoint `amde-arena`, offline hardened container runner specification, YAML/JSON submission validator, and static leaderboard export.
- Executed official offline Docker qualification V1 (`48036091355`), forensic V2 repair (`48052375157` — strict category separation, task-clustered Holm statistics, stateful continuous compute execution, fresh unseen referee OOD suite), and V2.1 Novelty verification-semantics erratum (`48059725331`), preserving all V1/V2/V2.1 bundles immutably under `results/arena/official/`.

## 6.0.0b1 — 2026-12-07 (Public Beta / TestPyPI `testpypi-v6.0.0b1`)

- **SE-QDM Symbolic Method Discovery (`amde.v6`, `amde-v6`):** Added typed stateful `AlgIR` DSL, congruence-closure `EGraph`, 3-trajectory `BehavioralProbe`, 4D `BehavioralMAPElites`, wake-sleep `MotifLibrary`, `ControlledMetaDiscovery` rollback gate, portable C99 kernel compilation, and adaptive hardware planner (`src/amde/v6/hardware.py`, `planner.py`).
- **Cloudflare Pages Static PWA (`web/`):** Added zero-cost static PWA for Campaign 2 results, safe explorer, and Arena standings.

## 5.0.0 – 5.1.x — 2026-11-08 to 2026-11-22 (Stable Tabular AutoML & Windows Hardening)

- **AMDE v5 Super Learner:** Added `AMDEClassifier`, `DynamicStackingEnsemble` (Top-K diverse Pareto candidates + L2 meta-learner), duplicate-aware train/val split, LightGBM/XGBoost/CatBoost integration, and published `amde-automl==5.0.0` and `5.0.1` on PyPI.
- **v5.1.1 Reliability Recovery:** Hardened `amde2.py` Windows Task Scheduler `/Query` + `/Run`, startup timeout guardian cleanup, and cross-platform CI across Python 3.10–3.14.

## 4.0.2 — 2026-11-04

### Core Library Correctness & Hardening (P0 Closure)
- **Model Space Rectification:** Renamed model family genome from `kernel_ridge` to `kernel_svc` across `SearchSpace`, `StandardEvaluationPipeline`, and `TPEStrategy`, mapping accurately to `sklearn.svm.SVC(C=1/alpha)` for multi-class classification. Preserved `kernel_ridge` as a backwards-compatible alias emitting a `DeprecationWarning`.
- **Search-Space Phenotype Consistency:** Ensured all active genes in `Candidate` genomes (including MLP hidden layer widths, activations, learning rates, and optimizers) directly dictate pipeline construction, while enforcing strict rejection of unsupported genes (such as dropout); added exhaustive regression tests in `tests/unit/test_model_space_kernel_svc.py`.
- **TPE Feedback History Accumulation:** Fixed `TPEStrategy.record_feedback()` to properly update the empirical observation history, ensuring subsequent candidate proposals mathematically depend on previous evaluations.
- **Ledger Tamper Evidency Hardening:** Upgraded SQLite WAL `EventLedger` block hashing to incorporate `experiment_id` and previous event block hashes; implemented full-chain verification with adversarial tamper-detection tests.
- **Pareto Archive Non-Dominated Solutions:** Hardened `ParetoArchive` to preserve exact non-dominated frontiers across validation loss, latency, and peak memory, and implemented out-of-bounds candidate detection for bounding reference points.
- **Cross-Platform CI & Windows Hardening:** Resolved Windows `PermissionError` and file-contention race conditions in state recovery polling loops; verified CI matrix across Ubuntu Linux and Windows on Python 3.10 through 3.14.

### Benchmark & Demonstration Qualification
- **Controlled Repeated Latency Protocol:** Replaced single-batch validation inference timing with a controlled repeated measurement protocol (`scripts/measure_controlled_latency.py`) utilizing monotonic `time.perf_counter`, 10 warm-up cycles, 30 repetitions, and independent profiling for single-sample ($B=1$), fixed batch ($B=100$), and validation batch ($B=360$).
- **Single-vs-Batch Latency Empirical Disclosure:** Documented that single-sample inference ($B=1$, median $\approx 0.32$ ms) is $67\times$ to $191\times$ slower per sample than batch inference ($B=100$, median $\approx 0.24$–$1.64$ ms per 100 samples) due to framework dispatch overhead; demonstrated that dividing batch latency by $N$ is invalid.
- **Pareto Hypervolume Recalculation & Reference Point Audit:** Audited bounding reference point validity; demonstrated that thresholds $r_{\text{lat}} \in \{5, 10, 20\}$ ms are mathematically invalid for the full search space because candidate latencies reach up to $20.001$ ms per 100 samples. Pre-specified $r = (0.0\text{ loss}, 50.0\text{ ms})$ as the valid bounding reference point.
- **Statistical Significance Audit:** Verified that exact sign-flip permutation Wilcoxon signed-rank tests show no statistically significant difference in accuracy between AMDE 4.0 and Random Search (adjusted $p=1.0000$), Optuna (adjusted $p=1.0000$), or Native TPE (adjusted $p=0.1875$); added regression test suite in `tests/unit/test_amde4_benchmark_stats.py`.
- **Candidate Deduplication Disaggregated Accounting:** Clarified 7-part disaggregated accounting across proposals, duplicates, rejections, and fits; disclosed that AMDE avoided redundant model fitting compared to Native TPE (48.7% duplicates), but did not save compute relative to Optuna or Random Search.
- **Reproducible Interactive Demonstration:** Created `notebooks/AMDE_Real_World_Demo.ipynb` and headless execution verification runner `scripts/test_execute_notebook.py`.

## 4.0.1 — 2026-11-02

### AMDE 4.0 Research Distribution
- Complete architectural reconstruction decoupling search spaces, isolated pipelines, Pareto archives, sealed holdout tests, and SQLite WAL event ledgers.
- Discounted Thompson Sampling (EGADA) meta-controller portfolio managing exploration across Random Search, Bayesian TPE, Evolutionary, and Local Refinement strategies.
- Cryptographic sealed holdout token gating (`create_sealed_holdout`).
- Cross-platform release packaging and SHA-256 manifest verification.

## 2.0.1 — 2026-10-31

### Reliability & Fault Tolerance Overhaul
- Hardened all file operations against Windows NTFS transient lock collisions (`WinError 5` / `WinError 32`) via `robust_replace` with exponential backoff and randomized jitter across locks, heartbeats, states, checkpoints, and log rotations.
- Integrated persistent cooperative deadline governor (`--duration-hours`, `deadline_utc`) into `plan.json` and `state.json`, eliminating fragile reliance on external detached shell sleep commands.
- Introduced configurable execution modes (`--mode {hybrid, classical, quantum}`).
- Added worker startup deadline guard (180s timeout) to detect and recover from hangs occurring before initial heartbeat emission.
- Fixed worker restart scheduling clock mismatch: converted `next_start_at` to use `time.monotonic()` instead of wall-clock `time.time()`.
- Separated startup failure classification from in-flight worker transient failures: exit code 2 in-flight follows the restart budget with backoff rather than causing an immediate campaign shutdown.
- Hardened `verify_campaign` to strictly enforce checkpoint presence for completed rounds.
- Replaced stubbed Windows sleep guard check in `doctor` with active Win32 API invocation (`SetThreadExecutionState`).
- Protected worker heartbeat writers with retry handling to avoid aborting model training during concurrent manager reads.
- Refactored 6-hour test harnesses (`AMDE2_Run_6Hour_Test.ps1`, `AMDE2_Attach_6Hour_Timer.ps1`) for robust directory initialization and cooperative shutdown.

## 2.0.0 — 2026-10-30

### Major runtime redesign
- Add a persistent AMDE 2 campaign manager and detached guardian for open-ended Classical CPU + Quantum CPU/CUDA research workers.
- Introduce immutable, checksummed campaign plans; atomic manager/guardian state; campaign-scoped stop markers; safe stop/resume; orphan-worker recovery; and PID identity validation against PID reuse.
- Add bounded worker retry/backoff and persistent restart budgets; manager watchdog; worker heartbeat watchdog; fail-closed configuration/backend handling; and explicit emergency force-stop.
- Add disk/RAM/VRAM/GPU-temperature monitoring with safe pause policies; Windows system-sleep inhibition while guardian is active; and optional Task Scheduler restart-at-logon integration.
- Add rotating worker logs, SQLite online backups, SHA-256/ZIP/SQLite verification, guarded restore, campaign verification and a runtime doctor.
- Preserve the 1.3.0 search/evaluation/research protocols; this version is a runtime/lifecycle upgrade, not a claim of new ML algorithmic superiority.

### Validation boundary
- New AMDE 2 unit and lifecycle integration tests pass in the Linux development container. Existing 1.3.0 unit tests pass in that container. Selected legacy hybrid lifecycle integration tests pass.
- Native Windows 11 / Python 3.14.7 / Quadro P2000 CUDA, Task Scheduler recovery and multi-day soak behavior remain target-machine qualification tasks. No 24-hour reliability claim is made from short tests.

## 1.3.0 — 2026-10-30

### Added
- Persistent cross-campaign discovery archive with canonical genome identity, append-only sightings and re-evaluated warm starts. Historical scores are not compared across different protocols.
- Hypothesis preregistration registry, family-level evidence evaluation, deterministic ablation plans, strict paired coverage, Holm-Bonferroni correction and normal-approximation power planning.
- Mixed-type external tabular ingestion with training-only median imputation, missing indicators and categorical one-hot encoding with explicit unknown/other buckets.
- Optional scikit-learn Extra Trees, Random Forest and HistGradientBoosting baselines for external tabular evaluation; library version and estimator parameters are protocol-hashed.
- AdaGrad and NAdam candidate optimizers and matching reference/PyTorch implementations and baselines.
- Parallel full-suite runner with separate unit/integration logs and machine-readable combined report.

### Strengthened
- Require at least six independent family clusters for confirmatory hypothesis/ablation inference; underpowered hypotheses are explicitly marked inconclusive.
- Cross-campaign warm starts no longer rank genomes using scores from incomparable protocol manifests.
- Expand and normalize optimizer behavioural descriptor coordinates for the complete optimizer vocabulary.

### Scope and evidence boundary
- The core model search remains bounded linear/small-MLP tabular research. CNN/Transformer/GNN architecture search, physical QPU execution, authenticated dataset provenance and universal generalization proofs are not included.
- Power analysis is a normal approximation and must be revisited with realistic family-level variance and dependence assumptions.
- This release must still pass target-machine Windows CUDA smoke and hybrid qualification; build-container tests do not certify Quadro P2000 throughput or long-duration stability.

## 1.2.2 — 2026-10-30

- Fix CUDA/auto smoke evaluations timing out during isolated PyTorch/CUDA worker startup on Windows.
- Keep explicit CPU smoke at 10-second quick/confirm limits; use bounded 45-second quick and 60-second confirm limits for auto/CUDA smoke.
- Preserve the 120-second overall smoke budget, protocol identity, candidate search space and benchmark semantics.
- Add three regression tests for CPU, CUDA and auto smoke timeout policy.

## 1.2.1 — 2026-10-30

### Fixed
- Fix detached hybrid PID liveness checks on Windows. The previous `os.kill(pid, 0)` probe could call `TerminateProcess` with exit code 0, killing the supervisor during `status` or `stop` checks and leaving worker children orphaned.
- Reuse AMDE's platform-aware `default_pid_alive` implementation: psutil when available, Windows process handles otherwise, and POSIX signal-zero probing only on POSIX.
- Add a regression test asserting that checking a live PID does not terminate the process. The detached hybrid integration test also exercises `start -> status -> stop`.

### Compatibility and qualification
- This is an operational hotfix; the 1.2.0 search grammar, candidate identity, benchmark protocol and experiment configuration semantics are unchanged.
- Existing 1.2.0 campaigns may be inspected with this hotfix, but do not resume a campaign that was interrupted by the defective detached controller until its worker processes, locks and checkpoint state have been inspected.
- Native Windows integration test 10 must pass on the target machine before detached hybrid campaigns are considered qualified.

## 1.2.0 — 2026-10-30

### Added
- DSL v2 with additional bounded operators and canonical AST normalization while retaining DSL v1 parsing.
- Progressively expanding open-ended search strategy, exact canonical-genome deduplication within a run/checkpoint, and diagnostic-only behavior fingerprints.
- Family-clustered generalization audit with bootstrap intervals, paired sign-flip testing, family robustness and provenance gates.
- External CSV benchmark runner with strict numeric validation, duplicate-grouped splits, data hashes, paired frozen-candidate/baseline evaluation and per-family statistical report.
- Detached hybrid control interface (`start`, `status`, `stop`, `logs`) and Windows wrapper.
- Regression integration tests for cooperative `stopped` worker exits and detached hybrid lifecycle.

### Fixed
- Return code for cooperative campaign status `stopped`.
- Supervisor handling of a worker that exits with campaign state `stopped`; it no longer treats the event as a transient failure requiring restart.
- Exact node-budget enforcement in random DSL expression generation.
- Input validation for statistical audit thresholds and external dataset resource caps.

### Compatibility and evidence boundary
- Bump engine/search/data protocol to 1.2.0; use new campaign IDs and preserve old 1.1.1 campaign evidence.
- Mathematical expression grammar is open-ended over finite trees, but each campaign remains explicitly resource bounded. Syntactic normalization is partial; full semantic equivalence is not claimed.
- The external generalization gate needs genuinely independent, preregistered, multi-domain external families. No external benchmark suite is bundled and no universal generalization claim is made.

## 1.1.1 — 2026-10-30

### Fixed
- Explicitly close the SQLite connection read by the campaign seed regression test. `sqlite3.Connection` context-manager exit commits/rolls back but does not close the handle; an open handle prevents `TemporaryDirectory` cleanup on Windows.
- Make `Ledger.close()` idempotent and visible on close failure; close the connection if schema migration fails during initialization.
- Ensure the engine's single-instance lock and log handler cleanup still run if finalization raises.
- Close multiprocessing pipe endpoints when worker startup fails and close any remaining process handles during exceptional batch cleanup.
- Add an explicit regression test that removes a database immediately after closing its `Ledger`.

### Changed
- Add NumPy to the optional `quantum` dependency extra to support PyTorch's NumPy bridge and avoid the missing-NumPy initialization warning.
- Bump package and engine version to 1.1.1. No benchmark, genome, metric, or quantum-circuit schema change is intended.

### Qualification boundary
- Re-ran the full unit suite and each integration case independently in the Linux build environment.
- Native Windows retest remains required to verify the reported `WinError 32` is resolved on the user's exact Python 3.14 / Windows installation. This environment cannot execute Windows file-lock semantics or the Quadro P2000 CUDA runtime.

## 1.1.0 — 2026-10-30

### Added
- Separate PyTorch exact-statevector simulator with bounded statevector memory, H/RY/RZ/CNOT, expectation values and ideal Grover amplitude amplification.
- Variational quantum classifier (VQC) with angle encoding, configurable entanglement, multiple optimizers/schedules, autograd and parameter-shift gradients.
- Quantum fidelity-kernel evaluation with matched CPU MLP and RBF kernel-ridge baselines.
- Quantum research campaign with fresh per-round seeds, SQLite trial ledger, atomic state, report/CSV leaderboard, bounded architecture archive and re-evaluation on new cohorts.
- BFS versus idealized Grover maze query-model demo that separately reports classical oracle construction, query count and simulator runtime and explicitly declines end-to-end speedup claims.
- Hybrid CPU + CUDA supervisor that runs the classical AMDE campaign and quantum-simulation campaign concurrently, with independent logs/ledgers, heartbeat, safe stop propagation, bounded restart/backoff, circuit breaker and child cleanup.
- Quantum doctor, maze demo and Windows launchers.
- Integration tests for a finite quantum campaign and two-worker supervisor start/stop lifecycle.
- Quantum campaign final reports now reflect the persisted terminal state (for example, `round_limit_reached`) rather than the prior transient `running` state.

### Changed
- Engine version is now 1.1.0. The classical genome, benchmark and metric schemas remain versioned independently; do not infer schema changes from the engine version alone.
- Release documentation now distinguishes classical ML, quantum-inspired methods (not implemented as a separate tensor-network engine in this release), exact statevector simulation and physical QPU execution.

### Evidence boundaries
- Quantum simulation is classical CPU/GPU computation over statevectors, not physical quantum execution.
- Grover's query advantage is conditional on a suitable oracle and does not automatically beat graph-aware BFS/A* for mazes. The included maze oracle is table-backed and its precomputation cost is reported separately.
- The QML campaign uses locally generated synthetic tasks. No real-world QML advantage is established.
- Build-container checks do not qualify native Windows CUDA, the Quadro P2000 runtime, unattended watchdog recovery, or 24/7 operation. Target-PC pilot and soak tests remain mandatory.

## 1.0.0 — 2026-10-30

- Expanded classical research task zoo and family-balanced metric v2.
- Added optimizer/schedule/model search-space expansion and multi-round genome warm-start archive.
- Added campaign reports, storage limits, canonical JSON v2 and checkpoint hash corrections.
- Kept holdout and promotion evidence boundaries explicit.

Earlier 0.2.x history is preserved in `reports/archive_0.2.x/`.
