# AMDE V7 Alpha Infinity is Public

**Release:** `v7.0.0a1`  
**Published:** 12 December 2026  
**Channel:** Alpha / GitHub pre-release  
**Source commit:** `9340a38d588914171a86f7b437abdaae40192453`

We are publishing **AMDE V7 Alpha Infinity** as an early public evaluation release. V7 extends the existing AMDE codebase with a Rust/PyO3 native runtime, Rust implementations of selected optimizer-representation components, and an Adaptive Compute Runtime (ACR), while retaining the Python tabular AutoML workflow.

This release is intended for developers and researchers who want to inspect the architecture, try the tabular estimator API, test the native package on a supported platform, and provide reproducible feedback.

**V7 Alpha is not a Stable release.** Its APIs and runtime behavior may change. It must not be treated as proof of superior predictive accuracy, faster execution, production readiness, or scientific novelty.

## Release links

- **GitHub release and downloads:** <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v7.0.0a1>
- **Repository:** <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine>
- **V7 merge / implementation PR:** <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/21>
- **Full V6 → V7 comparison:** [`V7_ALPHA_COMPARISON.md`](V7_ALPHA_COMPARISON.md)
- **Vietnamese quickstart:** [`GETTING_STARTED_VI.md`](GETTING_STARTED_VI.md)
- **V7.1 Stable requirements:** [`V7_1_STABLE_PRODUCT_REQUIREMENTS.md`](V7_1_STABLE_PRODUCT_REQUIREMENTS.md)

## What is included

### 1. Tabular AutoML API

The Python package exposes `AMDEClassifier` for classification and `AMDERegressor` for regression. The estimators follow a scikit-learn-style `fit` / `predict` workflow. Users provide their own features and target column, then define a bounded search budget and reproducibility seed.

### 2. Rust/PyO3 native runtime

V7 adds a separately packaged Rust/PyO3 native distribution. The Python bridge retains fallback behavior for supported paths when the native module is absent. The native package is separate from the main `amde-automl` distribution and must match the release version.

### 3. AlgIR and E-Graph implementation paths

V7 adds Rust implementations for selected typed optimizer intermediate-representation and E-Graph operations, alongside the existing Python/C99 lineage. Rewrites are bounded by the implemented runtime semantics; this is not a general theorem prover or unrestricted algebra system.

### 4. Adaptive Compute Runtime

ACR reports runtime capabilities and dispatch decisions across supported CPU paths and optional device discovery. Its fields are diagnostics and routing metadata. In particular, `memory_limit_mb` is advisory and does not impose a hard operating-system memory limit.

### 5. Packaging and release artifacts

The GitHub release contains Python and Rust-native wheels for Windows AMD64 and Linux x86_64 across the published CPython compatibility set, together with source distributions and a SHA-256 inventory. Check the release page for the exact filenames available.

## V6 and V7: what changed?

V7 builds on V6 rather than replacing it. The main architectural changes are the added Rust/PyO3 runtime, Rust AlgIR/E-Graph paths, and Rust ACR diagnostics. The tabular Python workflow continues, and V7 exposes a regression estimator alongside classification.

C99 execution, local experiment ledgers, and several AutoML facilities predate V7. They must not be described as inventions of V7. A detailed area-by-area comparison and claim boundaries are provided in [`V7_ALPHA_COMPARISON.md`](V7_ALPHA_COMPARISON.md).

## What this release does not claim

- No qualified V7-versus-V6 benchmark currently proves that V7 is faster.
- No qualified V7-versus-V6 or competitor benchmark proves higher predictive accuracy.
- Rust, SIMD, or a device listed by ACR does not by itself establish a performance benefit.
- Optional `wgpu` device discovery is experimental; it is not a completed GPU execution qualification.
- V7's native core does not require CUDA.
- The local SQLite/WAL ledger is tamper-evident relative to its hash chain, not externally immutable storage.
- The sealed holdout workflow is an in-process guard, not an OS-level sandbox or hostile-code isolation boundary.

## Known issue: OOD evaluation methodology

A source review after the Alpha candidate identified a methodological issue in the OOD evaluation path: the evaluator can select the best learning rate by evaluating the OOD task suite itself, rather than freezing the learning rate chosen from validation before opening OOD evaluation. Selecting a hyperparameter on the same OOD tasks used for reporting can bias the reported OOD score upward.

Until this is corrected and affected experiments are repeated, OOD results produced by the affected path must be treated as exploratory. They must not be presented as unbiased evidence of generalization to unseen tasks. The V7.1 remediation is to freeze the validation-selected learning rate, enforce that rule in both Python and Rust paths, add regression tests, and re-run affected evaluations.

This is a specific methodological issue in the OOD evaluation path. It does not mean every AMDE model fit or every historical result is automatically invalid.

## Supported installation platforms for this Alpha

The release assets target:

- Windows AMD64 with CPython 3.10–3.14.
- Linux x86_64 with CPython 3.10–3.14 (using the published manylinux wheels).
- Separate Rust/PyO3 wheels for Windows AMD64 and Linux x86_64.

There is no combined macOS Alpha wheel in this release. Do not install a wheel built for another operating system or architecture. Broader Windows/macOS/Linux and x86_64/ARM64 support is a V7.1 product goal that must be demonstrated by clean-install and runtime CI before it is claimed.

## How to try it

1. Open the [V7 Alpha release page](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v7.0.0a1).
2. Download the main `amde_automl-7.0.0a1-...whl` matching your Python version and platform.
3. Optionally download the matching `amde_v7_native-7.0.0a1-...whl` to enable the separately packaged Rust runtime.
4. Create a virtual environment, install the local wheel file(s), and run the import checks in the Vietnamese getting-started guide.
5. Start with `AMDEClassifier` or `AMDERegressor` using a local example dataset. Keep an independent test split.

The main PyPI project page has historically advertised `5.0.0`; the V7 Alpha assets are available from GitHub Releases. Do not assume `pip install amde-automl==7.0.0a1` is available until the package index confirms that version.

## V7.1 direction: make AMDE easier to use

The next release target is **V7.1 Stable**, not another public Alpha as the final deliverable. It must focus on both correctness and usability:

- one clear standard installation path for ordinary CPU users;
- no Rust compiler, C compiler, CUDA toolkit, or GPU required for the basic workflow when a compatible wheel exists;
- Python fallback if optional acceleration cannot load;
- a simple CSV/DataFrame workflow and a first-run example that does not download external datasets;
- clear task selection, compute budgets, progress, result summaries, and saved experiment reports;
- predictable diagnostics and actionable error messages;
- tested compatibility across explicitly listed Windows, Linux, and macOS environments and supported CPU architectures;
- optional GPU acceleration only where actual end-to-end execution tests pass;
- correction of the OOD evaluation issue and requalification of affected scientific results.

A broad compatibility promise will only be made for combinations covered by automated CI and clean installation tests. “Runs on every device” is not a meaningful or honest release criterion.

## How to report feedback

Please use [GitHub Issues](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/issues) and include:

- AMDE version and installation source;
- operating system, CPU architecture, and Python version;
- whether the Rust native wheel is installed;
- a minimal reproducible example and the exact error output;
- the configured seed and search budget if the issue concerns model results.

Do not post private datasets, personal information, credentials, or access tokens in public issues.

Thank you to everyone who evaluates the Alpha carefully and reports problems with reproducible evidence.