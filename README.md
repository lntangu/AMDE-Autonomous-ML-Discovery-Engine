# AMDE V7 Alpha

AMDE (Autonomous Machine Learning Discovery Engine) is a Python toolkit for tabular classification and regression, reproducible model search, and experimental discovery of optimizer update rules.

V7 Alpha extends the established V6 Python system with a typed optimizer IR, equality-saturation rewriting, and a Rust/PyO3 Adaptive Compute Runtime. The Python ML API remains available alongside these research components. V7 is an evaluation release: it is not a claim of better accuracy or faster training than V6 or other AutoML tools.

**Release status:** `7.0.0a1` is an unreleased candidate. PR #21 is Draft. Do not install it from PyPI or treat this branch as a qualified release.

## Who this is for

- Developers evaluating an AutoML API for structured data.
- ML systems researchers studying optimizer-rule representation and bounded native execution.
- Contributors who need auditable local experiments and reproducible test workflows.

AMDE is not a hosted service. It requires no account or API key. Model search can consume substantial CPU and memory; set explicit time or evaluation budgets.

## Capabilities

- Scikit-learn compatible `AMDEClassifier` and `AMDERegressor`.
- Training-only preprocessing with feature-schema checks.
- A typed AlgIR for optimizer-update expressions.
- Python and Rust E-Graph implementations with float64-aware rewrite rules.
- A Rust/PyO3 runtime with scalar, SSE4.2, and AVX2+FMA CPU paths where supported.
- A C99 register-machine kernel, exposed through a Python extension and a portable shared-library fallback.
- A Rust Adaptive Compute Runtime (ACR) for task and device routing.
- Existing V6 discovery, hardware scheduling, SQLite/WAL event ledger, and benchmark harness.
- CLI diagnostics for version, runtime capabilities, devices, and dispatch previews.

## Architecture

A simplified execution path is:

1. Python validates datasets, candidate requests, estimator parameters, and resource budgets.
2. Tabular wrappers split data before fitting their preprocessing pipeline. Validation and holdout partitions do not fit transforms.
3. Discovery code represents optimizer updates as AlgIR expressions. The E-Graph applies bounded rewrites and an extractor selects a candidate under the configured cost model.
4. Python calls Rust/PyO3 for native V7 tasks when the separately built native wheel is installed. The Python fallback remains available.
5. The V6 C99 register VM can execute compiled updates through its buffer extension or the portable `_algir_core` shared library.

### AlgIR

AlgIR represents optimizer state updates with typed scalar/vector expressions and validated operators. It compiles eligible programs to a bounded register form for execution. Float64 values and signed zero are preserved; rewrites that change runtime grouping, clipping, infinities, or NaNs are rejected.

### E-Graph

The E-Graph stores equivalent expression forms and applies a bounded rule set before extraction. The Python and Rust implementations are covered by parity and IEEE-754 regression tests. Equality here means equality under the implemented runtime semantics; it is not unrestricted symbolic algebra over real numbers.

### ACR

ACR reports available CPU capabilities, supported SIMD paths, and compatible `wgpu` devices. Its routing and memory fields describe a dispatch decision. `memory_limit_mb` is advisory metadata; it is not an enforced process memory cap.

### Python, Rust, and C99

The main distribution is `amde-automl`. The Rust/PyO3 binding is a separate `amde-v7-native` distribution. The C99 extension and portable core are built by the Python package build when a suitable compiler is available. Inspect runtime information instead of assuming a native module loaded.

### Classification, regression, and preprocessing

The classifier and regressor follow the scikit-learn estimator interface. They provide `fit`, `predict`, and `score` and can be cloned with scikit-learn utilities. AMDE builds preprocessing from training data, retains feature order, and rejects incompatible input schemas. Search results depend on data, installed model dependencies, time budget, and random seed.

### Resource intelligence

AMDE records hardware and runtime information and uses time/evaluation budgets in its search and dispatch logic. Some resource values are estimates or advisory. Alpha does not guarantee hard memory containment or operating-system process isolation.

### Audit and provenance

The repository includes a SQLite/WAL event ledger with hash-chain verification, plus source and environment metadata. Hashes can reveal later changes relative to a recorded value; local files are not externally immutable, and provenance becomes unavailable when Git metadata or Git execution is unavailable.

## GPU policy

V7 does not use CUDA. The Rust extension can be built with the optional `wgpu` feature and may enumerate Vulkan or DirectX devices. Device discovery is not proof that a GPU computation completed successfully. GPU execution is experimental and driver-dependent; CPU execution remains available. The local qualification run reported `cuda_used: false`.

## Installation

The V7 Alpha prerelease has not been published. The `amde-automl` name on package indexes may refer to V6. For now, use a checkout of this branch:

~~~bash
git clone --branch research/amde-v7-rust-native-acr https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine.git
cd AMDE-Autonomous-ML-Discovery-Engine
python -m pip install .
~~~

A compatible C compiler is needed to build the C99 extension. If it is unavailable, the Python fallback can still be used.

The V7 Rust extension is installed separately:

~~~bash
python -m pip install maturin
maturin build --release -m rust/crates/amde_py/Cargo.toml -i python -o dist_v7
python -m pip install --no-deps dist_v7/amde_v7_native-7.0.0a1-*.whl
~~~

Use the Python distribution and Rust wheel built for the same source revision. After the public Alpha prerelease is published, use the paired assets and instructions from its GitHub release page.

## Quickstart

This example uses scikit-learn's local toy datasets and does not download data.

~~~python
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split
from amde import AMDEClassifier, AMDERegressor

Xc, yc = load_breast_cancer(return_X_y=True)
Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    Xc, yc, stratify=yc, random_state=42
)
classifier = AMDEClassifier(time_budget=2, random_state=42)
classifier.fit(Xc_train, yc_train)
print(classifier.predict(Xc_test).shape, classifier.score(Xc_test, yc_test))

Xr, yr = load_diabetes(return_X_y=True)
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    Xr, yr, random_state=42
)
regressor = AMDERegressor(time_budget=2, random_state=42)
regressor.fit(Xr_train, yr_train)
print(regressor.predict(Xr_test).shape, regressor.score(Xr_test, yr_test))
~~~

The example was run against the dependency-isolated Windows wheel environment. The split occurs before estimator fitting, and preprocessing is fitted by each estimator on its training partition.

## Python API

~~~python
from amde import AMDEClassifier, AMDERegressor

classifier = AMDEClassifier(
    time_budget=10,
    random_state=42,
    metric="balanced_accuracy",
)
regressor = AMDERegressor(
    time_budget=10,
    random_state=42,
    metric="r2",
)
~~~

Common estimator methods are `fit(X, y)`, `predict(X)`, and `score(X, y)`. See `V7_ALPHA_INSTALLATION.md` and source docstrings for current constructor parameters and runtime requirements.

## CLI

The installed entry points include:

~~~console
amde-v7 --version
amde-v7 info --json
amde-v7 devices --json
amde-v7 dispatch --dim 64 --steps 80 --json
amde --version
amde doctor
~~~

`amde-v7 info --json` reports Rust availability, CPU features, CUDA status, and any enumerated `wgpu` devices. Dispatch output is a routing preview; an advisory memory value is not an enforced limit. Run `amde-v7 discover --help` before starting a discovery job and set a bounded workload.

## Dependencies and optional extras

The required distribution dependencies are listed in `pyproject.toml`: psutil, NumPy, SciPy, scikit-learn, LightGBM, XGBoost, CatBoost, pandas, and Matplotlib. Native build tools are required only for native build paths.

On Windows, import AMDE before loading scikit-learn's bundled OpenMP runtime if LightGBM will be used. If that runtime is already loaded when AMDE checks the process, AMDE fails closed for LightGBM candidate selection with an `EvaluationError`; restart the process and import AMDE before fitting or importing scikit-learn components that load its OpenMP DLL.

Optional extras include `dev`, `tabular`, `openml`, `benchmark`, `arena`, `arena-automl`, `arena-discovery`, `arena-statistics`, `arena-all`, `quantum`, `v6-torch`, `monitoring`, and `all`. Optional PyTorch tests are skipped when PyTorch is not installed. Install an extra only when its functionality is needed.

## Declared platforms and verified environments

Project metadata declares Python `>=3.10,<3.15` (Python 3.10 through 3.14). The package CI and release wheel matrix targets Ubuntu/Linux x86_64 and Windows AMD64 across those Python versions. A separate Rust CI workflow also runs macOS jobs, but the combined Python+C99+Rust distributions are not built or released for macOS; macOS is not a supported V7 Alpha installation target. Local qualification evidence here is Windows x64 with Python 3.14.7 and does not establish the complete Linux, Windows, or Python-version matrix. The historical PyO3 artifact built in this environment is an `abi3-py310` Windows x64 wheel; the historical Python package wheel is CPython 3.14 Windows x64.

## Test and qualification evidence

The latest corrected native-backed unit run on the current Python source snapshot reported **581 passed, 17 skipped, 0 failed, 2 warnings, and 66 subtests** on Windows CPython 3.14.7. Rust/PyO3 and C99 loaded; all 17 skips have explicit reasons and are optional PyTorch checks. The Python source overlay matched all 198 current Python files byte-for-byte. This is dirty-working-tree evidence, not qualification of an exact commit or clean release artifact. Focused results include LightGBM import-order tests **3 passed**, affected ML modules **26 passed**, manifest module **6 passed**, and manifest verifier **1,227/1,227**. Historical full-suite results are recorded separately in the qualification report and do not qualify this candidate.

These are local results from a working tree based on commit `0bc8f82`; the candidate contains staged and unstaged source changes and is not yet qualified on the final commit or full platform matrix. The acceptance matrix and qualification report track the remaining gates. No public release has been created.

## Benchmark evidence

No current V7 candidate performance comparison has been qualified. Historical V6/AMDE benchmark files are tied to their original revisions and protocols. The local digits fixture tests validate fixture structure; they are not V7 candidate performance results. No accuracy superiority, state-of-the-art, or universal speedup is claimed.

## Known limitations and Alpha stability

- This is an Alpha research candidate. APIs and runtime behavior may change.
- Cross-platform and Python-version qualification for the exact candidate commit is incomplete.
- Optional PyTorch cases and GPU execution are not qualified by the isolated unit run.
- The superseded 577-pass full-run log had 18 skips and did not record one reason. In the latest 581-pass run, all 17 skips are documented as optional PyTorch tests; PyTorch-specific behavior remains untested in this environment.
- ACR memory-limit reporting is advisory, not hard enforcement.
- Native wheel availability depends on platform and build toolchain.
- The hash-chain ledger is tamper-evident relative to recorded hashes, not externally immutable.
- No current-candidate comparative benchmark is available.
- Original findings V7-F01 through V7-F08 were not recovered; see the defect ledger.

Do not use V7 Alpha for safety-critical workloads. Review the task's data, model, and runtime requirements before relying on results.

## Roadmap to V7 Final

The roadmap is to close exact-commit CI and native safety gates, establish platform-specific packaging, finish provenance and evidence-integrity qualification, validate resource-enforcement semantics, and run a pre-registered comparative evaluation before making performance claims. See `V7_FINAL_ROADMAP.md`.

## Contributing and project links

- Repository: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine
- Draft Alpha pull request: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/21
- Issues: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/issues
- Contributing guide: `CONTRIBUTING.md`
- V7 installation: `V7_ALPHA_INSTALLATION.md`
- V6 vs V7 Alpha comparison: `AMDE_V6_VS_V7_FEATURE_COMPARISON.md`
- V7 architecture: `V7_ALPHA_ARCHITECTURE.md`
- Known limitations: `V7_ALPHA_KNOWN_LIMITATIONS.md`
- Acceptance matrix: `V7_ALPHA_ACCEPTANCE_MATRIX.md`
- Qualification report: `V7_ALPHA_QUALIFICATION_REPORT.md`
