# AMDE V7 Alpha Infinity

AMDE (Autonomous Machine Learning Discovery Engine) is a Python toolkit for tabular classification and regression, reproducible model search, and experimental discovery of optimizer update rules.

V7 Alpha extends the established V6 Python system with a typed optimizer IR, equality-saturation rewriting, and a Rust/PyO3 Adaptive Compute Runtime. The Python ML API remains available alongside these research components. V7 is an evaluation release: it is not a claim of better accuracy or faster training than V6 or other AutoML tools.

**Release status:** AMDE V7 Alpha Infinity is the `7.0.0a1` pre-release. Package publication is gated on merged-source CI and artifact verification. Use the versioned installation command below when the release is available on PyPI; the GitHub release provides the matching native assets and checksums.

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

## V6 and V7 at a glance

| Area | V6 baseline | V7 Alpha Infinity | Relationship and evidence |
|---|---|---|---|
| Tabular Python API | Python classification and model-search APIs | Keeps the Python estimator API, including classification and regression | Existing API surface is retained; estimator contract tests run in CI. |
| AlgIR | Python representation and C99 register VM | Adds a Rust implementation and native boundary validation | Extended implementation; AlgIR and native parity tests run in the Rust/ACR workflow. |
| E-Graph | Python E-Graph | Adds a Rust E-Graph and cross-implementation checks | Extended implementation; float64-sensitive rewrites remain bounded by runtime semantics. |
| C99 execution | C99 kernel and portable core | Retains and packages the extension plus a loadable platform core library | Existing capability with packaging and ABI regression checks; Windows DLL symbols are exercised in CI. |
| Native runtime | Python and existing native paths | Adds the separately packaged Rust/PyO3 runtime and CUDA-free ACR | New V7 component; native wheels and combined installs are checked by release CI. |
| Hardware and GPU | V6 hardware profiling and optional backends | Rust ACR reports CPU/device routes; optional `wgpu` discovery is experimental | Routing/device discovery does not establish GPU execution or hard resource enforcement. |
| Comparative performance | Historical V6 measurements | No qualified V7-versus-V6 comparative result | Unverified; no speed or accuracy superiority is claimed. |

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

Install the paired Alpha distributions from PyPI after publication:

~~~bash
python -m pip install "amde-automl==7.0.0a1" "amde-v7-native==7.0.0a1"
~~~

The Rust wheel is a separate distribution and must match the Python package version. To build from a source checkout instead:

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

Project metadata declares Python `>=3.10,<3.15` (Python 3.10 through 3.14). The release wheel matrix targets Linux x86_64 and Windows AMD64 across those versions. Rust/PyO3 wheels use the `abi3-py310` tag and are built for Linux manylinux 2_28 x86_64 and Windows AMD64. The combined Python+C99+Rust distributions are not built for macOS; macOS native CI coverage does not make macOS a supported Alpha installation target. The release workflow validates the exact candidate SHA, the C99 extension and shared library, PyO3 loading, combined installations, and package checksums. See [PR #21](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/21) for exact-commit workflow results.

## Test and qualification evidence

The repository's required release checks run against the exact candidate commit and cover the Python matrix, Rust and C99 native paths, notebook smoke, wheel and source distributions, clean combined installations, manifest integrity, and package hashes. The candidate's workflow results are linked from PR #21. Earlier local test totals refer to their recorded source snapshots and are not substitutes for those exact-commit checks. No benchmark result is represented as evidence of superior model quality or speed.

## Benchmark evidence

No current V7 candidate performance comparison has been qualified. Historical V6/AMDE benchmark files are tied to their original revisions and protocols. The local digits fixture tests validate fixture structure; they are not V7 candidate performance results. No accuracy superiority, state-of-the-art, or universal speedup is claimed.

## Known limitations and Alpha stability

- This is an Alpha research candidate. APIs and runtime behavior may change.
- Optional PyTorch cases may be skipped when PyTorch is not installed; GPU computation is not qualified by device discovery or CPU-only CI.
- ACR memory-limit reporting is advisory, not hard enforcement.
- Native wheel availability depends on platform and build toolchain.
- The hash-chain ledger is tamper-evident relative to recorded hashes, not externally immutable.
- No current-candidate comparative benchmark is available.
- The original V7-F01 through V7-F08 identifiers were not recovered; see the defect ledger and acceptance records for their dispositions.

Do not use V7 Alpha for safety-critical workloads. Review the task's data, model, and runtime requirements before relying on results.

## Roadmap to V7 Final

V7 Final work can build on the Alpha foundation through stronger enforceable resource containment, completed GPU execution qualification, broader platform coverage, and pre-registered comparative studies. See `V7_FINAL_ROADMAP.md` for the project's planned research and engineering sequence.

## Contributing and project links

- Repository: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine
- Alpha pull request: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/21
- Issues: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/issues
- Contributing guide: `CONTRIBUTING.md`
- V7 installation: `V7_ALPHA_INSTALLATION.md`
- V6 vs V7 Alpha comparison: `AMDE_V6_VS_V7_FEATURE_COMPARISON.md`
- V7 architecture: `V7_ALPHA_ARCHITECTURE.md`
- Known limitations: `V7_ALPHA_KNOWN_LIMITATIONS.md`
- Acceptance matrix: `V7_ALPHA_ACCEPTANCE_MATRIX.md`
- Qualification report: `V7_ALPHA_QUALIFICATION_REPORT.md`
