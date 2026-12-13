# AMDE V7.1 Stable — Product, Usability, Compatibility and Release Requirements

**Target release:** `7.1.0`  
**Release type:** Stable (after internal release candidates, if necessary)  
**Baseline:** AMDE V7 Alpha Infinity `7.0.0a1`  
**Purpose:** Turn the V7 Alpha architecture into a dependable, understandable, installable and broadly compatible product.

## 1. Product principle

AMDE V7.1 must not be judged only by the number of algorithms, Rust modules, SIMD paths, or research features it contains. A user must be able to:

1. understand what kind of problem AMDE can solve;
2. install it without manually building native components;
3. run a first example using a small local dataset;
4. understand the result, the metric, the compute budget, and the limitations;
5. reproduce the experiment or report an error with useful diagnostic information.

A sophisticated engine that users cannot install, start, or interpret is not a usable release. **User experience, installation and compatibility are release-critical engineering requirements, not optional documentation polish.**

## 2. Scope and non-goals

### In scope

- Tabular classification and regression.
- Python API compatible with common scikit-learn workflows.
- Simple CSV and pandas DataFrame onboarding.
- CPU-first execution with resource-aware defaults.
- Optional native acceleration with reliable Python fallback.
- Explicitly qualified Windows, Linux and macOS support targets.
- Clear CLI diagnostics, progress, reports and troubleshooting.
- Scientifically valid evaluation protocols and reproducible results.

### Not a V7.1 requirement unless separately approved

- Mobile-native applications.
- A hosted multi-tenant AutoML service.
- General foundation-model training for arbitrary text, audio, image or video tasks.
- A universal GPU promise for every vendor and driver.
- OS-level sandboxing or protection against malicious code by a local Python library.
- New research features that delay correction of existing correctness, methodology, packaging or UX defects.

## 3. Installation and first-run experience — P0

### 3.1 One standard installation path

**Target user experience:**

```bash
python -m pip install --upgrade pip
python -m pip install amde-automl
```

The stable package index must serve the matching stable release. The user should not need to choose among separate Python, C99 and Rust artifacts for ordinary CPU use.

A future optional extra may install the matching native runtime:

```bash
python -m pip install "amde-automl[native]"
```

The exact extra name and package metadata must be implemented and tested before being documented. Do not publish a command before its package-index artifacts exist.

### 3.2 No toolchain requirement for normal installation

- A compatible prebuilt wheel is the default path.
- Rust, Cargo, maturin and a C compiler are not required for the normal user install.
- Building from source remains a documented contributor/developer path.
- If native components cannot load, the supported Python fallback should either continue safely or produce a clear, actionable error. It must not fail silently while claiming acceleration is active.
- Installation must not require administrator/root privileges for a normal virtual-environment setup.
- The installer must not download or execute model code or remote scripts implicitly.

### 3.3 Dependency design

The current Alpha package declares several heavy model and scientific dependencies as core dependencies. V7.1 should review and reduce the mandatory dependency surface:

- Keep the minimal CPU estimator path as small as practically possible.
- Move optional model families and benchmark-only packages to clearly named extras.
- Avoid importing GPU frameworks during normal CPU imports.
- Keep dependency constraints explicit and test the supported version range.
- Generate a package dependency report for each release.

The goal is not to remove useful model families. The goal is to make the first installation proportionate to the functionality the user requested.

## 4. Compatibility and multi-device support — P0

“Supports all devices” is not an acceptable claim. V7.1 must publish a concrete support matrix and only mark combinations supported when clean install, import, fit/predict, serialization where supported, and CI have passed.

### 4.1 Proposed target matrix

| Platform | CPU architecture target | Python target | V7.1 policy |
|---|---|---|---|
| Windows 10/11 | x86_64 / AMD64 | 3.10–3.14, subject to CI | Primary desktop target. |
| Linux (supported glibc distributions) | x86_64 | 3.10–3.14, subject to CI | Primary server/workstation target. |
| Linux | ARM64 / aarch64 | 3.10–3.14, subject to CI | Target if native wheels and CI capacity are available; otherwise publish CPU fallback support separately. |
| macOS | Apple Silicon / arm64 | 3.10–3.14, subject to CI | Target for user-facing Python/CPU installation. |
| macOS | Intel x86_64 | 3.10–3.13/3.14, subject to CI and runner availability | Support only for versions actively tested and packaged. |
| WSL2 | Inherits supported Linux x86_64 environment | Matching Linux Python | Documented as a Linux environment, not a separate binary ABI. |
| Colab / Kaggle notebooks | Provider-managed Linux CPU first | Provider-managed Python | Optional integration examples; each notebook must be rerun in the hosted environment before claiming cloud verification. |

This table is a **target**, not a current support statement. The final V7.1 README must replace targets with verified results and may narrow the matrix if CI or wheel maintenance cannot support a combination reliably.

### 4.2 CPU-first baseline

- A standard CPU path must work without NVIDIA GPU, CUDA, Vulkan, DirectX or a vendor-specific GPU runtime.
- Runtime dispatch must detect host features and choose only a compatible instruction path.
- Scalar fallback must remain available when SIMD is not supported or disabled.
- Do not make AVX2/AVX-512 assumptions based only on machine family; check features at runtime.
- Keep thread count bounded by conservative defaults, with user override and no accidental nested oversubscription.
- Document memory and thread behavior accurately; advisory budgets must never be described as hard enforcement.

### 4.3 Optional GPU support

- GPU support remains opt-in.
- The normal install must not require CUDA.
- Add only backends with an end-to-end execution test on a named hardware/driver matrix.
- Separate device discovery from execution success in API return values and reports.
- If GPU initialization fails, provide a clear CPU fallback when the task is supported.
- Publish GPU support as a per-backend/per-platform matrix, not a universal statement.

## 5. Beginner-friendly user interface — P0

### 5.1 Required first-run commands

Proposed stable CLI surface (names are requirements, not current V7.0 features):

```bash
amde --version
amde doctor
amde demo
amde run --data data.csv --target target --task auto --time-budget 60
amde report --latest
```

Expected behavior:

- `amde doctor`: checks Python, package versions, supported CPU features, disk/RAM availability and optional native/GPU components; outputs actionable next steps.
- `amde demo`: runs an offline, bounded example with bundled or scikit-learn local data; no API key or external dataset download.
- `amde run`: guides the user through choosing the target column and task type, or accepts explicit CLI arguments.
- `amde report`: opens or prints a report containing the run summary, metric definitions, data split, seed, compute budget, selected candidate and runtime information.

The CLI must support `--help`, clear defaults, safe time/evaluation budgets, and nonzero exit codes on failed runs. Do not implement a large GUI merely for appearance; a reliable CLI + notebook + concise docs is the minimum viable onboarding experience.

### 5.2 Data onboarding

Minimum data interface:

- NumPy arrays and pandas DataFrames through the Python API.
- CSV via the beginner CLI path.
- Explicit target column selection.
- Explicit task types `classification`, `regression`, and `auto` only when automatic inference is reliable; ambiguous targets must prompt or fail with an explanation.
- Clear behavior for missing values, categorical values, duplicate rows, high-cardinality columns, datetime columns and unsupported input types.
- A preflight summary before expensive search: row count, feature count, target type, missing-value summary, memory estimate and chosen split policy.

Do not silently drop columns or coerce values without reporting what happened.

### 5.3 Results that users can understand

Every run summary should state:

- what task was run and which column was the target;
- which data split and random seed were used;
- which metric was optimized and what its direction means;
- how many evaluations were completed and why search stopped;
- wall-clock duration and approximate resource use;
- selected estimator/candidate and how to obtain predictions;
- validation score separately from final test score;
- warnings, skipped model families and fallback reasons;
- source version and dependency/runtime metadata.

Never display a single score without naming the metric, split and evaluation protocol.

### 5.4 Output artifacts

A stable run should be able to produce, at minimum:

- machine-readable JSON summary;
- human-readable Markdown or HTML report;
- reproducibility metadata (version, seed, split, parameters, environment);
- saved model artifact when its serialization contract is explicitly supported and tested;
- optional event ledger with verification command.

Artifact paths and filenames must be deterministic or clearly reported. Do not claim that a local ledger is immutable or independently timestamped.

## 6. Python API stability — P0

- Preserve a simple `fit(X, y)` / `predict(X)` pattern.
- Document constructor parameters, defaults, metric names and task boundaries.
- Ensure `get_params`, `set_params`, `clone`, `fit`, `predict`, `predict_proba` where applicable, and estimator tags behave consistently with tested scikit-learn versions.
- Classification and regression must have separate metric validation and clear errors for incompatible targets.
- Validate DataFrame columns, ordering and missing/extra columns predictably.
- Define reproducibility expectations: deterministic seed behavior must be tested, and non-deterministic native/device limitations documented.
- Test serialization/deserialization across a documented same-version scope; do not promise cross-version model compatibility until proven.
- Keep lower-level research APIs separate from beginner-facing estimator APIs.

## 7. Scientific correctness and reproducibility — P0

### 7.1 OOD selection-bias correction

- Select hyperparameters only using discovery/validation data according to the declared protocol.
- Freeze the selected learning rate before opening the OOD suite.
- Pass the fixed validation-selected value through both Python and Rust evaluation paths.
- Make OOD evaluation a read-only final measurement with respect to selection decisions.
- Add deterministic regression tests that fail if OOD evaluation enumerates or selects among learning rates.
- Re-run affected OOD experiments using the corrected protocol.
- Label old OOD outputs as exploratory or superseded where selection bias applies; preserve the historical artifacts rather than rewriting history.

### 7.2 Holdout threat model

- Describe sealed holdout as an accidental-access/workflow guard unless a separate process-isolated implementation is built.
- Do not use “secure sandbox”, “tamper-proof” or “impossible to leak” language for an in-process token gate.
- Add misuse tests and clear documentation of what the gate can and cannot prevent.

### 7.3 Comparative evaluation

- Preregister workload, datasets, splits, seeds, baselines, metrics, budget, hardware and statistical methods before benchmarking.
- Separate accuracy, latency, memory, throughput, energy and reliability claims.
- Use paired seeds/splits where appropriate, report uncertainty and correct for multiple comparisons.
- Do not advertise a performance improvement without controlled repetitions and a reproducible artifact.
- Keep V6, V7 Alpha and V7.1 benchmark artifacts tied to immutable commit hashes and protocol versions.

## 8. Native runtime and subsystem integration — P0

- Test Rust/PyO3, C99 and pure-Python fallback paths independently.
- Test clean combined installations of the Python and native distributions.
- Ensure package versions and ABI tags match.
- Test scalar/SIMD parity within defined numerical tolerances.
- Validate invalid buffers, sizes, alignment, NaN/Inf, signed zero, overflow and error propagation at native boundaries.
- Add sanitizer or equivalent native memory-safety checks where toolchains permit.
- Confirm that runtime metadata reflects the implementation actually loaded.
- Make optional native failures observable; no false claim that acceleration is active.
- Preserve a working CPU fallback on all declared platforms.

## 9. Release, CI and packaging — P0

Release gates for `7.1.0`:

1. No unresolved Critical or Blocker issues.
2. All confirmed major defects are fixed or explicitly accepted with a documented rationale and user impact.
3. All tests pass on the exact release commit, not merely a nearby local working tree.
4. Clean wheel and source-distribution installs pass in isolated environments.
5. Each platform/Python/architecture combination in the public support matrix is built and tested.
6. `pip check`, import, demo, fit/predict, CLI and report smoke tests pass after installation.
7. Python fallback works with optional native package absent.
8. Native package, when available, loads and reports the true active backend.
9. V7.1 OOD correction tests and corrected experiments pass review.
10. README, Vietnamese guide, troubleshooting, changelog, compatibility matrix and release notes match the shipped artifact.
11. SHA-256 manifests match final distributions.
12. The V6 stable tag and evidence remain unchanged.

Use internal release candidates (`7.1.0rc1`, etc.) to find compatibility regressions. The public final target remains `7.1.0` Stable.

## 10. Documentation and community readiness — P0

Required docs:

- English README with concise “what it does / what it does not do” section.
- Vietnamese getting-started guide, plus English getting-started guide.
- Installation instructions for PowerShell, Linux/macOS shell, and notebook environments where tested.
- One classification example and one regression example.
- CSV-to-result walkthrough.
- Metric and output interpretation guide.
- FAQ and troubleshooting index.
- Explicit Alpha-to-Stable migration notes.
- Platform support matrix that distinguishes tested, experimental and unsupported combinations.

A new user should be able to complete the first CPU demo in under five minutes after downloading dependencies, with no manual compiler setup and without reading architecture documents first. This target must be validated with an actual first-time user test, not inferred by developers.

## 11. Acceptance tests and measurable UX criteria

| ID | Requirement | Acceptance evidence |
|---|---|---|
| UX-01 | Standard install is one command in a fresh supported venv | Automated clean-environment install on every supported matrix cell. |
| UX-02 | Offline demo requires no external dataset or API key | Demo runs with network disabled after package dependencies are installed. |
| UX-03 | Beginner can complete first run quickly | Observed walkthrough by at least 3 users who did not author the code; record failures and time. |
| UX-04 | Clear task/target selection | Tests for classification, regression, ambiguous targets and invalid target columns. |
| UX-05 | Clear outputs | JSON + human-readable report contain task, metric, split, seed, budget and runtime metadata. |
| COMP-01 | CPU-only path works without GPU dependencies | Clean CPU-only install and full classifier/regressor smoke test. |
| COMP-02 | Native fallback is real and visible | Run with native package absent; verify fallback reason and successful supported task. |
| COMP-03 | SIMD dispatch is safe | Feature-masked tests and parity checks on scalar and available SIMD paths. |
| COMP-04 | Platform support claims are evidence-backed | Per-cell wheel build, install, import, fit/predict and CLI CI. |
| SCI-01 | OOD hyperparameter leakage is fixed | Regression tests prove fixed validation LR is used in OOD evaluation in Python and Rust. |
| SCI-02 | No unsupported speed/accuracy claims | Every claim maps to a reproducible artifact and exact code/protocol revision. |
| REL-01 | API contract is stable | Estimator checks, cloning, parameter, serialization and regression tests. |
| REL-02 | Package is reproducible | Final wheel/sdist manifests and isolated install reports match release commit. |

## 12. Version scope and roadmap

V7.1 should prioritize correctness, integration, usability and compatibility. It should not absorb every V7.5/V8/V9 research idea before the stable foundation is secure.

- **V7.1:** stability, scientific correction, product usability and platform support.
- **V7.5:** capability expansion in AutoML, model search, ensemble and discovery, with measured user value.
- **V8:** adaptive compute architecture and hardware-aware runtime research.
- **V9:** autonomous computational discovery and program synthesis under rigorous verification.
- **SECS:** long-term computational substrate vision.

A feature may be prototyped early if it directly improves a V7.1 release gate, but speculative research additions must not delay fixes to scientific correctness, installability, stability or the beginner workflow.