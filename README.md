<p align="center">
  <img src="assets/branding/amde-symbol.png" alt="AMDE Symbol" width="180"/>
</p>

# AMDE — Autonomous Machine Learning Discovery Engine

> **AMDE V8.0.0 (`amde-automl==8.0.0`, stdlib-first `dependencies = []`):** Upgrade `pip` first, then install `pip install "amde-automl[v8-classic]==8.0.0"` (GA, security-clean), `[v8-aim]` (GA, security-clean), or `[v8-full]` (GA core; optional `[gbdt]`/`[anmc-vision]` restricted due to unfixed upstream advisories). `anmc_mode="off"` default · **`medical_validity_status: NOT_ESTABLISHED`**.
>
> **Start here:** [`docs/GETTING_STARTED_V8.md`](docs/GETTING_STARTED_V8.md) · [`docs/releases/AMDE_V8_0_0_RELEASE_NOTES.md`](docs/releases/AMDE_V8_0_0_RELEASE_NOTES.md) · [`docs/releases/REPOSITORY_LAYOUT_AND_ARCHIVE_INDEX.md`](docs/releases/REPOSITORY_LAYOUT_AND_ARCHIVE_INDEX.md)

- **Current release: AMDE V7.1 Stable (`7.1.1`)**
- **V7.5 / AIM ULTRA integration branch (`amde/v7.5-foundation`, PR `#44` open/unmerged):** `SOFTWARE_READY=YES / PROVENANCE_VERIFIED=YES / QUAL003_HOST_REPLAY_VERIFIED=YES / QUAL003_VERIFIED=YES / AIM_ULTRA_GO=YES` — AIM ULTRA GA published on GitHub (`aim-ultra-ga-20261224`, `make_latest=false`; `v7.1.1` remains Latest stable; PyPI not included; separate V7.5 greenfield workstream not declared complete; dedicated SLM permanently `DEPRECATED_BY_PRODUCT_DECISION`). See [`docs/README.md`](docs/README.md), [`docs/aim-ultra/STATUS.md`](docs/aim-ultra/STATUS.md), [`docs/aim-ultra/FINAL_GO_AND_GITHUB_RELEASE_REPORT.md`](docs/aim-ultra/FINAL_GO_AND_GITHUB_RELEASE_REPORT.md), [`docs/aim-ultra/QUAL003_EXTERNAL_RECEIPT.json`](docs/aim-ultra/QUAL003_EXTERNAL_RECEIPT.json), [`docs/development/BRANCH_STRATEGY.md`](docs/development/BRANCH_STRATEGY.md), and [`SECURITY.md`](SECURITY.md).

**Distribution:** `amde-automl==7.1.1` (optional native runtime: `amde-v7-native==7.1.1`) — Python `3.10`–`3.14` on Windows AMD64 & Linux x86_64

AMDE is an open-source Python project for **automated machine learning on structured (tabular) data** and bounded symbolic discovery of optimizer-update rules. Its practical AutoML interface helps users search for and evaluate candidate machine-learning pipelines for classification and regression under a bounded compute budget. Its research components explore typed optimizer representations, equality-saturation rewriting, and native execution through Rust and C99.

> **Scope & Scientific Integrity:** AMDE V7.1 (`7.1.1`) is a stabilization, reliability, scientific-hygiene, and packaging release. It is not a claim that AMDE is universally more accurate or faster than V6, Optuna, FLAML, AutoGluon, or other AutoML systems outside preregistered protocols. Research modules (`AlgIR` / `E-Graph` / optional `wgpu` ACR device discovery) retain clear capability boundaries, and CPU execution does not require CUDA.

- **Official Website / Portal:** <https://amde-autonomous-ml-discovery-engine.pages.dev/>
- **GC2-001 Historical Publication (2026-12-21):** [Forensic audit, historical/non-qualified standings, diagnostic sensitivity results, and limitations](docs/championship/GC2_ULTIMATE_001_HISTORICAL_PUBLICATION.md) — qualification verdict: `NO-GO`; not a validated championship ranking.
- **PyPI Packages:** <https://pypi.org/project/amde-automl/> · <https://pypi.org/project/amde-v7-native/>
- **GitHub repository:** <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine>
- **Getting Started (EN / VI):** [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md) · [`docs/GETTING_STARTED_VI.md`](docs/GETTING_STARTED_VI.md)
- **Installation & Extras:** [`docs/INSTALLATION.md`](docs/INSTALLATION.md)
- **V7.1 Stable release notes:** [`docs/releases/AMDE_7.1.1_RELEASE_NOTES.md`](docs/releases/AMDE_7.1.1_RELEASE_NOTES.md) (previous: [`AMDE_7.1.0_RELEASE_NOTES.md`](docs/releases/AMDE_7.1.0_RELEASE_NOTES.md))
- **V7.1.1 public technical overview:** [`docs/AMDE_V7_1_1_TECHNICAL_OVERVIEW.md`](docs/AMDE_V7_1_1_TECHNICAL_OVERVIEW.md) — architecture, capabilities, native runtime, GPU boundaries, evidence, and limitations.
- **V7.1.0 OMEGA v3.0 benchmark & engineering audit:** [`benchmarks/OMEGA/v3.0/README.md`](benchmarks/OMEGA/v3.0/README.md)
- **Changelog:** [`CHANGELOG.md`](CHANGELOG.md)
- **Historical source archives:** [archive/ARCHIVE_INDEX.md](archive/ARCHIVE_INDEX.md) — verified ZIP snapshots for every Git tag, with commit pins and SHA-256 download verification.
- **V7.1 Stable product requirements:** [`docs/V7_1_STABLE_PRODUCT_REQUIREMENTS.md`](docs/V7_1_STABLE_PRODUCT_REQUIREMENTS.md)
- **Historical V7.0 Alpha reference (`7.0.0a1`):** [`docs/V7_ALPHA_COMPARISON.md`](docs/V7_ALPHA_COMPARISON.md), [`docs/ANNOUNCEMENT_V7_ALPHA_INFINITY.md`](docs/ANNOUNCEMENT_V7_ALPHA_INFINITY.md)
- **Issues and bug reports:** <https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/issues>

---

## 1. What does AMDE actually do?

A machine-learning project normally needs someone to choose candidate algorithms, configure their parameters, prepare the data, train the candidates, compare validation results, and decide which candidate to keep. An AutoML system automates part of that search-and-comparison work.

AMDE is intended to help with that process for **tabular data**: data arranged as rows and columns, such as CSV files or pandas DataFrames.

### Two common task types

| Task | What the model predicts | Example |
|---|---|---|
| **Classification** | A category or class | Predict whether a transaction belongs to class A or class B; classify a flower species. |
| **Regression** | A numeric value | Predict a house price, energy demand, or another continuous quantity. |

You provide:

- `X`: the input features (the columns the model is allowed to use).
- `y`: the target (the answer the model is learning to predict).
- A bounded time or evaluation budget and a reproducibility seed.

AMDE searches and evaluates candidate pipelines using its configured evaluation process. You then use the fitted estimator to generate predictions for new rows and evaluate those predictions on data that was not used for fitting.

### When AMDE may be useful

- You have a tabular dataset and want a systematic starting point for classification or regression.
- You want to compare candidate pipelines without manually tuning every model configuration.
- You need a repeatable experiment with an explicit random seed and a bounded search budget.
- You are studying AutoML systems, optimizer representations, or native execution paths.

### What AMDE is not

- It is **not** a chatbot and does not explain your business problem automatically.
- It is **not** a data-collection service. You must supply the dataset and define the target column correctly.
- It is **not** a guarantee that the selected model will be accurate or outperform a human-designed baseline.
- V7 is **not** a general-purpose foundation-model builder for arbitrary images, audio, video, or natural-language tasks.
- It is **not** a hosted web service. The package runs locally in your Python environment.
- Its in-process holdout guard is not an operating-system sandbox or a security boundary against hostile code running in the same process.

---

## 2. Release status

- **Current Stable release:** `7.1.1` (`amde-automl==7.1.1`, optional `amde-v7-native==7.1.1`, Git tag `v7.1.1`) — [`docs/releases/AMDE_7.1.1_RELEASE_NOTES.md`](docs/releases/AMDE_7.1.1_RELEASE_NOTES.md)
- **Historical V7 Alpha release:** `7.0.0a1` (Git tag `v7.0.0a1`, 12 December 2026, preserved for historical traceability)
- **Historical V6 Stable baseline:** `6.0.0` (Git tag `v6.0.0`, preserved immutable)

V7.1 extends and stabilizes the V6 and V7.0 Alpha codebase without replacing V6's `v6.0.0` tag or altering V6 historical test and benchmark evidence.

### Evidence labels used in this documentation

| Label | Meaning |
|---|---|
| **Implemented** | The functionality exists in the source tree. This alone does not mean every platform or use case is qualified. |
| **Tested in release workflows** | A named test or packaging workflow exercised the stated path. This is not a universal compatibility guarantee. |
| **Experimental** | The code or interface exists (for example optional `wgpu` ACR device discovery), with documented boundaries and explicit caveats. |
| **Not established** | Available evidence does not justify the claim. |
| **Planned** | A future roadmap requirement; not part of AMDE V7.1 Stable. |

---

## 3. Main capabilities in V7.1 Stable

| Area | V7.1 status | What that means in practice |
|---|---|---|
| Tabular classification | Implemented & verified | `AMDEClassifier` (`device="cpu"\|"auto"\|"gpu"\|"hybrid"`, `n_jobs`) executes end-to-end with class-index alignment and scikit-learn contract compliance. |
| Tabular regression | Implemented & verified | `AMDERegressor` supports outlier/extreme-scale conditioning, safe `RidgeCV`/constant-target guards, and deterministic seeded runs. |
| Training-time preprocessing | Implemented & verified | `TabularPreprocessor` fits strictly on training data, calls C99 `sanitize_clip_f64` when compiled (NumPy fallback otherwise), and rejects sparse/complex inputs cleanly. |
| Parallel duplicate-aware split | Implemented & verified | `amde.validation.split` uses Rust/Rayon `rust_duplicate_groups_f64` / `rust_duplicate_groups_u64` when `amde-v7-native` is installed, with identical Python fallback. |
| Typed optimizer IR (AlgIR) & E-Graph | Implemented & verified | Python, portable C99 (`_algir_native` / `_algir_core`), and Rust/PyO3 (`_amde_v7_native`) execute bounded rewrites and evaluation with verified numerical parity. |
| Adaptive Compute Runtime (ACR) | Experimental (`L4`-capable, CUDA-free) | `wgpu` rejects CPU software adapters (`llvmpipe`) implicitly and falls back to Rust SIMD CPU (`avx2+fma`) when no physical Vulkan/DX12/Metal GPU exists. |
| GPU & Hybrid CPU+GPU | L0 default; L2/L4 opt-in where supported | Default tabular AutoML is **L0 (CPU-only)**; `device="gpu"` / `"hybrid"` dispatches `xgboost` & `catboost` CUDA workers alongside CPU workers (`L4` verified on `Quadro P2000` `sm_61`), while `torch` `cu130` (`sm_75+`) falls back cleanly to CPU on `sm_61`. |
| Audit ledger | Implemented & verified | SQLite/WAL SHA-256 hash chain + atomic JSONL/audit bundle export (`EventLedger`). |
| Comparative V7 performance | Measured transparently | OMEGA v3.1 (`39/39` PASS at `budget=12s`, `39/39` qualified budget) resolves OMEGA v3.0 defects while honestly reporting negative deltas where fixed baselines score higher. |

---

## 4. V6 compared with V7.1 Stable

The purpose of this table is to describe **verified architectural and reliability changes**, not to imply that every new component is universally more accurate or faster.

| Area | V6 baseline | V7.1 Stable (`7.1.1`) | Evidence / boundary |
|---|---|---|---|
| Python tabular estimator API | Classification-oriented AutoML API and existing preprocessing path | Retains the estimator workflow and exposes `AMDEClassifier` and `AMDERegressor` | Regression support exists in V7 source and receives focused tests; broad model-quality superiority is not established. |
| AlgIR | Python representation and C99 register execution | Adds Rust implementation and native-boundary validation | New implementation path; parity tests are not a proof of universal numerical equivalence. |
| E-Graph | Python implementation | Adds Rust implementation and cross-implementation checks | Rewrites are deliberately bounded by supported floating-point/runtime semantics. |
| Native execution | Existing Python/C99 paths | Adds a separately distributed Rust/PyO3 runtime | A Rust wheel must match the Python release; the native package is optional for basic estimator usage. |
| Hardware-aware execution | Existing hardware profiling/scheduling | Adds Rust ACR diagnostics and dispatch routing | Memory fields are advisory; routing metadata does not prove GPU execution or hard isolation. |
| GPU approach | V6 includes optional backend paths | V7 native core is CUDA-free; optional `wgpu` discovery is experimental | No qualified V7 GPU performance or execution claim is made. |
| Audit/provenance | Existing SQLite/WAL hash-chain facilities | Retained with V7 provenance/runtime integration | Hash chains are tamper-evident, not externally immutable. |
| Performance comparison | Historical V6 results exist for their original commits/protocols | No qualified current V7-vs-V6 comparison | Do not transfer V6 benchmark numbers to V7. |

For a longer narrative and claim boundaries, see [`docs/V7_ALPHA_COMPARISON.md`](docs/V7_ALPHA_COMPARISON.md).

---

## 5. Installation

### Standard installation (`amde-automl==7.1.1`)

AMDE V7.1 provides prebuilt wheels for **Windows AMD64** and **Linux x86_64** on CPython `3.10`–`3.14` (see [`docs/INSTALLATION.md`](docs/INSTALLATION.md) for clean-environment setup and optional extras). Normal installation does not require Rust, Cargo, maturin, or a C compiler:

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install amde-automl==7.1.1
```

Optionally install the matching CUDA-free Rust PyO3 native extension distribution when using native V7 discovery/execution paths:

```bash
python -m pip install amde-v7-native==7.1.1
```

Prebuilt release wheels and SHA-256 distribution checksums for release tags are also attached on GitHub Releases (<https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases>), with Vietnamese setup instructions in [`docs/GETTING_STARTED_VI.md`](docs/GETTING_STARTED_VI.md). Always install matching release versions of `amde-automl` and `amde-v7-native` for your operating system and Python version. macOS pure-Python fallback is tested in `v7-rust-acr.yml` CI, while official combined wheel distribution assets focus on Windows AMD64 and Linux x86_64.

### Minimal environment check

After installation:

```bash
python -c "import amde; print('AMDE:', amde.__version__)"
python -c "from amde import AMDEClassifier, AMDERegressor; print('Estimator imports: OK')"
python -m pip check
```

A matching `amde-v7-native` wheel is optional for the basic `AMDEClassifier` / `AMDERegressor` examples. For native runtime diagnostics, use:

```bash
amde-v7 --version
amde-v7 info --json
amde-v7 devices --json
```

If `native_rust` is false, the Rust extension was not loaded. If a device is listed, that means it was discovered; it does **not** mean a GPU workload has been qualified.

---

## 6. Quickstart: classification

This example uses a small built-in scikit-learn dataset. It does not download an external dataset. The data is split before fitting so the final test partition is not used during model search.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from amde import AMDEClassifier

# 1. Load a local example dataset.
X, y = load_breast_cancer(return_X_y=True)

# 2. Hold back test data for a final, independent check.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=42,
)

# 3. Ask AMDE to search within a bounded time budget.
model = AMDEClassifier(
    time_budget=15,
    max_evaluations=12,
    random_state=42,
    use_stacking=False,
    verbose=1,
)
model.fit(X_train, y_train)

# 4. Predict data that was not used to fit the model.
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))
print("First five predictions:", predictions[:5])
```

### What the parameters mean

- `time_budget=15`: request a 15-second search budget. Actual wall-clock time can vary with the host, installed models, and system load.
- `max_evaluations=12`: cap the number of candidate evaluations. A search can stop when its time or evaluation limit is reached.
- `random_state=42`: use a fixed seed to make the run easier to reproduce.
- `use_stacking=False`: keep the first example simpler and avoid the additional stacking stage. Stacking can be explored later.
- `verbose=1`: request a progress summary.

The result is a fitted estimator, not a guarantee of a good model. The measured accuracy is specific to this dataset and split; it is not evidence of universal performance.

---

## 7. Quickstart: regression

Use regression when the target is a number rather than a category.

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from amde import AMDERegressor

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = AMDERegressor(
    time_budget=15,
    max_evaluations=12,
    random_state=42,
    use_stacking=False,
    verbose=1,
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, predictions))
print("RMSE:", mean_squared_error(y_test, predictions) ** 0.5)
print("R²:", r2_score(y_test, predictions))
```

MAE and RMSE are error measures (lower is generally better); R² is a fit statistic (higher is generally better, but it can be negative on poor predictions). Always compare with a simple baseline and inspect the data split.

---

## 8. Use a CSV file

For a CSV file where the column to predict is named `target`:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from amde import AMDEClassifier

# Replace the path and target column with your own dataset details.
df = pd.read_csv("my_dataset.csv")
X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = AMDEClassifier(time_budget=30, max_evaluations=20, random_state=42)
model.fit(X_train, y_train)
print("Test score:", model.score(X_test, y_test))
```

Use `AMDEClassifier` for a category target and `AMDERegressor` for a numeric target. If the target is not clear, stop and define the prediction task before training. Do not include the answer column in `X`; doing so would leak the answer into the model.

---

## 9. How to read the results

| Output | Meaning | What to check |
|---|---|---|
| Predictions | Model outputs for the supplied rows | Are the classes or numeric values plausible for the task? |
| Accuracy / F1 / balanced accuracy | Classification metrics | Check class imbalance and compare against a simple baseline. |
| MAE / RMSE / R² | Regression metrics | Compare errors with the scale of the target and a baseline model. |
| Evaluation count | Number of candidate evaluations performed | Confirm the configured search budget was respected. |
| Wall-clock time | Time spent by the run | Runtime depends on hardware, data size, model dependencies, and load. |
| Pareto frontier | Non-dominated candidates on the objectives used by the engine | A larger frontier is not automatically a better predictive model. |
| Ledger hash / chain status | Evidence that recorded ledger entries are internally consistent with the chain | It is not a remote timestamp or an externally immutable audit service. |

Do not choose a model from one metric alone. Keep a clean final test set, compare with a baseline, and report the dataset, split, seed, budget, software versions, and metrics.

---

## 10. Architecture at a glance

The V7 architecture combines several paths:

1. **Python AutoML layer:** validates inputs, preprocesses tabular features, performs candidate evaluation, and exposes scikit-learn-style estimators.
2. **AlgIR:** represents eligible optimizer update rules in a typed intermediate representation.
3. **E-Graph:** applies bounded equivalence rewrites before extracting a candidate under the configured cost model.
4. **Native execution:** Rust/PyO3 and C99 paths execute eligible native workloads when their corresponding components are available.
5. **Adaptive Compute Runtime:** reports CPU/device capabilities and routing decisions. Resource and memory fields are not hard process isolation.
6. **Audit/provenance:** records experiment-related events in a local SQLite/WAL hash-chain ledger.

See [`V7_ALPHA_ARCHITECTURE.md`](V7_ALPHA_ARCHITECTURE.md) and the source tree for implementation detail.

---

## 11. Known limitations and scientific integrity

These limitations remain explicitly documented in V7.1 Stable (`7.1.1`):

- **No blanket V7 superiority claim:** current evidence does not establish that V7 is universally faster or more accurate than V6 or competing AutoML frameworks outside preregistered protocols.
- **Confirmatory OOD LR hygiene (remediated in V7.1):** V7.1 fixes OOD learning-rate selection leakage across `AMDEV7DiscoveryEngine` and V7 confirmatory benchmark/baseline evaluation by freezing `fixed_lr` strictly from validation before evaluating held-out OOD/confirmatory tasks (`omega_confirmatory_v2_frozen_lr.json`). Earlier `7.0.0a1` confirmatory scores (`omega_confirmatory_v1.json`) and Arena Protocol 1.0.0 (`legacy_arena_v1_grid_sweep`) are preserved immutably as historical/legacy records and must not be cited as validation-frozen confirmatory evidence.
- **Holdout is not a sandbox:** the sealed holdout mechanism is an in-process workflow guard. It does not isolate untrusted code running in the same process.
- **Resource limits:** ACR's `memory_limit_mb` is advisory metadata, not an enforced operating-system memory cap.
- **GPU:** optional device discovery is experimental. Device enumeration does not prove a GPU computation completed correctly. CUDA is not required by the V7 native core.
- **Platform coverage:** combined wheel distribution targets Windows AMD64 and Linux x86_64, CPython 3.10–3.14; macOS pure-Python/Rust builds are exercised in CI without official combined macOS release wheel distribution.
- **Windows LightGBM/OpenMP:** an unsafe runtime import order can cause the LightGBM candidate path to fail closed. If this occurs, restart the Python process and import AMDE before other libraries that load the conflicting OpenMP runtime; report the exact error and environment.

Do not treat a proposed roadmap feature, a passing unit test, or a device detection result as proof of scientific novelty, production readiness, GPU execution, or universal compatibility.

---

## 12. Roadmap

| Milestone | Primary goal | Status |
|---|---|---|
| V7.0 Alpha Infinity | Publish the architectural baseline (`7.0.0a1`) and invite evaluation | Historical Alpha (`v7.0.0a1`) |
| **V7.1 Stable** | Stabilize runtime/deadlines, repair OOD scientific hygiene, verify native C99/Rust & cross-platform CI, and standardize `7.1.1` packaging | Current Stable (`7.1.1`) |
| V7.5 | Expand AutoML/discovery capabilities after the stable foundation is qualified | Future plan |
| V8 | Develop a more adaptive computational runtime and hardware-aware execution architecture | Research direction |
| V9 | Explore autonomous computational discovery and synthesis under rigorous validation | Research direction |
| SECS | Longer-term Self-Evolving Computational Substrate vision beyond current AutoML scope | Long-term research vision |

V7.1 (`7.1.1` Stable) means that defined release gates, hard-deadline SLAs, three-path termination integrity, OOD leakage controls, compatibility promises, and documented limitations have been verified on the exact release candidate rather than claiming bug-free perfection.

### Why SECS?

AMDE V7 still operates within defined candidate representations, operators, objectives, and evaluation budgets. These boundaries make experimentation tractable, but they also constrain the space of methods the system can discover. SECS is a long-term research direction exploring whether a computational substrate can discover, transform, and verify computational methods beyond selecting or optimizing within predefined candidates. This is a research hypothesis—not an implemented V7 capability or a proven replacement for AutoML.

---

## 13. Contributing and reporting issues

Useful issue reports include:

- AMDE version and source (wheel, source install, or repository commit).
- Operating system, CPU architecture, Python version, and whether the Rust native wheel is installed.
- A minimal reproducible example, the exact command, and the full error message.
- A note about whether the issue occurs with the Python fallback or native runtime.

Do not upload private datasets, personal information, access tokens, passwords, or other secrets in public issues.

## License

AMDE is distributed under the MIT License. See [MIT License](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/blob/release-amde-automl/LICENSE).

---

## Unified Platform (V7.5 + V8 Integration)

`lntangu/AMDE-Autonomous-ML-Discovery-Engine` is the single official AMDE repository unifying V6/V7.1.1 (`amde-automl`), **AIM ULTRA GA** (`aim-ultra-ga-20261224`), **V7.5 Foundation** (`src/amde_v75`, `rust/amde_v75_core`), and **V8 Discovery & Profiles** (`src/amde_v8`, `packaging/profiles/{classic,aim,full}/`).

- **Architecture:** [`docs/architecture/UNIFIED_PLATFORM_ARCHITECTURE.md`](docs/architecture/UNIFIED_PLATFORM_ARCHITECTURE.md)
- **Docs Hub:** [`docs/README.md`](docs/README.md)
- **Experiments & Negative Results:** [`experiments/README.md`](experiments/README.md)
- **Failure Knowledge (18 verified records, 9 prevention rules):** [`failure-knowledge/README.md`](failure-knowledge/README.md)
- **Governance & Unification Reports:** [`repository-governance/SINGLE_REPOSITORY_MASTER_REPORT.md`](repository-governance/SINGLE_REPOSITORY_MASTER_REPORT.md)
- **CLIs:** `amde`, `amde2`, `amde-v6`, `amde-v7`, `amde-arena`, `amde-ultra`, `aim-ultra`, `amde-v75`, `amde-v8`
- **Three Profiles (same product):** `classic` (lightweight AutoML), `aim` (World Model / Discovery / Verification boundaries), `full` (Classic + AIM + optional Domain Packs).
