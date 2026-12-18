# AMDE V7.1.1 — Public Technical Overview

**Release:** AMDE V7.1 Stable (7.1.1)  
**Release tag:** v7.1.1  
**Release source commit:** 7b033ec7e48f44dcb48f5de8e227ae3a91621c46  
**Python distribution:** amde-automl==7.1.1  
**Optional native distribution:** amde-v7-native==7.1.1  
**License:** MIT  
**Supported release wheel targets:** Windows AMD64 and Linux x86_64, CPython 3.10–3.14

> This document is a technical map of the V7.1.1 codebase and its published engineering evidence. It distinguishes shipped functionality from optional, experimental, hardware-dependent, and not-yet-qualified paths. It does not claim universal state-of-the-art performance or independent validation by an external organization.

## 1. What AMDE is

AMDE (Autonomous Machine Learning Discovery Engine) is an open-source Python project with two related but distinct areas:

1. **Tabular AutoML:** automated search and evaluation of machine-learning pipelines for classification and regression under bounded compute budgets.
2. **Optimizer and computational research:** typed optimizer representations, bounded symbolic rewriting, native execution, and experimental compute-runtime research.

The primary user-facing workflow accepts tabular features X, a target y, a search budget, and a reproducibility seed. AMDE evaluates candidate pipelines and exposes a fitted estimator for prediction. The research modules are optional lower-level components; users of the standard tabular API do not need to invoke them.

AMDE is not a chatbot, a general-purpose foundation model, or a hosted prediction service. V7.1.1 does not claim to train arbitrary image, audio, video, or language models.

## 2. At-a-glance architecture

AMDE separates its application, research, and evaluation concerns:

| Layer | Main components | Responsibility |
|---|---|---|
| Tabular API | AMDEClassifier, AMDERegressor | Scikit-learn-style fit, predict, scoring, and estimator lifecycle |
| Data preparation | TabularPreprocessor, duplicate-aware splitting | Training-only preprocessing, schema handling, missingness, and duplicate grouping |
| Search and evaluation | AMDE4Engine, SearchSpace, StandardEvaluationPipeline | Candidate generation, isolated evaluation, budget handling, and diagnostics |
| Search control | EGADA, TPE, evolutionary, random, local refinement | Allocate search effort among complementary proposal strategies |
| Multi-objective selection | ParetoArchive, Dynamic Stacking | Preserve candidate trade-offs and optionally build an OOF ensemble |
| Native execution | C99, Rust/PyO3, Rayon, SIMD | Accelerate eligible kernels while retaining portable fallbacks |
| Compute research | AlgIR, E-Graph, ACR | Represent and evaluate supported optimizer expressions and native compute paths |
| Provenance | EventLedger, artifact/checkpoint utilities | Record experiment events and detect changes relative to stored hashes |
| Long-running operations | AMDE2 Manager and Guardian | Supervise campaign processes, deadlines, checkpoints, and recovery |
| Evaluation infrastructure | Championship Arena | Run category-separated, protocol-bound benchmark workflows |

The paths are related but are not all traversed by every fit call. In particular, the symbolic discovery and ACR research paths are not prerequisites for ordinary tabular AutoML.

## 3. User-facing tabular AutoML

### 3.1 Classification and regression

V7.1.1 provides two separate estimators:

- **AMDEClassifier** for binary and multiclass classification.
- **AMDERegressor** for continuous-target regression.

The estimators follow the scikit-learn estimator conventions exercised by the release contract tests, including parameter inspection/cloning, fit/predict behavior, and task-specific validation.

Common controls include:

- **time_budget / time_budget_s:** bounded search time.
- **max_evaluations:** optional candidate-evaluation cap.
- **random_state / seed:** reproducibility control.
- **metric:** task-appropriate optimization metric.
- **use_stacking and stacking_k:** optional ensemble construction.
- **n_jobs:** candidate-level concurrency control.
- **device:** cpu, auto, gpu, or hybrid.

A time budget is a search constraint, not a guarantee that every operating-system, library-startup, cleanup, and finalization operation will finish at exactly that wall-clock time. Reports should retain both requested budget and measured elapsed time.

Minimal classification example:

~~~python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from amde import AMDEClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

model = AMDEClassifier(
    time_budget=30,
    max_evaluations=20,
    random_state=42,
    use_stacking=False,
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))
~~~

Minimal regression example:

~~~python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from amde import AMDERegressor

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = AMDERegressor(
    time_budget=30,
    max_evaluations=20,
    random_state=42,
    use_stacking=False,
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("R²:", r2_score(y_test, predictions))
~~~

These examples demonstrate API usage, not comparative performance claims. A valid evaluation keeps the final test partition outside preprocessing, tuning, candidate selection, and ensemble construction.

### 3.2 Search strategy portfolio and EGADA

AMDE4Engine coordinates a set of complementary proposal strategies:

| Strategy | Role |
|---|---|
| Random search | Broad stochastic exploration |
| Tree-structured Parzen Estimator (TPE) | Model promising and less-promising parameter regions |
| Evolutionary strategy | Selection and mutation of candidate configurations |
| Local refinement | Explore neighborhoods around useful candidates |
| EGADA controller | Adaptively allocate search opportunities across strategies |

The EGADA controller uses a discounted Thompson-sampling approach described in the project's architecture material. The intention is to adapt strategy allocation as observed rewards change, while retaining exploration rather than committing permanently to the first apparently successful strategy.

Candidate identity and evaluation identity are handled separately. Canonical candidate hashing supports deduplication; evaluation identity also needs to distinguish task, data, seed, fidelity, and evaluator context. Invalid, non-finite, failed, or timed-out evaluations should not be treated as successful candidate evidence.

### 3.3 Multi-objective Pareto selection

Candidate quality is not represented only by predictive score. The engine tracks trade-offs among:

1. Validation loss.
2. Inference latency.
3. Peak memory.

A candidate is Pareto-dominated when another candidate is at least as good on all tracked objectives and strictly better on at least one. The Pareto archive preserves non-dominated alternatives instead of collapsing every trade-off into a single scalar too early.

This is useful when a deployment needs a different balance of predictive quality, latency, and memory. A larger Pareto set does not itself mean that the final selected model is more accurate.

### 3.4 Dynamic stacking

When enabled, the estimator can select diverse candidates from the Pareto frontier and construct a second-level ensemble.

The classification path uses out-of-fold (OOF) predictions to train an L2-regularized logistic meta-learner. The regression path uses a corresponding stacking regressor with a RidgeCV-style meta-model. Base pipelines are refit according to the estimator configuration.

V7.1.1 includes guards intended to prevent unstable stacking from replacing a stronger single candidate without validation evidence. Stacking is optional and should be evaluated against the best base model on untouched data.

## 4. Data preparation and correctness

### 4.1 Training-only preprocessing

TabularPreprocessor fits transformations on training data and then applies those learned transformations to validation or prediction data. The documented path includes numeric conditioning, missing-value handling, categorical processing, schema alignment, and missingness indicators where enabled by the wrapper.

The training-only boundary is intended to avoid fitting imputation statistics, encoders, or other transformations using held-out observations.

### 4.2 Duplicate-aware splitting

AMDE's validation split utilities identify duplicate rows and support group-aware splitting so identical or equivalent records are less likely to leak across training and validation partitions. The native Rust/Rayon implementation has a Python fallback with parity tests.

V7.1.1 also replaces a prior floating-point NaN sentinel approach with canonicalization in uint64 bit space. The change handles signed zero and NaN representations without colliding with an ordinary finite floating-point value.

### 4.3 Numerical and estimator-contract guards

The V7.1.1 engineering reports describe fixes for:

- Multiclass probability-column alignment using estimator class labels.
- One-dimensional prediction-shape normalization.
- Extreme-scale regression conditioning and rejection of catastrophic candidates.
- Constant-target classification and regression cases.
- Missing and categorical data edge cases.
- Repeated-fit state preservation after pre-fit validation or deadline errors.
- Scikit-learn estimator contract checks.

These are correctness and reliability improvements. They do not guarantee that every arbitrary dataset or target distribution will produce a useful model.

## 5. Classical ML backend capability registry

The capability registry documents support at the model-family level rather than assuming every installed library supports every task and device.

The nine sub-families described by the V7.1.1 backend matrix are:

- HistGradientBoosting
- GradientBoosting
- RandomForest
- Linear models
- MLP
- Kernel SVC
- LightGBM
- XGBoost
- CatBoost

Capability checks cover task type, multiclass behavior, NaN/categorical handling, CPU/GPU support, installed versions, and backend load errors. Unsupported or unavailable backends should be excluded or reported explicitly rather than silently counted as successful execution.

On Linux, the native runtime includes a guarded libgomp.so.1 preload path for relevant LightGBM installations. If the runtime cannot be loaded safely, the error is surfaced and other eligible backends may still be used.

## 6. Parallel execution, budgets, and lifecycle safety

V7.1.1 adds candidate-level process concurrency through n_jobs and a spawn-based worker pool. Related controls include:

- A thread-budget policy to limit nested thread oversubscription.
- RAM-cap enforcement within the engine's resource-management design.
- Worker startup handshakes and bounded cleanup deadlines.
- Isolation for candidate evaluation.
- Timeout/preemption paths for long-running model evaluations.
- Forwarding evaluation diagnostics to the orchestration layer.
- Explicit failure states rather than silently accepting incomplete work.

The documented short-timeout guard uses bounded in-process execution for very small timeout values where process startup overhead would undermine the intended bound. The exact timeout behavior should be read from the pinned implementation and measured on the target environment.

These controls improve process management; they are not a substitute for an operating-system sandbox against hostile code.

## 7. Polyglot native runtime

V7.1.1 coordinates several implementation layers with separate responsibilities:

| Technology | Responsibility |
|---|---|
| Python | Public estimators, orchestration, search, evaluation, and integration |
| C99 | Portable numerical kernels, buffer handling, and eligible register-machine operations |
| Rust | Native duplicate grouping, AlgIR/E-Graph operations, and ACR runtime components |
| PyO3 | Python-to-Rust extension boundary |
| Rayon | Parallel native CPU operations |
| SIMD | Vectorized execution on supported CPU instruction sets |
| NumPy/Python fallback | Portable path when optional native components are unavailable |

The Rust runtime is distributed separately as amde-v7-native==7.1.1. It is optional for the basic classifier/regressor API. Matching Python and native distribution versions should be used.

The release reports include the following component-level measurements on their recorded workloads:

- C99 sanitize_clip_f64: approximately 2.80×–4.62× relative to the NumPy reference used in that microbenchmark.
- Rust duplicate grouping: approximately 2.69×–5.53× relative to the Python implementation used in that microbenchmark, with bit-level parity checks.
- AlgIR zero-copy path: up to 114.9× relative to the pure-Python comparison at dim=4096 in the recorded test.

These are specific microbenchmark results. They are not end-to-end AMDE speedup factors and must not be used to claim that the whole AutoML system is 114.9× faster.

### 7.1 Native safety and portability

The release qualification materials describe C99 AddressSanitizer/UndefinedBehaviorSanitizer checks, buffer validation, overflow/alignment/overlap guards, native/Python parity checks, locked Rust tests, and Python GIL-release checks around eligible native calls.

The portable fallback remains important: a missing optional native wheel should not be mislabeled as a native execution success, and capability reports should state which implementation actually ran.

## 8. Hardware modes, CUDA, and ACR are distinct

The estimator exposes device modes cpu, auto, gpu, and hybrid. CPU is the default and requires no CUDA installation.

### 8.1 CUDA estimator backend

The documented opt-in tabular GPU integration uses CUDA-capable XGBoost and CatBoost candidate workers. The capability probe performs small real backend fits rather than treating the presence of an NVIDIA device as proof that model training works.

The strict device=gpu path is designed to fail explicitly if no usable CUDA backend is verified. This prevents an unavailable GPU request from being reported as a GPU success after a silent CPU fallback.

### 8.2 PyTorch CUDA path

The AMDE2/PyTorch and V6 tensor paths have separate architecture constraints. The release report notes a PyTorch CUDA wheel targeting sm_75+; the Quadro P2000 (sm_61) qualification host could detect the device but could not execute those PyTorch kernels, so the implementation used a correctness-checked CPU fallback.

This behavior must not be conflated with XGBoost/CatBoost CUDA support.

### 8.3 Adaptive Compute Runtime (ACR) and WGPU

ACR is a separate CUDA-free compute-runtime research path. It reports CPU features, selected native paths, and optional WGPU adapter information. WGPU physical-GPU kernel execution is a separate qualification requirement from CUDA model training.

The V7.1.1 qualification host exposed Mesa llvmpipe, a software adapter. The implementation rejects it as physical GPU evidence and uses an eligible CPU fallback. Physical Vulkan/WGPU GPU execution is marked not verified in that host report.

### 8.4 GPU qualification vocabulary

The project's Section 7 scale distinguishes:

| Level | Meaning |
|---|---|
| L0 | No usable GPU backend |
| L1 | Device detected |
| L2 | Memory allocation verified |
| L3 | GPU kernels executed |
| L4 | Real model training/inference workload executed |
| L5 | GPU path integrated into AMDE search/evaluation |
| L6 | Production-qualified GPU execution with correctness, resource, and failure-handling evidence |

Device discovery is not execution. GPU candidate execution is not proof of end-to-end speedup. CUDA estimator workers, PyTorch CUDA, and WGPU ACR must be reported separately.

The V7.1.1 inventory marks multi-GPU execution as unsupported/not verified. Two visible GPUs do not automatically become one combined device, and a single AMDE task must not be described as distributed across multiple GPUs without explicit implementation and telemetry evidence.

## 9. Optimizer representation and symbolic discovery research

The repository includes optimizer-research components in the amde.v6 and amde.v7 namespaces. This lineage predates the V7.1.1 stabilization release; V7.1.1 continues integration and native implementation work rather than claiming that every underlying idea originated in this patch release.

### 9.1 AlgIR

AlgIR is a typed intermediate representation for a supported subset of optimizer update expressions and state variables such as first- and second-moment state and update deltas. It enables validation and execution of structured expressions rather than relying only on opaque Python callbacks.

### 9.2 E-Graph

The E-Graph stores alternative expression forms and applies a bounded set of rewrite rules before extracting a candidate under an implemented cost model. Equivalence is bounded by the supported rewrite and execution semantics. This is not an unrestricted theorem prover and does not prove arbitrary algebraic rewrites correct over all real inputs.

### 9.3 Behavioral discovery components

The research path includes components such as behavioral probing, MAP-Elites-style behavioral archiving, motif storage, and controlled validation/rollback gates. They are intended to explore and screen candidate update rules under specified tasks and budgets.

The existence of these components is not evidence that a discovered optimizer beats Adam, AdamW, RMSProp, or every established optimizer. The repository's FAQ and research reports explicitly preserve negative and inconclusive comparisons.

## 10. AMDE2 persistent runtime

AMDE2 is a campaign/process lifecycle subsystem rather than part of every tabular estimator fit. Its documented architecture includes:

- A persistent Campaign Manager.
- A detached Guardian/watchdog.
- Worker processes and heartbeat monitoring.
- Immutable, checksummed campaign plans.
- Atomic state and checkpoint writes.
- Bounded retries and restart budgets.
- Cooperative stop/resume.
- Hard-deadline enforcement and process cleanup.
- Resource-aware pause states.
- Identity checks to reduce PID-reuse and orphan-worker errors.

The Classical worker and quantum/statevector simulation worker are separate campaigns. The quantum module is a classical simulation path; it does not invoke a physical quantum processing unit and does not establish quantum advantage.

## 11. EventLedger, provenance, and holdout workflow guards

### 11.1 EventLedger

EventLedger stores experiment events in SQLite with WAL mode and a SHA-256 hash chain. Its documented capabilities include:

- Monotonic event sequencing.
- Canonical JSON payload serialization.
- Previous-event hash linkage.
- Chain verification.
- JSONL export.
- Audit-bundle metadata and digest verification.
- Optional HMAC authentication when an external key is supplied.

This is tamper-evident logging relative to a trusted anchor. A local hash chain is not inherently immutable against an operator who controls both the database and the stored anchor. External anchoring or a separately protected HMAC key is needed for stronger verification.

### 11.2 Sealed holdout and OOD guards

The single-use token workflow helps prevent accidental repeated access to a held-out test partition during an experiment. Related OOD guards are designed to prevent adaptive selection on confirmatory tasks.

These are in-process scientific workflow guards, not OS-level security sandboxes or protection against an adversary who controls the Python process.

## 12. Championship Arena and evaluation governance

amde.arena provides benchmark and submission infrastructure with separated evaluation categories. The documented Arena structure separates:

- Complete AutoML systems.
- Algorithm discovery systems.
- Discovered algorithm novelty/generalization.

The rulebook describes category boundaries, frozen suites, offline container execution specifications, artifact verification, paired statistical comparisons, and independent-replication semantics. A local smoke run must not be labeled an official sandboxed run. Automated same-host checks do not count as independent external replication.

Arena infrastructure is a benchmark execution and governance tool. A leaderboard is only as conclusive as its completed coverage, protocol, independent units, and statistical verdict.

## 13. V7.1.1 engineering evidence

The repository includes release notes, a capability inventory, estimator-contract report, backend matrix, native-runtime report, GPU/hybrid telemetry, defect ledger, OMEGA v3.1 results, packaging matrix, and security audit.

The OMEGA v3.1 report records a 39-row suite with:

- 39/39 executions completed.
- 0 execution timeouts and 0 execution failures.
- 35/39 within the nominal 12-second budget.
- 38/39 within the report's qualified 15.3-second budget.
- 38/39 final pass status; the remaining case is explicitly reported as a budget failure.

Selected workload results in that report include the multiclass and regression recoveries described in the release notes. These are workload-specific engineering results, not an independent, broad, matched-budget comparison against every current AutoML system.

**Evidence provenance note:** Some detailed qualification artifacts identify earlier stabilization/candidate commits (for example, ec8511d... and 4eadede...) in their own headers or run provenance. Read each artifact's recorded source SHA and protocol before attributing a measurement to the final release commit 7b033ec.... Do not assume every historical measurement was rerun on the final tag unless its evidence says so.

The authoritative starting points are:

- [V7.1.1 release notes](releases/AMDE_7.1.1_RELEASE_NOTES.md)
- [Capability inventory](../reports/v7_1_1/CAPABILITY_INVENTORY.md)
- [Qualification report](../reports/v7_1_1/AMDE_7_1_1_QUALIFICATION_REPORT.md)
- [Core estimators and scikit-learn report](../reports/v7_1_1/CORE_ESTIMATORS_AND_SKLEARN_REPORT.md)
- [Classical ML backend matrix](../reports/v7_1_1/CLASSICAL_ML_BACKEND_MATRIX.md)
- [GPU and hybrid telemetry](../reports/v7_1_1/GPU_HYBRID_TELEMETRY.md)
- [Defect ledger](../reports/v7_1_1/DEFECT_LEDGER.md)
- [OMEGA v3.1 benchmark](../benchmarks/OMEGA/v3.1/)

## 14. Installation and support

Standard installation:

~~~bash
python -m pip install amde-automl==7.1.1
~~~

Optional matching Rust/PyO3 native runtime:

~~~bash
python -m pip install amde-v7-native==7.1.1
~~~

Basic import check:

~~~bash
python -c "import amde; print(amde.__version__)"
python -c "from amde import AMDEClassifier, AMDERegressor; print('OK')"
python -m pip check
~~~

The published V7.1 release wheel matrix targets Windows AMD64 and Linux x86_64 for CPython 3.10–3.14. The exact state of each platform/runtime combination should be taken from the [packaging and support matrix](../reports/v7_1_1/PACKAGING_AND_SUPPORT_MATRIX.md), not generalized from one successful machine.

## 15. What V7.1.1 does not claim

For technical and scientific clarity, AMDE V7.1.1 does not claim:

- Universal superiority over AutoGluon, FLAML, Optuna, LightAutoML, or other AutoML systems.
- State-of-the-art performance across all tabular datasets.
- That every estimator run uses Rust, SIMD, CUDA, WGPU, or a GPU.
- That WGPU device discovery proves physical GPU execution.
- Multi-GPU execution in V7.1.1.
- That component microbenchmark speedups are end-to-end AutoML speedups.
- That a local SHA-256 chain is immutable against an operator controlling the database and anchor.
- That SealedHoldout is a secure OS sandbox.
- That optimizer discovery has defeated established optimizers.
- That quantum simulation runs on a physical QPU or demonstrates quantum advantage.
- That an in-process resource monitor is equivalent to hard OS-level isolation.

## 16. Further reading

- [README and project quickstart](../README.md)
- [System architecture](ARCHITECTURE.md)
- [User guide](USER_GUIDE.md)
- [Installation guide](INSTALLATION.md)
- [Vietnamese getting-started guide](GETTING_STARTED_VI.md)
- [AMDE2 architecture](AMDE2_ARCHITECTURE.md)
- [V7.1.1 release notes](releases/AMDE_7.1.1_RELEASE_NOTES.md)
- [V7.1.1 qualification report](../reports/v7_1_1/AMDE_7_1_1_QUALIFICATION_REPORT.md)
