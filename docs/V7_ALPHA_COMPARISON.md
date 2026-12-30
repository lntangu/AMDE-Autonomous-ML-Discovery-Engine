# AMDE V6 vs V7 Alpha Infinity — Feature and Evidence Comparison

**Comparison target:** V6 stable baseline (`v6.0.0`) vs V7 Alpha Infinity (`v7.0.0a1`)  
**V7 merged source commit:** `9340a38d588914171a86f7b437abdaae40192453`  
**Document status:** public comparison; claims are limited to source and release evidence available for this candidate.

## 1. How to read this comparison

This is an architectural and functional comparison, not a leaderboard. “New in V7” means a capability or implementation path was added or materially extended in V7. It does not mean the path is faster, more accurate, or better on every device.

| Evidence label | Meaning |
|---|---|
| **Retained** | Capability existed in V6 and remains in V7. |
| **Extended** | V7 adds an implementation, API, or additional validation to an existing area. |
| **New in V7** | V7 adds a new implementation path or public capability. |
| **Experimental** | Implemented but not fully qualified for broad use. |
| **Not established** | Available evidence does not support the stronger claim. |

## 2. Summary table

| Area | V6 baseline | V7 Alpha Infinity | Status / interpretation |
|---|---|---|---|
| Tabular classification | Classification-focused AutoML estimator and search path | Retains `AMDEClassifier` and its preprocessing/evaluation workflow | **Retained / extended.** Existing behavior must still be regression-tested. |
| Tabular regression | Regression was not part of the same public estimator surface in the inspected V6 baseline | Exposes `AMDERegressor` | **New public estimator capability.** Focused API tests exist; broad quality superiority is not established. |
| Preprocessing and feature schema | Existing tabular preprocessing path | Training-time preprocessing and schema/order checks continue | **Retained / hardened.** This does not remove the need for an independent test set. |
| AlgIR | Python-side typed optimizer representation and C99 register execution | Adds a Rust implementation and native-boundary checks | **Extended.** C99/AlgIR itself predates V7. |
| E-Graph | Python implementation | Adds a Rust E-Graph path with Python/Rust checks | **Extended.** Rewrite equivalence is bounded by implemented floating-point/runtime semantics. |
| C99 native kernel | Existing C99 kernel / portable core | Retains and packages C99 components with V7 ABI, buffer and packaging regression work | **Retained / hardened.** V7 did not invent C99 execution. |
| Rust/PyO3 runtime | No equivalent separately packaged V7 Rust/PyO3 distribution in the inspected V6 baseline | Adds `amde-v7-native` with an `abi3` wheel | **New in V7.** Separate installation; platform coverage is limited to released artifacts. |
| Adaptive Compute Runtime (ACR) | Existing hardware profiling and scheduling facilities | Adds Rust ACR metadata and task/device dispatch | **New implementation path / experimental.** ACR reports decisions; it is not a hard resource sandbox. |
| CPU SIMD | Existing optimized Python/native dependencies | Rust runtime can report scalar and supported CPU paths such as SSE4.2 and AVX2+FMA | **Extended / experimental by platform.** No V7 speedup is claimed. |
| GPU | V6 has optional backend/device facilities | V7 native core is CUDA-free; optional `wgpu` device discovery is available in some builds | **Experimental.** Device detection is not proof of successful GPU execution. |
| Experiment ledger | SQLite/WAL hash-chain audit functionality | Retains ledger and provenance facilities | **Retained.** A local hash chain is tamper-evident, not externally immutable. |
| CLI diagnostics | Existing project and V6 command-line entry points | Adds `amde-v7` diagnostics for runtime info, devices, dispatch preview, and discovery | **New in V7.** These are advanced diagnostics, not yet a beginner-oriented one-command workflow. |
| Comparative accuracy | V6 has historical benchmark results for its own commits and protocols | No qualified V7-vs-V6 comparison proving higher accuracy | **Not established.** V6 results must not be relabelled as V7 results. |
| Comparative runtime | V6 has historical measurements for its own code | No qualified V7-vs-V6 benchmark proving a speed advantage | **Not established.** Rust/SIMD presence alone does not prove a speedup. |
| Portability | V6 has its own previously qualified platform matrix | V7 Alpha assets target Windows AMD64 and Linux x86_64, CPython 3.10–3.14 | **Limited Alpha coverage.** No combined macOS Alpha wheel is published. |

## 3. Practical difference for users

For a user who only wants to train a tabular classifier or regressor, V7 is not a completely new workflow. The familiar Python estimator pattern remains central:

```python
from amde import AMDEClassifier

model = AMDEClassifier(time_budget=30, random_state=42)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

The most visible user-facing addition is the `AMDERegressor` estimator. Much of V7's architectural work is below that API: Rust/PyO3, a Rust implementation of AlgIR/E-Graph components, ACR diagnostics, and native packaging work.

A beginner does not need to use AlgIR, E-Graphs, ACR, Rust, or C99 to try the tabular estimator interface. The V7.1 goal is to make this distinction explicit and provide one simple installation and first-run route.

## 4. What the V7 evidence does and does not establish

### Established at source / package level

- The V7 source exposes `AMDEClassifier` and `AMDERegressor` from the `amde` package.
- The V7 source includes Rust/PyO3 bindings and a Rust ACR implementation.
- The release publishes separate Python and Rust-native distributions for the platforms represented by its assets.
- The native runtime reports runtime capabilities and dispatch information; the Python fallback path remains present in the bridge layer.

### Not established

- V7 is not proven to be faster than V6.
- V7 is not proven to have higher predictive accuracy than V6 or other AutoML libraries.
- Optional GPU device discovery is not proof of qualified GPU execution.
- The ACR memory limit is not an enforced process memory cap.
- A sealed holdout token is not a security sandbox.
- Passing unit or CI tests does not establish general scientific novelty or universal correctness.

## 5. Scientific issue requiring V7.1 remediation

Source review found a methodological problem in the OOD evaluation path: the path can evaluate candidate learning rates against the OOD task suite and select the best OOD learning rate from the same tasks used to report the OOD score. This is a form of selection bias and makes the resulting OOD number optimistic as an estimate of generalization to unseen tasks.

The correct remediation is to select the learning rate using validation data, freeze it before the OOD evaluation, pass that fixed value through both Python and Rust evaluation paths, add regression tests, and re-run affected OOD experiments. Until then, OOD scores from the affected path must be described as exploratory rather than as an unbiased generalization estimate.

The in-process `SealedOODSuite` / holdout workflow should also be described according to its actual threat model: it helps prevent accidental workflow access but does not protect against hostile code running in the same Python process.

## 6. Release and compatibility boundaries

The V7 Alpha release assets include:

- Python wheels for Windows AMD64 and Linux x86_64, CPython 3.10–3.14.
- Separate Rust/PyO3 wheels for Windows AMD64 and Linux x86_64 using the `abi3` Python compatibility tag.
- Source distributions and SHA-256 inventory files.

There is no combined Python+C99+Rust macOS Alpha wheel in this release. A future support statement must be based on clean installation and runtime tests for the exact operating system, CPU architecture, Python version, compiler/toolchain, and optional backend combination.

## 7. Roadmap interpretation

The roadmap below is a forward-looking plan, not a statement that these features are implemented in V7 Alpha.

- **V7.1 Stable:** correctness, OOD methodology, integration, packaging, first-run UX, and broad verified platform support. Do not delay these release gates with agent or LLM work.
- **V7.5:** additional AutoML/discovery capabilities and an optional, provider-neutral AMDE Agent Bridge. Hermes Agent may be used as a reference orchestrator, but it must not be a hard dependency. AIM may be prototyped and benchmarked for feasibility; it is not required at runtime.
- **V8:** continue adaptive compute/runtime architecture research and, if V7.5 feasibility gates demonstrate measurable value, introduce the AMDE Intelligence Model (AIM) as an official optional, AMDE-specialized language-model subsystem. Model size, base architecture, training method and quantization level must be chosen through held-out task benchmarks, not fixed in advance.
- **V9:** investigate verified autonomous computational research, including multi-agent workflows and model-assisted proposal/refinement under strict evidence, budget and human-approval boundaries.
- **SECS:** long-term research hypothesis; it is not implemented by adding an agent or an LLM and is not a proven replacement for AutoML.

The V7.1 stability and usability requirements are maintained in [`V7_1_STABLE_PRODUCT_REQUIREMENTS.md`](V7_1_STABLE_PRODUCT_REQUIREMENTS.md). The canonical system-level architecture and roadmap is [`ARCHITECTURE.md`](architecture/ARCHITECTURE.md).