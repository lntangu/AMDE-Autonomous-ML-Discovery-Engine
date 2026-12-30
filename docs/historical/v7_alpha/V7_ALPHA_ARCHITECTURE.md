# AMDE V7 Alpha Infinity — Architecture Overview

**Release:** `7.0.0a1` (Alpha)  
**Source commit:** `9340a38d588914171a86f7b437abdaae40192453`

This document describes the major V7 subsystems and their boundaries. It is an implementation overview, not a claim that every subsystem is production-ready or supported on every platform.

## 1. Two related but distinct user paths

AMDE V7 contains two related areas of functionality:

1. **Tabular AutoML:** a Python-facing workflow for classification and regression using `AMDEClassifier` and `AMDERegressor`.
2. **Optimizer and compute research:** experimental work on typed optimizer expressions (AlgIR), bounded E-Graph rewriting, native execution and the Adaptive Compute Runtime (ACR).

A user who only wants to train a tabular classifier or regressor does not need to use the lower-level AlgIR, E-Graph, Rust, C99 or ACR interfaces directly.

## 2. High-level architecture

```mermaid
flowchart TD
    USER[User dataset: X and y] --> API[Python estimator API]
    API --> PREP[Tabular preprocessing and schema checks]
    PREP --> SPLIT[Training and internal validation workflow]
    SPLIT --> SEARCH[Candidate search and evaluation]
    SEARCH --> MODEL[Selected fitted estimator]
    MODEL --> PRED[Prediction on new rows]
    SEARCH --> LEDGER[Optional local experiment ledger]

    subgraph Research[Experimental optimizer and compute research]
        DISC[AMDE V7 discovery engine] --> IR[Typed AlgIR]
        IR --> EGRAPH[Bounded E-Graph rewriting]
        EGRAPH --> EXTRACT[Candidate extraction]
        EXTRACT --> BRIDGE[Python native bridge]
        BRIDGE --> RUST[Rust / PyO3 implementation]
        BRIDGE --> FALLBACK[Python fallback]
        RUST --> ACR[Adaptive Compute Runtime]
        ACR --> CPU[CPU scalar and supported SIMD paths]
        ACR --> DEVICE[Optional device discovery / experimental wgpu path]
        IR --> C99[Existing C99 register-machine lineage]
    end
```

The diagram shows conceptual boundaries. It does not mean every estimator call traverses every native research component, and it does not mean a discovered device completed a GPU workload.

## 3. Tabular AutoML path

### Inputs

- `X`: feature matrix or supported tabular DataFrame.
- `y`: target values.
- Task-specific estimator (`AMDEClassifier` or `AMDERegressor`).
- Search budget, maximum evaluations where configured, random seed, and metric.

### Processing

1. Input and target validation.
2. Training-only preprocessing and feature schema handling.
3. Internal split and candidate pipeline evaluation.
4. Candidate comparison under the configured objective and budget.
5. Final estimator fitting/refitting according to the estimator configuration.
6. Prediction through the fitted estimator interface.

Users should still keep an independent external test set. The model search process is not a replacement for a correctly designed evaluation protocol.

## 4. AlgIR and E-Graph

AlgIR is a typed intermediate representation for supported optimizer update expressions and their scalar/vector operands. It enables validation and compilation of bounded programs.

The E-Graph stores alternative expression forms and applies a bounded rewrite set before candidate extraction. The supported equivalence relation follows implemented execution semantics, including floating-point behavior. It is not unrestricted symbolic algebra, a general-purpose theorem prover, or a proof that arbitrary rewrites are mathematically equivalent over all real inputs.

V6 already contained Python-side representation and C99 execution facilities. V7 extends this lineage with Rust implementations and native-boundary checks; it must not be described as if all of AlgIR or C99 originated in V7.

## 5. Native bridge and runtime

The Python bridge attempts to load `_amde_v7_native`, the PyO3 module supplied by the separate `amde-v7-native` distribution. When the module is absent, supported bridge operations can use Python fallback implementations.

The `amde-v7` command exposes runtime diagnostics and bounded discovery entry points. Runtime information should be interpreted literally:

- `native_rust: true` means the Rust module loaded.
- CPU feature fields describe reported host capabilities and selected paths.
- A device listed by ACR means it was discovered by the available backend.
- A dispatch decision describes routing, not proof of completed GPU execution.
- `memory_limit_mb` is advisory; it is not a hard process memory cap.

The V7 native core is CUDA-free. Optional `wgpu` device discovery is experimental and must not be confused with qualified GPU execution.

## 6. C99 and portability

The C99 register-machine path predates V7. V7 retains it and adds packaging, ABI and native-boundary regression work. Building or loading native components can depend on the operating system, architecture, compiler, Python ABI and wheel availability. The recommended user path is a matching prebuilt release wheel, not a source build.

The official V7 Alpha release assets target Windows AMD64 and Linux x86_64, CPython 3.10–3.14. There is no combined macOS Alpha wheel.

## 7. Audit and provenance

The project includes a local SQLite/WAL event ledger with a SHA-256 hash chain. A valid chain can help detect changes relative to stored hashes. It does not provide external immutable storage, independent trusted timestamps, or protection against an actor who can rewrite the entire local database and recompute the chain.

## 8. Scientific evaluation boundary

Source review identified an OOD evaluation issue: the affected evaluation path can select the best learning rate on the OOD suite rather than freezing the value selected on validation. OOD scores from that path must be treated as exploratory until the learning-rate choice is frozen before OOD evaluation, regression tests are added to both Python and Rust paths, and affected experiments are rerun.

The sealed holdout mechanism is an in-process workflow guard, not an operating-system sandbox or a defense against hostile code running in the same Python process.

## 9. What V7.1 must improve

V7.1 Stable must make the ordinary path much simpler: a single standard installation command, CPU-first execution, optional native acceleration with truthful fallback diagnostics, beginner-oriented `doctor`/demo/run/report workflows, clear CSV target selection, actionable errors, reports users can interpret, and compatibility matrices verified by clean-install CI. See [`docs/V7_1_STABLE_PRODUCT_REQUIREMENTS.md`](../../V7_1_STABLE_PRODUCT_REQUIREMENTS.md).