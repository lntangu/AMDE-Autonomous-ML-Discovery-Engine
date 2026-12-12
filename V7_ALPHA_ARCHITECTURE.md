# AMDE V7 Alpha Architecture

Version target: `7.0.0a1`<br>
Qualification status: **not qualified**

## System view

```mermaid
flowchart LR
    U[Python API and CLI] --> O[Python orchestration and ML workflows]
    O --> I[Typed AlgIR and V6-compatible runtime]
    I --> R[PyO3 native bindings]
    R --> A[amde_algir: bounded VM and task kernels]
    R --> E[amde_egraph: bounded canonicalization]
    R --> C[amde_acr: CPU-first dispatch and optional wgpu]
    O --> F[Python E-Graph and fallback execution]
    I --> N[C99 kernels and buffer extension]
    O --> P[Audit, provenance, manifests, evidence]
```

## Language boundaries

- **Python** owns the sklearn-style estimators, preprocessing, orchestration, discovery policies, CLI, evaluation contracts, and fallback behavior.
- **Rust** provides bounded AlgIR compilation/execution, E-Graph canonicalization, ACR dispatch, and PyO3 entrypoints. Native JSON entrypoints validate operator arity, types, program size, JSON size, saturation iterations, class counts, and batch counts before work.
- **C99** supplies portable, bounded kernels and an optional CPython buffer extension. It is retained for the V6 execution path where the ABI is narrow and native compilation is optional.
- **GPU support** is optional and routed through the existing `wgpu` path. CUDA is not a dependency or runtime path.

## Semantic contracts

AlgIR expressions are typed scalar/vector trees with explicit depth and node limits. The Rust and Python E-Graphs preserve exact finite constant values and signed zero. Rewrites avoid reassociation and identities that can change floating-point grouping, clipping, signed-zero results, or infinity/NaN behavior. Constant folding is limited to closed expressions and bounded outputs.

The Python estimator API remains the high-level user interface. V6 compatibility is provided through shared IR and evaluation modules; V6 stable branch and tag remain separate and unchanged.

## Resource and trust boundaries

Native JSON is treated as untrusted input and checked before deserialization work can grow beyond configured limits. The native task runner rejects malformed bytecode and excessive steps. ACR exposes dispatch metadata; `memory_limit_mb` remains advisory. Provenance and SHA-256 manifests support auditability but are not a complete tamper-proof security system.

## Packaging

`amde-automl` is the Python package and may include build-dependent C99 artifacts. `amde-v7-native` is a separate Maturin/PyO3 wheel. The package falls back to Python when that extension is unavailable. See the [installation guide](V7_ALPHA_INSTALLATION.md) and [known limitations](V7_ALPHA_KNOWN_LIMITATIONS.md).
