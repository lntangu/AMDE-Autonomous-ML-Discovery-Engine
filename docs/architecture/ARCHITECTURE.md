# AMDE System Architecture and Evolution Roadmap

**Document status:** Living architecture overview
**Current implementation baseline:** AMDE V7.1 Stable, `7.1.1`
**Historical V7.0 Alpha reference:** `7.0.0a1` at `9340a38d588914171a86f7b437abdaae40192453`
**Updated:** 2026-12-16

This document is the top-level architecture map for AMDE. It separates the capabilities stabilized in AMDE V7.1 (`7.1.1`) from proposed future work for V7.5, V8, V9, and SECS. Roadmap items are not claims that those capabilities already exist.

For historical V7 Alpha implementation notes, see [V7_ALPHA_ARCHITECTURE.md](../historical/v7_alpha/V7_ALPHA_ARCHITECTURE.md). For V7.1 release notes and requirements, see [docs/releases/AMDE_7.1.1_RELEASE_NOTES.md](../releases/AMDE_7.1.1_RELEASE_NOTES.md), [docs/releases/AMDE_7.1.0_RELEASE_NOTES.md](../releases/AMDE_7.1.0_RELEASE_NOTES.md), and [docs/V7_1_STABLE_PRODUCT_REQUIREMENTS.md](../V7_1_STABLE_PRODUCT_REQUIREMENTS.md).

---

## 1. Architectural goals

AMDE is a computational discovery and AutoML system. Its architecture should:

1. provide a usable tabular classification and regression workflow;
2. search and evaluate candidate methods under explicit objectives and budgets;
3. separate candidate generation from independent validation and final evaluation;
4. preserve experiment provenance and make results reproducible where the implementation permits;
5. use native acceleration only when the matching implementation is available and verified;
6. remain useful on a CPU-only installation;
7. allow optional agent and language-model assistance without making the computational engine depend on an LLM.

The system should be judged by correctness, reproducibility, usability and demonstrated utility, not by subsystem count or model size.

## 2. Current V7.1 Stable architecture

AMDE V7.1 (`7.1.1`) stabilizes two related but distinct paths on top of the hardened `amde.runtime.amde2` lifecycle governor:

### 2.1 User-facing tabular AutoML

The public Python path exposes `AMDEClassifier` and `AMDERegressor`. The user supplies a feature matrix or supported tabular DataFrame `X`, a target `y`, and a bounded search configuration. The estimator validates inputs, applies its training workflow, evaluates candidates against the configured objective and exposes fitted-model prediction and scoring methods.

A normal tabular user does not need to call AlgIR, E-Graph, Rust, C99 or ACR APIs directly.

### 2.2 Optimizer and compute research

The V7 research path includes:

- typed AlgIR representations for supported optimizer expressions;
- bounded E-Graph rewriting and candidate extraction;
- a Python/native bridge with supported Python fallback behavior;
- Rust/PyO3 native implementation paths;
- the existing C99 register-machine lineage;
- Adaptive Compute Runtime diagnostics and dispatch;
- optional device discovery through experimental backends.

These components are not necessarily traversed by every estimator call. Device discovery or a dispatch decision is not proof that a GPU workload completed. The V7 native core is CUDA-free, and CPU execution must not require CUDA.

### 2.3 Evidence and provenance

The project includes a local SQLite/WAL event ledger with a SHA-256 hash chain. This can help detect changes relative to stored hashes. It is not external immutable storage, an independent trusted timestamp service, or protection against an actor able to rewrite the complete local database and recompute its chain.

### 2.4 V7.1 Stable capabilities & remaining explicit boundaries

- **OOD learning-rate selection remediated in V7.1:** V7.1 freezes `fixed_lr` strictly from validation before held-out OOD/confirmatory evaluation across `AMDEV7DiscoveryEngine` and all 9 human reference baselines (`reports/v7/omega_confirmatory_v2_frozen_lr.json`, superseding historical `omega_confirmatory_v1.json`).
- **The in-process holdout workflow is not an OS sandbox.**
- **ACR memory fields described as advisory are not hard process memory limits.**
- **Optional device discovery must not be represented as completed GPU execution.**
- **Native build and wheel availability remain specific to the tested OS, architecture, compiler and Python ABI combinations (`Windows AMD64` and `Linux x86_64`, CPython `3.10`–`3.14`).**

The historical V7 Alpha boundary and limitations remain preserved in [V7_ALPHA_ARCHITECTURE.md](../historical/v7_alpha/V7_ALPHA_ARCHITECTURE.md) and [V7_ALPHA_KNOWN_LIMITATIONS.md](../historical/v7_alpha/V7_ALPHA_KNOWN_LIMITATIONS.md).

## 3. Target logical architecture

The following diagram is a forward-looking target. The agent and model layers shown here are not part of the V7.1 Stable implementation.

```mermaid
flowchart TD
    USER[User or Researcher] --> UX[Python API and CLI]
    UX --> CORE[AMDE Computational Engine]

    subgraph COREPATH[Deterministic Computational Path]
        CORE --> DATA[Data and schema validation]
        DATA --> SPLIT[Validation and holdout protocol]
        SPLIT --> SEARCH[Bounded search and candidate generation]
        SEARCH --> EVAL[Evaluation and comparison]
        EVAL --> RESULT[Selected candidate and reports]
        CORE --> RUNTIME[CPU and optional native runtime]
        CORE --> LEDGER[Experiment provenance and ledger]
    end

    subgraph OPTIONAL[Optional Intelligence and Orchestration]
        AGENT[External Agent Orchestrator] --> BRIDGE[AMDE Agent Bridge]
        AIM[AMDE Intelligence Model - planned for V8] --> BRIDGE
        BRIDGE --> CORE
    end
```

The core remains independently usable. The optional intelligence layer may propose actions and call approved interfaces, but it does not replace the engine's numerical evaluation, validation protocol or evidence records.

## 4. Cross-version architectural boundaries

### 4.1 Computational engine

The engine owns:

- data validation and task semantics;
- candidate generation and search budgets;
- objective and metric definitions;
- train/validation/holdout boundaries;
- actual model fitting and prediction;
- runtime dispatch and fallback reporting;
- experiment identifiers, configuration fingerprints and evidence records.

The engine must not delegate scientific truth to a language model. A model-generated explanation or hypothesis is not an experimental result.

### 4.2 Agent and language-model boundary

Future agents and language models interact through a typed, versioned interface. The interface should expose only explicit operations such as reading diagnostics, validating a configuration, launching a bounded run, retrieving a report and querying approved experiment metadata.

The interface must enforce:

- per-operation permissions;
- evaluation, time, memory and storage budgets;
- explicit experiment identity and configuration hashes;
- audit records for tool calls and returned artifacts;
- human approval for source modifications, destructive operations, holdout-policy changes, commits and releases.

Agent output is untrusted input. AMDE must validate tool arguments and results at the boundary.

## 5. Version roadmap and capability placement

### 5.1 V7.1 Stable - correctness and product foundation

V7.1 is a stabilization and productization release, not an agent or LLM release.

Primary work:

- fix confirmed correctness and integration defects;
- correct OOD selection methodology and rerun affected experiments;
- qualify Python, Rust and C99 integration and fallback behavior;
- simplify clean installation and dependency management;
- make classification and regression workflows understandable to new users;
- qualify platform support through exact-SHA CI and clean-install tests;
- improve reports, diagnostics, reproducibility and documented limitations.

V7.1 must not be delayed by speculative model-training or agent features.

### 5.2 V7.5 - agent integration and AIM research prototype

V7.5 may introduce an optional **AMDE Agent Bridge** and an agent orchestration integration.

A reference integration with [Hermes Agent](https://github.com/NousResearch/hermes-agent) is a candidate, not a hard dependency. AMDE should expose a provider-neutral interface so that Hermes, another compatible agent, or a user-written client can connect without changing the computational core.

V7.5 may also conduct an AIM feasibility track:

- define AMDE-specific tasks and an evaluation benchmark;
- curate versioned, licensed and quality-labelled training examples;
- compare candidate foundation models and sizes;
- test retrieval against versioned AMDE documentation and approved source snapshots;
- build a small domain-adapted prototype if the data and compute budget justify it.

The V7.5 product must remain fully usable without Hermes, an LLM, model weights, an API key or a network connection. AIM is exploratory in V7.5; it is not a required runtime component.

### 5.3 V8 - AMDE Intelligence Model as an official optional subsystem

V8 is the target version for a production-qualified **AMDE Intelligence Model (AIM)**, provided the V7.5 feasibility work demonstrates measurable value.

AIM is intended to be a domain-specialized language model for AMDE, not a general-purpose assistant renamed for the project. Its target tasks include:

- understanding AMDE architecture, APIs, configuration and version boundaries;
- translating research requests into valid, bounded experiment plans;
- selecting and explaining approved tools;
- triaging logs and proposing testable debugging hypotheses;
- summarizing experiment evidence without inventing unsupported conclusions;
- helping researchers compare methods and identify follow-up experiments.

AIM must not be the authority for metric computation, holdout access, model evaluation or claims of scientific correctness. Those remain engine responsibilities.

#### Model selection and training strategy

Do not hard-code a 500M, 1B, 4B or 7B parameter target in the architecture. Select the model size and base architecture through controlled comparisons using the same AMDE-specific train, validation and untouched holdout sets.

The development pipeline may include:

1. foundation-model screening with license and provenance review;
2. domain adaptation and supervised fine-tuning;
3. knowledge distillation from stronger teacher models where it improves held-out AMDE tasks;
4. preference optimization only when reliable preference data and a suitable evaluation protocol exist;
5. post-training quantization and runtime calibration;
6. evaluation of quality, latency, peak RAM/VRAM, disk size, power/thermal behavior and failure rate.

Quantization levels such as 8-bit, 6-bit, 5-bit and 4-bit are experimental candidates, not guaranteed quality-preserving settings. A quantized model is accepted only if it passes the same task benchmark and safety checks as its reference model.

#### Runtime and distribution

- Local inference should be CPU-first where practical, with optional hardware acceleration.
- The inference backend must be replaceable; do not bind AMDE's public API to one model runtime.
- Model weights should be separately versioned optional assets, not silently downloaded during a normal AMDE installation.
- Users must be able to run the core engine without AIM.
- Publish a model card, training-data summary, license inventory, benchmark results, quantization metadata and known limitations for each released AIM version.

### 5.4 V9 - verified autonomous computational research

V9 may investigate more autonomous research loops, including multiple specialized agents, automated hypothesis refinement, program or optimizer discovery, and model-assisted proposal generation.

This is a research target, not a promise of unrestricted self-modifying software. Any adaptive loop must preserve:

- immutable experiment records and versioned artifacts;
- independent validation and holdout separation;
- explicit compute and storage budgets;
- reproducible comparisons against baselines;
- rollback and human approval for changes to production code, protocols or release artifacts.

AIM may assist these workflows, but no model may certify its own discoveries.

### 5.5 SECS - long-term research direction

The Self-Evolving Computational Substrate (SECS) remains a long-term research hypothesis. It explores whether a computational substrate can discover, transform and verify computational methods beyond selecting or optimizing within predefined candidates.

SECS is not implemented by V7 Alpha, is not delivered merely by adding Hermes or AIM, and is not yet a proven replacement for AutoML. Any future claim must be supported by prior-art review, falsifiable hypotheses and independently reproducible evidence.

## 6. Architecture decision principles

1. **Core independence:** AutoML and computational execution must remain usable without an LLM or agent framework.
2. **Provider neutrality:** agent and model integrations must use stable interfaces rather than hard-coded vendors.
3. **Evidence over assertion:** every performance or quality claim must map to a reproducible artifact and protocol.
4. **Validation isolation:** proposal-generation components must not select or tune against final holdout results.
5. **Bounded autonomy:** all automated work must have explicit resource and permission boundaries.
6. **Optional acceleration:** the CPU path remains the baseline; native and GPU paths are qualified separately.
7. **Versioned knowledge:** model training data and retrieval sources must identify the AMDE version and source revision they describe.
8. **No silent mutation:** model or agent output cannot silently alter source, protocol, data, release metadata or evidence.

## 7. Release and research gates

A roadmap item moves from research to product only when all relevant gates are satisfied:

- the interface and threat model are documented;
- the implementation has unit, integration and failure-path tests;
- resource use is measured on representative hardware;
- the feature has an explicit CPU/fallback behavior where applicable;
- outputs are versioned and reproducible;
- benchmarks use an untouched holdout set and relevant baselines;
- known limitations and unsupported environments are published;
- the feature can be disabled without breaking the core engine.

For AIM specifically, V8 acceptance requires an independently held-out AMDE task benchmark showing that the specialized model provides a measurable benefit over (a) no model, (b) retrieval plus deterministic tools, and (c) a suitable external model baseline. The decision must account for inference cost, latency, reliability and maintenance burden, not only answer quality.

## 8. Related documents

- **Release notes V7.1 Stable (`7.1.1`):** [docs/releases/AMDE_7.1.1_RELEASE_NOTES.md](../releases/AMDE_7.1.1_RELEASE_NOTES.md) (previous: [docs/releases/AMDE_7.1.0_RELEASE_NOTES.md](../releases/AMDE_7.1.0_RELEASE_NOTES.md))
- [V7 Alpha architecture and implementation limits](../historical/v7_alpha/V7_ALPHA_ARCHITECTURE.md)
- [V7 Alpha known limitations](../historical/v7_alpha/V7_ALPHA_KNOWN_LIMITATIONS.md)
- [V7.1 Stable product requirements](../V7_1_STABLE_PRODUCT_REQUIREMENTS.md)
- [V7 Alpha comparison and version roadmap](../V7_ALPHA_COMPARISON.md)
- [Vietnamese getting-started guide](../GETTING_STARTED_VI.md)

---
**Status note:** Sections 2 and 3 describe the V7.1 Stable architecture baseline. Sections 5.2 through 5.5 describe proposed future work. A roadmap entry is not evidence of implementation or release qualification.
