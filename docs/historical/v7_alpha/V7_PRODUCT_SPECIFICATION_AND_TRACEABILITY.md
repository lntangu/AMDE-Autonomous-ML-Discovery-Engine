# AMDE V7 Product Specification and Traceability

Updated: 2026-12-11 09:16 Asia/Saigon<br>
Status: **Recovered from repository documents and Git history; Alpha scope still under qualification**

## Source evidence

The recovered V7 product direction is supported by:

- Current-branch `docs/v7/AMDE_V7_ARCHITECTURE_AND_RESULTS.md`.
- Current-branch `docs/v7/OMEGA_SKEPTICAL_AUDIT_AND_FINAL_REPORT.md`.
- Current-branch `docs/v7/OMEGA_BENCHMARK_AND_PRIOR_ART_REPORT.md`.
- Current-branch `docs/v7/AMDE_V7_DEVELOPMENT_LOG.md`.
- Git-history document `docs/v7/AMDE_V7_0_MASTER_ARCHITECTURE.md` at commit `cd90cc1e96f3e29f2c659c8533fa85fb349977cc` and its companion `AMDE_V7_0_MASTER_ROADMAP.md`.
- The user's AMDE V7 Alpha engineering directive, which is authoritative for the current mission and release gates.

Historical benchmark claims are preserved as historical evidence, not assumed to describe this worktree or candidate. The current branch and exact commit are the authority for implementation state.

## Recovered product direction

The original V7 vision is a distinct, polyglot autonomous ML and algorithm-discovery system. Its architectural direction includes typed AlgIR, equivalence-aware E-Graph search, ACR dispatch, high-level Python ML workflows, Rust/PyO3 native components, portable C99 support, optional GPU execution, audit/provenance, and experimental discovery tracks. The master architecture also records a longer-term dimension-agnostic data contract and agentic discovery layer. Those longer-term items must not be silently dropped merely because Alpha is narrower.

The current Alpha release must be a coherent, honest subset with stable contracts. N-D marketing, LLM-assisted discovery, GPU acceleration, or comparative superiority are not accepted as implemented merely because they appear in a roadmap or report.

## Feature traceability

| Recovered requirement | Evidence source | Current implementation evidence | Alpha disposition | Beta/Final disposition |
|---|---|---|---|---|
| Typed AlgIR expressions and native execution with a Python-compatible interface | Master architecture; current architecture report; `src/amde/v6/ir.py`; `rust/crates/amde_algir` | Python and Rust implementations exist. This execution added Rust recursive arity/type/shape validation; `amde_algir` tests pass. | Alpha requirement; core validator and full Python/native parity still require broader qualification. | Retain only with sound semantics, bounded inputs, stable serialization, and exact parity contracts. |
| E-Graph canonicalization that preserves declared program semantics | Master architecture; Rust `amde_egraph`; Python fallback `src/amde/v6/egraph.py` | Native and fallback implementations exist. This execution removed decimal quantization and approximate zero/one identity rewrites; targeted tests pass. | Alpha requirement; other rewrites and malformed JSON boundaries remain under adversarial review. | Stable only after complete rewrite soundness and resource-limit evidence. |
| ACR runtime with CPU-first dispatch and optional portable GPU path | Master architecture; `src/amde/v7/runtime.py`; `rust/crates/amde_acr` | Dispatch and capability metadata exist; actual memory-limit enforcement is unresolved. Historical GPU results are single-trial and not current qualification. | CPU path is in Alpha scope; GPU remains optional/experimental unless exact build and CI evidence exists. | Expand only with measured dispatch benefit, enforced budgets, and platform-specific qualification. |
| Classification and real regression through public sklearn-style estimators | Current wrapper and architecture docs; `src/amde/wrapper.py` | `AMDEClassifier` and `AMDERegressor` exist; the current work added fit-finalization, convergence, and alias regressions. Focused tests pass. | Essential Alpha feature; full end-to-end suite, clean packaging, and supported sklearn matrix remain pending. | Stabilize public API, persistence, compatibility, and migration guidance. |
| Stable tabular preprocessing schema and deterministic feature ordering | Current wrapper/preprocessor docs and tests; `src/amde/preprocessing/tabular.py` | Fit-time DataFrame schema checks exist; current work added rejection for extra columns. Focused tests pass. | Essential Alpha feature; all transition, missingness, categorical, duplicate-label, and serialization cases remain to verify. | Preserve strict schema contract and broaden data-quality diagnostics. |
| Genuine spatial/temporal N-D semantics, separated from flat tabular width | Master architecture and roadmap at `cd90cc1` | Current code includes vector-shaped optimizer tasks; this alone does not demonstrate generic N-D tensor contracts, semantic axes, or spatial operators. | Not established as a stable Alpha capability; publish precise limits. | Original V7 requirement for later milestones: recover storage/semantic/task contracts, implement and qualify supported dimensions. |
| Multi-fidelity discovery, Pareto search, and Omega tracks | Current development log and benchmark reports | Components and historical experiments exist; some tracks are disabled or opt-in, and confirmatory comparisons were inconclusive. | Experimental Alpha capability only where the exact API and result are tested. | Retain or expand based on user value and confirmatory evidence. |
| Reproducibility, audit, and honest provenance | Master architecture; `src/amde/runtime/provenance.py`; ledger/evidence files | Hash-chain, provenance, manifest, and evidence-isolation components exist; explicit invalid-root classification remains open. | Alpha requirement; repeated-run, non-Git, archive, and zero-mutation gates remain pending. | Stable only with complete failure/interruption and artifact verification. |
| CUDA-free core and optional GPU backend | Master architecture and current runtime | Core ACR is Rust/C99/CPU-oriented; WGPU is feature-gated but the default-feature policy and fallback claims need verification. | Core install must not require CUDA; report actual backend and fallback. GPU support is not yet a qualified Alpha claim. | Keep GPU optional and support only tested device/OS/toolchain combinations. |
| Installable CLI, Python API, wheel, and source distribution | Master architecture; `pyproject.toml`; current CLI/workflows | Package entrypoints and version changes exist in local commits. Exact current-SHA clean installs are not yet tested. | Alpha requirement; packaging and CLI gates remain pending. | Stable installation, migration, and support matrix required for Final. |
| Scientific comparison with preserved negative/inconclusive results | Current benchmark reports and `reports/v7` artifacts | Historical C1–C8 report records n=5 and Holm comparisons as inconclusive; Optuna and Adam results are not surpassed in that evaluation. | Preserve; make no superiority claim. Current worktree has no new confirmatory benchmark. | Larger preregistered confirmatory suite only if a superiority claim is pursued. |
| Agentic / Hermes-inspired discovery intelligence | Master architecture at `cd90cc1` | No verified Alpha implementation identified in current work. | Unconfirmed for Alpha; not required to qualify the core Alpha subset. | Research/optional Final track; untrusted proposals must remain separated from trusted evaluation. |

## Unrecovered identifiers and unconfirmed proposals

- `V7-F01` through `V7-F08`: **UNDEFINED — ORIGINAL FINDING NOT RECOVERED**. The identifiers are references in reports/matrices only; their original descriptions were not found.
- The directive's improvement examples (`amde doctor`, dataset preflight, experiment bundles, budget estimator, capability registry, diagnostic explanations) are proposals to inspect, not proof that a feature is absent. `amde doctor` already exists. Remaining proposals are deferred until the core scope and existing functionality are mapped.

## Alpha scope boundary

Alpha should establish correct Classification and Regression behavior, schema-safe tabular preprocessing, safe AlgIR/E-Graph/ACR execution, truthful provenance and resource status, tested CLI/package artifacts, and a justified support matrix. Experimental tracks and optional backends may remain documented as experimental. Full general N-D, agentic LLM workflows, GPU speed claims, and AutoML superiority are not Alpha acceptance criteria unless current code and evidence prove them.

This traceability map will be updated as code, tests, packaging, and qualification evidence are inspected. A row marked implemented is not a release pass until the stated acceptance evidence exists for the exact candidate.
