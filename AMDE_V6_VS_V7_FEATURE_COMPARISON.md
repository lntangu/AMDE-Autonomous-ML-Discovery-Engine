# AMDE V6 vs V7 Alpha: Feature Comparison

## Scope and evidence

This is a source-level comparison of the frozen V6 release line and the current V7 Alpha working tree. V6 reference: `origin/release-amde-automl` at `7a56eec` when inspected (package version 6.0.0). V7 reference: branch `research/amde-v7-rust-native-acr`, HEAD `0bc8f82b9e56cf6da1106bd4dc205f6810b0b77b`, plus staged and unstaged working-tree changes. V7 is not a clean committed candidate yet.

Evidence used: branch README and pyproject, relevant V6 and V7 source paths, current tests, and the local qualification records. This is not an independent audit and does not claim a fresh full V6 test run. The words NEW and IMPROVED describe source capabilities; they do not imply superiority or performance gains.

Labels:
- **NEW** — V7 capability verified to be absent in the inspected V6 source.
- **IMPROVED** — both versions provide the capability and V7 has a concrete implementation or validation change.
- **EXISTING** — substantially the same user capability exists in both.
- **EXPERIMENTAL** — implemented in V7 but not fully stable or qualified.
- **NOT SUPPORTED** — the stated capability is absent from V7's declared scope.
- **UNVERIFIED** — available evidence is insufficient to determine the actual status.

## Executive comparison

| Area | Status | V6 baseline and V7 evidence |
|---|---|---|
| AutoML discovery | IMPROVED | Both contain candidate discovery/search. V7 adds its Rust ACR and native optimizer-discovery path; no comparative quality or speed result is established. |
| Classification | EXISTING | Both expose AMDEClassifier and tabular model search. |
| Regression | NEW | AMDERegressor is present in V7; no AMDERegressor class was found in the inspected V6 release branch. V7 regression tests pass locally. |
| Model selection | EXISTING | Both select among candidate estimators or update rules; no V7 superiority claim is supported. |
| Preprocessing | IMPROVED | Both preprocess tabular data. V7 adds stricter feature-order/schema contracts and training-only fit behavior, with regression tests. |
| AlgIR | IMPROVED | V6 already has AlgIR and a C99 register VM. V7 adds Rust-side validation/parity and maintains float64/signed-zero semantics. |
| E-Graph | IMPROVED | V6 has a Python E-Graph. V7 adds a Rust implementation and parity/IEEE-754 guards; its expanded implementation remains experimental. |
| ACR | IMPROVED | V6 has hardware profiling, planning, and scheduling. V7 adds Rust ACR task/device routing. The memory limit is advisory. |
| Python execution | EXISTING | Both provide Python APIs and execution paths. |
| Rust/PyO3 | EXPERIMENTAL | No PyO3 extension was found in the inspected V6 release source. V7 provides a separately packaged Rust/PyO3 abi3 binding; its full cross-platform qualification is incomplete. |
| C99 native kernels | IMPROVED | V6 already contains the C99 AlgIR kernel and portable core. V7 hardens ABI, alignment, buffer, NULL, and cross-version lifetime checks; it does not introduce C99 itself. |
| SIMD and parallelism | EXPERIMENTAL | V6 uses NumPy/native libraries and optional Torch paths. V7 reports scalar, SSE4.2, and AVX2+FMA CPU paths and includes Rayon. Exact platform performance has not been benchmarked. |
| GPU architecture | EXPERIMENTAL | V6 contains optional Torch CUDA/MPS execution. V7 can compile its optional wgpu route and enumerate Vulkan/DirectX devices; no V7 GPU execution qualification is available. V7 reports cuda_used=false. |
| N-D computing | NOT SUPPORTED | V7 does not claim general N-dimensional tensor or arbitrary shader semantics. Native coverage is for bounded optimizer-state vectors and tested 1D/2D shapes. |
| Resource Intelligence | IMPROVED | Both report hardware and schedule work. V7 ACR exposes native task/device routing; memory_limit_mb is advisory, not enforcement. |
| Budget management | IMPROVED | Both support bounded search. V7 adds ACR workload budgets and explicit route metadata; OS-level hard resource containment is absent. |
| Guardian/runtime recovery | EXISTING | V6 runtime lifecycle and recovery behavior remain in the shared system. V7 includes fixes and regression coverage, not a new isolation model. |
| Audit ledger | EXISTING | Both include the AMDE hash-chained SQLite/WAL ledger facilities. A local ledger is tamper-evident, not externally immutable. |
| Provenance | IMPROVED | Both record provenance. V7 explicitly treats missing Git metadata or failed Git execution as unavailable rather than fabricating values; the test runs in a temporary isolated repository. |
| Reproducibility | EXISTING | Deterministic seeds, source/runtime information, and evidence checks exist in both. Current V7 outputs still need final-commit and cross-platform qualification. |
| CLI | IMPROVED | Both have command-line tools. V7 adds info, devices, dispatch, and discover diagnostics under amde-v7. |
| Python API | IMPROVED | The estimator API continues from V6; V7 adds regression and the v7 runtime API. |
| Packaging | EXPERIMENTAL | Both build Python artifacts. V7 adds a separate Rust abi3 wheel and a compiled C99 path. Current wheel/sdist and native wheel passed local Windows checks but were built from a dirty source snapshot. |
| Cross-platform support | UNVERIFIED | Metadata/workflows declare a broad Python and OS matrix. Current local qualification is Windows x64/Python 3.14.7 only; exact-candidate CI on every declared platform is outstanding. |
| Developer diagnostics | IMPROVED | V7's info/devices/dispatch commands expose native availability and routing details. Diagnostics do not certify that a reported device completed work. |
| Testing and CI | UNVERIFIED | V7 adds native, boundary, parity, and integration tests. The exact current commit has not completed the full remote CI matrix. |
| V7 performance evidence | NOT SUPPORTED | No current V7 candidate benchmark establishes an accuracy, throughput, or general performance advantage. Historical V6 results are not transferred to V7. |

## Technical notes

### AutoML, estimators, and preprocessing

V6 and V7 both provide tabular classification search and model-selection behavior. The inspected V6 release branch exports AMDEClassifier; V7 also exports AMDERegressor. The local V7 quickstart was exercised on scikit-learn breast-cancer classification and diabetes regression datasets. It verifies basic fit/predict/score behavior only and is not a comparative model-quality result.

V7's preprocessing tests cover data-frame/array input contracts, consistent feature ordering, and rejecting incompatible columns. The notebook path splits data before fitting preprocessing and fails closed if its pinned OpenML input cannot be loaded. These controls improve workflow integrity; they do not make the in-process holdout guard an adversarial sandbox.

### AlgIR, E-Graph, ACR, and native code

AlgIR and the C99 VM predate V7. The V7 change is the added Rust/PyO3 implementation, validation at native boundaries, and explicit Python/Rust behavior checks. The E-Graph changes remove rewrites that can change floating-point grouping, clipping, NaN/infinity behavior, or signed zero. These are correctness changes, not evidence of faster execution.

V7's ACR routes described tasks and reports available backends. A reported memory budget is metadata and must not be represented as an enforced cap. C99 extension and portable DLL loading were both exercised in dependency-isolated Windows installs. The separate Rust extension loaded in those environments and reported AVX2+FMA on the local machine.

### GPU and portability

The V7 native package may be built with wgpu support. Device enumeration through a Vulkan or DirectX driver is evidence of discovery only; this work did not qualify a GPU computation. CUDA was not used. Current Windows/Python 3.14 results do not validate Linux, macOS, other Windows toolchains, or Python 3.10–3.13.

### Audit, provenance, and science

V6 and V7 both retain local audit facilities. The V7 provenance regression prevents inherited malformed Git configuration from contaminating the test repository and preserves honest failure reporting in production. Local checksum and hash-chain files can be modified by a user with filesystem access; independent storage is needed for stronger immutability.

Historical V6 experiments and the repository's historical digits fixture are explicitly tied to their own versions and protocols. The V7 benchmark report makes no current-candidate superiority claim. A future comparison must pin both source revisions, datasets, seeds, budgets, hardware, dependencies, exclusions, and raw evidence before drawing conclusions.

## Sources

- V6 baseline branch: `origin/release-amde-automl`; `pyproject.toml`; `src/amde/wrapper.py`; `src/amde/v6/{ir,egraph,backends,hardware,planner,scheduler}.py`; `src/amde/v6/_native/`.
- V7 source: `src/amde/v7/`; `rust/crates/amde_{algir,egraph,acr,py}/`; `src/amde/preprocessing/tabular.py`; `src/amde/validation/split.py`; `tests/unit/test_v7_*.py`.
- Qualification: `V7_ALPHA_ACCEPTANCE_MATRIX.md`, `V7_ALPHA_QUALIFICATION_REPORT.md`, `V7_ALPHA_BENCHMARK_REPORT.md`, and `V7_ALPHA_KNOWN_LIMITATIONS.md`.
