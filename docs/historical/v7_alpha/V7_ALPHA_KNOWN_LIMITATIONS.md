# AMDE V7 Alpha Infinity — Known Limitations

**Current public status:** Alpha / pre-release `7.0.0a1`  
**Published:** 2026-12-12  
**Merged source commit:** `9340a38d588914171a86f7b437abdaae40192453`  
**Purpose:** A current user-facing limitations register. Historical pre-release gate records remain preserved in [the qualification report](V7_ALPHA_QUALIFICATION_REPORT.md) and [acceptance matrix](V7_ALPHA_ACCEPTANCE_MATRIX.md).

V7 Alpha is publicly released, but it is not a Stable release. The pre-release NO-GO decisions recorded on 2026-12-11 describe earlier candidates before the final exact-candidate checks, merge, and publication on 2026-12-12. Their historical findings have not been deleted.

## 1. Scientific and evaluation limitations

### OOD learning-rate selection

A source-level review after Alpha publication identified a methodological issue in the OOD evaluation path: the evaluator can select the best learning rate by evaluating the OOD task suite itself, rather than freezing the learning rate selected on validation before opening OOD evaluation.

Selecting a hyperparameter using the same OOD tasks used for reporting can bias the reported OOD score upward. Therefore:

- OOD results produced by the affected path must be treated as exploratory.
- They must not be presented as unbiased evidence of generalization to unseen tasks.
- V7.1 must freeze the validation-selected learning rate before OOD evaluation.
- The rule must be enforced and tested in both Python and Rust implementations.
- Affected experiments must be rerun under a documented protocol.

This is a specific issue in the OOD evaluation path. It does not mean every AMDE model fit or every historical result is automatically invalid.

### No demonstrated performance or accuracy superiority

- No qualified current V7-vs-V6 benchmark establishes a speed advantage.
- No qualified current V7 experiment establishes higher predictive accuracy than V6 or another AutoML tool.
- Rust, SIMD, and a native wheel are implementation facts, not proof of a performance benefit.
- Historical V6 measurements remain tied to their original source revisions and protocols; they must not be relabelled as V7 results.

## 2. Runtime, resource, and native limitations

- **ACR memory budget:** `memory_limit_mb` is advisory metadata. ACR does not enforce an operating-system process memory cap.
- **GPU:** Optional `wgpu` device discovery is experimental. A listed device does not prove that a GPU workload completed correctly. The V7 native core does not require CUDA.
- **Rust/PyO3:** `amde-v7-native` is distributed separately from `amde-automl`. Use matching release versions. If the extension is absent, supported operations may use Python fallback paths with different performance characteristics.
- **C99:** C99 extension/shared-library availability depends on the published wheel or the local build toolchain. Ordinary users should prefer the matching prebuilt release wheel.
- **Holdout boundary:** The sealed holdout mechanism is an in-process workflow guard, not an OS sandbox and not protection against hostile code running in the same Python process.
- **N-dimensional scope:** The current optimizer IR/native task coverage does not establish general-purpose N-dimensional tensor semantics, arbitrary spatial operators, or arbitrary WGSL shader compilation.

## 3. Platform and dependency limitations

The official Alpha artifacts target:

| Component | Published target |
|---|---|
| Main Python wheel | Windows AMD64 and Linux x86_64 |
| Python versions | CPython 3.10–3.14 |
| Rust/PyO3 wheel | Separate Windows AMD64 and Linux x86_64 `abi3` wheels |
| macOS combined distribution | Not published in this Alpha |

Do not install a wheel built for another operating system or CPU architecture. macOS and ARM64 compatibility are V7.1 targets, not current Alpha promises.

Additional boundaries:

- Project metadata declares scikit-learn `>=1.3`; the complete dependency interval has not been qualified as a full compatibility matrix.
- Optional model families and optional extras can change which candidate families are available.
- The native runtime and optional GPU route are dependent on compatible platform artifacts, CPU features, drivers, and runtime libraries.
- “Supports every device” is not a supported claim. Use the published and tested matrix only.

### Windows LightGBM/OpenMP import order

On Windows, an unsafe OpenMP runtime import order can cause the LightGBM candidate-evaluation path to fail closed with an `EvaluationError`. When LightGBM evaluation is required, start a fresh Python process and import AMDE before importing components that load the conflicting scikit-learn/OpenMP runtime. The behavior and workaround should be requalified on the actual Python/dependency combination being used.

## 4. Alpha release boundary

- Public APIs and implementation details may change before V7.1 Stable.
- The GitHub release is a pre-release; it must not be represented as a production-certified Stable release.
- The release qualification workflows establish the specific checks recorded in PR #21. They do not prove every possible dataset, device, driver, model family, or external deployment is safe.
- Do not use this Alpha version for safety-critical decisions without a separate, appropriate validation process.

## 5. Historical pre-release findings

The original pre-publication acceptance and qualification reports are preserved as dated evidence. Their 2026-12-11 NO-GO status refers to an earlier candidate and the outstanding gates at that time. The post-release addendum records the subsequent merge, exact-candidate checks, packaging, and publication on 2026-12-12.

The unresolved or unrecovered identifiers `V7-F01` through `V7-F08` remain unknown unless supported by a separately recovered source record. They must not be assigned guessed descriptions or dispositions.

## 6. V7.1 remediation priorities

1. Correct OOD hyperparameter selection and rerun affected experiments.
2. Fix all independently confirmed critical and major defects without treating unverified hypotheses as confirmed bugs.
3. Simplify installation and separate core dependencies from optional model/native extras where technically safe.
4. Provide a beginner-first CSV/DataFrame workflow, clear progress and result summaries, useful diagnostics, and actionable errors.
5. Qualify Windows, Linux, and macOS and x86_64/ARM64 only where CI and clean-install tests pass.
6. Keep CPU as a reliable default; make native acceleration optional and observable; only advertise GPU execution after end-to-end qualification.
7. Publish reproducible compatibility, serialization, benchmark, and known-limitation evidence.

See [V7.1 Stable Product Requirements](../../V7_1_STABLE_PRODUCT_REQUIREMENTS.md).
