# AMDE V7 Roadmap: Alpha to Final

This roadmap separates required stabilization from optional research. Every stage begins from an identified source SHA and preserves V6 stable history.

## Stage A — Alpha stabilization

**Goal:** qualify a coherent `7.0.0a1` pre-release with stable Python contracts and bounded native behavior.

Required exit evidence:

- Resolve or recover the original `V7-F01`–`V7-F08` findings; close all P0/P1 defects.
- Pass estimator, preprocessing, AlgIR, E-Graph, ACR, native safety, provenance, and mutation gates.
- Build and install the Python wheel, sdist, and optional native wheel in clean environments.
- Pass exact-SHA CI across every declared platform and Python version.
- Freeze a 100-point acceptance matrix with score at least 95 and every hard gate passing.
- Publish honest limitations and benchmark evidence; do not publish a superiority claim without a reviewed experiment.

## Stage B — Beta engineering

**Goal:** improve supported workflows without expanding unsupported claims.

- Test the declared scikit-learn and Python ranges at their minimum and maximum versions.
- Exercise cancellation, process crash, SQLite WAL recovery, repeated-run reproducibility, packaging rollback, and evidence immutability.
- Profile real CPU/GPU dispatch with multi-trial fair baselines; implement a memory cap only if the API promises one.
- Validate optional GPU paths on named devices and drivers; retain a clear CPU fallback.
- Add persistence, schema migration, and public API deprecation tests.
- Decide whether each experimental Omega/discovery track should be kept, narrowed, or removed based on reproducible utility.

## Stage C — Release candidate

**Goal:** freeze contracts and produce reproducible artifacts.

- Freeze dependencies, data, supported platforms, CLI/API contracts, benchmark protocol, and artifact layout.
- Run the full test matrix, native sanitizers, wheel/sdist installation, notebook checks, and repeated no-mutation suite twice.
- Perform an independent adversarial review of FFI, JSON, bytecode, provenance, privacy, and resource limits.
- Rebuild artifacts from the tagged candidate source in clean CI, verify checksums, inspect archives, and retain signed provenance where available.
- Require review of every P0/P1 defect and every scientific/performance statement.

## Stage D — V7 Final

**Goal:** deliver only capabilities with stable contracts and evidence.

- Establish genuine N-dimensional data/task semantics before marketing arbitrary tensor capability.
- Implement additional spatial or temporal operators only with user requirements, reference implementations, and parity tests.
- Run powered, preregistered multi-seed discovery comparisons on sealed tasks; report negative results and uncertainty.
- Consider agentic or LLM-assisted discovery only after a threat model, cost model, deterministic fallback, and measurable benefit are demonstrated.
- Keep arbitrary WGSL compilation, broad GPU support, and distributed search out of scope until their maintenance and safety costs are justified.

## Current status

The present checkout has not passed Alpha hard gates. The current candidate remains a local draft; see [the qualification report](V7_ALPHA_QUALIFICATION_REPORT.md). No stage is complete by roadmap declaration alone.
