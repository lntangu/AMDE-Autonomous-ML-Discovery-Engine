# AMDE v6 Architectural Decisions (`ADRs`)

**Date:** 2026-12-07  
**Branch:** `research/amde-v6-foundation`

---

## ADR-001: Typed Stateful Vectorized Algorithm IR (`AlgIR`) Over Raw Python ASTs
- **Decision:** Represent discovered methods as typed (`VEC` / `SCALAR`), bounded (`max_nodes_per_expr=32`, `max_total_nodes=72`, `max_depth=7`), stateful multi-register programs updating `(m, v, prev_g, prev_x)` and producing `delta_x` (`x_{t+1} = x_t - lr * delta_x`). Zero `eval()`/`exec()`.
- **Alternatives Considered:** Raw Python source mutations (`AlphaEvolve`/`OpenEvolve` style) or legacy `dsl-v2` scalar trees (`src/amde/discovery/dsl.py`).
- **Rationale:** Raw Python code mutations suffer syntax invalidity and opaque equivalence without LLMs; scalar `dsl-v2` lacks vector reductions (`rms_norm`, `mean_dot`, `max_abs`) and memory registers (`prev_g`, `prev_x`) needed for dimension-invariant modern optimizers.

## ADR-002: Pure-Python Bounded Equality Saturation (`EGraph`) + 3-Trajectory Behavioral Probe
- **Decision:** Implement an in-process Union-Find congruence-closure E-Graph (`max_iters=4`, `max_eclasses=512`) over sound algebraic axioms (commutativity, associativity, additive/multiplicative/negation/abs/sign/lerp identities, closed constant folding) paired with a deterministic 3-trajectory finite behavioral probe (`BehavioralProbe`).
- **Alternatives Considered:** Syntactic JSON hash cache only (`CandidateDeduplicator` in v5), or Rust `egg` FFI dependency.
- **Rationale:** Syntactic hashing misses algebraic equivalence (such as `add(a, b)` vs `add(b, a)` or `add(a, 0)` vs `a`); pure-Python E-Graph adds sub-millisecond overhead with zero new compiled external dependencies and cross-platform portability across Linux/Windows Python 3.10–3.14.

## ADR-003: Behavioral MAP-Elites (`4x4x3x3`) + Wake-Sleep Motif Library
- **Decision:** Replace tabular `NegativeMemory` with a 144-niche 4D behavioral archive (`complexity`, `sign_dominance`, `scale_adaptivity`, `memory_persistence`) and periodic cross-niche sub-DAG compression (`MotifLibrary.sleep_extract`).
- **Alternatives Considered:** Single-objective top-K elitism or aging regularized evolution (`Lion`-style).
- **Rationale:** Quality-diversity preserves diverse stepping stones (e.g., sign-based vs norm-normalized vs adaptive-moment methods) and lets Sleep extraction harvest subtrees that generalize across multiple niches rather than overfitting one formula.

## ADR-004: Strict Unified Budget Accounting for Memetic Constant Polishing
- **Decision:** Count **every** evaluation inside `polish_constants()` directly against the engine's total evaluation budget (`evals_consumed <= budget`), alongside all initial and mutated candidates.
- **Alternatives Considered:** Uncounted post-hoc or per-candidate local constant tuning.
- **Rationale:** Uncounted local optimization would bias comparisons against `Random`, `StandardGP`, and `RegEvo_LionStyle`. Unified accounting guarantees strict evaluation parity.

## ADR-005: Versioned Reversible `SearchPolicyGenome` for Controlled Meta-Discovery
- **Decision:** Parameterize AMDE v6's search policy (`op_weights`, parent sampling weights, `polish_prob`, `polish_max_evals`, `sleep_interval`, `bandit_eta`, `stagnation_window`) inside a validated SHA-256-versioned `SearchPolicyGenome`. Promote a meta-discovered policy only after passing held-out meta-validation; otherwise roll back cleanly to `SearchPolicyGenome.default()`.
- **Alternatives Considered:** Arbitrary self-modifying Python code (`DGM`-style without formal constraints).
- **Rationale:** Constrained, versioned, empirically gated meta-policies provide measurable self-improvement testability with deterministic rollback safety on 6 CPU cores.

## ADR-006: Zero-Leakage Three-Tier Benchmark Isolation + Independent Differential & PyTorch Verifiers
- **Decision:** Separate tasks into **Discovery (`D1–D6`)**, **Validation (`V1–V4`)**, and single-use token-gated **Sealed OOD (`OOD1–OOD8`)**. Freeze discovered candidate and scalar `lr` strictly before touching `SealedOODSuite`. Independently verify finalists with (1) an independent pure-Python scalar interpreter (`max_abs_diff < 1e-5`), (2) real `torch.autograd` 2-layer MLPs on `Breast Cancer` and `Wine`, and (3) adversarial stability & complexity scaling probes.
- **Rationale:** Eliminates benchmark leakage, prevents metric gaming, and proves whether CPU-discovered `AlgIR` rules transfer cleanly to genuine PyTorch autograd neural networks.
