# AMDE v6 Research Vision

**Current Package Release:** `6.0.0` Stable (experimental `amde.v6` track; originally introduced in `6.0.0b1`)
**Focus:** Sample-efficient symbolic optimization discovery without mandatory cloud LLM or GPU lock-in.

## Core Thesis

Existing frontier algorithm discovery pipelines typically couple expensive cloud LLM sampling to simple evolutionary loops, leaving massive wasted compute on syntactically distinct yet algebraically or behaviorally identical programs. AMDE v6 investigates an orthogonal neuro-symbolic substrate:

1. **Compact Typed IR (`AlgIR`):** Separates persistent state registers (`m_t`, `v_t`, `prev_g`, `prev_x`) from bounded tensor/scalar update expressions.
2. **Saturation-Guided E-Graphs:** Collapses algebraic redundancies prior to fitness evaluation.
3. **Behavioral MAP-Elites & Probe Gating:** Deduplicates functionally identical optimizers across 3 probing trajectories and rejects non-stationary or sign-asymmetric degenerate updates before costly training loops.
4. **Reversible Meta-Discovery:** Tunes discovery operator probabilities only when held-out meta-validation verifies improvement; otherwise rolls back cleanly.

While Campaign 2 demonstrates that surrogate selection across discovery/validation vs. high-condition-number OOD tasks remains an open research problem (`seed=37` `0.4461` OOD vs `seed=23` `0.8383` OOD), AMDE v6 establishes an inspectable, deterministic, reproducible laboratory for CPU-accessible method discovery.
