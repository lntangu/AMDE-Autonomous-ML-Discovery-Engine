# AMDE 7.0 — Autonomous Discovery Prior Art, Research Gap & Design

**Status:** Experimental Research Specification (Branch: `research/amde-v7-rust-native-acr`)  
**Scope:** Algorithmic improvements in `src/amde/v7/discovery.py` evaluated strictly against AMDE V6 (`SE_QDM_Engine`), classical baselines (`Random`, `StandardGP`, `RegEvo_LionStyle`), and 6 human-designed optimizers under zero-leakage Discovery → Validation → Sealed OOD splits.

---

## 1. Current Prior Art Landscape (2023–2026)

| System / Family | Core Mechanism | Search Space | Key Strengths | Known Limitations / Cost Profile |
| :--- | :--- | :--- | :--- | :--- |
| **AlphaEvolve** (DeepMind, 2025) | LLM-guided evolutionary code mutation + multi-evaluator cascade + MAP-Elites-style archive | Arbitrary source files (Python/C++/kernels) | Discovers breakthroughs on open math & systems kernels | Closed proprietary frontier-LLM loop; high API cost & non-deterministic external LLM dependency; not locally reproducible without proprietary endpoints |
| **FunSearch** (Romera-Paredes et al., *Nature* 2024) | Island-based evolutionary program search with LLM mutation over priority functions | Single-function Python skeletons | Strong combinatorial heuristics | High LLM token burn; no algebraic equivalence reduction; high duplicate rate |
| **OpenEvolve / ShinkaEvolve** (2025) | Open-source evolutionary code discovery with island archives, diff-based LLM mutations, and novelty/bandit sampling | General Python programs | Reproducible open-source scaffolds for LLM-driven code search | Requires external LLM inference; evaluation throughput still bottlenecked by Python interpreter |
| **Lion / AutoML-Zero / Symbolic RegEvo** (Chen et al., 2023; Real et al., 2020) | Regularized (aging) evolution with warm-start/functional hash dedup over symbolic update graphs | Typed optimizer or ML primitive graphs | Zero external API dependency; discovers compact, interpretable symbolic rules (e.g., Lion) | Sample-inefficient without behavioral screening or surrogate pre-ranking; sensitive to brittle LR spikes |
| **Learned Optimizers (VeLO / L2O)** (Metz et al., 2022) | Meta-trained neural parameter-update networks | Dense neural weights | Strong in-distribution adaptation | Opaque weights; poor interpretability; high meta-training compute; out-of-distribution drift |
| **MAP-Elites / Quality-Diversity (QD)** (Mouret & Clune, 2015) | Grid archive indexed by low-dimensional behavioral descriptors | Arbitrary parameterized or symbolic policies | Maintains stepping stones across diverse behavioral niches | Purely reactive evaluation: spends full budget evaluating unpromising mutations before filtering |
| **Hyperband / ASHA** (Li et al., 2020) | Asynchronous successive halving across fidelity rungs (steps/epochs) | Hyperparameters / architectures | Large wall-clock compute speedup via early pruning of poor candidates | Can bias against slow-starting algorithms if rung 1 is too short; must NOT be conflated with matched full-eval budgets |
| **Optuna / FLAML / AutoGluon** | TPE/CMA-ES HPO, Cost-Frugal Optimization (CFO), multi-layer stack ensembling | Tabular ML pipelines & HPO spaces | Dominant open-source tabular AutoML systems | Search over fixed human-engineered model/HPO libraries rather than synthesizing novel algebraic update algorithms |
| **AMDE V6 (`SE_QDM_Engine`)** | Typed AlgIR + E-Graph algebraic dedup + 4D Behavioral MAP-Elites + Wake-Sleep motif extraction + online operator bandit | Symbolic optimizer update rules (`m`, `v`, `delta`) | Zero-prior, zero-API, reproducible, algebraic+behavioral deduplication, sealed OOD verification | (1) Evaluates every surviving mutation blindly without a behavioral surrogate; (2) No gradient scale-invariance filter before full eval; (3) Ranks elites only by single-best-LR mean Discovery score (vulnerable to brittle single-LR overfitting); (4) Python evaluation loop limits compute-budget throughput |

---

## 2. Identified Research Gaps in AMDE V6

Forensic analysis of AMDE V6's discovery logs and V2.1 Championship Arena results highlights four concrete, testable defects:

1. **Blind Post-Probe Evaluation (No Acquisition Surrogate):**  
   After E-Graph canonicalization and the 3-trajectory `BehavioralProbe`, V6 immediately spends a full 24-rollout Discovery evaluation (6 tasks × 4 LRs) on every valid mutation. Because Rust now evaluates E-Graph + BehavioralProbe in `<0.15 ms`, generating a candidate pool of `K = 12` unique valid proposals costs `<2 ms`—less than 1% of a full Discovery evaluation in Python, and negligible even in Rust—creating an opportunity for **cheap behavioral surrogate acquisition**.
2. **Scale-Explosion Leakage into Full Evaluation:**  
   V6's `BehavioralProbe` tests gradients of scale `0.05` to `20.0`, but does not test extreme `100x` gradient spikes (which occur on high-condition-number tasks like `OOD1_highdim_quad` with $\kappa = 5000$ and early steps of `OOD4_digits_mlp`). Unnormalized polynomial update rules pass the V6 probe and waste Discovery budget before diverging on OOD.
3. **Single-LR / Mean-Only Selection Bias:**  
   V6's `evaluate_program_on_tasks` picks the single best LR from `(0.003, 0.01, 0.03, 0.1)` and optimizes the arithmetic mean across tasks. A candidate that scores `0.95` on 5 easy tasks at `lr = 0.1` but collapses to `0.05` on 1 hard task or diverges at `lr = 0.03` can outrank a smooth, well-conditioned adaptive rule that generalizes better to Sealed OOD.
4. **Conflation of Sample Efficiency and Wall-Clock Throughput:**  
   V6 runs sequential Python task loops (`~12.9s` for 30 evals), leaving multi-core CPU throughput unused during single-run search. Separating **`eval_budget`** (matched full-evaluation sample efficiency) from **`compute_budget`** (matched wall-clock time using Rust fused rollouts + bounded Rayon batching + optional 2-rung ASHA screening) makes both axes scientifically auditable without distorting either protocol.

---

## 3. AMDE V7 Discovery Mechanisms (`src/amde/v7/discovery.py`)

AMDE V7 keeps V6's zero-prior fairness rule (**no seeded Adam/Lion**, identical AlgIR primitives, identical frozen task suites, zero OOD leakage) and adds four orthogonal, toggleable mechanisms:

1. **Zero-Cost 100x Scale-Invariance Probe (`use_scale_invariance_probe=True`):**  
   Extends `BehavioralProbe` inside Rust (`amde_algir::behavioral_probe_native`) with a 2-step `100x * sym_grad` probe at `lr = 0.1`. Candidates that diverge (`NaN/Inf/Clamp`) are rejected at zero task-evaluation cost; surviving candidates receive a continuous `scale_stability` $\in (0, 1]$ feature (`1 / (1 + 0.15 * overshoot)`).
2. **Pool-Based Behavioral UCB Surrogate (`use_surrogate_pool=True`, `pool_size=12`):**  
   Once `surrogate_warmup = 12` evaluated candidates are collected, each discovery iteration generates up to `K = 12` unique E-Graph-canonicalized, probe-valid proposals from the QD archive + `OnlineOperatorBandit` + `MotifLibrary`. Each proposal is embedded into a deterministic 16-D behavioral-structural feature vector:
   - 4D behavioral descriptor (`complexity_norm`, `sign_dominance`, `scale_adaptivity`, `memory_persistence`),
   - `scale_stability` from the 100x probe,
   - 3 normalized AST sizes (`m_expr`, `v_expr`, `delta_expr`),
   - 8 normalized operator-family frequencies.
   A closed-form L2-regularized Ridge regressor ($\alpha = 1.0$) predicts expected objective value, paired with standardized $k$-NN distance uncertainty ($\beta = 0.35$) to form a deterministic UCB score. Only the highest-UCB candidate(s) consume task evaluations.
3. **Stability-Regularized Selection Objective (`use_stability_regularization=True`):**  
   Computed strictly from existing `per_task` and `per_lr_scores` outputs (**zero additional rollouts**):
   $$S_{\text{stab}} = 0.65 \cdot F_{\text{raw}} + 0.20 \cdot \text{CVaR}_{25\%}(\text{tasks}) + 0.15 \cdot (F_{\text{raw}} \cdot R_{\text{LR}}) - 0.002 \cdot C_{\text{norm}}$$
   where $\text{CVaR}_{25\%}$ is the worst-quartile mean across tasks and $R_{\text{LR}} \in [0, 1]$ is the ratio of adjacent-LR mean fitness to best-LR fitness. Importantly, **all reported Discovery, Validation, and Sealed OOD benchmark scores still use the exact unmodified V6 raw fitness $F_{\text{raw}}$** so every head-to-head comparison is apples-to-apples.
4. **Strictly Separated Budget Protocols (`protocol="eval_budget"` vs `protocol="compute_budget"`):**
   - `eval_budget`: Hard cap on full-suite evaluations; ASHA early-stopping is **disabled** so 1 evaluation in V7 equals 1 evaluation in V6/Random/GP/RegEvo.
   - `compute_budget`: Hard cap on wall-clock seconds (`time_budget_s`); evaluates batches in parallel via bounded Rust Rayon (`native_eval_batch`, `workers=4`) with optional 2-rung ASHA screening (`max_steps_override=25` rung-1 -> top-25% promoted to full steps).

---

## 4. Falsifiable Hypotheses & Honest Reporting Contract

- **H1 (Execution Throughput):** Rust fused rollouts + bounded Rayon reduce per-evaluation wall-clock time by $\ge 10\times$ vs V6 `pure_python` / `compiled_numpy` on the frozen Discovery/Validation suites while preserving `<1e-10` parity on smooth deterministic tasks.
- **H2 (Sample Efficiency — `eval_budget=60`, 10 seeds):** On strictly matched evaluation budgets, AMDE V7 improves or matches AMDE V6 and classical baselines on Sealed OOD raw fitness, evaluated via exact paired sign-flip permutation tests ($2^{10} = 1024$ permutations) with Holm-Bonferroni correction. **Null-result clause:** If Holm-adjusted $p \ge 0.05$ against AMDE V6 on Sealed OOD at `eval_budget=60`, the result MUST be reported as `INCONCLUSIVE / NO_SIGNIFICANT_GAIN`, never spun as a win.
- **H3 (Compute Efficiency — `compute_budget=2.0s`, 5 seeds):** Under strictly matched wall-clock budgets on identical hardware, AMDE V7 evaluates substantially more unique full candidates than Python V6 and achieves higher Discovery/Validation/OOD quality or transparently reports any failure to generalize.
- **Zero-Leakage Invariant:** `SealedOODSuite` is never touched during search or validation selection; it is opened at most once per seed to evaluate the single final Validation-selected candidate (and baselines).
