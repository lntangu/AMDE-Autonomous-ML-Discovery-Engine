# AMDE v6 Repository Forensic Audit

**Date:** 2026-12-07  
**Baseline Commit:** `bbea26718e6bfa412639af6a94d48666bb670013` (`maintenance/amde-v5.1.1-ci-repair`, CI run `47655532599` 8/8 PASS)  
**Target Branch:** `research/amde-v6-foundation`

---

## 1. Executive Summary of Existing Codebase

Repository inspection across `src/amde/` reveals **27,427 lines of Python** organized across **three distinct historical architectural layers** that coexist inside the same package:

1. **Layer 1 — Early Research Orchestrator & Optimizer DSL (`v1/v2`)**
   - Core modules: `src/amde/orchestrator.py` (2,289 LOC), `src/amde/runtime/amde2.py` (2,240 LOC), `src/amde/storage/ledger.py` (898 LOC), `src/amde/models/trainer.py` (649 LOC), `src/amde/discovery/dsl.py` (472 LOC), `src/amde/discovery/genome.py` (365 LOC), `src/amde/search/open_ended.py` (174 LOC), `src/amde/evaluation/isolation.py` (356 LOC), `src/amde/evaluation/generalization.py` (260 LOC), `src/amde/research/{ablation,hypotheses,statistics}.py` (569 LOC).
   - **Capabilities observed in code:** Implements a safe JSON AST expression language (`dsl-v1`/`dsl-v2`) evaluated elementwise in pure Python for scalar weight/bias/momentum/velocity update rules (`w_update`, `b_update`, `m_update`, `v_update`), schema-checked JSON genomes (`Levels A–D`), subprocess isolation with worker RSS monitoring (`WorkerJob`), preregistered falsifiable hypothesis evaluation, and paired family-level statistical audits (`audit_generalization`).
2. **Layer 2 — EGADA Tabular Discovery Prototype (`v3`)**
   - Core modules: `src/amde/discovery/engine.py` (296 LOC, `AMDE3DiscoveryEngine`), `src/amde/discovery/memory.py` (161 LOC), `src/amde/discovery/strategies.py` (230 LOC), `src/amde/discovery/controller.py`, `src/amde/discovery/surrogate.py`.
   - **Capabilities observed in code:** Multi-strategy portfolio with discounted Thompson Sampling (`EGADAController`), `Elasticity`/`ParetoArchive`, `EliteArchive`, `NegativeMemory`, and `CandidateDeduplicator`.
3. **Layer 3 — Production Tabular AutoML & Super Learner (`v4/v5.1.1`)**
   - Core modules: `src/amde/wrapper.py` (1,201 LOC, `AMDEClassifier`, `DynamicStackingEnsemble`), `src/amde/engine.py` (550 LOC, `AMDE4Engine`), `src/amde/evaluation/pipeline.py` (699 LOC), `src/amde/preprocessing/tabular.py` (550 LOC), `src/amde/ledger/event_ledger.py` (424 LOC), `src/amde/validation/split.py` (351 LOC), `src/amde/space/search_space.py` (308 LOC).
   - **Capabilities observed in code:** Scikit-Learn compliant AutoML classifier wrapping 7 fixed tabular model families (`lgbm`, `xgboost`, `catboost`, `tree_ensemble`, `mlp`, `linear`, `kernel_svc`), OOF stacking, duplicate-aware data splitting, and tamper-evident SQLite WAL SHA-256 `EventLedger`.

---

## 2. Verification of Documentation Claims vs Source Code

| Document Claim | Code Reality Verified | Status |
| :--- | :--- | :--- |
| `README.md`: "AMDE v5.0... 7 distinct model families... TabularPreprocessor... DynamicStackingEnsemble" | Verified in `src/amde/wrapper.py`, `space/search_space.py`, `preprocessing/tabular.py`, `evaluation/pipeline.py`. However, `README.md` omits Layers 1 & 2 (`discovery/dsl.py`, `orchestrator.py`, `quantum/`) completely. | **PARTIAL / SCOPE-OMITTED** |
| `README.md:311` BibTeX cites `Version 5.1.0`; `pyproject.toml:7` & `src/amde/__init__.py` use `5.1.1` | BibTeX snippet in `README.md` is stale by one patch release (`5.1.0` vs `5.1.1`). | **MINOR DRIFT** |
| `docs/AMDE_5_ARCHITECTURE.md:5` lists `License: Apache-2.0` | `pyproject.toml:11`, `LICENSE`, and `README.md:322` specify `MIT`. | **DOCUMENTATION CONFLICT** |
| `README.md:29` notes `SealedHoldoutTest` is an in-process Python barrier | Confirmed in `src/amde/evaluation/sealed.py` and `src/amde/wrapper.py` (unlike `evaluation/isolation.py` which uses `multiprocessing` `spawn`). | **VERIFIED** |

---

## 3. Architectural Debt & Bottlenecks Blocking Frontier Discovery

1. **Fixed Tabular AutoML Ontology in v4/v5 (`SearchSpace`):** `src/amde/space/search_space.py` only searches hyperparameters of 7 hardcoded Scikit-Learn / GBDT estimators. It cannot express, synthesize, or discover new algorithms or learning rules.
2. **Scalar-Only Elementwise Expression Bottleneck in `dsl.py`:** `src/amde/discovery/dsl.py` operates strictly on Python floats per parameter element inside pure-Python nested loops (`models/trainer.py`). It lacks:
   - Vectorized array types (`VEC` vs `SCALAR`), cross-parameter reductions (`rms_norm`, `mean_dot`, `max_abs`), and previous-step memory (`prev_g`, `prev_x`), preventing discovery of norm-adaptive, curvature-aware, or coupled vector methods.
   - Algebraic equality saturation: `canonicalize_expr` (`dsl.py:162-180`) performs only shallow single-pass constant folding, operand sorting on 5 commutative ops, and basic neutral elements (`dsl.py:165-168` explicitly warns it cannot collapse multi-step algebraic equivalence).
3. **Hardcoded Tabular Negative Memory:** `src/amde/discovery/memory.py:140-148` embeds a 2D vector `[family_idx, norm_lr]` over 5 hardcoded AutoML families; it cannot index general program behavior, failure modes, or behavioral diversity niches.
4. **Absence of Sub-Program Library Learning (Motif Abstraction):** Neither `search/open_ended.py` nor `engine.py` compresses recurring successful subexpressions from archives into reusable abstractions.
5. **Static Discovery Policies:** `EGADAController` tunes arm weights over 3–4 fixed proposal operators but cannot adapt its own QD parent sampling balance, E-Graph/motif probabilities, constant-polishing budget, or bandit learning rate across problem distributions.
6. **Duplicated Plumbing Across Layers:** Two separate `EventLedger` / `Ledger` implementations (`ledger/event_ledger.py` vs `storage/ledger.py`), two separate `ParetoArchive` / `CandidateDeduplicator` pairs (`archive/` vs `discovery/`), and 4,500+ LOC of CLI/process relay code in `orchestrator.py` and `runtime/amde2.py` tightly coupled to legacy `RunConfig` checkpoints.

---

## 4. Reusable Components & v6 Isolation / Migration Strategy

| Disposition | Components | Technical Rationale for v6 |
| :--- | :--- | :--- |
| **Preserve & Reuse Directly** | `amde.research.statistics` (`paired_sign_flip`, `bootstrap_mean_ci`, `holm_bonferroni`, `power_analysis`), `amde.research.hypotheses`, `amde.research.ablation`, `amde.evaluation.generalization`, `amde.ledger.event_ledger.EventLedger`, `amde.core.identity.canonical_json`, `amde.runtime.supervisor` | Dependency-free, rigorously tested in CI (411 unit tests + 14 integration gates), enforces exact family-clustered statistical validity, SHA-256 tamper-evident WAL logging, and clean Windows/Linux lifecycle. |
| **Preserve Untouched (v5 Line)** | `amde.wrapper`, `amde.engine` (`AMDE4Engine`), `amde.preprocessing.tabular`, `amde.evaluation.pipeline`, `amde.validation.split`, `amde.space.search_space` | Production v5.1.1 AutoML line; must remain untouched on `maintenance/release` branches without regression risk. |
| **Replace Inside `src/amde/v6/`** | `discovery/dsl.py` $\rightarrow$ **`amde.v6.ir`** (`AlgIR`: typed `VEC`/`SCALAR` stateful multi-register vectorized IR); shallow `canonicalize_expr` $\rightarrow$ **`amde.v6.egraph`** (Union-Find congruence-closure E-Graph + behavioral probe); tabular `NegativeMemory` $\rightarrow$ **`amde.v6.qd_archive`** (`BehavioralMAPElites` + Wake-Sleep `MotifLibrary`); static search $\rightarrow$ **`amde.v6.engine`** + **`amde.v6.meta_policy`** (controlled versioned `SearchPolicyGenome`). | Directly resolves every representational, deduplication, memory, and meta-adaptation limitation blocking frontier discovery on CPU-scale hardware. |
| **Isolate From v6** | `orchestrator.py` (2,289 LOC), `runtime/amde2.py` (2,240 LOC), `storage/ledger.py` (898 LOC), `quantum/`, `discovery/engine.py` | Monolithic v1/v2/v3 coupling creates unnecessary technical debt if imported into v6; retain intact for v5 backward-compatibility tests only. |

---

## 5. High-Value Research Opportunities Identified

1. **Equivalence-Aware Stateful Program Search (E-Graph + Behavioral Probe):** Combining bounded equality saturation with 3-trajectory finite behavioral fingerprinting collapses both algebraic redundancies (`x + 0`, `neg(neg(x))`, commutative/associative reorderings) and numerically indistinguishable candidate programs before spending evaluation budget.
2. **Quality-Diversity + Wake-Sleep Sub-DAG Compression Without LLMs in Critical Path:** Pairing a 4D Behavioral MAP-Elites grid with cross-niche sub-DAG motif extraction discovers compositional algorithmic building blocks deterministically on CPU without LLM API latency/cost.
3. **Budget-Accounted Memetic Constant Polishing:** Treating structural program synthesis and continuous constant tuning in one unified evaluation budget prevents bloated evolutionary trees trying to approximate simple real scalars like $0.9$ or $0.05$.
4. **Controlled Meta-Discovery of AMDE's Search Policy:** Searching and gating AMDE's own `SearchPolicyGenome` via a meta-train / meta-val split directly investigates whether AMDE can improve *how it discovers algorithms* while enforcing strict rollback if meta-validation fails.
