# AIM ULTRA — Architecture Anchor

**Product:** one flagship product, AIM ULTRA. Internal gates are engineering checkpoints, not separate product versions.  
**Status:** architecture/research baseline only; functional AIM ULTRA implementation is not yet present.  
**Date:** 2026-12-19.

## Mission

Build a verification-first, resource-bounded autonomous algorithm/AutoML discovery system that can map its capability frontier, diagnose why it fails, generate informative new challenges, select the smallest justified remedy, discover or compose new methods, and qualify improvements on unseen task-generator families.

AIM ULTRA is not an LLM wrapper and is not a claim of AGI. LLMs are optional proposal/reasoning adapters. They do not own benchmark truth, candidate execution authority, verifier policy, holdout access or promotion decisions.

## Protected baseline

- AMDE V7.1.1 tag: `v7.1.1`
- Protected SHA: `7b033ec7e48f44dcb48f5de8e227ae3a91621c46`
- Never change the tag, commit, stable APIs, published packages or release assets.
- This branch, `research/aim-ultra-foundation`, was created from that exact commit.
- Work in a separate worktree. Preserve the original dirty workspace and the prior AIM V3 worktree.

## Core architecture

1. **Native Discovery Substrate:** typed AlgIR/DSL, reference execution, sound equivalence/canonicalization, Rust/SIMD acceleration behind conformance tests.
2. **Strategic Research Reasoning:** planner, literature analyst, hypothesis proposer, experiment designer, implementer, adversarial critic and result analyst. Roles are replaceable; agent consensus is not proof.
3. **VCFE — Verified Capability Frontier Engine:** capability maps, frontier detection, contrastive diagnostic tasks, controlled causal interventions, minimal remedy selection and machine-readable Capability Gap Certificates.
4. **Challenger / Self-Evolving Task Environment:** generates valid, solvable, provenance-bearing task families, including whole held-out generator mechanisms; tracks solvability, diversity and stepping-stone transfer.
5. **DSE — Discovery Space Evolution:** changes typed operators, abstractions, representations and grammar only when VCFE evidence shows that the current space is insufficient.
6. **Discovery portfolio:** SG-NNE, CE-OCE, WS-CPS, adaptive Meta-Search Evolution and bounded Test-Time Adaptation.
7. **Discovery World Model + Policy/Value:** predicts outcomes, cost, uncertainty and information gain; all decisions remain subject to hard deterministic budgets.
8. **Independent Verification Authority:** schema/type/resource checks, property tests, independent differential semantics, replay, selected formal checks and matched-budget empirical qualification.
9. **Evidence Ledger + Continual Memory:** immutable provenance, raw evidence references, positive/negative results, versioned models and reversible promotion.
10. **Orchestration + Adapters:** resource scheduler, optional LLM/MCP/Hermes, optional GPU and compiler/storage backends.

## DSE classification rule

- Type 1: macro/cache; no new semantics.
- Type 2: compressive abstraction; better sample/search efficiency but no new expressivity.
- Type 3: semantics-new operator.
- Type 4: representation change.
- Type 5: grammar/meta-space change.

Type 1/2 are legitimate engineering gains, but cannot be reported as expressive-power expansion. Type 3/4/5 require evidence against the old space, explicit assumptions and independent verification.

## Non-negotiable trust boundaries

- No unrestricted generated Python, `eval`, `exec`, arbitrary imports or candidate network access.
- Proposers cannot modify verifier, evaluator, sealed holdouts, trusted references or promotion thresholds.
- Determinism self-check is not independent semantic evaluation.
- Metadata-only dataset IDs are not a materialized-data fingerprint.
- Subprocess + Job Object is resource containment, not a hardened sandbox for arbitrary hostile native code.
- Historical GC2/Benchmark1008 results are regression/development evidence, not sufficient unseen-family generalization evidence.
- Report skipped, blocked, timed-out and failed runs; never hide denominator changes.

## +30% target

The engineering target is at least **30% relative improvement in verified target-reaching rate on held-out generator families**, compared with the strongest pre-registered baseline under matched compute budgets. This target is subject to confidence intervals and guardrails: no evaluator leakage, no increase in false promotions, no critical verifier regression and no hidden compute/API advantage.

This is not a calibrated claim that the probability of completing AIM ULTRA has risen by 30%.

## Internal gates

- **Gate 0 — Forensic reconciliation:** verify base SHA, worktree isolation, AIM V3 provenance and reuse matrix.
- **Gate 1 — Trust foundation:** independent semantic reference, materialized-data/split fingerprints, evidence bundle, replay and complete resource accounting.
- **Gate 2 — Discovery Learning Core:** versioned contracts, capability map and validated synthetic diagnostic suite.
- **Gate 3 — VCFE MVI:** contrastive probes, controlled interventions, blinded cause diagnosis and CGCs.
- **Gate 4 — DSE MVI:** Type 1/2 first, then Type 3 only after semantic verification and old-space expressivity tests.
- **Gate 5 — Challenger + co-evolution:** held-out generator families and transfer.
- **Gate 6 — Discovery portfolio:** SG-NNE, WS-CPS, CE-OCE, Meta-Search and bounded TTT; every component must pass ablation.
- **Gate 7 — AIM ULTRA qualification:** pre-registered, matched-budget, multi-seed, unseen-family and independent replication.

## Known AIM V3 issues to re-audit

The previous V3 work was reported as conditionally ready for V8 integration review, not release-qualified or statistically qualified. Prior reports identified:
- no independent AST semantic evaluator;
- dataset registry fingerprints based on metadata/IDs rather than materialized array contents;
- incomplete `executed_steps_k` / peak RSS evidence on some traces;
- platform/resource tests blocked or incomplete;
- a Python-vs-Rust backend confound in one earlier pilot;
- System 1 still experimental;
- subprocess + Job Object not a general hostile-code sandbox.

Do not assume these are fixed without checking the exact source commit and rerunning tests in the new worktree.

## First implementation target

Do not build every subsystem at once. Start with Gate 0 and Gate 1, then a small VCFE diagnostic benchmark with blinded planted causes: search policy, representation, operator/expressivity and resource budget. Measure confusion matrix, false-remedy rate, transfer to held-out generator families, intervention cost and confidence intervals. Stop if the trust boundary is not sound.

## Progress truth

The branch and architecture anchor exist. Functional AIM ULTRA source code, VCFE qualification, DSE/Challenger integration and AMDE V8 integration are not complete. Progress must be reported by weighted deliverables and evidence, not an invented success percentage.
