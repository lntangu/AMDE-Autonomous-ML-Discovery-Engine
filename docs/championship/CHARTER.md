# AMDE Championship Arena — Charter

- **Protocol Version:** `1.0.0`
- **Audit Date:** `2026-12-08`
- **Repository:** `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine`

## 1. Mission

The **AMDE Championship Arena** is an open-source, reproducible competition platform that evaluates:

1. **AutoML & Tabular Learning Systems** — **Championship 01: AutoML Championship**
2. **Autonomous Algorithm-Discovery Engines** — **Championship 02: Discovery Championship**
3. **Discovered Optimizer Artifacts** — **Championship 03: Novelty & Generalization Championship**

Its core engineering commitment is scientific honesty:

- **Never collapse three different scientific questions into one tournament.** An AutoML classifier, a genetic/LLM search engine, and an extracted parameter update formula answer fundamentally different questions.
- **Never conflate local smoke runs with official standings.** Only cryptographically verified runs executed inside the sandboxed official runner with `RunOfficiality.OFFICIAL_SANDBOXED` appear in official championship standings. If no official runs have been executed for a track, the leaderboard reports **`NO OFFICIAL CHAMPIONSHIP RESULTS YET`**.
- **Never automate "proven novel" claims.** Automated 4-layer screening can classify duplicates, parameter tweaks, and structural/functional variants, and flag candidates as `CANDIDATE_NOVEL`, while `INDEPENDENTLY_VALIDATED_NOVEL` strictly requires independent replication plus signed Layer 4 human review.

## 2. Three Separated Championships

| Championship | Primary Evaluated Entity | Primary Tracks / Budget Protocols |
|---|---|---|
| **01. AutoML Championship** | Tabular models, foundation models, complete AutoML systems | `model_only` vs `complete_automl_system` vs `tabular_foundation_model`; `cpu_only` vs `gpu_supported`; `iid` vs `beyond_iid`; `evaluation_budget` vs `compute_budget` |
| **02. Discovery Championship** | Autonomous algorithm-discovery engines | `model_free_non_llm` vs `llm_assisted_standardized` vs `llm_assisted_byom`; `sample_efficiency` vs `compute_efficiency`; Discovery -> Validation -> Sealed OOD referee |
| **03. Novelty & Generalization Championship** | Individual discovered algorithm artifacts | 4-layer novelty screening (canonical AST/E-Graph, multi-regime behavioral probes, prior-art baselines, human review gate) + multi-seed OOD evaluation + deterministic reproduction |

## 3. Anti-Hype Governance Commitments

- Zero synthetic or placeholder official standings.
- Zero cherry-picked subset reporting without explicit scope labeling (`SMOKE_NON_OFFICIAL`, `UNSANDBOXED_LOCAL_NON_OFFICIAL`, `OFFICIAL_SANDBOXED`).
- Failed, timed-out, or unsupported runs remain visible in standings with explicit status counts rather than being silently dropped.
- Untrusted third-party submissions are never executed directly in PR GitHub Actions workflows.
