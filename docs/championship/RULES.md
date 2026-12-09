# AMDE Championship Arena — Competition Rules (`1.0.0`)

## 1. Strict Track Separation Rules

### Championship 01: AutoML Championship
1. **System Class Separation:** `complete_automl_system`, `model_only`, and `tabular_foundation_model` are never combined into a single primary championship ranking.
2. **Hardware Track Separation:** `cpu_only` and `gpu_supported` entrants compete on separate tracks unless an explicit hardware-normalized side-table labels each entrant's hardware allocation.
3. **Generalization Regime Separation:** `iid` splits remain completely separate from `beyond_iid` splits (grouped, forward temporal, and covariate shift).
4. **Budget Fairness:** Competitors under `evaluation_budget` (identical max trials / evaluations) are compared separately from `compute_budget` (identical wall-clock time, CPU cores, thread caps, and RAM limits).

### Championship 02: Discovery Championship
1. **Engine vs. Artifact Separation:** Discovery engines (`amde_v6_full`, `optuna_tpe_discovery`, `regularized_evolution_discovery`, `openevolve`, etc.) are ranked strictly on their discovery ability under shared search budgets; their output programs are emitted as immutable `CandidateArtifact` objects evaluated in Championship 03.
2. **LLM Disclosure Separation:**
   - `model_free_non_llm`: zero LLM inference calls.
   - `llm_assisted_standardized`: identical pinned model, prompt budget, token budget, and API cost cap.
   - `llm_assisted_byom`: entrant-supplied model with mandatory provider, model version, token count, and estimated USD cost disclosure.
3. **Three-Tier Holdout Separation:** Search engines may only observe Discovery tasks during search and Validation tasks for hyperparameter/LR selection; Sealed OOD tasks (`SealedOODSuite`) are opened once by the referee strictly after discovery halts.

### Championship 03: Novelty & Generalization Championship
1. **Multi-Dimensional Evaluation:** No algorithm artifact is judged by a single scalar score. Every candidate carries `(novelty_class, nearest_prior_art_similarity, ood_mean_score, stability, deterministic_parity, failure_count)`.
2. **Minimum Novelty Thresholds:** Candidate artifacts are tested via exact canonicalization, behavioral probing, and 11+ prior-art reference optimizers before entering human review.

## 2. Disqualification & Integrity Rules
- Reading held-out `X_test` / `SealedOODSuite` during search or tuning triggers immediate disqualification (`LeakageAuditResult.passed == False`).
- Any tampering with `SHA256SUMS.txt`, `results.json`, or `manifest.json` invalidates the run bundle via `amde-arena verify`.
- Writing non-RFC-8259 JSON values (`NaN`, `Infinity`) is rejected by both serializer and verifier.
