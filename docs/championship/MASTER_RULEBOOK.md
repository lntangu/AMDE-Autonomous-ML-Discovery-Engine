# AMDE World Championship Arena — Master Rulebook (Protocol 1.0.0)

**Version:** `1.0.0`  
**Audit Date:** `2026-12-08`

## 1. Three Independent Championships

1. **Championship 01 — AutoML Championship (`automl`)**
   - Compares complete AutoML frameworks (`complete_automl_system`), single-family model baselines (`model_only`), and tabular foundation models (`tabular_foundation_model`) **strictly within category** (`by_category_and_scope` and `verdicts_by_category`). Cross-category normalization, cross-category ranking, and cross-category verdicts are prohibited (`cross_category_ranking_prohibited=true`).
   - Hardware tracks (`cpu_only` vs `gpu_supported`) and generalization regimes (`iid` vs `beyond_iid` temporal/grouped/shift) remain strictly separated.
   - Fairness invariant: every AutoML system fits ONLY on `(X_train, y_train)` with optional read-only `(X_val, y_val)` tuning (`AMDEv5ClassifierAdapter` strictly fits on `X_train, y_train`). `X_test` and test labels are strictly held out until scoring.
   - Complete-system qualification requires at least 3 complete AutoML systems completing the eligible task suite, `>= 8` datasets, and `>= 5` seeds.

2. **Championship 02 — Autonomous Algorithm Discovery Championship (`discovery`)**
   - Evaluates discovery *systems* (search engines), never conflating search engine performance with individual candidate algorithm novelty.
   - Disjoint tiers: Discovery tasks -> Validation/LR tasks -> `SealedOODSuite` referee tasks.
   - Two separated budget divisions: `sample_efficiency` (matched objective evaluations) and `compute_efficiency` (matched wall-clock time).
   - Model-free engines (`model_free_non_llm`) and LLM-assisted engines (`llm_assisted_standardized`, `llm_assisted_byom`) remain strictly separated; external proprietary/uninstalled frameworks (`alphaevolve_ref`, `funsearch`) remain `PAPER_REFERENCE_ONLY` and never enter measured tables.

3. **Championship 03 — Discovered Algorithm Novelty & Generalization Championship (`novelty`)**
   - Screens frozen candidate `CandidateArtifact` submissions (linked to real `emitted_artifacts` via `--from-discovery-bundle`) against `12` canonical prior-art optimizer references (`sgd`, `momentum`, `nesterov`, `sign_sgd`, `rmsprop`, `adagrad`, `adam`, `adamw`, `lion`, `sophia_diagonal_clip_ref`, `decoupled_sign_wd_ref`, `adafactor_rms_ref`).
   - Enforces four separated reporting views per candidate:
     1. Raw structural hash match
     2. Canonical algebraic AST equivalence & skeleton similarity
     3. Multi-regime `(delta_t, m_t, v_t)` state-transition behavioral probing
     4. Fresh unseen multi-seed referee OOD evaluation (`fresh_referee_ood_v2`, separated from reused Discovery `SealedOODSuite`), five separated replication flags (`DETERMINISTIC_REPEAT_VERIFIED`, `MULTI_SEED_REPRODUCED`, `INDEPENDENT_PROCESS_REPRODUCED`, `INDEPENDENT_RUNNER_REPRODUCED`, `INDEPENDENTLY_VALIDATED_NOVEL`), and optional adversarial checks.
   - Hard governance rules: automated heuristics, same-host repeat checks, multi-seed runs, or same-host subprocess checks never set `independent_replication_verified=True` and never assign `INDEPENDENTLY_VALIDATED_NOVEL` without verified external independent-runner evidence and a signed Layer 4 `HumanReviewRecord`.
   - Independent statistical unit discipline: Discovery clusters repeated seed evaluations strictly by independent `ood_task` (`n_units == 8` in `full_v6`), and Novelty clusters strictly by independent `task_family` (`n_units == 8` in `full_v6`), never treating `task x seed` observations as independent units.

## 2. Official Verdicts & Integrity Rules

Every verified championship bundle emits one of five verdicts via `determine_championship_verdict()`:

- `VERIFIED_WINNER`: Top-ranked completed entrant beats runner-up on paired unit-level cluster comparison with Holm/sign-flip `p <= 0.05`, `n_seeds >= 2`, `n_units >= 2`.
- `VERIFIED_TIE`: Statistical performance between leader and runner-up is indistinguishable within tie tolerance.
- `INCONCLUSIVE`: Multiple entrants completed validly, but `p > 0.05` across independent task units.
- `INCOMPLETE`: Insufficient completed entrants (`< 2`) or insufficient seeds/units (`< 2`).
- `NO_OFFICIAL_RESULTS`: No verified `OFFICIAL_SANDBOXED` bundle exists in `results/arena/official/`.

See [RESULTS_INTERPRETATION.md](RESULTS_INTERPRETATION.md), [OFFICIAL_RUNNER_SPEC.md](OFFICIAL_RUNNER_SPEC.md), and [SECURITY_AUDIT.md](SECURITY_AUDIT.md).
