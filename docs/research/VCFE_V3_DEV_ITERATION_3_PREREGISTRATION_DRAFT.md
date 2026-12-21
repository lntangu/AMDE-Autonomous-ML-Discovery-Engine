# VCFE v3 Dev Iteration #3 — Preregistration Draft

**Status:** **`DRAFT — NOT FROZEN`** *(Development-only exploratory protocol; NO blind holdout created, sealed, or accessed; NO superiority claim.)*  
**Date:** 2026-12-21  
**Baseline Commit:** `1283a17ef70d05793742065e60107fd6d07eea12` (`research/vcfe-v3-dev-iteration-2`; Draft PR `#40` preserved untouched)  
**Working Branch:** `research/vcfe-v3-dev-iteration-3`  
**Generator Version:** `vcfe-v3-dev-iter2-2.0.0` *(unchanged from Iteration #2)*  
**Prior Version:** `vcfe-v3-hier-prior-1.0.0`  
**Calibration Version:** `vcfe-v3-calib-iter3-2.0.0`  
**Uniform Budget:** `B = 4` interventions per case

**Immutable Historical Evidence Preserved (SHA-256 Verified):**
- Root V7.1.1 `SHA256SUMS.txt` (`1,274` entries): `aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986`
- `docs/research/VCFE_V3_DEV_EXPLORATORY_REPORT.json` (`eeda039`): `ea9a6bf989be418f654eb47c4297dfdc034335649dff8e1318678f5ea60fb7d3`
- `docs/research/VCFE_V3_DEV_ITERATION_2_REPORT.json` (`1283a17`): `c0c85cd76e0ba4ebdea6a10f6095052ed2cbabae345fe914ec4aa9d2ed885881`
- `docs/research/VCFE_V3_DEV_ITERATION_2_REPORT.md` (`1283a17`): `7fa3f8f53d71eb5798a6b8c4eeb0d98a75c9277518d6d63a300d6f22be6f6c89`
- `docs/research/VCFE_V3_DEV_ITERATION_2_PREREGISTRATION_DRAFT.md` (`1283a17`): `e84b11c28d3bbd0785cdd81d051e8d60f30d1a8d1eeda63793671763d4626441`
- VCFE v1 (`docs/research/vcfe_evidence/`) & VCFE v2 (`docs/research/vcfe_v2_evidence/`, `4,487/4,487`) — untouched.

---

## 1. Privileged-State Isolation Protocol (FIX-004)

Three separated components in `src/amde/aim_ultra/vcfe_v3/isolation_ipc.py` and `_candidate_worker.py`:

| Component | Ownership | Hard Restrictions |
|---|---|---|
| `PrivilegedCaseAuthority` *(parent process)* | Owns `HiddenCaseSpecV3`, `BlindCaseHandleV3`, ground truth, twin identity, mechanism family, category, objective, oracle scoring, and action transcript. | Never serialized or passed to candidate code. `privileged_spec_for_oracle()` exists only for parent-side scoring. |
| `CandidateSessionProxy` | Thin zero-reference view containing immutable deep copies of `case_token`, `baseline_obs`, `allowed_interventions`, and opaque callables `remaining_budget_fn` / `execute_fn`. | Zero `_spec`, zero `_handle`, zero `HiddenCaseSpecV3` GC referents. Mutating returned copies does not affect parent state. |
| `run_candidate_subprocess()` *(separate OS process)* | Runs candidate worker with `shell=False`, scrubbed environment (`scrub_environment()` + `extra_env_deny`), isolated empty temporary `cwd`, `PYTHONPATH=src/` only, `MAX_IPC_MESSAGE_BYTES=262,144`, strict RFC 8259 JSON-lines, forbidden-key wire assertion, allowlisted commands (`act`, `finish`), `max_turns=64`, and label-free error codes. | Rejects unknown commands, extra keys, malformed actions, NaN/Inf, budget overflow, and cross-case token queries. |

**Honest Security Boundary Statement:** Subprocess IPC establishes genuine **separate-process memory and IPC isolation** against Python object introspection (`_spec`, `gc.get_objects()`, parent stack frames, imported modules, environment secrets, evaluator temp files, and cross-case state). It does **not** claim VM/gVisor syscall isolation against hostile native C/OS exploits on bare Windows.

---

## 2. Explicit Hierarchical Single/Multi Prior (FIX-005)

`P(S) = P(category(S)) * P(S | category(S))` where `p_single + p_multi = 1.0`, `sum_{len(S)=1} P(S | single) = 1.0`, `sum_{len(S)=2} P(S | multi) = 1.0`, and `NO_FAULT = 0.0` on faulty baselines. Hypothesis-count multiplicity (`36` pairs vs `9` singles) cannot silently invert aggregate class mass.

| Preset / Grid ID | `p_single` | `p_multi` | Prespecified Interpretation |
|---|---:|---:|---|
| `benchmark_prevalence` | `0.7500` | `0.2500` | Matches identifiable dev benchmark prevalence (`54/72` single, `18/72` multi); **NOT** a claimed real-world deployment prior. |
| `equal_category` | `0.5000` | `0.5000` | Neutral category-mass reference control. |
| `conservative_multi` | `0.8500` | `0.1500` | Parsimonious single-fault preference. |
| `legacy_v2_unnormalized` | `0.3125` | `0.6875` | Reproduces V2 implicit `(w_single=1.0, w_multi=0.55)` strictly as a historical comparison control. |
| Sensitivity grid | `0.90..0.3125` | `0.10, 0.25, 0.50, 0.6875` | Prespecified posterior TV distance & top-1 agreement sweep (zero eval-label tuning). |

---

## 3. Three-Way Disjoint Seed Split & Action-Conditioned Calibration (FIX-006)

Compile-time asserted pairwise disjointness (`src/amde/aim_ultra/vcfe_v3/calibration_v2.py`):

- **`FIT_SEEDS_V3`:** `(4101, 4102, 4103, 4104, 4105, 4106, 4107, 4108)` — `8 × 72 = 576` identifiable cases (`5,184` single-step probes across all `9` actions; NI cases excluded). Used strictly for likelihood & baseline feature fitting.
- **`DECISION_CAL_SEEDS_V3`:** `(6101, 6102, 6103, 6104)` — `4 × 84 = 336` cases (includes NI cases). Used strictly for abstention-threshold calibration (`tau_selective_risk`, `tau_coverage_constrained`).
- **`EVAL_SEEDS_V3_ITER3`:** `(3001, 5201, 5202, 5203)` — `4 × 84 = 336` cases. Never inspected during model fitting or threshold selection.

**Hierarchical Action-Conditioned Likelihood:** `P(y1, y2 | S, action, rem_count_bucket, base_ctx, latent_mechanism m)` with latent mechanism identity marginalized (`P(m) = 1/|M|`, never exposed to candidate policies):
- **Level 1 (`pool_action_probs`):** Global `(action, hit, rem_bucket)` pool with Laplace smoothing `alpha = 0.5`.
- **Level 2 (`mech_action_probs`):** `(mechanism, action, hit, rem_bucket)` shrunk toward Level 1 with `kappa = 2.0`. Zero-support cells (`n2 = 0`, including structurally impossible `(hit=1, rem_bucket=2)` cells for 1- and 2-cause faults) explicitly back off to Level 1 and are counted in `support_summary.l2_zero_support_pooled`.
- **Level 3 (`mech_action_ctx_probs`):** `(mechanism, action, hit, rem_bucket, base_ctx)` where `base_ctx ∈ {early_stop, diverged, normal}` is observable-only; used only when `n3 >= 5`, otherwise backs off explicitly to Level 2 (`l3_low_support_backoff`).

**Multi-Cause Baseline Ablation:** `independent_noisy_or` (`use_pair_interaction=False`) vs `pair_interaction_corrected` (`use_pair_interaction=True`, empirical joint pair feature rates shrunk toward noisy-OR with `kappa = 2.0`).

**Sensitivity:** 6-fold Leave-One-Mechanism-Family-Out (`LOMO`) excluding each held-out mechanism completely from `FIT_SEEDS_V3`.

---

## 4. Independent Decision-Cost Model & Abstention Rules (FIX-007)

Default transparent `DecisionCostModel` (`src/amde/aim_ultra/vcfe_v3/decision.py`):
- `loss_correct = 0.0`
- `loss_wrong_single = 1.0`
- `loss_wrong_multi = 1.25`
- `loss_wrong_ni_commit = 1.50`
- `loss_abstain_ident = 0.45`
- `loss_abstain_ni = 0.0`
- `weight_probe_cost = 0.05`
- `loss_unnecessary_post_y2 = 0.25`

Note: `expected_commit_loss` evaluates `(1 - p) * err_w` over the 46-hypothesis posterior (committing to a single-cause hypothesis iff `p >= 0.55`, and to a multi-cause hypothesis iff `p >= 0.64` under default costs). It does not model latent `P(NI | obs)` explicitly — this limitation is exposed directly via `false_conf_ni_rate` and the threshold curve.

Rules compared (all thresholds chosen strictly on `DECISION_CAL_SEEDS_V3`, never on eval):
- `fixed_tau_055` (baseline threshold)
- `calibrated_selective_risk` (minimizes expected decision loss subject to `false_conf_ni_rate <= 0.05`; feasibility explicitly reported)
- `coverage_constrained` (minimizes expected decision loss subject to `coverage >= 0.70`; feasibility explicitly reported)
- `cost_sensitive_bayes` (Bayes optimal decision under `DecisionCostModel`, plus sensitivity sweep `loss_abstain_ident ∈ {0.25, 0.45, 0.65, 0.85}`)

---

## 5. Planned Gate Before Any Freeze or Blind Holdout

This document remains **`DRAFT — NOT FROZEN`**. Before creating, sealing, or executing any VCFE v3 blind holdout:
1. Resolve empirical failure modes identified by Iteration #3 (prior symmetry-breaking on NI twins, L2/L3 support coverage, ECA vs rule baselines, and LOMO generalization).
2. Expand to genuinely distinct mechanism families (not renamed objective formulas) and pass independent mechanism-diversity audit.
3. Freeze model, prior, cost matrix, baseline fairness, statistical protocol, and family count `G`.
4. Pass independent pre-holdout audit (`GO`) and preserve explicit `Q-10` external-review status.
