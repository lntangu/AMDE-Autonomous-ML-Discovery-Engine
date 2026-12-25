# AMDE V8 — Phase AE Validation & Acceptance Report

**Base commit (Phase AB/AC/AD preserved unchanged):** `b19f7b030b4fcb49a744ae7a71a8f1048fe41742`
**Feature branch / governance:** `phase-ae/regime-aware-router` → private PR to `main` (`lntangu/amde-v8-foundation`, `isPrivate: true`). GitHub branch protection returned `HTTP 403` on the current free private plan; enforced manual PR + 5/5 CI gate without changing visibility.

## 1. Architecture Implemented (`AE2`–`AE5`, `AE8`)

- New module [optimizer_router.py](../../src/amde_v8/optimizer_router.py) (zero eager `numpy`/`scipy` imports; zero hard-coded dataset names; all 5 legacy selectors preserved unchanged):
  - `classify_optimization_regime()`: train-only measurable regime classifier (`REGIME_A_SMOOTH_FULL_BATCH`, `REGIME_B_FIRST_ORDER_OR_STOCHASTIC`, `REGIME_C_NUMERICAL_OR_CONDITIONING_RISK`, `REGIME_D_UNCERTAIN`), rejects `uses_heldout=True`, attaches `{value, method, provenance, limit, runtime_ms, uncertainty_note}`.
  - `run_lbfgsb_optional()`: lazy optional SciPy `L-BFGS-B` provider recording `nfev`, `njev`, `nit`, `wall_clock_ms`, `converged`, and failing closed on `NaN`/exceptions.
  - `RegimeAwareOptimizerRouter`: orchestrates problem characterization → candidate routing → risk-aware selection (`AsymmetricMADSelector` default for Regime B) → conservative/abstention Regime C → uncalibrated VOI pilot planning (`ValueOfInformationEngine`) for Regime D.
- Pre-registration: [phase_ae_preregistration.json](../../evidence/phase_ae_preregistration.json). Raw outputs: [phase_ae_results.json](../../evidence/phase_ae_results.json). Minimal SBOM: [phase_ae_sbom.json](../../evidence/phase_ae_sbom.json).

## 2. Regime A — Full-Batch Smooth Convex Benchmark (`27` Real Datasets, `135` Folds)

- **L-BFGS-B fairness accounting (`AE4`):** `124/135` folds converged, mean `nfev = 20.47/fold` (`maxfun=40`). Mean wall-clock per fold: `sgd_tuned` **`9.886 ms`**, `adam_tuned` `10.458 ms`, `norm_mom_rms` `16.039 ms`, `lbfgs_matched` `25.339 ms` (`1.58×` slower than `norm_mom_rms` due to line search overhead).
- **Naturally classified regimes (zero dataset-name rules):** `REGIME_A = 20`, `REGIME_B = 3` (`ozone-level-8hr`, `climate-model-simulation-crashes`, `bank-marketing`), `REGIME_C = 4` (`blood-transfusion`, `energy_efficiency`, `elevators`, `house_sales`).

| Arm | LODO 27 Mean [CI95] | Med / Worst | Blind `AB→AC` (14) Mean |
|---|---|---|---:|
| `oracle_upper_bound` (eval only) | 0.00000 | 0.0 / 0.0 | 0.00000 |
| `lbfgs_matched` | **0.00079** `[0.00029, 0.00143]` | 0.00000 / 0.00658 | **0.00098** |
| **`regime_aware_router`** | **`0.00087`** `[0.00036, 0.00152]` | `0.00005` / **`0.00658`** | **`0.00103`** |
| `norm_mom_rms` | 0.00379 `[0.00086, 0.00894]` | 0.00052 / 0.06547 | 0.00168 |
| `current_1d` | 0.00793 `[0.00251, 0.01457]` | 0.00123 / 0.06547 | 0.03565 |
| `momentum_0.7` | 0.00887 `[0.00318, 0.01688]` | 0.00172 / 0.08440 | 0.00807 |
| `asym_mad` | 0.00935 `[0.00126, 0.02242]` | 0.00123 / 0.14734 | 0.00178 |
| `adam_tuned` | 0.01240 `[0.00481, 0.02248]` | 0.00347 / 0.10411 | 0.00538 |
| `sgd_tuned` | 0.01386 `[0.00732, 0.02215]` | 0.00596 / 0.08460 | 0.01379 |
| `simple_heuristic` | 0.01692 `[0.00557, 0.03117]` | 0.00224 / 0.14734 | 0.02221 |
| `sgd_fixed` | 0.02824 `[0.01342, 0.04515]` | 0.00977 / 0.16258 | 0.03644 |

Router NT: `2/27` vs `sgd_fixed` (`5/27` vs `adam_tuned`) in LODO; `1/14` vs `sgd_fixed` (`3/14` vs `adam_tuned`) blind. Notably routed `elevators` to `norm_mom_rms` (`0.00000` regret) and `climate` to `NO_SAFE_ADVANTAGE` (`0.00000` regret).

## 3. Regime B — Real Stochastic Mini-Batch Benchmark (`10` Datasets, `batch=32`, `3` Seeds)

- **`10/10` refused `REGIME_A` (`8` → `REGIME_B`, `2` → `REGIME_C`: `blood-transfusion`, `energy_efficiency`).**
- **`norm_mom_rms` beat noisy `L-BFGS-B` on `8 / 10` real datasets** (e.g. `diabetes_efron2004`: `0.5377` vs `0.8118`; `space_ga`: `0.6013` vs `0.8863`; `cpu_small`: `0.3002` vs `0.5741`; `autoMpg`: `0.7079` vs `0.9561`).
- **`adam_mb` beat noisy `L-BFGS-B` on `8 / 10` real datasets.**
- Demonstrates empirical regime complementarity rather than universal single-optimizer superiority.

## 4. Regime C Stress, AE8 3-Pool VOI Audit, Parity & Performance

- **AE9 Parity & Synthetic Regime C Stress** *(labeled synthetic engineering stress test, NOT real calibration)*: **`18/18` programs 0-ULP bitwise Python/Rust parity** (`v75-fp64-exact-v1`, incl. `±0.0`, subnormal, cancellation), special-value `DivergenceError` parity (`NaN`/`±inf`/`1e8`), `1e8` ill-conditioning & overflow routed to `REGIME_C`, `L-BFGS-B` `NaN` fail-closed confirmed.
- **AE8 3-Pool Independent VOI Pilot Audit** *(calibration stays **`INSUFFICIENT_EVIDENCE_UNCALIBRATED`**)*: `meta_voi` beat `lowest_cost`, `random_200`, and `no_pilot` on **6/6 cells** across `AC full 12` (`15%`: `0.0000` vs `headroom` `0.2652` / `rand200` `0.1817`; `35%`: `0.0000`), `AC hard 8` (`15%`/`35%`: `0.0000`), and swapped **`AB 11`** (`20%`: `0.0000`; `35%`: `0.0935` vs `0.1004`/`0.1547`/`0.1558`).
- **AE9 Performance:** Mean routing latency **`0.1177 ms`**, total script **`45.49 s`**, peak RSS **`295.55 MB`**, `memory_limit_enforced: false`, `requires_cuda_llm_internet: false`.
- **AE11 Matrix (12 separate verdicts):** [phase_ae_acceptance_matrix.json](../../evidence/phase_ae_acceptance_matrix.json) — **`5 PASS`**, **`6 PASS_WITH_LIMITATIONS`**, **`1 INSUFFICIENT_EVIDENCE`**, **`0 NO_GO`**.
- **Domain Packs:** All 3 (`tabular_ml`, `numerical_optimization`, `scientific_experimentation`) remain **`VALIDATED`**.
