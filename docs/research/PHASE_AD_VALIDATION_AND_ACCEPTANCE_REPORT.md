# AMDE V8 — Phase AD Validation & Acceptance Report

**Base commit (Phase AB & AC preserved unchanged):** `c7153a360c96bac2041c665f3725136e057f2c19`
**Scope:** Private repository `lntangu/amde-v8-foundation` (`QUALIFIED_PRIVATE_RELEASE_CANDIDATE`). Zero modifications to `v7.5.0-foundation-freeze` (`980b7d5`), `v7.5.1` (`37b0eb8`), `aim-ultra-ga-20261224` (`8122a33`), `AGKTI` (`c90abbb`), protected upstream (`05cda258`), Phase AB/AC artifacts, or legacy selectors.

## 1. AD1 — Exact Failure Reproduction (Symmetric `z * inner_loocv_rmse`)

Evidence: [phase_ad_failure_reproduction.json](../../evidence/phase_ad_failure_reproduction.json).

- Across the 27 Phase AC tasks: `24` positive gains (`max = +0.15597`) vs `3` mild negative gains (`min = -0.00234`) → **upside/downside extreme ratio `66.65×`**, **skewness `+2.376`**, **`pstdev = 0.04003` vs `1.4826 × MAD = 0.01296` (`3.09×` inflation)**.
- `inner_loocv_rmse` jumped from `0.01333` (blind `AB→AC`) to `0.03417–0.04794` (median **`0.04681`**, **`3.51×` inflation**) in 27-task LODO, causing **12/13 false abstentions** (`pred > 0` AND actual gain `> 0`), including `banknote-authentication` (`lcb=-0.00552`, regret `0.15740`) and `elevators` (`lcb=-0.01290`, regret `0.14734`).
- `climate-model-simulation-crashes` (`-0.00102`) had negative predicted gain (`-0.00292` LODO / `-0.01743` blind). `credit-g` (`-0.00234`) and `diabetes_efron2004` (`-0.00123`) were mild Ridge model-misspecification cases.

## 2. AD2–AD3 — Pre-Registered Asymmetric Selectors & Fair Strongly Tuned Baselines

Pre-registration: [phase_ad_preregistration.json](../../evidence/phase_ad_preregistration.json). Raw results: [phase_ad_results.json](../../evidence/phase_ad_results.json).
New selectors added alongside untouched legacy `ObjectiveAwareSelector` and `RevisedObjectiveAwareSelector` in [optimizer_selector.py](../../src/amde_v8/optimizer_selector.py): `AsymmetricRiskSelector` (LPM-2 `sigma_down`, `z_down=1.0`), `AsymmetricMADSelector` (`1.4826 × MAD`, `z_mad=0.5`), and `AsymmetricCVaRSelector` (10% downside CVaR on LOOCV residuals).

### Head-to-Head vs Nested-Tuned Strong Baselines (`27` tasks, 40 steps, inner 80/20 split of `X_tr`)

| Baseline Comparison | `norm_mom_rms` W / T / L | Mean Gain (`baseline - nmr`) | Cluster CI95 |
|---|---:|---:|---|
| vs `sgd_tuned` | **25 / 2 / 0** | **`+0.01007`** | `[+0.00552, +0.01554]` |
| vs `adam_tuned` | **20 / 0 / 7** | **`+0.00861`** | `[+0.00194, +0.01810]` |
| vs `lbfgs_matched` (40 evals) | 6 / 8 / **13** | **`-0.00301`** | `[-0.00810, -0.00018]` |

**Honest scientific conclusion:** At 40 full-batch steps on smooth convex L2 logistic and Ridge MSE problems, zero-tuning `norm_mom_rms` **outperforms tuned SGD and tuned Adam**, but **loses to matched quasi-Newton `L-BFGS-B`** (`mean regret 0.00079`, median `0.00002`, worst `0.00659` vs `norm_mom_rms` `0.00380`). On `banknote-authentication`, 3-seed grouped splits showed `adam_tuned` slightly ahead of both `lbfgs_matched` and `norm_mom_rms` (`0.1273` vs `0.1379`/`0.1375` split 0) due to implicit regularization against overfitting separable data at `reg=0.01`.

## 3. AD4 — Multi-Protocol Selector Generalization & Risk-Coverage Trade-Off

### 27-Task Nested LODO & Leave-One-Domain-Out (identical results across both protocols) vs `sgd_fixed`

| Arm | Mean Regret [CI95] | Med / Worst | Coverage (`S / U / N`) | NT vs `sgd_fixed` |
|---|---|---|---:|---:|
| `oracle_upper_bound` (eval only) | 0.00000 | 0.0 / 0.0 | — | 0/27 |
| **`lbfgs_matched`** | **`0.00079`** `[0.00030, 0.00143]` | `0.00002` / **`0.00659`** | — | — |
| `norm_mom_rms` | `0.00380` `[0.00087, 0.00895]` | `0.00052` / `0.06547` | — | 3/27 |
| `rms_comm_a` | `0.00416` `[0.00103, 0.00961]` | `0.00091` / `0.06706` | — | — |
| `momentum_tuned` | `0.00677` `[0.00380, 0.01064]` | `0.00351` / `0.04045` | — | — |
| `current_1d` | `0.00794` `[0.00252, 0.01457]` | `0.00123` / `0.06547` | `20 / 1 / 6` | 3/27 |
| **`asym_mad`** (`1.4826×MAD`) | **`0.00935`** `[0.00126, 0.02242]` | `0.00123` / **`0.14734`** | **`23 / 3 / 1`** | **`2/27`** |
| `hybrid_blend_a` | `0.01188` `[0.00468, 0.02100]` | `0.00208` / `0.08812` | — | — |
| `adam_tuned` | `0.01240` `[0.00481, 0.02248]` | `0.00347` / `0.10411` | — | — |
| `sgd_tuned` | `0.01386` `[0.00732, 0.02215]` | `0.00596` / `0.08460` | — | — |
| `simple_heuristic` | `0.01692` `[0.00557, 0.03117]` | `0.00224` / `0.14734` | — | — |
| `asym_lpm2` (`sigma_down`) | `0.02007` `[0.00527, 0.03760]` | `0.00123` / `0.16258` | `16 / 10 / 1` | 2/27 |
| `revised_sym_rmse` | `0.02138` `[0.00673, 0.03891]` | `0.00123` / `0.16258` | `14 / 13 / 0` | 2/27 |
| `asym_cvar10` | `0.02688` `[0.01211, 0.04414]` | `0.00644` / `0.16258` | `2 / 24 / 1` | 0/27* |
| `sgd_fixed` | `0.02824` `[0.01342, 0.04515]` | `0.00977` / `0.16258` | — | — |

*\*`asym_cvar10` achieved 0/27 NT solely via unacceptable coverage collapse (`24/27 UNCERTAIN`) because upside outliers pulled the Ridge intercept upward, turning modest wins into negative residuals relative to the inflated mean.*

- **Blind `AB→AC` (`n=14`):** `asym_mad`, `asym_lpm2`, and `revised_sym_rmse` tied at **`0.00178`** (`12 / 1 / 1`, `1/14` NT vs `2/14` direct), outperforming `adam_tuned` (`0.00538`), `momentum_tuned` (`0.00692`), `sgd_tuned` (`0.01379`), `simple_heuristic` (`0.02221`), `current_1d` (`0.03565`), and `sgd_fixed` (`0.03644`), while trailing `lbfgs_matched` (`0.00098`).
- **27-task LODO vs `adam_tuned` fallback:** `asym_mad` achieved **`0.00658`** (`17 / 8 / 2`, **`4/27` NT** vs `7/27` direct `norm_mom_rms`), beating `adam_tuned` (`0.01240`) by `-46.9%`.
- **Focus-5 LODO decisions:** `banknote` (`asym_mad`: `SELECTED`, `0.00661` vs `lpm2`/`sym`/`cvar`: `UNCERTAIN`, `0.16258`); `climate` (`mad`/`lpm2`/`cvar`: `NO_SAFE_ADVANTAGE`, `0.00000`); `diabetes_efron2004` (`0.00123`) & `credit-g` (`0.00234`) missed by Ridge; `elevators` (`UNCERTAIN`, `0.14734` across all 4 Ridge selectors).

## 4. AD5–AD7 — Geometry Stability, Transfer & 6-Cell VOI Matrix

- **AD5 Geometry Scale Stability (`PASS`):** `max_abs_diff = 0.0` across all 8 metrics under `1e-3`, `1.0`, and `1e3` scaling (after `StandardScaler`).
- **AD6 Cross-Objective Transfer (`INSUFFICIENT_EVIDENCE` vs AD6 strict gate):** `norm_mom_rms` beat `adam_tuned` cross-objectively (`log→mse` `+0.01323`; `mse→log` `+0.00491`), **but lost to `lbfgs_matched`** (`log→mse` **`-0.00646`**; `mse→log` **`-0.00024`**).
- **AD7 6-Cell VOI Matrix (`AC_HELDOUT`, pre-run linear cost proxy, zero leakage; calibration remains `INSUFFICIENT_EVIDENCE_UNCALIBRATED`):**

| Pool / Budget | `meta_voi` Regret (Realized) | `headroom_voi` Regret | `lowest_cost` | `highest_unc` | `random` (200) | `no_exp` |
|---|---:|---:|---:|---:|---:|---:|
| `full_12` / `15%` (`3552 ms`) | **`0.0000` (`0.303`)** | `0.2652` | `0.2652` | `0.2604` | `0.1817` | `0.2892` |
| `full_12` / `35%` (`8289 ms`) | **`0.0000` (`0.668`)** | `0.0000` | `0.0387` | `0.2859` | `0.0419` | `0.3279` |
| `full_12` / `60%` (`14209 ms`) | **`0.0000` (`0.741`)** | `0.0000` | `0.0000` | `0.2859` | `0.0522` | `0.3279` |
| `hard_8` / `15%` (`3248 ms`) | **`0.0000` (`0.345`)** | `0.0000` | `0.2472` | `0.2604` | `0.1189` | `0.2892` |
| `hard_8` / `35%` (`7578 ms`) | **`0.0000` (`0.686`)** | `0.0000` | `0.0387` | `0.0387` | `0.0195` | `0.3279` |
| `hard_8` / `60%` (`12991 ms`) | **`0.0000` (`0.717`)** | `0.0000` | `0.0000` | `0.2859` | `0.0483` | `0.3279` |

## 5. AD8–AD11 — Packs, Performance, Verification & Acceptance Matrix

- **AD8 Domain Packs:** `3/3` manifests valid; `tabular_ml`, `numerical_optimization`, and `scientific_experimentation` remain **`VALIDATED`**.
- **AD9 Performance (`PASS`):** `52.06 s` total, peak RSS `313.87 MB`, geometry `15.18 ms/task`, cold/warm selector `6.453 / 6.877 ms`, 6-cell VOI `264.448 ms`, `memory_limit_enforced: false`, `requires_cuda_llm_internet: false`.
- **AD11 Matrix (12 separate verdicts):** [phase_ad_acceptance_matrix.json](../../evidence/phase_ad_acceptance_matrix.json) — **`2 PASS`**, **`8 PASS_WITH_LIMITATIONS`**, **`2 INSUFFICIENT_EVIDENCE`**, **`0 NO_GO`**.
