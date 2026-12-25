# AMDE V8 — Phase AC Validation & Acceptance Report

**Base commit (Phase AB preserved unchanged):** `74d51c0c6b3270825a8dd56fb7dff494d7e8f41a`
**Scope:** Private repository `lntangu/amde-v8-foundation` (`QUALIFIED_PRIVATE_RELEASE_CANDIDATE`). Zero modifications to `v7.5.0-foundation-freeze` (`980b7d5`), `v7.5.1` (`37b0eb8`), `aim-ultra-ga-20261224` (`8122a33`), `AGKTI` (`c90abbb`), protected upstream (`05cda258`), or any Phase AB artifact.

## 1. AC1 — Phase AB Freeze & Native Artifact Identity Audit

Full checksums and rebuild metadata recorded in [phase_ac_artifact_identity.json](../../evidence/phase_ac_artifact_identity.json).

- **All 5 Phase AB artifacts verified unchanged by SHA-256.**
- **V7.5.1 vs `amde_v75_core-7.5.0a1` resolution:**
  - `V8` `rust/amde_v75_core/src/lib.rs` and `Cargo.toml` are **byte-identical** to tag `v7.5.1` (`37b0eb81465aa78a4232ce1b0615f2440d1a071c`). `src/amde_v75/ir.py` matches `v7.5.1` functionally (3-line docstring elaboration only).
  - `Cargo.toml` intentionally kept `version = "7.5.0-alpha.1"` (`7.5.0a1`, ABI `cp310-abi3`, runtime contract `v75-fp64-exact-v1`) across `v7.5.1` to preserve ABI/wheel-loader compatibility. **Package version (`7.5.0a1`) must be distinguished from implementation source revision (`v7.5.1` / `37b0eb8`).**
  - Local Phase AC rebuilt fresh from pinned source (`maturin build --release --locked`): wheel SHA-256 `45a422b0ef3033ae23183a659ccc5e6fa7311542142e8765698b4348af0fdc47`, `.so` SHA-256 `f3d93cf3c8e707dcf56bac8d664e66ed0078516f52d92f33b307d1f7fc9e90e1`. Stale `/tmp/amde_v75_unpack_0xXl7p` (`.so` `fa419290...`) was explicitly excluded.

## 2. AC2–AC3 — Licensing, Provenance & Statistical Power (35 Unique Families)

Manifest: [phase_ac_corpus_manifest.json](../../evidence/phase_ac_corpus_manifest.json). Pre-registration (frozen before download): [phase_ac_preregistration.json](../../evidence/phase_ac_preregistration.json).

- **35 real datasets, 35 unique generating-family clusters, 0 excluded:** `17` `AB_DEV` (`11` clf + `6` reg) + `18` brand-new disjoint `AC_HELDOUT` (`12` clf + `6` reg).
- **SPDX vs platform-tag separation:** `5` `BSD-3-Clause`, `1` `CC-BY-4.0` (`energy_efficiency`), `1` `CC0-1.0` (`house_sales`), **`28` OpenML `Public` → `UNSPECIFIED_NOT_SPDX` (`RESEARCH_REFERENCE_ONLY_DO_NOT_REDISTRIBUTE`)**. Zero raw OpenML ARFFs committed to Git.
- **Citation recovery:** `31/35` recovered (`20` recovered from OpenML description blocks, `6` OpenML `citation` field, `5` sklearn docs); **`4` remain `missing_upstream`** (`openml_181`, `openml_1462`, `openml_216`, `openml_44066`).
- **Excluded siblings/synthetic:** `breast-w`/`wdbc` (same family as `breast_cancer`), `1504` steel-plates duplicate, `1467` climate duplicate, NASA MDP siblings (`kc1`/`pc1`/`pc4`, kept only `kc2`), `cpu_act` (sibling of `cpu_small`), `boston`, `bodyfat` (`Density` leak risk), synthetic `madelon` & `pollen`, and artificial `hill-valley`. Collector overlap (`cpu_small`/`kin8nm`/`elevators` via Luis Torgo) and temporal autocorrelation risks (`eeg-eye-state`, `ozone-level-8hr`, `stock`, `wind`) are explicitly flagged.
- **Analytical power (`α=0.05` two-sided, `80%` power, `σ_brier=0.18`):** `n=11` (AB) → `MDE≈0.152`; `n=12` (AC) → `MDE≈0.145`; `n=23` (combined) → `MDE≈0.105`. Detecting `ΔBrier=0.08` requires `n≈42`; `ΔBrier=0.05` requires `n≈104`.

## 3. AC4 — Robust VOI Calibration (`INSUFFICIENT_EVIDENCE_UNCALIBRATED`)

Raw outputs: [phase_ac_results.json](../../evidence/phase_ac_results.json).
`AB_DEV` RF win rate was `5/11 (45.5%)`, whereas `AC_HELDOUT` was `9/12 (75.0%)` (strong cohort shift).

| Split / Estimator | `n` Clusters | Brier Score | Cluster CI95 | 4-Bin ECE | Gate (`CI95_hi<0.25 & ECE<=0.12`) |
|---|---:|---:|---|---:|---|
| Blind `AB→AC` constant prior (`0.4545`) | 12 | 0.2748 | `[0.2521, 0.2975]` | 0.2955 | FAIL |
| Blind `AB→AC` meta-conditioned (6 pre-RF feats) | 12 | **0.1515** | `[0.0481, 0.2710]` | **0.1184** | FAIL (`CI95_hi >= 0.25`) |
| Combined LODO constant prior | 23 | 0.2603 | `[0.2190, 0.3017]` | 0.0000* | FAIL |
| Combined LODO meta-conditioned | 23 | **0.1385** | **`[0.0696, 0.2213]`** | 0.1901 | FAIL (`ECE > 0.12`) |

*\*Single-bin degeneracy: all 23 constant LODO predictions fell inside `[0.50, 0.75]`, making 4-bin ECE trivially `0.0`.*

**Blind `AC_HELDOUT` tight-budget policy benchmark** (`35%` = `8288.58 ms`, **pre-run linear `rows×features` cost proxy**, `0.75 ms` overhead, best single gain `0.3279`):
- `domain_meta_conditioned_voi`: regret **`0.0000`**, realized value **`0.6683`**, IG `2.7307` bits (`cost=8161.98 ms`)
- `existing_headroom_voi`: regret **`0.0000`**, realized value `0.6552`, IG `1.9030` bits (`cost=7971.40 ms`)
- `lowest_cost_first`: regret `0.0387`, realized `0.3844`
- `random` (200-seed mean): regret `0.0419` (range `[0.0000, 0.2859]`)
- `highest_uncertainty_first`: regret `0.2859`, realized `0.1240`
- `no_additional_experiment`: regret `0.3279`, realized `0.0000`

Verdict: calibration stays **`INSUFFICIENT_EVIDENCE_UNCALIBRATED`**; policy decision value is **`PASS_WITH_LIMITATIONS`**.

## 4. AC5 — 8-Arm Objective-Aware Selector (Blind `AB→AC` vs 27-Task Nested LODO)

`RevisedObjectiveAwareSelector` (`ridge_alpha=5.0`, `z_crit=0.5`, fixed pre-registered) uses 6 train-only diagnostics including new split-half `grad_variance_ratio` (`uses_heldout=False`).

| Arm | Blind `AB→AC` (`n=14`) Mean [CI95] | Blind Med / Worst | Blind NT vs SGD | 27-Task LODO Mean [CI95] | LODO Med / Worst | LODO NT vs SGD |
|---|---|---|---|---|---|---|
| `oracle_upper_bound` (eval only) | 0.00000 | 0.0 / 0.0 | 0/14 | 0.00000 | 0.0 / 0.0 | 0/27 |
| `best_fixed_inner` (`norm_mom_rms`) | 0.00051 `[0.00008, 0.00099]` | 0.0 / 0.00234 | 2/14 | 0.00034 `[0.00011, 0.00063]` | 0.0 / 0.00234 | 3/27 |
| `fixed_norm_mom_rms` | 0.00051 `[0.00008, 0.00099]` | 0.0 / 0.00234 | 2/14 | 0.00034 `[0.00011, 0.00063]` | 0.0 / 0.00234 | 3/27 |
| **`revised_selector`** | **`0.00061`** `[0.00011, 0.00117]` | `0.0` / **`0.00241`** | **`1/14`** | `0.01792` `[0.00436, 0.03415]` | `0.00051` / `0.15740` | **`2/27`** |
| `current_selector` (1D nonlin) | 0.03448 `[0.01014, 0.06293]` | 0.01022 / 0.15740 | **0/14** | 0.00448 `[0.00076, 0.00887]` | 0.00002 / 0.04354 | 3/27 |
| `simple_heuristic` (`nl > 0.01`) | 0.02104 `[0.00362, 0.04493]` | 0.00229 / 0.14734 | — | 0.01347 `[0.00407, 0.02618]` | 0.00102 / 0.14734 | — |
| `fixed_momentum` | 0.03537 `[0.01077, 0.06415]` | 0.01295 / 0.15803 | — | 0.02461 `[0.01152, 0.04095]` | 0.00939 / 0.15803 | — |
| `fixed_sgd` | 0.03527 `[0.01111, 0.06354]` | 0.01311 / 0.15740 | — | 0.02479 `[0.01193, 0.04074]` | 0.00929 / 0.15740 | — |

**Key diagnostic finding:** In blind `AB→AC` (`12 SELECTED, 1 UNCERTAIN, 1 NO_SAFE_ADVANTAGE`), `revised_selector` cut mean regret **-98.3%** vs `fixed_sgd` (`0.00061` vs `0.03527`) and **-98.2%** vs `current_selector`, while avoiding negative transfer on `climate-model-simulation-crashes` (`-0.00102`, leaving only `credit-g` `-0.00234`). **However**, in full 27-task LODO (`14 SELECTED, 13 UNCERTAIN, 0 NO_SAFE_ADVANTAGE`), two huge-win outliers (`banknote-authentication` `+0.156`, `elevators` `+0.147`) inflated the homoscedastic `z * inner_loocv_rmse` band, forcing `13/27` conservative `UNCERTAIN` fallbacks to `sgd_base` (regret `0.01792`). **Next fix:** asymmetric downside-risk gating rather than symmetric global RMSE.

## 5. AC6–AC10 — Transfer, Domain Packs, Parity, Performance & Matrix

- **AC6 Cross-Objective Transfer (`PASS_WITH_LIMITATIONS`):**
  - Pre-registered AC6 gate passed strictly for `norm_mom_rms` vs fixed-LR `sgd_base`:
    - `within_logistic (AB→AC, n=8)`: direct `+0.02491` `[0.00066, 0.06345]` (2/8 NT); revised `+0.02504` `[0.00078, 0.06354]` (1/8 NT, 7/8 selected)
    - `within_mse (AB→AC, n=6)`: direct `+0.04790` `[0.01437, 0.09115]` (0/6 NT); revised `+0.02276` `[0.00628, 0.04550]` (0/6 NT, 4/6 selected)
    - `cross_logistic→mse (n=6)`: direct & revised `+0.04790` `[0.01437, 0.09115]` (0/6 NT, 6/6 selected)
    - `cross_mse→logistic (n=8)`: direct & revised `+0.02491` `[0.00066, 0.06345]` (2/8 NT: `climate`, `credit-g`; 8/8 selected)
  - Not generalized beyond fixed-LR `sgd_base` (not yet compared against tuned Adam/L-BFGS/tuned-LR SGD), and single-family training caused `revised` to behave as direct transfer (`6/6`, `8/8`).
- **AC7 Domain Packs:** `tabular_ml`, `numerical_optimization`, and `scientific_experimentation` validate cleanly (`3/3`) and **remain `VALIDATED`** (none promoted).
- **AC8 Parity & Perf:** Fresh rebuilt `v7.5.1` native wheel (`is_stale_tmp_wheel: false`): **`18/18` candidate programs bitwise 0-ULP parity**, overflow guard parity confirmed (`1/1`). Mean geometry `9.416 ms/task`, blind selector `2.237 ms`, LODO selector `70.429 ms`, VOI policy `0.75 ms`, full 35-dataset run `176.58 s`, peak RSS `298.75 MB`.
- **AC9 Verification:** Local `ruff F/B/E9` clean, `cargo test --locked` **`4/4` passed**, **`10/10` AGKTI probes `PASS`** (including `PROBE-010`/`PR-029`), local `pytest` **`58 passed, 1 skipped` in `7.37 s`**. Cross-platform 3-OS CI verifies software/packaging/tests (NOT scientific superiority).
- **AC10 Matrix:** [phase_ac_acceptance_matrix.json](../../evidence/phase_ac_acceptance_matrix.json) — 12 separate verdicts: **`3 PASS`**, **`8 PASS_WITH_LIMITATIONS`**, **`1 INSUFFICIENT_EVIDENCE`**, **`0 NO_GO`**.
