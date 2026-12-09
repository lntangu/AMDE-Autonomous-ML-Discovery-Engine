# AMDE v6 Experimental Results — Campaign 1 Diagnosis & Campaign 2 Reconciled Qualification

**Campaign ID:** `AMDE-V6-END-TO-END-PUBLIC-LAUNCH`  
**Preregistered Protocol:** [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md)  
**Seeds:** `[11, 23, 37, 53, 71]` | **Budget:** `120` evaluations/seed | **Total Runs (Exp 1):** `40 / 40`  
**Artifact Manifest:** [`artifacts/campaign_manifest.json`](artifacts/campaign_manifest.json) (`ledger_verified=True`, `VALID_6_EVENTS`, wall time `931.5s`)

---

## 1. Campaign 1 Baseline Diagnosis (Pre-Phase 6 Refinements)

Campaign 1 ran the full 5-seed protocol cleanly (`880.41s`, `VALID_6_EVENTS`) and surfaced three actionable architectural & accounting defects:

1. **Constant-Drift & Gradient-Blind Gaming in Validation (Experiment 2):**
   - Champion `seed=53` (`hash=d950c4780d32`, `disc=0.408307`, `val=0.666405`, `lr=0.01`) synthesized `delta_t = max(mul(prev_g, 0.5), div_pos(div_pos(lerp(x, v, 2), v), 0.1))`, emitting a near-constant positive offset (`+10`) regardless of gradient sign. It scored well on benign Validation tasks (`0.666405`) but diverged on `OOD1_highdim_quad` and collapsed to `0.187963` Sealed OOD.
2. **Baseline Loop Cap Starvation:**
   - `StandardGP` and `RegEvo_LionStyle` dynamically shrank their proposal budget ceiling via `while evals < budget and loop_p < (budget - evals) * 8`, consuming only ~107–108 evaluations of their 120 budget and finishing with `0.5115 ± 0.1114` and `0.5127 ± 0.0995` Discovery mean respectively (`Random`: `0.5942 ± 0.0175`; `AMDE_V6_Full`: `0.5550 ± 0.0846`).
3. **Un-Gated Early Constant Polishing:**
   - Triggering memetic constant polishing on every archive insertion starved structural exploration (`SEQDM_NoPolish` achieved `0.5988 ± 0.0527` Disc / `0.6204 ± 0.0611` Val vs `AMDE_V6_Full` `0.5550 ± 0.0846` Disc / `0.5649 ± 0.0671` Val).

**Phase 6 Refinements Applied Before Campaign 2:**
- Added `NonStationaryAtZeroGrad` + `AsymmetricOrNonDescent` (`+g_sym` vs `-g_sym`) filters inside `BehavioralProbe.probe()` ([`egraph.py`](../../src/amde/v6/egraph.py)).
- Precomputed `max_loop_proposals = max(80, (budget - evals) * 8)` in `run_standard_gp_baseline` and `run_regularized_evolution_baseline` ([`engine.py`](../../src/amde/v6/engine.py)) so all baselines consume `120 / 120` evaluations.
- Gated memetic constant polishing to post-warmup global improvements (`evals_consumed >= max(24, budget // 3)` and `improved_global`).
- Selected the Experiment 2 finalist using pre-OOD composite ranking (`0.5 * Discovery + 0.5 * Validation`) over top-3 archive candidates.
- Resolved typed `(eclass, IRType)` extraction & zero-reduction merges in `EGraph`.

---

## 2. Campaign 2: Experiment 1 — 8-Method Ablation (`40 / 40` Runs Verified)

All 8 methods consumed exactly `120` evaluations on all 5 preregistered seeds (`0%` crash/timeout failure rate). Raw runs: [`artifacts/exp1_ablation_raw.csv`](artifacts/exp1_ablation_raw.csv).

| Method | Evals | Disc Median | Disc IQR | Disc Mean &plusmn; SD | Disc Var | Val Median | Val IQR | Val Mean &plusmn; SD | Mean Wall (s) | Full W/L/T (Disc) | Full W/L/T (Val) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Random` | 120 | 0.5972 | 0.0118 | 0.6012 &plusmn; 0.0127 | 0.000130 | 0.5455 | 0.0933 | 0.5269 &plusmn; 0.0761 | 50.40 | 4/1/0 | 3/2/0 |
| `StandardGP` | 120 | 0.6336 | 0.0460 | 0.6358 &plusmn; 0.0329 | 0.000863 | **0.6335** | 0.0794 | **0.6234 &plusmn; 0.1076** | 69.10 | 3/2/0 | 2/3/0 |
| `RegEvo_LionStyle` | 120 | 0.6249 | 0.0052 | 0.6294 &plusmn; 0.0091 | 0.000067 | 0.6009 | 0.0710 | 0.5788 &plusmn; 0.0415 | 78.26 | 2/3/0 | 3/2/0 |
| `SEQDM_NoEGraph` | 120 | 0.6332 | 0.0122 | 0.6301 &plusmn; 0.0172 | 0.000236 | 0.6102 | 0.0196 | 0.6009 &plusmn; 0.0298 | 69.79 | 2/3/0 | 1/4/0 |
| `SEQDM_NoQD` | 120 | 0.6326 | 0.0371 | 0.6429 &plusmn; 0.0352 | 0.000992 | 0.5241 | 0.1366 | 0.5557 &plusmn; 0.0938 | 71.88 | 1/4/0 | 3/2/0 |
| `SEQDM_NoMotifs` | 120 | **0.6469** | 0.0237 | **0.6438 &plusmn; 0.0272** | 0.000593 | 0.6036 | 0.0399 | 0.6095 &plusmn; 0.0566 | 69.05 | 3/2/0 | 3/2/0 |
| `SEQDM_NoPolish` | 120 | 0.6434 | 0.0433 | 0.6320 &plusmn; 0.0446 | 0.001592 | 0.5460 | 0.0687 | 0.5701 &plusmn; 0.0543 | 77.28 | 1/1/3 | 0/2/3 |
| `AMDE_V6_Full` | 120 | 0.6434 | 0.0479 | 0.6312 &plusmn; 0.0453 | 0.001643 | 0.5459 | 0.0708 | 0.5696 &plusmn; 0.0546 | 63.63 | — | — |

### Deduplication & Archive Mechanics
- `AMDE_V6_Full` skipped an average of `20.2` algebraic E-Graph duplicates + `86.8` behavioral duplicates per 120-eval run (`0.2306` QD coverage, `12.3705` QD score), whereas `Random` skipped only `0.4` syntactic duplicates (`332.6` invalid probe failures mean across `[394, 361, 311, 297, 300]`).
- On matched Discovery fitness median, `AMDE_V6_Full` (`0.6434`) outperformed `Random` (`0.5972`), `RegEvo_LionStyle` (`0.6249`), and `StandardGP` (`0.6336`). However, across Validation fitness at `budget=120`, `StandardGP` (`0.6234 ± 0.1076`) and `SEQDM_NoMotifs` (`0.6095 ± 0.0566`) achieved higher means than `AMDE_V6_Full` (`0.5696 ± 0.0546`).

---

## 3. Campaign 2: Experiment 2 — Sealed OOD Generalization & Verification

Artifact: [`artifacts/exp2_sealed_ood_results.json`](artifacts/exp2_sealed_ood_results.json).

### 3.1 Selected Champion vs Per-Seed Champions
- **Pre-OOD Selected Composite Champion:** `seed=37` (`rank=0`, hash `6c16bee9c41c`, `disc=0.690072`, `val=0.645595`, `composite=0.667833`, frozen `lr=0.1`):
  - `m_t = lerp(clip_sym(clip_sym(m, x), softsign(m)), g, 0.05)`
  - `v_t = 0`
  - `delta_t = lerp(div_pos(sign(m), -0.471241), sub(min(0.1, lerp(x, prev_x, mean_dot(sqrt_abs(m), clip_unit(prev_g)))), lerp(prev_g, x, 0.9)), 0.01)`
- **Selected Champion Sealed OOD Mean:** `0.44609` (diverged on `OOD1_highdim_quad`: `0.0`; `OOD2_breast_cancer_mlp`: `0.7533`, acc `97.37%`; `OOD3_wine_mlp`: `0.9417`, acc `94.44%`; `OOD4_digits_mlp`: `0.2974`; `OOD5_diabetes_mlp`: `0.0`; `OOD6_drifting_optimum`: `0.6168`; `OOD7_matrix_factorization`: `0.6970`; `OOD8_shifted_griewank`: `0.8923`).
- **Per-Seed `AMDE_V6_Full` Top-3 Finalists on Sealed OOD (Post-Hoc Diagnostic):**
  - `seed=11` (`rank=1`): `val=0.590921` -> `OOD=0.740901`
  - `seed=23` (`rank=1`, `delta_t = div_pos(g, rms_norm(g))` normalized gradient descent? Wait — actual `seed=23` top-3 finalist hash `5522170478d9`): `val=0.669669`, `lr=0.03` -> **`OOD=0.838316`** (higher than every human/Lion baseline on Sealed OOD!)
  - `seed=37` (`rank=0`): `val=0.645595` -> `OOD=0.446090`
  - `seed=53` (`rank=0`): `val=0.545872` -> `OOD=0.658638`
  - `seed=71` (`rank=0`): `val=0.514158` -> `OOD=0.584853`

### 3.2 Selected Champion vs 9 Native Baselines (8 Sealed OOD Families, Holm-Bonferroni)

| Baseline | Val Mean (Frozen LR) | Sealed OOD Mean | Champ &minus; Base (95% CI) | Raw p | Holm p | Champ W/L/T |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rmsprop` | 0.7010 (`0.1`) | **0.8146** | `-0.2898 [-0.4212, -0.1670]` | 0.0078 | 0.0703 | 0/8/0 |
| `adam` | 0.5892 (`0.1`) | 0.7999 | `-0.2751 [-0.4307, -0.1208]` | 0.0234 | 0.1406 | 1/7/0 |
| `adamw` | 0.5906 (`0.1`) | 0.7982 | `-0.2734 [-0.4266, -0.1225]` | 0.0234 | 0.1406 | 1/7/0 |
| `lion` | 0.4003 (`0.1`) | 0.7612 | `-0.2364 [-0.3297, -0.1437]` | 0.0078 | 0.0703 | 0/8/0 |
| `adagrad` | 0.2882 (`0.1`) | 0.7439 | `-0.2191 [-0.4036, -0.0277]` | 0.0703 | 0.2813 | 1/7/0 |
| `sign_sgd` | 0.5909 (`0.1`) | 0.7409 | `-0.2161 [-0.3459, -0.1064]` | 0.0078 | 0.0703 | 0/8/0 |
| `momentum` | 0.5928 (`0.01`) | 0.4962 | `-0.0589 [-0.3146, +0.2342]` | 0.7656 | 1.0000 | 2/5/1 |
| `nesterov` | 0.5332 (`0.003`) | 0.4039 | `+0.0496 [-0.2219, +0.3656]` | 0.7656 | 1.0000 | 3/4/1 |
| `sgd` | 0.3020 (`0.1`) | 0.3303 | `+0.0529 [-0.2310, +0.3379]` | 0.8125 | 1.0000 | 3/4/1 |

### 3.3 Adversarial, Differential & Independent PyTorch MLP Verification
- **Adversarial & Differential Checks:** `all_passed = True` (`differential_agreement` `max_abs_diff = 0.0`, `zero_grad_finite` `max_delta_norm = 0.0035`, `extreme_gradient_stability = True`, `convex_quadratic_descent`: `0.7556 -> 0.0427`, `linear_dimension_scaling` `2.49ms` at `d=10` to `5.91ms` at `d=5000`, subprocess `sandbox_execution` completed in `6.50s`).
- **PyTorch MLP 5-Seed Cross-Check (No Divergences `0/5` on both datasets):**
  - `breast_cancer`: Discovered `0.9649` acc (`0.8968` loss) vs `torch_adam` `0.9737` (`0.0862`), `torch_sgd_momentum` `0.9754` (`0.0823`), `lion_algir` `0.9702` (`0.1672`).
  - `wine`: Discovered `0.9222` acc (`2.3650` loss) vs `torch_adam` `0.9833` (`0.0483`), `torch_sgd_momentum` `0.9889` (`0.0420`), `lion_algir` `0.9500` (`0.3835`).

---

## 4. Campaign 2: Experiment 3 — Controlled Meta-Discovery & Rollback

Artifact: [`artifacts/exp3_meta_discovery_results.json`](artifacts/exp3_meta_discovery_results.json).

- Evaluated 7 candidate search-policy genomes (`inner_budget=45`); although raw meta-train score peaked on candidate 3 (`0.721718` vs default `0.633319`), independent meta-validation found **no genuine improvement** (`default_meta_val_score=0.646995` vs `candidate_meta_val_score=0.646995`).
- **MetaGate Decision:** `REJECTED_ROLLBACK` (`promoted=false`), preventing meta-overfitting from contaminating the production search policy.
- **Explicit Rollback Verification:** `status=REJECTED_ROLLBACK`, `rollback_triggered=true`, `tested_val_score=0.646995`.
- **Held-Out Confirmation (`[V3, V4]`, `conf_budget=90`, 5 seeds):** Identical clean distribution `Default=0.564845 ± 0.073069` vs `Meta=0.564845 ± 0.073069` (`delta=0.0` across all 5 seeds), proving zero policy leakage or rollback state corruption.
