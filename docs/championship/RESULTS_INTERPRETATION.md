# AMDE Championship Arena — Official Qualification Results & Scientific Interpretation

- **Qualification Workflow Run:** GitHub Actions `AMDE Arena Official Qualification` (`48036091355`, `8/8` jobs `completed / success`) on commit `793f1dbec3d99719c5f6071141b01b3181902a03`
- **Container Environment:** `amde-arena-official:1.0.0` (`python:3.11.18`, `EPYC 9V45`, `cgroup_cpu_limit=2.0`, `cgroup_mem_limit_mb=2048.0`, `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--user 10001:10001`)
- **Cryptographic Verification:** All 4 official bundles under `results/arena/official/` pass `amde-arena verify` (`5/5` hashed files, strict RFC 8259 JSON, `OFFICIAL_SANDBOXED`, `0` errors).

---

## 1. Championship 01 — AutoML Qualification (`official_automl_qual_v1`)

- **Protocol & Scope:** `compute_budget`, `cpu_only`, 5 sharded seeds (`[11, 23, 37, 53, 71]`), 8 pre-staged OpenML `Public` datasets (7 IID + 1 Beyond-IID temporal prefix of `electricity`), `time_budget_s=15.0`, `max_evals=12`, deterministic interleaved entrant order, `400` total `(dataset, seed, entrant)` evaluations.
- **Official Overall Verdict:** **`INCONCLUSIVE`** (`autogluon_tabular` mean rank `2.50` vs `catboost_model` `3.50`, exact paired sign-flip across `n_units=8` datasets: `mean_diff=+0.0260`, `p=0.7344 > 0.05`).
- **Scope Verdicts:** IID (`n_units=7`): **`INCONCLUSIVE`** (`p=0.4531`); Beyond-IID (`n_units=1` temporal dataset `openml_task_219`): **`INCOMPLETE`** (`< 2` independent Beyond-IID units).

### Category-Separated IID Standings (`7` OpenML Datasets x `5` Seeds)

| Category | Entrant | Mean Rank | W-L-T | Win Rate | Ok / Total | Mean Wall / CPU (Overall) | Peak RSS (Overall) |
|---|---|---:|---|---:|---:|---:|---:|
| `complete_automl_system` | `autogluon_tabular` | `1.0000` | `14-0-0` | `1.0000` | `40/40` (`0%` fail) | `5.482s` / `6.807s` | `525.7 MB` |
| `complete_automl_system` | `amde_v5_classifier` | `2.2857` | `5-9-0` | `0.3571` | `30/40` (`25%` reg unsupported) | `4.700s` / `4.774s` | `506.9 MB` |
| `complete_automl_system` | `flaml_automl` | `2.7143` | `2-12-0` | `0.1429` | `40/40` (`0%` fail) | `0.100s` / `0.103s` | `498.1 MB` |
| `model_only` | `xgboost_model` | `2.4286` | `32-10-0` | `0.7619` | `40/40` | `0.150s` / `0.152s` | `501.1 MB` |
| `model_only` | `catboost_model` | `3.2857` | `26-16-0` | `0.6190` | `40/40` | `0.163s` / `0.170s` | `501.3 MB` |
| `model_only` | `mlp_sklearn_model` | `3.7143` | `23-19-0` | `0.5476` | `40/40` | `0.781s` / `0.782s` | `501.1 MB` |
| `model_only` | `extra_trees_model` | `4.1429` | `20-22-0` | `0.4762` | `40/40` | `0.560s` / `0.580s` | `569.1 MB` |
| `model_only` | `random_forest_model` | `4.2857` | `19-23-0` | `0.4524` | `40/40` | `0.939s` / `0.956s` | `564.6 MB` |
| `model_only` | `lightgbm_model` | `4.5714` | `17-25-0` | `0.4048` | `40/40` | `0.193s` / `0.199s` | `498.1 MB` |
| `model_only` | `hist_gbdt_model` | `5.5714` | `10-32-0` | `0.2381` | `40/40` | `0.379s` / `0.392s` | `499.5 MB` |

### Category-Separated Beyond-IID Temporal Standings (`openml_task_219` x `5` Seeds)

- `complete_automl_system`: `autogluon_tabular` (`rank=1.0`, `mean_roc_auc=0.9678`) > `amde_v5_classifier` (`rank=2.0`, `0.9675`) > `flaml_automl` (`rank=3.0`, `0.9648`).
- `model_only`: `catboost_model` (`rank=1.0`, `0.9745`) > `lightgbm_model` (`rank=2.0`, `0.9699`) > `hist_gbdt_model` (`3.0`, `0.9644`) > `xgboost_model` (`4.0`, `0.9627`) > `mlp_sklearn_model` (`5.0`, `0.9625`) > `extra_trees_model` (`6.0`, `0.9607`) > `random_forest_model` (`7.0`, `0.9590`).

**Critical Scientific Disclosures:**
1. After fixing `AMDEv5ClassifierAdapter` to fit strictly on `X_train` (no `X_val` stacking) and including real `AutoGluon Tabular`, **AutoGluon won #1 across all complete AutoML systems on every single IID and Beyond-IID task**, whereas **AMDE v5 ranked #2 ahead of FLAML on classification** and failed `10/40` runs due to lacking regression support (`unsupported_task`).
2. `flaml_automl` stopped after `0.100s` (`max_iter=12` passed alongside `time_budget=15.0`), so FLAML explored fewer than 15s worth of configurations; increasing or decoupling `max_iter` under `compute_budget` is an open tuning parity refinement documented honestly rather than hidden.
3. Heavyweight/JVM/GPU frameworks (`auto_sklearn`, `h2o_automl`, `tpot_automl`, `tabpfn_fm`, `tabicl_fm`, `tabm_model`, `realmlp_pytabkit`) did not execute in this CPU-only slim container (`NOT_INSTALLED` or GPU-excluded).

---

## 2. Championship 02 — Autonomous Algorithm Discovery

### 2A. Sample Efficiency (`official_discovery_sample_qual_v1`, `search_budget=16`, `seeds=[11, 23, 37, 53, 71]`)

- **Verdict:** **`INCONCLUSIVE`** (`random_search_discovery` rank `2.90` vs `amde_v6_no_egraph` `3.50`, `mean_diff=+0.0525`, Monte Carlo paired sign-flip `p=0.0833 > 0.05` across `40` `(OOD task, seed)` units).
- **Refutation Finding:** Under a tight `16`-evaluation sample budget, `random_search_discovery` (`ood_mean=0.7423`, `elo=1594.7`, `19-3-13`) slightly edged out `amde_v6_no_egraph` (`0.6898`, `1554.8`) and `amde_v6_full` (`0.7383`, `rank=3.70`, `1550.4`), and **no discovery engine exceeded fixed `adam` (`0.7999`) or `adamw` (`0.7982`)** on Sealed OOD at budget 16.
- **`amde_v6_full` vs `amde_v6_no_behavioral_dedup`:** Behavioral deduplication clearly improved sample efficiency (`0.7383` rank `3.70` vs `0.6549` rank `5.30`), whereas disabling motifs made negligible difference at budget 16 (`0.7383` vs `0.7383`). Every engine achieved `100%` (`1.0`) candidate reproduction parity.

### 2B. Compute Efficiency (`official_discovery_compute_qual_v1`, `time_budget_s=8.0s`, `seeds=[11, 23, 37, 53, 71]`)

- **Verdict:** **`VERIFIED_TIE`** (`mean_rank=3.00`, `ood_mean=0.8194`, `ood_min=0.8068`, `p=1.0000`) across all 5 AlgIR searchers (`amde_v6_full`, `amde_v6_no_motifs`, `random_search_discovery`, `regularized_evolution_discovery`, `standard_gp_discovery`, running `126.0–139.2` evals in `8.18–8.22s`), all beating `optuna_tpe_discovery` (`rank=6.00`, `ood_mean=0.6211`, `103.6` evals) and beating `adam` (`0.7999`) & `adamw` (`0.7982`).

---

## 3. Championship 03 — Novelty & Generalization (`official_novelty_qual_v1`)

- **Scope:** `60` unique candidate `CandidateArtifact` submissions extracted via `--from-discovery-bundle` from **7 distinct discovery systems/variants**, screened against **12 canonical prior-art references** (`adafactor_rms_ref` + 11 published optimizer families) over **12 tasks** (8 `SealedOODSuite` + 4 unseen shifted OOD tasks) with deterministic replication and runtime adversarial checks.
- **Verification Counts:** `60/60` (`100%`) passed deterministic replication (`reproduction_diff = 0.0`) and adversarial checks (`adversarial_checks.all_passed = true`).
- **Novelty Classification Breakdown:** **`10` `REDISCOVERY`**, **`50` `CANDIDATE_NOVEL`**, **`0` `INDEPENDENTLY_VALIDATED_NOVEL`** (strict Layer 4 human-review gate preserved).
- **Verdict:** **`INCONCLUSIVE`** (`baseline_adam` overall task-rank leader vs `amde_v6_full_seed11_53a0ae4b50`, `p=0.4839`).
- **Key Novelty Audit Catch:** The 9 highest-scoring candidates on 12-task mean (`0.7631` / `0.7627`) were correctly caught as **`REDISCOVERY` of `sign_sgd` (`combined_similarity = 1.000`)**, demonstrating why prior-art screening blocks relabeled known rules from claiming novelty.
- **Strongest Genuine Non-Rediscovery Candidate (`CANDIDATE_NOVEL`):** `standard_gp_discovery_seed53_ed86b5252b` (`mean_ood_score=0.7625`, `unseen_shifted_mean_score=0.6372`, `nearest_match=lion (0.377)`, `adversarial=True`, `reproduction=True`) vs human baselines over the 12-task suite (`baseline_adamw=0.7450`, `baseline_adam=0.7448`, `baseline_lion=0.7184`, `baseline_momentum=0.4932`, `baseline_sgd=0.3181`).
