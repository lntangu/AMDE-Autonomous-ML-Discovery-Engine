# AMDE Championship Arena — Official Qualification Results & Scientific Interpretation

- **Current Official V2 Qualification Workflow Run:** GitHub Actions `AMDE Arena Official Qualification` (`48052375157`, `8/8` jobs `completed / success`) on commit `9436496d7a39d2750608e4aa8c21b6e07b2f8b4c`
- **Current Official V2.1 Novelty Semantics Erratum Run:** GitHub Actions `AMDE Arena Official Qualification` (`48059725331`, `stage-and-build-image` + `novelty-qual-v2-1` `completed / success`) on commit `b52c82c0d09ccbd7fea1d970e78dcdabb1b31c2c`
- **Container Environment:** `amde-arena-official:1.0.0` (`python:3.11.18`, `EPYC 9V45`, `cgroup_cpu_limit=2.0`, `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--user 10001:10001`)
- **Cryptographic Verification:** All **9** official bundles (`4` V1 preserved + `4` V2 + `1` V2.1) pass `amde-arena verify` (`0` errors).
- **Important Disclosure on Unevaluated Systems:** External proprietary/API-gated/excluded systems (`AlphaEvolve`, `FunSearch`, `OpenEvolve`, `ShinkaEvolve`, `CodeEvolve`, `EoH`, `TPOT`, `H2O`, `auto-sklearn`, `TabPFN`, `TabICL`) were **not** evaluated (`PAPER_REFERENCE_ONLY` or `NOT_INSTALLED`). AMDE makes **zero** superiority claims against unevaluated systems.

---

## 1. Current Championship 01 — AutoML Qualification (`official_automl_qual_v2`)

- **Protocol & Scope:** `compute_budget`, `cpu_only`, 5 sharded seeds (`[11, 23, 37, 53, 71]`), 8 pre-staged OpenML `Public` datasets (`7` IID + `1` Beyond-IID temporal `openml_task_219`), `time_budget_s=20.0`, `max_evals=200`, `400` total `(dataset, seed, entrant)` evaluations, `0` budget overruns.
- **Strict Category Separation (`cross_category_ranking_prohibited=true`):** `complete_automl_system` and `model_only` are normalized, ranked, and statistically audited strictly separately (never combined into a mixed ranking).

### 1A. Category `complete_automl_system` (`3` Entrants, Strictly Separated)

- **IID (`n_units=7` datasets, `5` seeds):** Verdict **`INCONCLUSIVE`** (`autogluon_tabular` `mean_rank=1.5714` vs `flaml_automl` `2.1429`, exact paired sign-flip `mean_diff=+0.1857`, `p=0.1406`).
- **Beyond-IID (`n_units=1` temporal dataset, `5` seeds):** Verdict **`INCOMPLETE`** (`< 2` independent Beyond-IID units).
- **All Scopes (`n_units=8` datasets, `5` seeds):** Verdict **`INCONCLUSIVE`** (`p=0.3203`).

| Scope | Entrant | Mean Rank | W-L-T | Win Rate | Ok / Total | Mean Wall / CPU | Max RSS | Eval Trials |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `iid` (`7`) | `autogluon_tabular` | `1.5714` | `10-4-0` | `0.7143` | `40/40` (`0%`) | `5.857s` / `7.566s` | `561.7 MB` | `4..10` |
| `iid` (`7`) | `flaml_automl` | `2.1429` | `6-8-0` | `0.4286` | `40/40` (`0%`) | `19.995s` / `20.019s` | `561.7 MB` | `85..3783` |
| `iid` (`7`) | `amde_v5_classifier` | `2.2857` | `5-9-0` | `0.3571` | `30/40` (`25%` reg unsupported) | `9.682s` / `9.753s` | `564.1 MB` | `0..200` |
| `beyond_iid` (`1`) | `flaml_automl` | `1.0000` | `2-0-0` | `1.0000` | — | — | — | — |
| `beyond_iid` (`1`) | `amde_v5_classifier` | `2.0000` | `1-1-0` | `0.5000` | — | — | — | — |
| `beyond_iid` (`1`) | `autogluon_tabular` | `3.0000` | `0-2-0` | `0.0000` | — | — | — | — |

### 1B. Category `model_only` (`7` Entrants, Strictly Separated)

- **IID (`n_units=7` datasets, `5` seeds):** Verdict **`INCONCLUSIVE`** (`xgboost_model` `2.4286`, `32-10-0` vs `catboost_model` `3.2857`, `26-16-0`, `p=0.9219`).
- **Beyond-IID (`n_units=1`, `5` seeds):** **`INCOMPLETE`** (`catboost_model` `1.0000`, `6-0-0` > `lightgbm_model` `2.0000` > `hist_gbdt_model` `3.0000` > `xgboost_model` `4.0000` > `mlp_sklearn_model` `5.0000` > `extra_trees_model` `6.0000` > `random_forest_model` `7.0000`).
- **All Scopes (`n_units=8`, `5` seeds):** **`INCONCLUSIVE`** (`xgboost_model` `2.625`, `35-13-0` vs `catboost_model` `3.000`, `32-16-0`, `p=0.5469`). All 7 model-only entrants finished `40/40` (`0%` fail, `0` overruns).

---

## 2. Current Championship 02 — Autonomous Algorithm Discovery

- **Independent Statistical Unit:** `ood_task` (`n_independent_units=8` disjoint `SealedOODSuite` tasks, averaging `5` seeds `[11, 23, 37, 53, 71]` per task; `total_task_seed_observations=40`). `0` budget overruns.

### 2A. Sample Efficiency (`official_discovery_sample_qual_v2`, `search_budget=32`, `time_budget_s=180.0`)

- **Verdict:** **`INCONCLUSIVE`** (`random_search_discovery` mean rank `2.25` vs `amde_v6_full` `2.625`, exact paired sign-flip `mean_diff=+0.0040`, `p=0.8984` across `n_units=8`).
- **Standings & Evolutionary Telemetry:**
  - `random_search_discovery`: rank `2.25` (`46-10-0`, `win=0.8214`, `gens=0.0`, `mut=0`, `xo=0`, `uniq=32.0`)
  - `amde_v6_full`: rank `2.625` (`39-9-8`, `win=0.7679`, `gens=65.8`, `mut=274`, `xo=55`, `uniq=32.0`)
  - `amde_v6_no_motifs`: rank `2.625` (`39-9-8`, `win=0.7679`, `gens=65.6`, `mut=265`, `xo=63`, `uniq=32.0`)
  - `standard_gp_discovery`: rank `4.375` (`29-27-0`, `win=0.5179`, `gens=24.0`, `mut=132`, `xo=33`, `uniq=32.0`)
  - `amde_v6_no_egraph`: rank `4.75` (`26-30-0`, `win=0.4643`, `gens=65.0`, `mut=271`, `xo=54`, `uniq=32.0`)
  - `optuna_tpe_discovery`: rank `5.125` (`23-33-0`, `win=0.4107`, `gens=32.0`, `uniq=32.0`)
  - `amde_v6_no_behavioral_dedup`: rank `7.0` (`8-48-0`, `win=0.1429`, `gens=36.2`, `mut=142`, `xo=39`, `uniq=32.0`)
  - `regularized_evolution_discovery`: rank `7.25` (`6-50-0`, `win=0.1071`, `gens=24.0`, `mut=158`, `aging_evictions=80`, `uniq=32.0`)

### 2B. Compute Efficiency (`official_discovery_compute_qual_v2`, `search_budget=2000`, `time_budget_s=15.0`)

- **Verdict:** **`INCONCLUSIVE`** (`random_search_discovery` rank `2.0` vs `amde_v6_full` `2.875`, exact paired sign-flip `mean_diff=+0.0180`, `p=0.3906` across `n_units=8`).
- **Continuous Stateful Execution (Zero Restart Tie):**
  - `random_search_discovery`: rank `2.0` (`32-8-0`, `uniq=176.4`)
  - `amde_v6_full`: rank `2.875` (`25-15-0`, `gens=320.4`, `mut=1319`, `xo=283`, `uniq=162.4`)
  - `standard_gp_discovery`: rank `3.0` (`24-16-0`, `gens=121.6`, `mut=618`, `xo=199`, `uniq=133.6`)
  - `amde_v6_no_motifs`: rank `3.5` (`20-20-0`, `gens=315.2`, `mut=1277`, `xo=299`, `uniq=160.2`)
  - `optuna_tpe_discovery`: rank `4.125` (`15-25-0`, `gens=147.0`, `uniq=147.0`)
  - `regularized_evolution_discovery`: rank `5.5` (`4-36-0`, `gens=97.2`, `mut=585`, `aging_evictions=486`, `uniq=105.2`)

---

## 3. Current Championship 03 — Novelty & Generalization Erratum (`official_novelty_qual_v2_1`)

- **Why V2.1 Supersedes V2 (`official_novelty_qual_v2`):** V2 erroneously set `independent_replication_verified=True` on all `105` candidates from same-host deterministic/multi-seed checks. V2.1 (`48059725331`) strictly enforces separate verification tiers so `independent_replication_verified == independent_runner_verified`.
- **Fresh Unseen Referee Suite (`fresh_referee_ood_v2`, `8` task families x `5` seeds):**
  - Human baselines: `baseline_adamw` (`0.7187`, rank `4.625`, `843-29-0`, win `0.9667`) > `baseline_adam` (`0.7177`, rank `5.0`, `840-32-0`, win `0.9633`) > `baseline_lion` (`0.6669`) > `baseline_momentum` (`0.4587`) > `baseline_sgd` (`0.3580`).
  - Top candidate (`amde_v6_no_egraph_seed23_3306b57868`, `CANDIDATE_NOVEL`): `fresh_referee_ood_mean=0.676853`, `reused_discovery_sealed_ood_mean=0.818785`, rank `22.875` (`697-175-0`, win `0.7993`), `subprocess_reproduction_attempted=True`, `independent_process_reproduced=True`, `independent_runner_verified=False`, `independent_replication_verified=False`.
  - **Official Verdict:** **`INCONCLUSIVE`** (`baseline_adamw` vs `baseline_adam`, `mean_diff=+0.0010`, `p=0.4219`, `n_units=8`). No discovered candidate outperformed tuned `adamw` or `adam` on the fresh unseen referee suite.
- **Replication & Novelty Breakdown (`105` Unique Candidates):**
  - Classes: **`20` `REDISCOVERY`**, **`85` `CANDIDATE_NOVEL`**, **`0` `INDEPENDENTLY_VALIDATED_NOVEL`**.
  - `deterministic_repeat_verified`: `105/105`; `multi_seed_reproduced`: `105/105`; `subprocess_reproduction_attempted` / `independent_process_reproduced`: `3/105`; `independent_runner_verified`: **`0/105`**; `independent_replication_verified`: **`0/105`**; signed human reviews: **`0/105`**.

---

## 4. Immutable V1 Historical Baseline (`48036091355`, Superseded Archive)

Retained untouched under `results/arena/official/official_*_qual_v1/` and documented for forensic comparison in [`V1_FORENSIC_AUDIT_AND_V2_SUPERSEDING.md`](V1_FORENSIC_AUDIT_AND_V2_SUPERSEDING.md):
- `official_automl_qual_v1`: suffered cross-category overall normalization/verdict (`autogluon_tabular` `2.50` vs `catboost_model` `3.50`, `INCONCLUSIVE`) and `flaml_automl` capped at `max_iter=12` (`0.100s`).
- `official_discovery_sample_qual_v1` & `official_discovery_compute_qual_v1`: suffered `task x seed` (`40`-unit) statistical pseudoreplication and chunk-reset GP/RegEvo `pop_size` collapse causing an artificial `0.8194` `VERIFIED_TIE`.
- `official_novelty_qual_v1`: screened `60` candidates over `SealedOODSuite` + `4` shifted tasks without independent subprocess separation or `fresh_referee_ood_v2`.
