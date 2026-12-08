# AMDE Championship Arena — Execution & Verification Ledger

**Protocol:** `1.0.0` (`amde.arena.protocol`)  
**Branch:** `research/amde-championship-arena` -> `research/amde-v6-public-beta` (**PR #19**, Open, Unmerged)  
**Starting Base Commit:** `519d07e571edc18f1298b61509351450b363115e`

## 1. Execution Log

| Stage | Scope | Status | Commit / Run ID | Evidence / Key Outcomes |
|---|---|---|---|---|
| Baseline Reconciliation | PR #19, PR #17, protected branches, OpenML 8-dataset API metadata & `Public` licenses | Done | `519d07e` | All 8 OpenML tasks verified `Public`; `release-amde-automl` (`9a147e7`) & `research/amde-v6-public-beta` (`8a3ea40`) untouched. |
| V1 Implementation & Official Qualification (Historical Baseline) | First hardened Docker qualification (`ubuntu-22.04`, `amde-arena-official:1.0.0`, `5/5` security self-test); produced `official_*_qual_v1` | Preserved (Superseded) | `793f1db` / Run `48036091355` | `8/8` Docker jobs succeeded; V1 bundles remain 100% immutable in `results/arena/official/official_*_qual_v1/`. |
| V2 Forensic Repair & Official Qualification | Fixed AutoML category separation, FLAML compute `max_iter=None`, strict compute overruns, `ood_task` independent clustering, stateful GP/RegEvo continuity, and multi-seed `fresh_referee_ood_v2` + top-3 subprocess repro | Done (`8/8` PASS) | `9436496` / Run `48052375157` | `8/8` Docker jobs succeeded; `container_security_audit_v2.json` `5/5` PASS; zero budget overruns; V2 bundles archived in `results/arena/official/official_*_qual_v2/`. |
| V2.1 Novelty Semantics Erratum & Official Sandbox Run | Fixed `independent_replication_verified` conflation; separated deterministic repeat, multi-seed, subprocess repro (`3/105`), and external independent-runner verification (`0/105`) | Done (`2/2` active jobs PASS) | `b52c82c` / Run `48059725331` | `stage-and-build-image` + `novelty-qual-v2-1` PASS; `container_security_audit_v2_1.json` `5/5` PASS; `official_novelty_qual_v2_1` verified (`0` errors). |
| Leaderboard, Docs, Review Package & Final Verification | Verified all `9/9` official bundles + `3/3` community bundles (`12/12` verified), generated V2/V2.1 reports, rebuilt Web PWA (`v6`), authored audit & review docs, re-verified full suite + manifest + wheel | Done | Current HEAD | Zero V1/V2 bundle mutations; PR #19 updated with verified V2/V2.1 evidence; see `INDEPENDENT_REVIEW_PACKAGE.md`. |

## 2. Official Championship Summary (`results/arena/official/`)

- **01. AutoML V2 (`official_automl_qual_v2`):** `400` runs (`10` entrants x `8` OpenML tasks x `5` seeds, `0` overruns). Category-separated (`cross_category_ranking_prohibited=true`):
  - `complete_automl_system`: IID `autogluon_tabular` (`1.5714`) > `flaml_automl` (`2.1429`, `19.995s`, `85..3783` trials) > `amde_v5_classifier` (`2.2857`, `30/40 ok`, `10` reg unsupported), `p=0.1406` (`INCONCLUSIVE`); `beyond_iid` (`1` task): `INCOMPLETE` (`flaml_automl` `1.0` > `amde_v5_classifier` `2.0` > `autogluon_tabular` `3.0`).
  - `model_only`: IID `xgboost_model` (`2.4286`) > `catboost_model` (`3.2857`), `p=0.9219` (`INCONCLUSIVE`); `beyond_iid` (`1` task): `INCOMPLETE` (`catboost_model` `1.0`).
- **02A. Discovery Sample V2 (`official_discovery_sample_qual_v2`):** `8` entrants x `5` seeds at `budget=32`, clustered strictly on `8` independent `ood_task` units. Verdict: **`INCONCLUSIVE`** (`random_search_discovery` `2.25` vs `amde_v6_full` `2.625`, `p=0.8984`; GP `24.0` gens / RegEvo `80` evictions).
- **02B. Discovery Compute V2 (`official_discovery_compute_qual_v2`):** `6` entrants x `5` seeds at `15.0s` continuous stateful compute (`8` independent `ood_task` units). Verdict: **`INCONCLUSIVE`** (`random_search_discovery` `2.0` vs `amde_v6_full` `2.875`, `p=0.3906`; GP `121.6` gens / RegEvo `486` evictions; false `VERIFIED_TIE` eliminated).
- **03. Novelty V2.1 Erratum (`official_novelty_qual_v2_1`):** `105` candidates from `official_discovery_sample_qual_v2` evaluated across `8` fresh unseen referee task families x `5` seeds (`fresh_referee_ood_v2`): `baseline_adamw` (`0.7187`) > `baseline_adam` (`0.7177`) > top candidate (`0.6769`), verdict **`INCONCLUSIVE`** (`p=0.4219`). `20 REDISCOVERY`, `85 CANDIDATE_NOVEL`, `0 INDEPENDENTLY_VALIDATED_NOVEL`; `105` deterministic repeat, `105` multi-seed, `3` subprocess reproduced, **`0` independent-runner verified**, **`0` `independent_replication_verified`**.
- **Historical Archive (Immutable):** `official_automl_qual_v1`, `official_discovery_sample_qual_v1`, `official_discovery_compute_qual_v1`, `official_novelty_qual_v1` preserved untouched under `results/arena/official/`.
