# AMDE Championship Arena — Execution & Verification Ledger

**Protocol:** `1.0.0` (`amde.arena.protocol`)  
**Branch:** `research/amde-championship-arena` -> `research/amde-v6-public-beta` (**PR #19**, Open, Unmerged)  
**Starting Base Commit:** `519d07e571edc18f1298b61509351450b363115e`

## 1. Execution Log

| Stage | Scope | Status | Commit / Run ID | Evidence / Key Outcomes |
|---|---|---|---|---|
| Baseline Reconciliation | PR #19, PR #17, protected branches, OpenML 8-dataset API metadata & `Public` licenses | Done | `519d07e` | All 8 OpenML tasks verified `Public`; `release-amde-automl` (`9a147e7`) & `research/amde-v6-public-beta` (`8a3ea40`) untouched. |
| Phase 1 Engineering | Fixed `AMDEv5ClassifierAdapter` `X_val` fairness, implemented `AutoGluon`/`TPOT`/`TabPFN`/`H2O` adapters, added `ChampionshipVerdict`, `--user 10001:10001`, `security-self-test`, OpenML staging, sharded runner, `compute_efficiency`, 12 prior-art baselines, `--from-discovery-bundle`, `4`-view novelty reporting | Done | `793f1db` | `24/24` Arena unit tests + integration tests PASS; `998/998` `SHA256SUMS.txt` verified. |
| Phase 2 Official Docker Qualification | GitHub Actions `AMDE Arena Official Qualification` (`amde-arena-official:1.0.0`, `ubuntu-22.04`, `--network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges --user 10001:10001`) | Done (`8/8` PASS) | Run `48036091355` | `stage-and-build-image`, 5/5 `automl-qual-shard` (`11,23,37,53,71`), `automl-qual-aggregate`, and `discovery-and-novelty-qual` all succeeded. `container_security_audit.json` passed `5/5` invariants. |
| Phase 3 Artifact Verify & Leaderboard | Downloaded verified bundles into `results/arena/official/`, ran `verify`, `reproduce`, `report`, `leaderboard build`, updated Web PWA (`v4`) + docs | Done | Local verification | `4/4` official bundles + `3/3` community bundles PASS (`verified_count=7`, `rejected_count=0`); `reproduce` parity `diff=0.0`; `verify_web_pwa.py` `13/13` HTTP 200 PASS. |
| Note on `793f1db` CI Matrix | Push `AMDE CI` (`48036091196`) hit `1/487` timing failure on `windows-2022 3.11` (`test_budget_ledger_schema_and_contents`: `2.594 != 1.063`, `15/15` integration passed), while PR `AMDE CI` (`48036104084`) passed `8/8` | Observed | `48036104084` / `48036091196` | Tracked honestly; re-verifying full matrix on final commit SHA. |

## 2. Official Championship Qualification Summary (`results/arena/official/`)

- **01. AutoML (`official_automl_qual_v1`):** `400` runs (`10` entrants x `8` OpenML tasks x `5` seeds). Overall verdict **`INCONCLUSIVE`** (`autogluon_tabular` rank `2.50` vs `catboost_model` `3.50`, `p=0.7344`); Beyond-IID **`INCOMPLETE`** (`1` temporal task); within `complete_automl_system`: AutoGluon (`1.00`) > AMDE v5 (`2.29` IID / `2.00` Beyond-IID, `25%` regression `unsupported_task`) > FLAML (`2.71`, `0.100s` early stop on `max_iter=12`).
- **02A. Discovery Sample-Efficiency (`official_discovery_sample_qual_v1`):** `8` entrants x `5` seeds at `budget=16`. Verdict **`INCONCLUSIVE`** (`random_search_discovery` `0.7423` vs `amde_v6_no_egraph` `0.6898`, `p=0.0833`).
- **02B. Discovery Compute-Efficiency (`official_discovery_compute_qual_v1`):** `6` entrants x `5` seeds at `8.0s`. Verdict **`VERIFIED_TIE`** across 5 AlgIR searchers (`0.8194`, `p=1.0`), beating `optuna_tpe_discovery` (`0.6211`).
- **03. Novelty & Generalization (`official_novelty_qual_v1`):** `60` candidates from `7` discovery systems/variants across `12` tasks (`60/60` adversarial & replication PASS): `10 REDISCOVERY` (caught `sign_sgd` mimics at top OOD scores), `50 CANDIDATE_NOVEL`, `0` false auto-certifications. Top novel candidate `standard_gp_discovery_seed53_ed86b5252b` (`0.7625` OOD mean, `0.6372` unseen shifted OOD). Verdict: **`INCONCLUSIVE`** (`p=0.4839`).
