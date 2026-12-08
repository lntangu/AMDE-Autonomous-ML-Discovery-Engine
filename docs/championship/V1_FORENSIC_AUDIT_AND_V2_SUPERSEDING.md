# AMDE Championship Arena — V1 Forensic Audit, V2 Superseding Qualification & V2.1 Erratum

**Status:** V1 (`48036091355`, harness commit `793f1db`) is preserved immutable under `results/arena/official/official_*_qual_v1/` and `reports/arena/official_*_qual_v1/` and is scientifically superseded by **V2** (`48052375157`, harness commit `9436496`) and **V2.1 Novelty Semantics Erratum** (`48059725331`, commit `b52c82c`).  
**Rule:** Never delete, overwrite, or mutate V1 or V2 artifacts.

---

## 1. Side-by-Side Defects Found in V1 (`48036091355`) and V2/V2.1 Repairs

| Subsystem | V1 Forensic Defect (`48036091355`) | V2 / V2.1 Scientific & Systems Repair | Verification Proof |
|---|---|---|---|
| **AutoML Category Separation** (`automl.py`) | `all_normalized_ranking` and overall `INCONCLUSIVE` verdict mixed `complete_automl_system` and `model_only` into a single normalized table (`autogluon_tabular` `2.50` vs `catboost_model` `3.50`, `p=0.7344`). | Removed cross-category normalization, ranking, and verdicts (`category_separated=True`, `cross_category_ranking_prohibited=True`). All normalization, ranking, and statistical verdicts run strictly within `(category, track_scope)`. | `official_automl_qual_v2` separates `complete_automl_system` (`autogluon_tabular` `1.5714` IID) from `model_only` (`xgboost_model` `2.4286` IID); `beyond_iid` (`n_units=1`) stays `INCOMPLETE`. |
| **FLAML Compute Budget Capping** (`adapters/automl/builtin.py`) | `flaml_automl` passed `max_iter=12` even under `compute_budget` (`15s`), stopping after `0.100s` mean wall time (`rank=2.7143`, `2-12-0`). | Under `budget_protocol == "compute_budget"`, `FLAMLAutoMLAdapter` sets `max_iter=None`, letting FLAML search for the full pre-registered `time_budget_s=20.0s`, and logs `_track_iter + 1` as `eval_trials`. | In `official_automl_qual_v2`, FLAML ran `mean_wall=19.995s`, `eval_trials=85..3783`, `0` overruns, rising to `2.1429` IID and `1.0000` Beyond-IID (`2-0-0`). |
| **Compute-Budget Wall-Clock Discipline** (`automl.py`, `discovery.py`) | Overrun timing wasn't strictly enforced as a hard disqualifier in rankings. | `BUDGET_OVERRUN` excludes offending observations from `ok` rankings while retaining raw failure/overrun rows in `records` and `failure_summary`. | `0` budget overruns across all 400 AutoML V2 records and all 70 Discovery V2 records; regression tests verify `BUDGET_OVERRUN` handling. |
| **Discovery Pseudoreplication** (`discovery.py`) | Clustered significance across `f"{t_id}__seed{seed}"` (`8 x 5 = 40` pseudo-units), inflating statistical sample size `5x`. | Clustered strictly by independent `ood_task` (`n_independent_units=8` in `full_v6`), averaging per-seed scores per task before exact paired sign-flip & Holm correction. | `official_discovery_sample_qual_v2` and `_compute_qual_v2` report `n_independent_units=8`, `n_seeds=5`, `total_task_seed_observations=40`. |
| **Standard GP & RegEvo Compute Continuity** (`v6/engine.py`, `adapters/discovery/builtin.py`) | `run_standard_gp_baseline` & `run_regularized_evolution_baseline` clamped `init_n = max(10, ...)` and `pop_size = 20` inside `compute_efficiency` `1s` restart chunks (`budget=6`), collapsing to pure random initial draws (`0` generations, `0` evictions, artificial `VERIFIED_TIE` at `0.8194`). | Added stateful `time_budget_s` directly inside `SE_QDM_Engine` and all baselines (`init_n = min(..., budget - 2)`, `eff_pop_size = min(pop_size, 8)` under `time_budget_s`), continuous population/eviction queue/archive without chunk restarts, rejected `budget < 6` (`invalid_budget`), and emitted 11-key `search_telemetry`. | `standard_gp_discovery` executed `24.0` mean gens (`132` mut, `33` xo) in sample V2 and `121.6` mean gens (`618` mut, `199` xo) in compute V2; `regularized_evolution_discovery` executed `80` / `486` aging evictions; false `VERIFIED_TIE` disappeared (`INCONCLUSIVE`). |
| **Novelty Fresh Referee vs Reused Discovery OOD** (`championships/novelty.py`) | Evaluated `SealedOODSuite` overlapping Discovery championship scoring (`60` candidates, `1` seed evaluation pass for candidate fitness). | Built seed-parameterized `fresh_referee_ood_v2` (8 unseen task families across `[11, 23, 37, 53, 71]`), evaluated candidates & 5 baselines multi-seed, separated `reused_discovery_sealed_ood_mean` vs `fresh_referee_ood_mean`, and ran clean subprocess reproducibility on top 3. | `official_novelty_qual_v2` & `v2_1` report `n_independent_units=8` (`task_family`), `fresh_referee_ood_v2`; `baseline_adamw` (`0.7187`) > `baseline_adam` (`0.7177`) > best candidate (`0.6769`), `INCONCLUSIVE` (`p=0.4219`). |
| **Novelty Replication Semantics Bug (V2.1 Erratum)** (`classification.py`, `novelty.py`) | Even in V2 (`official_novelty_qual_v2`), `novelty.py` passed `independent_replication_verified=bool(multi_seed_repro or deterministic_repeat)`, marking all `105/105` candidates `independent_replication_verified=True` even though only `3` ran subprocess verification and `0` had external independent-runner verification. | Enforced strict separation in `NoveltyAssessment`: `deterministic_repeat_verified`, `multi_seed_reproduced`, `subprocess_reproduction_attempted`, `independent_process_reproduced`, `independent_runner_verified`, and strict `independent_replication_verified == independent_runner_verified`. Added `replication_evidence_summary`. | In `official_novelty_qual_v2_1` (`48059725331`): `total_candidates=105`, `deterministic_repeat_verified=105`, `multi_seed_reproduced=105`, `subprocess_reproduction_attempted=3`, `independent_process_reproduced=3`, `independent_runner_verified=0`, `independent_replication_verified=0`, `independently_validated_novel=0`. |

---

## 2. Cloudflare Checks Forensic Finding (Account-Level Action Required)

Repository search confirms AMDE V6/Arena contains **zero Cloudflare Workers code, zero `wrangler.toml`/`wrangler.json`, and zero repository webhooks**: it is purely a static PWA under `web/` deployed via **Cloudflare Pages Free**.

- On commit `9436496`, `Cloudflare Pages` succeeded (`https://ddf4697c.amde-autonomous-ml-discovery-engine.pages.dev/web/` returned `HTTP/2 200`).
- Two failing GitHub check runs on PR #19 (`Workers Builds: amde-v6-web-preview` and `Workers Builds: amde-autonomous-ml-discovery-engine`, app `cloudflare-workers-and-pages`) fail with:
  `Preview creation failed: This Worker does not exist on your account.`
- These two checks originate from orphaned Cloudflare Git-connected Worker build configurations inside Cloudflare account `827cc4066626aa193ba6bfe5cf31a9d0` and **cannot** be removed from inside Git repository files.

### Exact Manual Cloudflare Dashboard Remediation
1. Open Cloudflare Dashboard (`https://dash.cloudflare.com/827cc4066626aa193ba6bfe5cf31a9d0/workers-and-pages`).
2. Delete or disconnect the Git integration on the two nonexistent Workers Build triggers:
   - `Workers Builds: amde-v6-web-preview`
   - `Workers Builds: amde-autonomous-ml-discovery-engine`
3. Verify the active **Cloudflare Pages** project (`amde-autonomous-ml-discovery-engine`) has Build output directory set to `web` (currently `/` serves 404 while `/web/` serves HTTP 200).
