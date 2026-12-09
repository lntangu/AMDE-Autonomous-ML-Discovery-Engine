# Official AMDE Championship Arena Bundles

This directory stores cryptographically hashed (`manifest.json` + SHA-256) bundles produced strictly by the isolated offline qualification container runner (`amde-arena-official:1.0.0`, `OfficialityStatus = OFFICIAL_SANDBOXED`).

- **Authoritative Summary & Scientific Audit:** See [`docs/championship/RESULTS_INTERPRETATION.md`](../../../docs/championship/RESULTS_INTERPRETATION.md) and [`docs/launch/BENCHMARK_TRANSPARENCY.md`](../../../docs/launch/BENCHMARK_TRANSPARENCY.md).
- **Cryptographic Bundle Verification:** `amde-arena verify` passes on all **9** preserved official bundles below (`4` V1 historical archive + `4` V2 + `1` V2.1 erratum).
- **Important Independence & Scope Disclosure:** All official bundles here executed inside author-controlled GitHub Actions Docker runners (`--network=none`, `--read-only`, CPU affinity). Third-party external runner verification remains **`0 / 105`** (`NOT INDEPENDENTLY VERIFIED` by an external laboratory), and unevaluated systems (`AlphaEvolve`, `FunSearch`, `OpenEvolve`, `ShinkaEvolve`, `CodeEvolve`, `EoH`, `TPOT`, `H2O`, `auto-sklearn`, `TabPFN`, `TabICL`) remain `PAPER_REFERENCE_ONLY` or `NOT_INSTALLED`.

---

## Current Official Qualification Bundles (V2 / V2.1)

| Bundle Directory | Championship | Workflow Run | Result Hash Prefix | Honest Statistical Verdict & Scope |
|---|---|---|---|---|
| `official_automl_qual_v2/` | `automl` (`compute_budget`, `cpu_only`, 5 seeds, 8 datasets) | `48052375157` | `9eaa1cda9c40` | Category-separated: Complete IID (`n=7`) **`INCONCLUSIVE`** (`autogluon_tabular` `1.5714` > `flaml_automl` `2.1429` > `amde_v5_classifier` `2.2857`, `p=0.1406`); Model-Only IID (`n=7`) **`INCONCLUSIVE`** (`xgboost_model` `2.4286`, `p=0.9219`); Beyond-IID (`n=1`) **`INCOMPLETE`**. `0` overruns. |
| `official_discovery_sample_qual_v2/` | `discovery` (`sample_efficiency`, `budget=32`, 5 seeds, 8 tasks) | `48052375157` | `b12c488e2e41` | Independent task clustering (`n_units=8`): **`INCONCLUSIVE`** (`random_search_discovery` `2.25` vs `amde_v6_full` `2.625`, `p=0.8984`). `0` overruns. |
| `official_discovery_compute_qual_v2/` | `discovery` (`compute_budget`, `15.0s` continuous stateful, 5 seeds, 8 tasks) | `48052375157` | `e5d2cf875259` | Independent task clustering (`n_units=8`): **`INCONCLUSIVE`** (`random_search_discovery` `2.0` vs `amde_v6_full` `2.875`, `p=0.3906`). Genuine GP (`121.6` gens) & RegEvo (`97.2` gens) execution verified; `0` overruns. |
| `official_novelty_qual_v2_1/` | `novelty` (Erratum superseding V2 semantics; `fresh_referee_ood_v2`, 105 candidates + 5 baselines) | `48059725331` | `f4d611b461cc` | **`INCONCLUSIVE`** (`baseline_adamw` `0.7187` > `baseline_adam` `0.7177` > top candidate `0.6769`, `p=0.4219`). Classes: `20` `REDISCOVERY`, `85` `CANDIDATE_NOVEL`, **`0` `INDEPENDENTLY_VALIDATED_NOVEL`**. `independent_process_reproduced`: `3/105`; **`independent_runner_verified`: `0/105`** (`independent_replication_verified`: `0/105`). |
| `official_novelty_qual_v2/` *(Superseded by V2.1)* | `novelty` (Historical V2 bundle; semantics erratum fixed in V2.1) | `48052375157` | `cc62e6431fd6` | Preserved immutable V2 bundle where `independent_replication_verified` was erroneously conflated with same-host deterministic/multi-seed checks. Superseded by `official_novelty_qual_v2_1/`. |

---

## Preserved Superseded V1 Historical Archive (`48036091355`)

Retained untouched as immutable historical evidence; do not use for current comparative claims (see [`docs/championship/V1_FORENSIC_AUDIT_AND_V2_SUPERSEDING.md`](../../../docs/championship/V1_FORENSIC_AUDIT_AND_V2_SUPERSEDING.md)):

- `official_automl_qual_v1/` (`result_hash` prefix `68011aa3d258`) — superseded due to cross-category normalization and `flaml_automl` `max_iter=12` bug.
- `official_discovery_sample_qual_v1/` (`result_hash` prefix `a8f00d6c1597`) — superseded due to `task x seed` (`40`-unit) statistical pseudoreplication.
- `official_discovery_compute_qual_v1/` (`result_hash` prefix `072d94dbd92d`) — superseded due to chunk-reset `pop_size` tie and `task x seed` pseudoreplication.
- `official_novelty_qual_v1/` (`result_hash` prefix `cfff494a8775`) — superseded by V2/V2.1 fresh referee suite and strict replication-tier separation.

---

## Verify All Official Bundles Locally

```bash
for d in results/arena/official/*; do
  [ -d "$d" ] && amde-arena verify --run-dir "$d" --json
done
```
