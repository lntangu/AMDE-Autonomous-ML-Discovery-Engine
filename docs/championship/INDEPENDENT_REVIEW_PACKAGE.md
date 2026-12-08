# PR #19 Independent Review Package — AMDE Championship Arena (Protocol 1.0.0)

- **Branch / Target:** `research/amde-championship-arena` -> `research/amde-v6-public-beta`
- **Pull Request:** [#19](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/19) (`OPEN`, unmerged, zero self-approval)
- **Official V2 Qualification:** GitHub Actions Run [`48052375157`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48052375157) (`8/8` jobs passed on `9436496`)
- **Official V2.1 Novelty Erratum:** GitHub Actions Run [`48059725331`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48059725331) (`stage-and-build-image` + `novelty-qual-v2-1` passed on `b52c82c`)

---

## 1. Architecture & Data-Flow Overview

- `src/amde/arena/protocol.py`: Defines `ChampionshipType`, `BudgetProtocol`, `EntrantStatus`, `ChampionshipVerdict`, `ReplicationStatus` (`DETERMINISTIC_REPEAT_VERIFIED`, `MULTI_SEED_REPRODUCED`, `INDEPENDENT_PROCESS_REPRODUCED`, `INDEPENDENT_RUNNER_REPRODUCED`, `INDEPENDENTLY_VALIDATED_NOVEL`), `EntrantCategory`, `RunOfficiality`.
- `src/amde/arena/championships/automl.py`: Executes zero-leakage train/val/test evaluation across staged OpenML datasets (`--seed-shard` + `merge-shards`) with strict category separation (`by_category_and_scope`, `verdicts_by_category`, zero cross-category mixing) and strict `COMPUTE_BUDGET` overrun handling (`BUDGET_OVERRUN`).
- `src/amde/arena/championships/discovery.py` + `src/amde/v6/engine.py`: Runs continuous stateful search engines (`SE_QDM_Engine`, Random Search, Standard GP, Regularized Evolution, Optuna TPE) under `sample_efficiency` and `compute_efficiency`, emits top unique `CandidateArtifact` programs, clusters stats strictly on independent `ood_task` units, and logs 11-key `search_telemetry`.
- `src/amde/arena/championships/novelty.py` + `src/amde/arena/novelty/`: Loads candidates via `--from-discovery-bundle`, evaluates against multi-seed `fresh_referee_ood_v2` (disjoint from reused `SealedOODSuite`), runs optional isolated subprocess reproduction (`--verify-subprocess-repro`), enforces 4-layer AST/E-Graph/behavioral/prior-art screening (`12` references), and enforces strict Layer 4 human-review & independent-runner gates.
- `src/amde/arena/artifacts/` & `leaderboard/builder.py` & `web/`: Writes immutable SHA-256 bundles (`manifest.json`, `results.json`, `results.csv`, `hardware.json`, `evaluation.log`, `SHA256SUMS.txt`), verifies strict RFC 8259 JSON + digests (`verify_run_bundle`), separates `v2_1_current` / `v2_current` vs preserved `v1_superseded_historical`, and renders static PWA dashboards (`web/`).

---

## 2. Primary Source Files Modified in V2 / V2.1 Remediation

- Engine & Arena Core: `src/amde/v6/engine.py`, `src/amde/arena/protocol.py`, `src/amde/arena/cli.py`
- Adapters: `src/amde/arena/adapters/automl/base.py`, `src/amde/arena/adapters/automl/builtin.py`, `src/amde/arena/adapters/discovery/builtin.py`
- Championships & Novelty: `src/amde/arena/championships/automl.py`, `src/amde/arena/championships/discovery.py`, `src/amde/arena/championships/novelty.py`, `src/amde/arena/novelty/classification.py`
- Leaderboard & Reporting: `src/amde/arena/leaderboard/builder.py`, `src/amde/arena/reporting/markdown.py`, `src/amde/arena/reporting/html.py`
- Web PWA & CI Workflows: `web/index.html`, `web/app.js`, `web/sw.js`, `scripts/v6/verify_web_pwa.py`, `.github/workflows/arena-official-qualification.yml`, `benchmarks/arena/qualification_trigger.json`
- Tests & Docs: `tests/unit/test_arena_statistics_scoring.py`, `tests/unit/test_arena_novelty.py`, `tests/integration/test_arena_championships.py`, `docs/championship/*`

---

## 3. V1 Forensic Defects & V2/V2.1 Repairs

See [`V1_FORENSIC_AUDIT_AND_V2_SUPERSEDING.md`](V1_FORENSIC_AUDIT_AND_V2_SUPERSEDING.md) for the complete table mapping every V1 defect (`all_normalized_ranking` cross-category mixing, FLAML `max_iter=12` cap, Discovery `task x seed` pseudoreplication, GP/RegEvo `pop_size` chunk-reset tie, Novelty `105/105` `independent_replication_verified` conflation) to its verified V2/V2.1 fix.

---

## 4. V2 & V2.1 Empirical Results & Honest Limitations

- **AutoML V2 (`official_automl_qual_v2`):**
  - `complete_automl_system`: `autogluon_tabular` leads IID (`1.5714`, `10-4-0`), `flaml_automl` leads `beyond_iid` (`1.0`, `2-0-0`, full `19.995s` compute, `85..3783` trials), `amde_v5_classifier` ranks `#2` Beyond-IID / `#3` IID (`30/40 ok`, `10` regression `unsupported_task`). Statistical verdict: `INCONCLUSIVE` on IID (`p=0.1406`) and `all_scopes` (`p=0.3203`), `INCOMPLETE` on `beyond_iid` (`n_units=1`).
  - `model_only`: `xgboost_model` leads IID (`2.4286`, `32-10-0`) and `all_scopes` (`2.625`, `35-13-0`); `catboost_model` leads `beyond_iid` (`1.0`, `6-0-0`); `INCONCLUSIVE` on IID (`p=0.9219`) and `all_scopes` (`p=0.5469`), `INCOMPLETE` on `beyond_iid`.
- **Discovery V2 (`official_discovery_sample_qual_v2` & `official_discovery_compute_qual_v2`):**
  - `random_search_discovery` ranked `#1` (`2.25` sample, `2.0` compute) slightly ahead of `amde_v6_full` (`2.625` sample, `2.875` compute) with `p=0.8984` (sample) and `p=0.3906` (compute) -> **`INCONCLUSIVE`**. No false `VERIFIED_TIE`.
  - **Not Evaluated:** `AlphaEvolve`, `FunSearch`, `OpenEvolve`, `ShinkaEvolve`, `CodeEvolve`, `EoH`, `TPOT`, `H2O`, `auto-sklearn`, `TabPFN`, `TabICL` were **not** executed (`PAPER_REFERENCE_ONLY` or `NOT_INSTALLED`); AMDE makes **zero** superiority claims over unevaluated systems.
- **Novelty V2.1 (`official_novelty_qual_v2_1`):**
  - `105` unique candidates vs `5` prior-art baselines over `8` fresh unseen referee task families x `5` seeds (`fresh_referee_ood_v2`): `baseline_adamw` (`0.7187`) and `baseline_adam` (`0.7177`) outperformed all discovered candidates (best candidate `amde_v6_no_egraph_seed23_3306b57868`: `0.676853` fresh referee vs `0.818785` reused discovery OOD) -> **`INCONCLUSIVE`** (`p=0.4219`).
  - Classes: `20 REDISCOVERY`, `85 CANDIDATE_NOVEL`, `0 INDEPENDENTLY_VALIDATED_NOVEL`.

---

## 5. Statistical Methodology & Independence Units

- Significance uses `build_statistical_audit` & `determine_championship_verdict` with exact/Monte-Carlo paired sign-flip tests + Holm-Bonferroni correction at `alpha=0.05`.
- **Independent units (`n_units`):** `dataset_id` (`7` IID / `8` all_scopes / `1` Beyond-IID in AutoML), `ood_task` (`8` in Discovery `full_v6`), `task_family` (`8` in Novelty `full_v6`). Multi-seed runs (`[11, 23, 37, 53, 71]`) are averaged within each independent task unit before testing.

---

## 6. Novelty Verification Semantics

| Field | Exact Evidence Required | `official_novelty_qual_v2_1` Count (`105` total) |
|---|---|---:|
| `deterministic_repeat_verified` | Same-process seed-0 repeat evaluation within `1e-9` | `105` |
| `multi_seed_reproduced` | Finite positive fitness across `>= 2` seeds (`5` seeds in V2.1) | `105` |
| `subprocess_reproduction_attempted` | Isolated fresh Python subprocess re-evaluation launched (top 3 by fresh OOD mean) | `3` |
| `independent_process_reproduced` | Fresh subprocess starting from zero memory matches within `1e-7` | `3` |
| `independent_runner_verified` | External non-author host attestation matching structural hash & fitness | `0` |
| `independent_replication_verified` | Strictly `True` **only** when `independent_runner_verified == True` | `0` |
| `INDEPENDENTLY_VALIDATED_NOVEL` | Candidate passes Layers 1–3 AND `independent_runner_verified == True` AND signed `HumanReviewRecord` | `0` |

---

## 7. Container Security & Limitations

- Hardened Docker runner `amde-arena-official:1.0.0` passed `5/5` self-test checks (`capabilities_dropped`, `network_disabled`, `no_new_privs`, `non_root_user`, `read_only_rootfs`) in both `48052375157` (`container_security_audit_v2.json`) and `48059725331` (`container_security_audit_v2_1.json`).
- **Limitation:** Linux container isolation + `--network=none` protects curated open-source entrants but is weaker than a Firecracker/gVisor MicroVM boundary for arbitrary adversarial PR code.

---

## 8. Reproducible Verification Commands

```bash
python3 -m unittest discover -s tests/unit -p "test_arena*.py" -v
python3 -m unittest tests/unit/test_v6_foundation.py tests/integration/test_arena_championships.py -v
python3 -m amde.arena.cli verify --run-dir results/arena/official/official_automl_qual_v2 --json
python3 -m amde.arena.cli verify --run-dir results/arena/official/official_discovery_sample_qual_v2 --json
python3 -m amde.arena.cli verify --run-dir results/arena/official/official_discovery_compute_qual_v2 --json
python3 -m amde.arena.cli verify --run-dir results/arena/official/official_novelty_qual_v2_1 --json
python3 -m amde.arena.cli reproduce --artifact results/arena/official/official_novelty_qual_v2_1 --artifact-id amde_v6_no_egraph_seed23_3306b57868 --suite full_v6 --seed 11 --json
python3 scripts/verify_manifest.py
python3 scripts/v6/verify_web_pwa.py
```

---

## 9. CI Run Links & Artifact References

- V1 Official Qualification (`superseded`): [`48036091355`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48036091355) -> `results/arena/official/official_*_qual_v1/`
- V2 Official Qualification (`Automl + Discovery + Novelty`): [`48052375157`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48052375157) -> `results/arena/official/official_{automl,discovery_sample,discovery_compute,novelty}_qual_v2/`
- V2.1 Official Novelty Erratum (`Novelty replication semantics`): [`48059725331`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/48059725331) -> `results/arena/official/official_novelty_qual_v2_1/`

---

## 10. Remaining Risks & Manual Actions

1. **Independent Non-Author Replication (`INDEPENDENT_RUNNER_REPRODUCED`) & Layer 4 Human Review:** Currently `0/105` candidates have external-host attestation or signed `HumanReviewRecord`; required before any candidate can earn `INDEPENDENTLY_VALIDATED_NOVEL`.
2. **Beyond-IID AutoML Sample Size (`INCOMPLETE`):** Only 1 Beyond-IID dataset (`openml_task_219`) exists in the public staged suite; adding `>= 5` additional grouped/temporal/shift datasets is required for Beyond-IID statistical significance.
3. **Orphaned Cloudflare Workers Builds Account Settings:** `Workers Builds: amde-v6-web-preview` and `Workers Builds: amde-autonomous-ml-discovery-engine` exist in Cloudflare account `827cc4066626aa193ba6bfe5cf31a9d0` (outside the Git repo) and require manual deletion in Cloudflare Dashboard; AMDE itself uses Cloudflare Pages only (`Cloudflare Pages` deploy succeeds).
