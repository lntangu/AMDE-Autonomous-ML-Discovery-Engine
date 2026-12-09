# AMDE — Scientific Credibility & Benchmark Transparency Ledger

**Audit Date:** 2026-12-09  
**Policy:** Every empirical claim is traced to preserved commits, manifests, and SHA-256 artifacts. Inconclusive, losing, and superseded results remain intact alongside wins. Immutable historical evidence under `results/arena/official/`, `reports/arena/`, and `research/v6/artifacts/` is never altered or overwritten.

---

## Classification Taxonomy

- **`VERIFIED`:** Reproducibly executed under logged protocol & automated verification checks with intact artifact hashes.
- **`REPRODUCED`:** Deterministically re-executed across seeds or separate subprocess verification.
- **`EXPLORATORY`:** Preliminary single-dataset or low-budget benchmark; does not establish general statistical claims.
- **`INCONCLUSIVE`:** Paired statistical testing failed to separate methods at Holm-adjusted $\alpha = 0.05$ (or budget constraints prevent inference).
- **`NOT INDEPENDENTLY VERIFIED`:** Executed in author-controlled local or GitHub Actions CI environments without third-party independent laboratory replication.

---

## Master Benchmark Registry

| Benchmark Series | Commit / Run ID | Datasets / Suite | Seeds & Budget | Baselines | Statistical Method | Key Quantitative Outcome | Honest Verdict | Classification | Reproduction Command | Evidence Path |
|---|---|---|---|---|---|---|---|---|---|---|
| **AMDE v4.0.2 Digits Benchmark** | `v4.0.2` | `sklearn.datasets.load_digits` (`1797 × 64`, 10 classes) | `5` seeds; `30` fits (`50` exploratory suite) | Random Search, Optuna TPE, AMDE Native TPE | Exact sign-flip permutation Wilcoxon + Holm correction | Mean test accuracy **`98.11% ± 0.23%`**; Random Hypervolume `49.6891` > AMDE `49.5788` | Accuracy parity/difference not statistically established ($p \ge 0.05$; vs Random Holm $p=1.0$) | `EXPLORATORY` · `INCONCLUSIVE` · `NOT INDEPENDENTLY VERIFIED` | `python -m amde.examples.real_world_demo --trials 30 --seeds 5` | [`docs/CLAIMS_LEDGER.md`](../CLAIMS_LEDGER.md), `reports/real_world_demo/latest/` |
| **AMDE v6 Campaign 2 — Exp 1 (Ablation)** | `research/v6` | `build_discovery_tasks` + `build_validation_tasks` | `5` seeds `[11,23,37,53,71]`, `budget=120` | 8 methods (Random, StandardGP, RegEvo_LionStyle, 5 SE-QDM ablations) | Median, IQR, Mean ± SD, per-seed W/L/T | `AMDE_V6_Full` Discovery median **`0.6434`** vs Random `0.5972` (4/1/0 W/L/T); `StandardGP` Val mean **`0.6234`** > `AMDE_V6_Full` `0.5696` | Full SE-QDM improves Discovery median over Random/RegEvo, mixed on Validation mean | `VERIFIED` · `INCONCLUSIVE` (no Val sweep) · `NOT INDEPENDENTLY VERIFIED` | `python scripts/verify_manifest.py` | [`research/v6/EXPERIMENT_RESULTS.md`](../../research/v6/EXPERIMENT_RESULTS.md), `research/v6/artifacts/exp1_ablation_raw.csv` |
| **AMDE v6 Campaign 2 — Exp 2 (Sealed OOD & PyTorch MLP)** | `research/v6` | Single-use `SealedOODSuite` (`8` problem families) + PyTorch MLP (`breast_cancer`, `wine`) | `5` seeds; frozen Val LR | 9 native AlgIR baselines (SGD, Momentum, RMSProp, Adam, AdamW, Lion, etc.) | Paired permutation + Holm-Bonferroni (`8` OOD families) | Selected composite champion (`seed=37`) OOD **`0.4461`** (diverged on `OOD1_highdim_quad`) vs `RMSProp` **`0.8146`**, `Adam` `0.7999`; post-hoc `seed=23` reached `0.8383`. 6/6 adversarial checks pass; `0` MLP divergences (`96.49%` breast_cancer) | Pre-OOD champion did **not** outperform RMSProp/Adam/Lion; **zero universal superiority claim** | `VERIFIED` · `INCONCLUSIVE` · `NOT INDEPENDENTLY VERIFIED` | `amde-v6 verify --baseline adam` | [`research/v6/AMDE_V6_RESEARCH_REPORT.md`](../../research/v6/AMDE_V6_RESEARCH_REPORT.md), `research/v6/artifacts/exp2_sealed_ood_results.json` |
| **AMDE v6 Campaign 2 — Exp 3 (Meta-Discovery Gate)** | `research/v6` | `MetaDiscovery` validation & held-out confirmation | 7 search-policy genomes | Default SE-QDM policy vs meta policy | Exact paired check + rollback verification | `0.6470 -> 0.6470`; triggered `REJECTED_ROLLBACK` cleanly; held-out `0.5648 ± 0.0731` identical | Rollback safety verified | `VERIFIED` (gate behavior) · `NOT INDEPENDENTLY VERIFIED` | Inspect manifest artifacts | `research/v6/artifacts/exp3_meta_discovery_results.json` |
| **Championship Arena V1** | Run `48036091355` (`793f1db`) | AutoML V1, Discovery Sample/Compute V1, Novelty V1 | `5` seeds; offline Docker `amde-arena-official:1.0.0` | AutoGluon, FLAML, AMDE v5, 7 models, 8 discovery baselines | Paired permutation (V1 contained cross-category + task×seed defects) | Preserved immutable archive; superseded by V2 forensic repair | Superseded (`V1_FORENSIC_AUDIT_AND_V2_SUPERSEDING.md`) | `VERIFIED` (archive integrity) · **SUPERSEDED** | `amde-arena verify --run-dir results/arena/official/official_automl_qual_v1` | `results/arena/official/official_*_qual_v1/`, [`docs/championship/V1_FORENSIC_AUDIT_AND_V2_SUPERSEDING.md`](../championship/V1_FORENSIC_AUDIT_AND_V2_SUPERSEDING.md) |
| **Championship Arena V2 — AutoML (`official_automl_qual_v2`)** | Run `48052375157` (`9436496`) | 8 frozen OpenML tasks (`7` IID, `1` Beyond-IID temporal `openml_task_219`) | `5` seeds `[11,23,37,53,71]`, `20.0s` CPU limit, `max_evals=200` | Strictly separated: Complete (`AutoGluon`, `FLAML`, `AMDE v5`) vs 7 Model-Only (`XGBoost`, `CatBoost`, `LightGBM`, `HistGBDT`, `MLP`, `ExtraTrees`, `RandomForest`) | Dataset-clustered mean rank, paired sign-flip permutation + Holm correction | **Complete IID (`n=7`):** `autogluon_tabular` rank **`1.5714`** (`40/40`) > `flaml_automl` `2.1429` (`40/40`) > `amde_v5_classifier` `2.2857` (`30/40`, `25%` reg unsupported), `p=0.1406`. **Model-Only IID (`n=7`):** `xgboost` `2.4286` vs `catboost` `3.2857` (`p=0.9219`). **Beyond-IID (`n=1`):** `INCOMPLETE`. | Complete IID **`INCONCLUSIVE`**; Beyond-IID **`INCOMPLETE`** | `VERIFIED` (offline Docker bundle) · `INCONCLUSIVE` · `NOT INDEPENDENTLY VERIFIED` | `amde-arena verify --run-dir results/arena/official/official_automl_qual_v2 --json` | `results/arena/official/official_automl_qual_v2/`, [`docs/championship/RESULTS_INTERPRETATION.md`](../championship/RESULTS_INTERPRETATION.md) |
| **Championship Arena V2 — Discovery (`official_discovery_*_qual_v2`)** | Run `48052375157` (`9436496`) | `8` independent `SealedOODSuite` tasks | `5` seeds; Sample (`budget=32`) & Compute (`15.0s` continuous stateful) | `AMDE_V6` ablations, `Random`, `StandardGP`, `RegEvo`, `Optuna TPE` | Independent task clustering (`n_units=8`), paired sign-flip + Holm | **Sample (`budget=32`):** `random_search_discovery` rank **`2.25`** > `amde_v6_full` `2.625` (`p=0.8984`). **Compute (`15s`):** `random_search_discovery` **`2.0`** > `amde_v6_full` `2.875` (`p=0.3906`). `0` budget overruns; telemetry confirmed GP (`121.6` gens) & RegEvo (`97.2` gens) genuinely ran. | Both Sample & Compute divisions **`INCONCLUSIVE`** | `VERIFIED` · `INCONCLUSIVE` · `NOT INDEPENDENTLY VERIFIED` | `amde-arena verify --run-dir results/arena/official/official_discovery_sample_qual_v2 --json` | `results/arena/official/official_discovery_*_qual_v2/` |
| **Championship Arena V2.1 — Novelty Erratum (`official_novelty_qual_v2_1`)** | Run `48059725331` (`b52c82c`) | Fresh unseen `fresh_referee_ood_v2` (`8` task families × `5` seeds) | `105` unique discovered candidates + `5` human baselines | `AdamW`, `Adam`, `Lion`, `Momentum`, `SGD` | Task-family clustering (`n_units=8`), separated replication tiers | `baseline_adamw` (`0.7187`) > `baseline_adam` (`0.7177`) > top candidate `3306b57868` (`0.6769` fresh, `0.8188` reused). Classes: `20` `REDISCOVERY`, `85` `CANDIDATE_NOVEL`, **`0` `INDEPENDENTLY_VALIDATED_NOVEL`**. **`0/105`** third-party runner verified. | **`INCONCLUSIVE`** ($p=0.4219$); no candidate beat tuned `AdamW`/`Adam` | `VERIFIED` (semantics erratum) · `INCONCLUSIVE` · `NOT INDEPENDENTLY VERIFIED` | `amde-arena verify --run-dir results/arena/official/official_novelty_qual_v2_1 --json` | `results/arena/official/official_novelty_qual_v2_1/`, [`docs/championship/INDEPENDENT_REVIEW_PACKAGE.md`](../championship/INDEPENDENT_REVIEW_PACKAGE.md), [`docs/championship/RESULTS_INTERPRETATION.md`](../championship/RESULTS_INTERPRETATION.md) |

---

## Systems Explicitly NOT Evaluated Head-to-Head

The following external frameworks are **never** falsely placed inside measured rankings:
- `AlphaEvolve`, `FunSearch`: `PAPER_REFERENCE_ONLY` (proprietary or external Frontier-LLM gated).
- `OpenEvolve`, `ShinkaEvolve`, `CodeEvolve`, `EoH`: `NOT_INSTALLED` (LLM API dependency excluded from zero-network offline qualification container).
- `H2O AutoML`, `auto-sklearn`, `TPOT`, `TabPFN`, `TabICL`: `NOT_INSTALLED` in the current CPU container image.

---

## Independent Verification Instructions for External Auditors

1. **Verify SHA-256 repository integrity:**
   ```bash
   python scripts/verify_manifest.py
   ```
2. **Verify all 9 preserved official Arena bundles (`4` V1 + `4` V2 + `1` V2.1):**
   ```bash
   for d in results/arena/official/*; do
     amde-arena verify --run-dir "$d" --json
   done
   ```
3. **Inspect local Hardware & Quickstart determinism:**
   ```bash
   python examples/quickstart.py
   ```
