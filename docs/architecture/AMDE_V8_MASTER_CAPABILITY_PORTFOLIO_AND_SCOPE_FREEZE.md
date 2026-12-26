# AMDE V8 — Master Capability Portfolio, Cross-Domain Contracts & Scope Freeze Candidate

**Canonical baseline (reconciled post-PR #54):** `lntangu/AMDE-Autonomous-ML-Discovery-Engine` (`main @ 4e68d92427bb280df32f4202dfd27458e0974bc6` — `AMDE CI` `51936601835` `12/12 PASS`, `V7.5/V8` `51936601820` `5/5 PASS`) + Level-2 expansion PR #55 (`time_series_forecasting`, `artifact_signing`, wheel manifest fix, external Survival eval, UCI probe, CI flake fix).
**Companion authoritative docs (no duplicated prose):**
- [`AMDE_V8_BREAKTHROUGH_ARCHITECTURE_ASSESSMENT.md`](AMDE_V8_BREAKTHROUGH_ARCHITECTURE_ASSESSMENT.md) — 19-dimension V7.1.1 / V7.5 / V8 audit & unified N-D architecture.
- [`AMDE_V7_1_1_VS_V8_ADVANCEMENT_SCORECARD.md`](../releases/AMDE_V7_1_1_VS_V8_ADVANCEMENT_SCORECARD.md) — 12-dimension head-to-head scorecard (`v1`→`v2`).
- [`AMDE_V8_BREAKTHROUGH_ROADMAP.md`](../roadmap/AMDE_V8_BREAKTHROUGH_ROADMAP.md) — 3-level roadmap.
- [`PLATFORM_INSTALL_AND_ARCH_AUDIT_20261226.md`](../engineering/PLATFORM_INSTALL_AND_ARCH_AUDIT_20261226.md) — clean-venv wheel install, startup, circular imports, `ResourceControllerV2`, OSV/PyPI advisories.
- [`AIM_V3_DISCOVERY_AND_DIAGNOSIS_REPORT.md`](../research/AIM_V3_DISCOVERY_AND_DIAGNOSIS_REPORT.md) — OpenML ceiling, `56`-family shortfall, `CAL`-only VOI diagnosis.

---

## 1. Evidence-Driven Prioritization Model (Weighted Rubric)

Weights: **Real-world value `25%` | Arch leverage `20%` | Impact/efficiency `20%` | Feasibility `15%` | Validation evidence `10%` | Maintenance/deps `10%`** (1–5 scale; risks tracked explicitly).

| Capability / Domain Pack | Value (25%) | Leverage (20%) | Impact (20%) | Feasib. (15%) | Evidence (10%) | Maint (10%) | Score | Status / Decision | Key Risk |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Unified `AdaptiveDiscoveryEngine` (tabular + multimodal)** | 5 | 5 | 5 | 5 | 5 | 5 | **`5.00`** | **`INTEGRATION_TESTED`** (PR #54) | Un-interruptible sklearn `fit()` inside `digits` 8s budget |
| **Survival & Event-Time Domain Pack (`survival_analysis`)** | 5 | 5 | 5 | 5 | 4 | 5 | **`4.90`** | **`INTEGRATION_TESTED`** (`WeibullAFT` gradient sign bug caught & fixed!) | PH violation; tail censoring (`G(t)>=0.05` clipped); **NOT clinical validity** |
| **Learning-to-Rank & Hybrid Recommendation (`ranking_recommendation`)** | 4 | 4 | 4 | 5 | 4 | 5 | **`4.30`** | **`INTEGRATION_TESTED`** | Cold-start zero-content fallback; group imbalance |
| **Time-Series Domain Pack (`time_series_forecasting`)** | 4 | 4 | 4 | 5 | 4 | 5 | **`4.25`** | **`INTEGRATION_TESTED`** (causal ffill, embargo gap, split-conformal, future-poison anomaly proof) | Non-stationary residual drift / exchangeability violation |
| **Ed25519 Artifact Signing (`artifact_signing`)** | 4 | 4 | 3 | 5 | 5 | 5 | **`4.20`** | **`UNIT_TESTED`** (optional `cryptography`, rejects unsigned/tampered/wrong-key) | Key management & CI release signing ceremony still pending |
| **Lightweight `amde-v8-classic` wheel split** | 4 | 4 | 4 | 4 | 4 | 4 | **`4.00`** | `PLANNED` (Level 2) | Downstream callers importing GBDTs without extras |
| **AIM V3 Non-OpenML Independent Corpus (`>= +56` families)** | 3 | 3 | 3 | 2 | 5 | 4 | **`3.20`** | **`BLOCKED`** (`56` families short) | Cross-portal sibling dataset leakage |
| **Labeled Image/Speech Accuracy + INT8 Quantization** | 4 | 3 | 4 | 3 | 3 | 3 | **`3.40`** | `PLANNED` (Level 2) | ImageNet domain shift; CPU eval cost |
| **Graph GNN / Video / 3D / 4D Neural Backbones** | 4 | 3 | 4 | 2 | 2 | 2 | **`3.05`** | `DEFERRED` (Level 3) | Heavy optional deps / accelerator cost |
| **RL / Bandits / Offline OPE** | 3 | 2 | 3 | 3 | 2 | 3 | **`2.65`** | `DEFERRED` (Level 3) | Outside Classic core; high OPE variance |

---

## 2. Six Validated Built-In Domain Packs (`amde-domain-pack/1.0.0`, ALL `6/6` Verified Bundled in Wheel)

| `domain_id` | Entrypoint | Lifecycle | Key Algorithms | Key Metrics | Constraints & Honesty Notes |
|---|---|---|---|---|---|
| `tabular_ml` | `amde_v8.pipeline:DiscoveryPipeline` | `VALIDATED` | `logistic_regression`, `ridge`, `random_forest` | `accuracy`, `r2` | `zero_duplicate_leakage`, `strict_schema_columns` (note: rejects `NaN`; use `AdaptiveDiscoveryEngine` for messy tabular) |
| `numerical_optimization` | `amde_v8.optimizer_router:RegimeAwareOptimizerRouter` | `VALIDATED` | Regime-aware routing | Objective, regret | Train-only geometry |
| `scientific_experimentation` | `amde_v8.scientific:ScientificDiscoveryEngine` | `VALIDATED` | Hypothesis + replay verifier | Brier, ECE | Negative results preserved |
| **`survival_analysis`** | `amde_v8.survival:SurvivalDiscoveryWorkflow` | `VALIDATED` | `kaplan_meier`, `cox_ph_l2`, `weibull_aft`, `cox_aft_blend` | `harrell_c_index`, `uno_c_index`, `ipcw_ibs` | **`medical_validity_claim: false`**; train-only KM censoring `G(t)`; per-cohort + LOCO OOD |
| **`ranking_recommendation`** | `amde_v8.ranking:RankingDiscoveryWorkflow` | `VALIDATED` | `pointwise_ridge`, `pairwise_logistic`, `hybrid_svd_content` | `ndcg@10`, `map@10`, `mrr` | Strict query-group splits; explicit cold-start counts |
| **`time_series_forecasting`** | `amde_v8.time_series_pack:TimeSeriesDiscoveryWorkflow` | `VALIDATED` | `naive`, `drift`, `seasonal_naive`, `moving_average`, `holt_linear`, `lag_ridge`, `exog_lag_ridge`, `tree_lag_gbdt`, `causal_rolling_mad` | `mae`, `rmse`, `mase`, `smape`, `pinball_loss`, `interval_coverage`, `interval_width`, `anomaly_f1` | Causal-only imputation & anomaly detection (future-poison tested); embargo gap; chronological split-conformal |

---

## 3. Requirements-to-Tests & Evidence Traceability Matrix

| Requirement | Source Implementation | Test Suite | Empirical / Verification Artifact |
|---|---|---|---|
| Unified tabular + multimodal discovery | `src/amde_v8/discovery_engine.py` | `tests/test_v8_adaptive_discovery_engine.py` | `evidence/v711_vs_v8_breakthrough_bench_v1.json`, `v2.json` |
| Resource-aware Caruana OOF regression | `src/amde_v8/algorithm_ecosystem.py` | `tests/test_v8_oof_regression_ensemble.py`, `tests/test_v8_classic_edge_cases_and_stress.py` | `evidence/classic_regression_ensemble_eval_v2_ra.json`, `classic_adaptive_stress_bench_v1.json` |
| Survival right-censoring & LOCO OOD | `src/amde_v8/survival.py` | `tests/test_v8_survival_and_ranking_packs.py` | `evidence/domain_packs_survival_ranking_bench_v1.json` (`cox_ph_l2` C=`0.798–0.802`, `weibull_aft` C=`0.796–0.802` / IBS=`0.132–0.138`, LOCO trial C=`0.799–0.808`) |
| Learning-to-rank & cold-start hybrid rec | `src/amde_v8/ranking.py` | `tests/test_v8_survival_and_ranking_packs.py` | `evidence/domain_packs_survival_ranking_bench_v1.json` (`ndcg@5`: ridge `0.9441`, pairwise `0.9407`; cold-start `4.21` vs `1.59`) |
| Real pretrained vision/text/audio + canonical E2E | `src/amde_v8/modalities/neural_providers.py` | `tests/test_v8_neural_e2e.py`, `tests/test_v8_full_canonical_integration.py` | `evidence/neural_provider_benchmark_v2.json` |
| Probability calibration & drift | `src/amde_v8/calibration.py` | `tests/test_v8_calibrated_predictor.py` | `evidence/voi_world_model_calibration_v2_104plus.json` (`REJECTED_WORSENED_BRIER` honored) |
| Canonical V7.5 foundation & Rust parity | `src/amde_v75/*`, `rust/amde_v75_core/*` | `tests/test_v75_foundation.py`, `cargo test --locked` | `verify_v7_5_provenance.py`, `SHA256SUMS.txt` (`aedc09d1...`) |
| Supply-chain, governance & packaging | `scripts/security_supply_chain_audit.py`, `scripts/validate_governance.py` | CI (`AMDE CI`, `AIM ULTRA`, `V7.5/V8`) | `evidence/platform_install_and_perf_v1.json` |

---

## 4. Cross-Domain Composable Workflows (All Using Canonical V7.5 Stack)

1. **Data Quality + Anti-Leakage + Adaptive AutoML + Drift + Replay** (`IMPLEMENTED_INTEGRATION_TESTED`): `analyze_tabular_rows` → `_row_group_ids` → `AdaptiveDiscoveryEngine.discover_tabular` → `PlattCalibrator` → `detect_distribution_shift` → `WalEventLedger`/`ArtifactRegistry`.
2. **Survival + Imbalanced Cohort Adaptation + IPCW Evaluation** (`IMPLEMENTED_INTEGRATION_TESTED`): `SurvivalDiscoveryWorkflow` (reports `registry` vs `trial` independently + LOCO OOD + `medical_validity_claim: false`).
3. **Query-Group Ranking + Cold-Start Hybrid Recommendation** (`IMPLEMENTED_INTEGRATION_TESTED`): `RankingDiscoveryWorkflow` + `HybridRecommender` (zero within-query leakage).
4. **Vision + Text + Late/Hybrid Cross-Modal Fusion + Missing-Modality Stress** (`IMPLEMENTED_INTEGRATION_TESTED`): cached `MobileNetV3-Small` + offline `all-MiniLM-L6-v2` → `cross_modal_retrieve_and_fuse` / `discover_multimodal` → canonical V7.5 bundle.
5. **Symbolic / Neural Proposal → Deterministic Verifier → Empirical Experiment** (`PROTOTYPE / PARTIAL`): `primitive_library.py` + `scientific.py` + `ReplayIndependentVerifier` (full neuro-symbolic loop remains Level 3).

---

## 5. V8 Scope Freeze Candidate (`37` Registered Capabilities — NOT Product Completion %)

- **`QUALIFIED` (`6`):** `3` Classic + `3` AIM (frozen evidence, cross-platform green).
- **`INTEGRATION_TESTED` (`11`):** `6` Classic + `5` FULL (`evidence/AMDE_V8_QUALIFICATION_MATRIX.json`: `classic` `3Q / 6I / 2U`, `aim` `3Q / 4U`, `full` `5I / 14U`).
- **`UNIT_TESTED` (`20`):** `2` Classic (incl. `amde.v8.artifact_signing`) + `4` AIM + `14` FULL.
- **External Survival evaluation (`evidence/external_survival_benchmark_v1.json`, `3` real OpenML datasets, `medical_validity_claim: false`):** `cox_ph_l2` / `weibull_aft` / `cox_aft_blend` beat `kaplan_meier` on all 3 (`veteran` `46166`: C `0.695` / IBS `0.175`; `lung` `46162`: C `0.611` / IBS `0.205`; `whas` `46169`: C `0.747` / IBS `0.173`).
- **Wheel packaging fix verified (`evidence/platform_wheel_v2_verification.json`):** `[tool.setuptools.package-data]` now bundles all `6/6` `domain_manifest.json` files (previously `0`!); clean Python `3.12.15` venv (`1285.4 KB` wheel, `9` installed dists, zero GBDT/torch/transformers/cryptography) validated `amde-v8 domain list` + `domain validate` in `111.45 ms`.
- **`BLOCKED` (explicit external prereqs, not hidden):**
  - AIM V3 VOI calibration (`56` independent non-OpenML generating families short; UCI catalog probe `evidence/aim_v3_uci_source_probe_v1.json` confirmed `690` listed / `688` name-distinct candidates awaiting individual license/family/SHA-256 curation).
  - Unprivileged OS hard RAM limit (`memory_limit_enforced: false` on WSL2/Linux CI; `UNSUPPORTED` on Windows CI).
  - Upstream fixes unavailable for `lightgbm==4.7.0` (`CVE-2026-92786`), `pillow==13.0.0` (`CVE-2026-137940`), legacy `paste==1.0.15` (`RUSTSEC-2024-0436`).
  - Artifact signing (`UNSIGNED_SHA256_VERIFIED_ONLY`).
- **`DEFERRED` (post-freeze):** `amde-v8-classic` wheel dependency split, labeled natural-image/speech WER benchmarks, neural `video`/`graph`/`3D`/`4D`, distributed/multi-GPU, RL/bandits.

> [!WARNING]
> Do **not** run a final "V8 superiority" benchmark or declare GA until: (a) PR #54 + this expansion pass cross-platform CI green on `main`, (b) `amde-v8-classic` packaging split or explicit dependency policy is approved, and (c) external labeled benchmarks are collected for any `FULL` modality proposed for `QUALIFIED`.
