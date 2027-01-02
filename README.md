# AMDE — Autonomous ML Discovery Engine

*[Tiếng Việt](docs/README_VI.md) · [Master Product Spec](docs/product/AMDE_V8_MASTER_PRODUCT_SPECIFICATION.md) · [Docs Hub](docs/README.md) · [API & CLI Ref](docs/api/AMDE_V8_API_AND_CLI_REFERENCE.md)*

**Current release: AMDE V8.0.1 (`amde-automl==8.0.1`, Git tag `v8.0.1`)** — **LIVE on [PyPI](https://pypi.org/project/amde-automl/8.0.1/)** (run [`52724228774`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52724228774), PEP 740 attested), [TestPyPI](https://test.pypi.org/project/amde-automl/8.0.1/) (run [`52722783458`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/52722783458)), and [GitHub Releases](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v8.0.1) (`20` verified assets, keyless Sigstore `5/5`, wheel SHA-256 `53c28668088d18a865c74c5d6065d8eb3b7d658f7785903da25e855f3bb90501`).
**Status & provenance:** See [`RELEASE_STATUS.md`](docs/product/RELEASE_STATUS.md) · [`PyPI Provenance FAQ`](docs/security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md) *(explains the intentional `publish-v7-alpha.yml` → `publish-v8-pypi.yml` workflow migration)* · [`Model Architecture Audit`](docs/product/AMDE_MODEL_AND_PROVIDER_ARCHITECTURE_AUDIT.md). **Upcoming patch candidate (`amde-automl==8.0.2`, NOT yet tagged `v8.0.2` or published on PyPI):** [`AMDE_V8_0_2_RELEASE_NOTES.md`](docs/releases/AMDE_V8_0_2_RELEASE_NOTES.md) — includes `TD-001..TD-005` fixes (`python -m amde_v8`, native `roc_auc`, regression MLP target scaling, metadata/docstring sync) plus the optional local-first **ACTN** runner (`[actn]` / `amde-actn`). `amde-v7-native==7.1.1` is V7.1.1-only. Previous V8 release: [`v8.0.0`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v8.0.0) (preserved immutably; Track-A benchmark announcement: [`AMDE_V8_0_0_TRACK_A_BENCHMARK_ANNOUNCEMENT.md`](docs/releases/AMDE_V8_0_0_TRACK_A_BENCHMARK_ANNOUNCEMENT.md)).
**License:** MIT · **Python:** `>=3.10,<3.15` (`3.10–3.14`) · **Docs Portal:** https://amde-autonomous-ml-discovery-engine.pages.dev/ · **Repository:** https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine

AMDE is a CPU-first, offline-capable platform for **automated machine learning discovery, adaptive experimentation, primitive/algorithm discovery, scientific verification, and reproducible evidence generation**. Rather than wrapping an LLM prompt loop around a fixed AutoML template, AMDE combines a canonical audit-ledger/resource foundation (`amde_v75`), adaptive discovery pipelines and multimodal/N-D contracts (`amde_v8`), and backward-compatible tabular AutoML estimators (`amde` `7.1.1` compat). `AIM ULTRA` is one independent research subsystem within the repository — not the entire AMDE product.

---

## Table of Contents

1. [What Makes AMDE Different](#what-makes-amde-different)
2. [V7.1.1 vs V7.5 vs V8 Comparison](#v711-vs-v75-vs-v8-comparison)
3. [Architecture](#architecture)
4. [Track-A Independent AutoML Benchmark (`v8.0.0`)](#track-a-independent-automl-benchmark-v800)
5. [Separate Head-to-Head Evaluation (V7.1.1 vs V8)](#separate-head-to-head-evaluation-v711-vs-v8)
6. [Install & Quickstart](#install--quickstart)
7. [ACTN — Local-First Community Testing Runner (`8.0.2` Candidate)](#actn--local-first-community-testing-runner-802-candidate)
8. [Limitations & Roadmap](#limitations--roadmap)
9. [Repository Map & Documentation Hub](#repository-map--documentation-hub)

---

## What Makes AMDE Different

| Aspect | Conventional AutoML | AMDE V8 |
|---|---|---|
| Core loop | Fixed model/HPO search over tabular `(X, y)` | Adaptive experimentation + task intelligence + algorithm/primitive discovery + failure diagnosis |
| Evidence & replay | Score log or pickled pipeline | Content-addressed `ArtifactRegistry` (SHA-256), hash-chained `WalEventLedger`, `ExperimentStore`, and `amde-v8 replay` verification |
| Dependency model | Heavy monolithic ML stack at import | Stdlib-first wheel (`dependencies = []`), zero eager `numpy`/`sklearn`/`torch` imports on CLI startup, opt-in extras |
| Resource & safety | Ad-hoc timeouts | `ResourceControllerV2`, `shell=False` bounded subprocesses, `O_NOFOLLOW` single-fd ONNX check, `allow_auto_download=False`, `anmc_mode="off"` kill-switch |
| Modalities | Tabular only | Tabular production baseline + N-D out-of-core contracts and 9 modality pipelines (`UNIT_TESTED` / `INTEGRATION_TESTED` CPU contracts) |

---

## V7.1.1 vs V7.5 vs V8 Comparison

Live `CapabilityRegistry` count (`src/amde_v8/capability_registry.py`): **`39` registered capabilities** (`6` `QUALIFIED`, `13` `INTEGRATION_TESTED`, `20` `UNIT_TESTED`). Statuses below use exact qualification labels; none imply clinical/medical validation.

| Capability | V7.1.1 | V7.5 | V8 addition | Code path | Evidence | Status | Limitation |
|---|---|---|---|---|---|---|---|
| Tabular AutoML (`AMDEClassifier`, `AMDERegressor`) | Core estimator + CLI (`amde.__version__ == "7.1.1"`) | Preserved | Exposed via `[v7-compat]` extra | `src/amde/wrapper.py`, `src/amde/engine.py` | `tests/unit/test_amde_classifier_wrapper.py`, Track-A `837`-fold campaign | `QUALIFIED` | No `roc_auc`/`neg_log_loss` training objective yet; wall-clock `time_budget` nondeterminism in `EGADAController`/wrapper |
| Canonical Foundation (`WalEventLedger`, `ResourceControllerV2`, `ArtifactRegistry`, `ExperimentStore`) | Legacy `EventLedger` | Canonical frozen base (`v7.5.0-foundation-freeze`) | Reused directly by V8 | `src/amde_v75/` | `tests/test_v75_foundation.py` | `QUALIFIED` | Unprivileged OS RAM limit is monitored, not kernel-enforced |
| Exact fp64 Rust core (`_amde_v75_core`) | Legacy ACR Rust crate | `#![forbid(unsafe_code)]` PyO3 workspace | Source-level kernels tested in CI | `rust/amde_v75_core/` | `v8-unified-platform.yml` `cargo test --locked` | `INTEGRATION_TESTED` | **Not shipped** in pure-Python `v8.0.0`/`v8.0.1` wheels (`python_fallback` active) |
| `AdaptiveDiscoveryEngine` | Absent | Classic helper only | Low-fidelity screening, linear anchor, OOF Caruana, Platt gate, PSI/KS drift, verified replay bundle | `src/amde_v8/discovery_engine.py` | `tests/test_v8_adaptive_discovery_engine.py`, `evidence/v711_vs_v8_breakthrough_bench_v2.json` | `INTEGRATION_TESTED` | Not the backend benchmarked in Track-A; `digits` 8s budget still hits partial exhaustion |
| Task Intelligence | Absent | Absent | Schema/ID/temporal/quality profiling & routing | `src/amde_v8/task_intelligence.py` | `tests/test_v8_phase_ag_ah.py` | `UNIT_TESTED` | Heuristic profiling on small metadata samples |
| Algorithm Ecosystem & Optimizer Router | Fixed search families | Basic dispatch | Unified family dispatch + `OptimizerRouter` | `src/amde_v8/algorithm_ecosystem.py`, `src/amde_v8/optimizer_router.py` | `tests/test_v8_phase_aj_ak_al_am.py` | `QUALIFIED` (router) / `INTEGRATION_TESTED` (ecosystem) | Optional GBDTs require `[gbdt]` |
| AlgIR, E-Graph & Bounded Primitive Library | Experimental `amde.v6` | Read-only GA adapter | Typed discovery + bounded primitive library | `src/amde/v6/`, `src/amde_v8/algo_discovery.py`, `src/amde_v8/primitive_library.py` | `tests/test_v8_slice2.py` | `QUALIFIED` (discovery) / `UNIT_TESTED` (primitives) | Symbolic regression remains `UNIT_TESTED` |
| Failure Diagnosis & Failure Frontier | Failure records | Ledger errors | Structured diagnosis & frontier tracking | `src/amde_v8/failure_diagnosis.py`, `src/amde_v8/failure_frontier.py` | `tests/test_v8_phase_aj_ak_al_am.py` | `UNIT_TESTED` | Diagnostic heuristics; no auto-self-modification |
| Adaptive Compute | Thread policy | `ResourceControllerV2` | Compute planner | `src/amde_v8/adaptive_compute.py` | `tests/test_v8_phase_aj_ak_al_am.py` | `UNIT_TESTED` | External Ray/Slurm/S3 adapters are contracts only |
| N-D Out-of-Core Engine & Chunked Storage | Absent | Absent | Chunked streaming & checkpoint/resume | `src/amde_v8/nd_engine.py`, `src/amde_v8/nd_streaming.py` | `tests/test_v8_phase_aj_ak_al_am.py` | `UNIT_TESTED` | Synthetic/contract qualification only |
| 9 Modality Pathways + Cross-Modal Fusion (text, image, audio, video, time-series, graph, 3D, 4D, cross-modal) | Absent | Absent | CPU contracts + optional pretrained encoders (`ResNet-18`, `MobileNetV3`, `ViT-B/16`, `MiniLM`, `wav2vec2`) | `src/amde_v8/modalities/` | `tests/test_v8_neural_providers.py`, `evidence/neural_provider_benchmark_v2.json` | `UNIT_TESTED` (contracts) / `INTEGRATION_TESTED` (optional neural) | **No** labeled real-world task accuracy / speech WER established; video/graph/3D/4D non-neural |
| Calibration, Drift & VOI | Absent | Absent | Platt gate, PSI/KS drift, World Model, VOI | `src/amde_v8/world_model.py`, `src/amde_v8/voi.py` | `evidence/phase_aa_validation_results.json` | `INTEGRATION_TESTED` (calib/drift) / `UNCALIBRATED` (VOI) | `VOI` meta-learning probabilities remain `UNCALIBRATED` |
| Capability Registry, Provider SDK & 6 Domain Packs | Absent | Absent | `39` manifests, SDK validation, `6` packs (`tabular_ml`, `numerical_optimization`, `scientific_experimentation`, `ranking_recommendation`, `survival_analysis`, `time_series_forecasting`) | `src/amde_v8/capability_registry.py`, `src/amde_v8/sdk.py`, `src/amde_v8/domain_packs/` | `tests/test_v8_domain_packs.py`, `tests/test_v8_phase_af_contracts.py` | `UNIT_TESTED` (SDK) / `INTEGRATION_TESTED` (3 packs) | No external third-party plugin ecosystem yet |
| Profiles (`CLASSIC` / `AIM` / `FULL`) | Single base install | Frozen core | `[v8-classic]`, `[v8-aim]`, `[v8-full]` extras under `amde-automl` (`profiles.py` aligned in `8.0.1`) | `src/amde_v8/profiles.py`, `pyproject.toml` | `tests/unit/test_v801_hardening.py` | `VERIFIED` | Unified wheel physically includes all `.py` files; `scipy` pulled transitively by `scikit-learn` |
| AIM ULTRA GA Subsystem | Absent | Independent GA tag `aim-ultra-ga-20261224` | Read-only `AimUltraGaAdapter` (`verification_source` added in `8.0.1`) | `src/amde/aim_ultra/`, `src/amde_v75/adapters/aim_ultra_ga.py` | `tests/test_unified_bridge.py`, `aim-ultra-foundation.yml` | `QUALIFIED` | Strictly isolated subsystem; `cwd` Git check depends on checkout presence |

---

## Architecture

```mermaid
flowchart TD
    F["V7.5 Canonical Foundation (src/amde_v75: WalEventLedger, ResourceControllerV2, ArtifactRegistry, ExperimentStore, optional rust/amde_v75_core)"]
    C["V8 Contracts & Isolation (task_contract, capability_registry, profiles, anmc safe runtime)"]
    T["Task Intelligence (schema, ID, temporal, quality & regime profiling)"]
    D["Adaptive Discovery (discovery_engine, algo_discovery, primitive_library, failure_diagnosis, failure_frontier, world_model)"]
    A["Algorithm Ecosystem (optimizer_router, sklearn/GBDT adapters, AMDEClassifier/AMDERegressor compat)"]
    N["N-D & Modality Pathways (nd_engine, nd_streaming, 9 modalities, optional neural providers)"]
    V["Verification & Replay (SHA-256 CAS bundles, replay verifier, artifact_signing)"]
    P["Profiles, SDK & CLI (CLASSIC / AIM / FULL, 6 Domain Packs, Provider SDK, amde-v8 CLI)"]

    F --> C
    C --> T
    T --> D
    D --> A
    D --> N
    A --> V
    N --> V
    V --> P
```

---

## Track-A Independent AutoML Benchmark (`v8.0.0`)

Full post-audit report & raw JSONLs: [`benchmarks/v8_track_a/results/AMDE_V8_INDEPENDENT_AUTOML_BENCHMARK_REPORT.md`](benchmarks/v8_track_a/results/AMDE_V8_INDEPENDENT_AUTOML_BENCHMARK_REPORT.md) · [`RERUN5_REPRODUCIBILITY_AUDIT.md`](benchmarks/v8_track_a/results/RERUN5_REPRODUCIBILITY_AUDIT.md) · [`SHA256SUMS_TRACK_A.txt`](benchmarks/v8_track_a/results/SHA256SUMS_TRACK_A.txt)

> **MANDATORY IMPLEMENTATION DISCLOSURE:** Track-A benchmarked the published pure-Python **`amde_automl-8.0.0-py3-none-any.whl[v7-compat]`** using **`AMDEClassifier` and `AMDERegressor`** (zero native Rust/C99 binaries). It did **NOT** benchmark `AdaptiveDiscoveryEngine`, ANMC specialists, N-D streaming, or Rust `_amde_v75_core`. It is **not** an official AMLB/TabArena leaderboard ranking and does **not** prove universal superiority or equal-budget tuning parity.

- **Cohort & limits:** `31` OpenML tasks (`12` binary, `7` multiclass, `12` regression; `0` `P-HOLDOUT-LOCKED` overlap) × `3` folds × `9` systems = **`837` fold-runs** (`827 OK`, `10 ERROR` — all `tpot`), `2 vCPU` / `2 GiB RAM`, nominal `60s` budget (`python@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76`).
- **All 9 benchmarked systems:** `amde_v8_automl`, `amde_v7_1_1` *(with Rust `amde-v7-native==7.1.1`)*, `autogluon_tabular`, `flaml`, `lightautoml`, `mljar_supervised`, `sklearn_hgb`, `sklearn_rf`, `tpot` (`gama==23.0.0.post1` was `NOT_COMPATIBLE_WITH_PY312`).

### Summary of Verified Track-A Findings

| Task Cohort | Metric | Key Result (Clustered per-task Wilcoxon, Holm `alpha=0.05`) | Honest Interpretation |
|---|---|---|---|
| **Binary (`n=12`)** | `roc_auc` | AMDE mean **`0.9022`** (range across 9 systems: `0.8971–0.9130`); all Holm `p >= 0.3398` | Competitive parity; **no** statistically significant universal advantage |
| **Binary (`n=12`)** | `balanced_accuracy` *(AMDE objective)* | AMDE mean **`0.8265`** vs `mljar_supervised` `0.8124` (`p_holm=0.0039`, `12/0/0`) and `tpot` `0.7890` (`p_holm=0.0103`, `11/0/1`) | AMDE significantly outperformed **those two specific comparisons**; parity vs remaining 6 systems |
| **Multiclass (`n=7`)** | `log_loss` | AMDE mean `0.7817`; `autogluon` `0.7054` (`p_raw=0.0156`, `p_holm=0.1250`) | **Inconclusive / underpowered:** at `n=7, m=8`, minimum possible `p_holm = 0.1250 > 0.05` |
| **Regression (`n=12`, full cohort)** | `rmse` | AMDE mean `233.7881` vs `sklearn_hgb` `636.6088` (`p_holm=0.0117`, `11/0/1`); `lightautoml` `9.9682` (`p_holm=1.0`); `mljar` `8,034,351.21` (fold-0 explosion) | Dominated in raw scale by `Brazilian_houses` (`tid=359938`), where AMDE solved fold 0 linearly (`15.90`) but dropped to tree-scale error on folds 1–2 (`4388.77`, `3685.07`) |
| **Regression (`n=11`, sensitivity excl. `Brazilian_houses`)** | `rmse` | AMDE **`9.8979`** vs `sklearn_hgb` `10.1337` (`p_holm=0.0205`, `10/0/1`) and `tpot` `14.9405` (`p_holm=0.0078`, `11/0/0`); parity vs other 6 | Sensitivity analysis only — **not** universal superiority |
| **Parity vs V7.1.1** | All 3 cohorts | Identical `primary_value` on `36/93` folds; `p_holm=1.0` on binary, multiclass, and regression | Parity between V8 `[v7-compat]` and V7.1.1 |

### Reproducibility (`rerun5`, `5` tasks × fold `0` × `9` systems = `45` pairs)
- **Overall:** `45/45` status matches · `35/45` primary metric exact (`<=1e-4`) · `41/45` close (`<=1%`) · `0/9` `pip_freeze` diffs (`env_rerun5/` archived).
- **AMDE V8 (`amde_v8_automl`):** **`2/5` primary exact**, **`4/5` primary close**, **`1/5` all-metrics exact**, **`0/5` model-size exact** (`boston` RMSE `+18.15%`, `ilpd` `balanced_accuracy` `-12.0 pp` at identical `roc_auc`, `space_ga` model size `10.7x` swing).
- **Root cause reproduced in V8.0.1:** Fixed-budget `AMDE4Engine` (`n_jobs=1` and `n_jobs=2`) is repeatable (`wine` `budget=6`, `diabetes` `budget=18`). Wall-clock `time_budget` drift arises from `EGADAController`'s `improvement / sqrt(train_duration)` reward sensitivity and `time.monotonic()` phase deadlines inside `wrapper.py`; opt-in time-invariant deterministic search is queued for **`V8.1.0`**.

### Key Methodology Disclosures
- **Objective mismatch:** `AMDEClassifier` optimizes `balanced_accuracy`/`accuracy`/`macro_f1` only (not `roc_auc`/`log_loss`).
- **Competitor presets & overruns:** `tpot` (`search_space='linear'`, `83/83 > 60s`, `10` errors, multiclass `log_loss` blowups `5.49`/`13.37`); `flaml` (`93/93 > 60s`); `autogluon_tabular` (default `medium_quality`, median `13.65s`); `mljar_supervised` (`mode='Explain'`). `fit_time_s` includes imports/sanitization.
- **Memory correction:** Container-lifetime monotonic `cgroup memory.peak` is **not** per-fold RSS (withdrawn prior `11.6%` RAM claim; `RUSAGE_SELF` median is `337.51` vs `341.14 MiB` for V8 vs V7.1.1).
- **Environment skew:** Heterogeneous AWS/Azure CPUs (`provenance/host_info_summary.json`); `scikit-learn` `1.10.0` vs `1.9.1` (`autogluon`) vs `1.7.2` (`flaml`/`lightautoml`/`tpot`).

---

## Separate Head-to-Head Evaluation (V7.1.1 vs V8)

> **Different protocol — do NOT mix with Track-A.** See [`docs/releases/AMDE_V7_1_1_VS_V8_ADVANCEMENT_SCORECARD.md`](docs/releases/AMDE_V7_1_1_VS_V8_ADVANCEMENT_SCORECARD.md) and [`evidence/v711_vs_v8_breakthrough_bench_v2.json`](evidence/v711_vs_v8_breakthrough_bench_v2.json).

`6` datasets × `3` seeds (`n_jobs=1`, `8.0s` budget) comparing V7.1.1 (`AMDE4Engine`) vs V8 `AdaptiveDiscoveryEngine` (`v8_adaptive_cpu`, zero GBDT):
- **V8 led** binary/3-class/NaN `log_loss` (`breast_cancer` `0.1023` vs `0.1581`; `wine` `0.0700` vs `0.1028`; `bc_nan5%` `0.1016` vs `0.1480`) and regression wall-clock time (`diabetes` `5061` vs `7071 ms`; `space_ga` `5586` vs `7756 ms`).
- **V7.1.1 led** `digits` (`log_loss` `0.0839` vs `0.1250`, `acc` `0.9719` vs `0.9674`), `diabetes` RMSE (`55.1750` vs `55.9605`), and `space_ga` RMSE (`0.1086` vs `0.1164`; `v8_adaptive_gbdt`: `0.1102`).

---

## Install & Quickstart

Install **AMDE V8.0.1 (`amde-automl==8.0.1`) directly from PyPI** (upgrade `pip` first on Windows Python 3.12 because `pip 25.0.1` warns on PEP 639 metadata). For SHA-256-pinned offline/GitHub Release installation, see [`docs/GETTING_STARTED_V8.md`](docs/GETTING_STARTED_V8.md). *(Note: PyPI's rendered long description for immutable `8.0.1` reflects pre-PR#77 `README.md`; refreshing it awaits a future `8.0.2`/`8.1.0` patch.)*

```bash
python -m pip install --upgrade pip
python -m pip install "amde-automl[v8-classic]==8.0.1"
python -m pip check
```

Extras: `[v8-classic]` (CPU-first; `scipy` pulled transitively by `scikit-learn`), `[v8-aim]` (discovery + read-only AIM adapter), `[v8-full]` (adds explicit `scipy`), `[v7-compat]` (adds GBDTs/`pandas`/`matplotlib` for `AMDEClassifier`/`AMDERegressor`), `[actn]` (zero extra dependencies; optional local-first ACTN testing runner included in `8.0.2` candidate).

### CLI Diagnostics

```bash
amde-v8 info --human
amde-v8 doctor
amde-v8 anmc status
```

### Adaptive Discovery & Reproducible Replay (`[v8-classic]`)

```python
import tempfile
from pathlib import Path
from sklearn.datasets import load_diabetes, load_wine
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine

with tempfile.TemporaryDirectory() as td:
    ws = Path(td)
    X_c, y_c = load_wine(return_X_y=True)
    clf_rep = AdaptiveDiscoveryEngine(ws / "clf").discover_tabular(
        X_c, y_c, task="classification", time_budget_s=15.0, seed=42
    )
    print("Wine:", clf_rep.verification_status, "oof_log_loss=", clf_rep.cv_summary.get("selected_oof_log_loss"))

    X_r, y_r = load_diabetes(return_X_y=True)
    reg_rep = AdaptiveDiscoveryEngine(ws / "reg").discover_tabular(
        X_r, y_r, task="regression", time_budget_s=15.0, seed=42
    )
    print("Diabetes:", reg_rep.verification_status, "oof_rmse=", reg_rep.cv_summary.get("selected_oof_rmse"))
```

```bash
amde-v8 discover --csv my_data.csv --target label --task classification --out ./out_run --engine adaptive --time-budget-s 30
amde-v8 replay --ws ./out_run --bundle <report_artifact_sha256>
```

### Tabular Classification & Regression (`[v7-compat]`)

```python
from sklearn.datasets import load_diabetes, load_wine
from sklearn.model_selection import train_test_split
from amde import AMDEClassifier, AMDERegressor

Xw, yw = load_wine(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(Xw, yw, test_size=0.25, random_state=42, stratify=yw)
clf = AMDEClassifier(time_budget=15, random_state=42, metric="balanced_accuracy").fit(Xtr, ytr)
print("Wine preds:", clf.predict(Xte)[:5])

Xd, yd = load_diabetes(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(Xd, yd, test_size=0.25, random_state=42)
reg = AMDERegressor(time_budget=15, random_state=42, metric="neg_rmse").fit(Xtr, ytr)
print("Diabetes preds:", reg.predict(Xte)[:5])
```

---

## ACTN — Local-First Community Testing Runner (`8.0.2` Candidate)

**ACTN** (`amde_actn`, `0.1.0`, merged into `main` for the upcoming `amde-automl==8.0.2` patch release — not yet on PyPI `8.0.1`) is an **optional, local-first, offline-capable** community testing and benchmarking runner. It adds **zero mandatory dependencies** (`actn = []`; `dependencies = []`), leaving AMDE Core completely independent whether ACTN is installed, disabled, or offline.

- **Local execution & Quick Test:** Run `amde-actn quick-test --output actn_quick.json` (or `python -m amde_actn`) for `8` offline compatibility, input-validation, synthetic tabular, and determinism checks.
- **Deterministic synthetic benchmark suites:** `7` registered suites (`benchmark_suite_version = "1.0.0"`, in-memory `CC0-1.0` datasets): `quick_test`, `compatibility`, `binary_classification`, `multiclass_classification`, `regression`, `runtime_memory`, and `reproducibility`. **These synthetic benchmarks are NOT external AMLB or TabArena validation.**
- **JSON report schema (`v1.0.0`):** Strict Draft 2020-12 schema (`src/amde_actn/schemas/actn_report_schema_v1.json`) with digest integrity, duplicate `task_id` quarantine, and persisted `reproducibility_metadata.time_budget_s`.
- **Privacy sanitization & explicit optional local export:** No account registration is required, and no automatic upload occurs. Reports redact paths, usernames, hostnames, IPs, emails, and tokens; optional sharing/export requires explicit review (`amde-actn report sanitize actn_quick.json --preview`, then `--output shareable.json --confirm-local-export`).
- **Independent rerun verification:** `amde-actn report verify-rerun actn_quick.json` verifies suite/task/AMDE versions, seeds, all comparable metrics, and canonical digests. When `--time-budget-s` is omitted, it automatically inherits the report's recorded `reproducibility_metadata.time_budget_s` (or the suite default for legacy reports) while honoring explicit `--time-budget-s` overrides. Incomplete / `PARTIAL_BUDGET_EXHAUSTED` executions stay honestly `UNVERIFIED` and are never relabeled `REPRODUCED`.
- **Static browser report inspector:** `web/actn.html` parses local JSON reports purely in browser memory under strict CSP (**basic structure check only** — never full validation or independent reproduction).
- **Explicit boundaries:** **No account registration · No automatic upload · No deployed coordinator · No arbitrary remote code execution · No distributed training.**

Guides: [`ACTN Guide (EN)`](docs/actn/ACTN_GUIDE_EN.md) · [`Hướng dẫn ACTN (VI)`](docs/actn/ACTN_GUIDE_VI.md) · [`ACTN Report Schema`](docs/actn/ACTN_REPORT_SCHEMA.md).

---

## Limitations & Roadmap

- **Shipped in V8.0.0:** Unified stdlib-first pure-Python wheel, `AdaptiveDiscoveryEngine`, `39` registered capabilities, `6` Domain Packs, `amde-v8` CLI, SHA-256 WAL/replay, reconciled `manifests/v8.0.0/` (`15/15` assets), Sigstore bundles (unsigned Git tag).
- **Published in V8.0.1 ([`v8.0.1`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/releases/tag/v8.0.1), run `52457935997`, see [`AMDE_V8_0_1_RELEASE_NOTES.md`](docs/releases/AMDE_V8_0_1_RELEASE_NOTES.md)):** `EvaluationError` fix in `AMDE4Engine.evaluate_sealed_holdout()`, worker pipe `OSError` guards, canonical-hash archive tie-breaking, compiler-less `setup.py` fallback, aligned `profiles.py`, `AimUltraGaAdapter` `verification_source`, single-fd ONNX validation (zero TOCTOU), clean CycloneDX 1.5 SBOMs (`8`-comp classic, `28`-comp full) + live `pip-audit`/`cargo-audit` gating, SHA-pinned `.github/workflows/release-v8.yml`, `5/5` Sigstore bundles (`KEYLESS_SIGSTORE_OIDC_VERIFIED`), README & archive index overhaul.
- **Prepared for V8.0.2 (patch candidate on `main`, NOT yet tagged or published on PyPI — see [`AMDE_V8_0_2_RELEASE_NOTES.md`](docs/releases/AMDE_V8_0_2_RELEASE_NOTES.md)):** `TD-001` (`python -m amde_v8`), `TD-002` (native `test_metrics["roc_auc"]`), `TD-003` (regression `MLPRegressor` target scaling), `TD-004`/`TD-005` (profile metadata & `PlattCalibrator` docstring sync), cross-platform CI (`v8-0-2-cross-platform.yml`), and optional local-first **ACTN** (`[actn]` / `amde-actn`, `reproducibility_metadata.time_budget_s` persistence and `verify-rerun` inheritance with incomplete-execution guard).
- **Planned for V8.1.0:** Native `amde-v75-core` abi3 platform wheels, `roc_auc`/`neg_log_loss` training objectives in `AMDEClassifier`, opt-in deterministic `max_evals`/time-invariant controller mode, PyPI Trusted Publishing gate for `v8.*`, signed Git tags.
- **Long-term research:** Calibrated VOI meta-learning, labeled real-world multimodal/neural task benchmarks, distributed multi-node execution backends.
- **Explicit disclosures:** `v8.0.0` and `v8.0.1` wheels ship zero compiled Rust/C99 binaries (`python_fallback`); `v8.0.x` optional extras carry `lightgbm==4.7.0` (`CVE-2026-92786`) and `pillow==13.0.0` (`CVE-2026-137940`, also via `[gbdt]`/`[viz]`/`matplotlib`); core/`[v8-classic]`/`[v8-aim]`/`[v8-full]` report `0` advisories (`2026-12-29`); `v8.0.1` Git tag is unsigned (`5/5` release artifacts carry verified keyless Sigstore bundles); post-release SBOM generator (`1.3.0`) fixes transitive runtime retention (published `v8.0.1` full SBOM omitted `packaging`); `VOI` is **`UNCALIBRATED`**; **`medical_validity_status: NOT_ESTABLISHED`**.

---

## Repository Map & Documentation Hub

| Path | Role |
|---|---|
| `src/amde/` | Tabular AutoML (`AMDEClassifier`, `AMDERegressor`), `AMDE4Engine`, V6/V7 compat, isolated `aim_ultra/` |
| `src/amde_v75/` | Canonical V7.5 foundation (`WalEventLedger`, `ResourceControllerV2`, `ArtifactRegistry`, `ExperimentStore`, GA adapter) |
| `src/amde_v8/` | Unified V8 engine, `profiles.py`, `modalities/`, `domain_packs/`, `anmc/`, `capability_registry.py`, CLI |
| `src/amde_actn/` | Optional local-first ACTN testing/benchmarking runner (`actn = []`, `amde-actn`, schema `v1.0.0`; `8.0.2` candidate) |
| `rust/` | `amde_v75_core` (`#![forbid(unsafe_code)]`) + legacy V7.1.1 ACR crates |
| `benchmarks/` | Track-A (`benchmarks/v8_track_a/`) + historical OMEGA v3.0/v3.1 suites |
| `evidence/` | Qualification receipts, `GLOBAL_FAMILY_REGISTRY.json`, `v711_vs_v8` JSONs |
| `tests/` | `62` top-level `test_*.py`, `88` `tests/unit/`, `8` `tests/integration/`, `tests/aim_ultra/` |
| `docs/` | Guides, API docs, release notes, `aim-ultra/`, historical `research/` |
| `archive/` | `amde_v4_legacy_archive.zip`, `legacy_v4/`, `ARCHIVE_INDEX.md`, `TAG_ARCHIVE_MANIFEST.json` |
| `manifests/` | `v8.0.0/` reconciliation receipt, `v7.5/V7_5_PROVENANCE_DELTA.json`, `research/SHA256SUMS_AIM_ULTRA.txt` |
| `failure-knowledge/` | Structured failure records validated by governance checks |
| `experiments/` | Historical experimental records |
| `reports/` | Historical V5/V6/V7 audit and demo reports |

Key docs: [Master Product Spec](docs/product/AMDE_V8_MASTER_PRODUCT_SPECIFICATION.md) · [Vietnamese README](docs/README_VI.md) · [API & CLI Ref](docs/api/AMDE_V8_API_AND_CLI_REFERENCE.md) · [V7→V8 Migration](docs/user-guides/V7_TO_V8_MIGRATION_GUIDE.md) · [Developer Guide](docs/developer-guides/DEVELOPER_GUIDE.md) · [Benchmark Methodology V8](docs/benchmarks/BENCHMARK_METHODOLOGY_V8.md) · [PyPI V8.0.1 Readiness](docs/product/PYPI_V8_0_1_DISTRIBUTION_AND_READINESS.md) · [Archive & Layout Index](docs/releases/REPOSITORY_LAYOUT_AND_ARCHIVE_INDEX.md) · [Architecture](docs/architecture/ARCHITECTURE.md) · [Release Notes Index](docs/releases/RELEASE_NOTES.md) · [Getting Started V8](docs/GETTING_STARTED_V8.md) · [CLI Guide](docs/user-guides/INSTALL_AND_CLI_GUIDE.md) · [Security Policy](SECURITY.md) · [Changelog](CHANGELOG.md) · [Track-A Report](benchmarks/v8_track_a/results/AMDE_V8_INDEPENDENT_AUTOML_BENCHMARK_REPORT.md) · [V7.1.1 vs V8 Scorecard](docs/releases/AMDE_V7_1_1_VS_V8_ADVANCEMENT_SCORECARD.md) · [V8.0.1 Release Notes](docs/releases/AMDE_V8_0_1_RELEASE_NOTES.md) · [V8.0.0 Release Notes](docs/releases/AMDE_V8_0_0_RELEASE_NOTES.md) · [V7.1.1 Guides](docs/GETTING_STARTED.md) · [Citation](CITATION.cff)
