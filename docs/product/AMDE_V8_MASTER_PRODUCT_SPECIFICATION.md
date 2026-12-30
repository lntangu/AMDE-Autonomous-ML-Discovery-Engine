# AMDE V8 — Master Product Specification (Single Source of Truth)

- **Product Version (PyPI, TestPyPI & GitHub Releases):** `amde-automl==8.0.1` (tag `v8.0.1`, `20` assets, `5/5` keyless Sigstore bundles; live on PyPI via run `52724228774`, PEP 740 attested — see [`RELEASE_STATUS.md`](RELEASE_STATUS.md) & [`PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md`](../security/PYPI_PROVENANCE_AND_ATTESTATION_FAQ.md))
- **Model Ownership Audit:** Zero bundled deep pretrained neural weights; see [`AMDE_MODEL_AND_PROVIDER_ARCHITECTURE_AUDIT.md`](AMDE_MODEL_AND_PROVIDER_ARCHITECTURE_AUDIT.md)
- **V7 Native Extension (`amde-v7-native`):** `7.1.1` *(CUDA-free Rust extension for V7.1.1 ONLY — not a V8 runtime package)*
- **Frozen Foundation Anchor:** `v7.5.0-foundation-freeze` (`src/amde_v75/`)
- **V7.1.1 Compatibility Surface:** `amde.__version__ == "7.1.1"` (immutable root `SHA256SUMS.txt` = `aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986`)
- **License:** MIT · **Supported Python:** `>=3.10,<3.15` (`3.10–3.14`) · **Operating Systems:** Linux x86_64, Windows x86_64, macOS ARM64
- **Core Doctrine:** CPU-first, offline-capable, zero mandatory CUDA/LLM/Internet access, stdlib-first wheel (`dependencies = []`), `allow_auto_download=False`, `anmc_mode="off"` kill-switch (`AMDE_ANMC_DISABLE=1`).
- **Subsystem Boundaries:** `AIM ULTRA` (`src/amde/aim_ultra/`) is an isolated research subsystem; SLM is deprecated from AIM ULTRA product scope (`research/slm_deprecated/`); `SECS` belongs to `V9`.

---

## 1. Product Identity & Scope

AMDE (**Autonomous ML Discovery Engine**) is a CPU-first, offline-capable Python platform combining:

1. **Canonical Foundation (`src/amde_v75/`):** Hash-chained SQLite `WalEventLedger`, `ResourceControllerV2`, SHA-256 CAS `ArtifactRegistry`, `ExperimentStore`, and read-only `AimUltraGaAdapter`.
2. **Adaptive Discovery & Multimodal/N-D Layer (`src/amde_v8/`):** `AdaptiveDiscoveryEngine`, `DiscoveryPipeline`, `TaskIntelligence`, `OptimizerRouter`, `AlgorithmEcosystem`, `DomainPackRegistry` (`6` packs), `CapabilityRegistry` (`39` manifests), `TaskReplaySpec` / `VerificationReceipt` replay verification, `anmc` safe runtime, and `9` modality CPU contracts (+ optional pretrained neural providers).
3. **Backward-Compatible Tabular AutoML (`src/amde/`):** `AMDEClassifier`, `AMDERegressor`, `AMDE4Engine`, active `src/amde/v6/` (`16` files), and isolated `src/amde/aim_ultra/` (`73` `.py` files).

**Intended users:** ML engineers, research scientists, and reproducible-benchmark auditors seeking verifiable tabular AutoML and algorithm/primitive discovery without opaque cloud APIs or mandatory GPUs.

**What AMDE V8.0.1 is NOT:**
- **NOT** a clinical/medical device (`medical_validity_status: NOT_ESTABLISHED`).
- **NOT** shipped with compiled Rust `_amde_v75_core` binaries in the `v8.0.0`/`v8.0.1` PyPI/GitHub wheels (`native_backend: python_fallback`, built with `AMDE_DISABLE_NATIVE_BUILD=1`).
- **NOT** guaranteed universally superior to competing AutoML frameworks (Track-A evaluates `amde_automl==8.0.0[v7-compat]`, not `AdaptiveDiscoveryEngine`, and is not an official AMLB/TabArena leaderboard).
- **NOT** a kernel sandbox against malicious native code or arbitrary untrusted Python plugins.

---

## 2. Product Editions (Three Extras, One Unified Codebase)

The unified wheel `amde-automl` physically contains the Python modules for all profiles and exposes `dependencies = []` at base so importing `amde_v8` or running `amde-v8 info` triggers zero heavy ML imports. Choose dependencies via extras in `pyproject.toml`:

| Edition | `pyproject.toml` Extra | Exact `pyproject.toml` Dependencies | Transitive Notable Deps | Requires LLM / GPU / AIM? | Notes & Limitations |
|---|---|---|---|---|---|
| **AMDE V8 Classic** | `[v8-classic]` | `numpy>=1.24`, `scikit-learn>=1.3`, `psutil>=5.9` | `scipy` *(pulled transitively by `scikit-learn`)* | `false` / `false` / `false` | CPU-first tabular discovery (`AdaptiveDiscoveryEngine`), `amde-v8` CLI, `6` Domain Packs, SHA-256 WAL/replay. Zero GBDT/Pillow/AIM runtime imports. `0` advisories (`2026-12-29`). |
| **AMDE V8 AIM Standalone** | `[v8-aim]` | `psutil>=5.9` | None | `false` / `false` / `true` | Research/algorithm discovery, scientific hypothesis tooling, read-only `AimUltraGaAdapter` (requires checkout/tag `aim-ultra-ga-20261224` for GA verification). `VOI` remains **`UNCALIBRATED`**. `0` advisories (`2026-12-29`). |
| **AMDE V8 FULL** | `[v8-full]` | `numpy>=1.24`, `scikit-learn>=1.3`, `scipy>=1.10`, `psutil>=5.9` | Explicit `scipy` | `false` / `false` / `true` | Combines Classic + AIM + N-D streaming contracts + SciPy L-BFGS-B + Domain Packs + SDK. Optional `[gbdt]`, `[viz]`, `[anmc-*]` remain opt-in. `0` advisories for core `[v8-full]` (`2026-12-29`). |
| **V7.1.1 Compatibility** *(addon)* | `[v7-compat]` | `numpy`, `scipy`, `scikit-learn`, `psutil`, `lightgbm>=4.0`, `xgboost>=2.0.0`, `catboost>=1.2.0`, `pandas>=2.0`, `matplotlib>=3.7` | `pillow` *(via `matplotlib`)* | `false` / `false` / `false` | Enables `AMDEClassifier` / `AMDERegressor` with GBDTs. **Security restriction:** pulls `lightgbm==4.7.0` (`CVE-2026-92786`) and `pillow==13.0.0` (`CVE-2026-137940`) as of `2026-12-29`. |

> **Metadata Discrepancy Disclosed (V8.0.1):** `src/amde_v8/profiles.py` lists `PROFILE_AIM.optional_deps = ("numpy>=1.24", "scikit-learn>=1.3")`, whereas `pyproject.toml` `[v8-aim]` declares `["psutil>=5.9"]` (and `PROFILE_CLASSIC.optional_deps` omits `psutil>=5.9` which `pyproject.toml` includes). Because V8.0.1 runtime bytes are frozen, `pyproject.toml` is authoritative for pip dependency resolution; aligning `profiles.py` metadata is queued for **V8.1.0**.
>
> **Installation Extras vs. Runtime Execution Profiles:** `[v8-classic]`, `[v8-aim]`, `[v8-full]`, and `[v7-compat]` select **installed packages only** — installing `[v8-full]` does **not** activate `extreme_performance`. Runtime search policy is controlled separately by `execution_profile` (`governed_deterministic` default vs opt-in `extreme_performance` in `src/amde_v8/execution_profiles.py`, both with `allow_gpu=False`, `gpu_budget="disabled"`, `verification_policy="strict"`, `require_independent_replay=True`). Invoke via the `amde-v8` console script (`amde-v8 discover --engine adaptive --execution-profile ...`); `python -m amde_v8` is not available in `8.0.1`. See [`AMDE_V8_API_AND_CLI_REFERENCE.md`](../api/AMDE_V8_API_AND_CLI_REFERENCE.md#14-installation-extras-vs-runtime-execution-profiles-amde_v8execution_profiles).

---

## 3. Implemented System Architecture

```mermaid
flowchart TD
    V75["V7.5 Foundation (src/amde_v75/: WalEventLedger, ResourceControllerV2, ArtifactRegistry, ExperimentStore, python_reference compute)"]
    RUST["Optional Rust Core (rust/amde_v75_core/: #![forbid(unsafe_code)], source/CI only — absent from v8.0.x wheels)"]
    AIM["Isolated AIM ULTRA GA (src/amde/aim_ultra/, read-only AimUltraGaAdapter)"]
    V6["Active V6 & V7.1.1 Compat (src/amde/v6/, wrapper.py, engine.py)"]
    CORE["V8 Core Contracts (task_contract, capability_registry, profiles, replay_contract, anmc kill-switch)"]
    ENG["Discovery & Routing (discovery_engine, pipeline, task_intelligence, optimizer_router, algorithm_ecosystem, algo_discovery, scientific, world_model, voi)"]
    MOD["Domain Packs (6) & Modalities (9 CPU contracts + optional neural providers) & N-D Streaming"]
    CLI["Public Entrypoints (amde-v8, amde-v75, amde-ultra, aim-ultra, amde, amde-v7, amde-v6, amde-arena, amde2)"]

    V75 --> CORE
    RUST -.->|optional source build| V75
    AIM -.->|read-only adapter| V75
    V6 -.->|optional v7-compat| CORE
    CORE --> ENG
    CORE --> MOD
    ENG --> CLI
    MOD --> CLI
```

**Canonical infrastructure invariant:** Do **not** create duplicate event ledgers, artifact registries, experiment stores, or resource controllers. All V8 workflows reuse `WalEventLedger`, `ResourceControllerV2`, `ArtifactRegistry`, and `ExperimentStore` from `src/amde_v75/`.

---

## 4. Canonical Capability & Maturity Registry (`39` Live Entries)

Generated directly from `amde_v8.capability_registry.build_default_capability_registry()`: **`6` `QUALIFIED`**, **`13` `INTEGRATION_TESTED`**, **`20` `UNIT_TESTED`** (by required profile: `13` `classic`, `7` `aim`, `19` `full`).

> **Status rules:** `QUALIFIED` requires automated tests + evidence refs (never promoted solely from passing unit tests). `UNIT_TESTED` indicates contract/unit verification without real-world benchmark qualification. `UNCALIBRATED` / `NOT_IMPLEMENTED` / `DEPRECATED` disclosures follow below.

| Capability ID | Required Profile | Status | Verification | Entrypoint Module | Required Deps | Evidence Refs |
|---|---|---|---|---|---|---|
| `amde.core.tabular_automl` | `classic` | `QUALIFIED` | `VERIFIED` | `amde.wrapper` | `numpy`, `pandas`, `sklearn` | `tests/unit/test_amde_classifier_wrapper.py` |
| `amde.v75.classic_automl` | `classic` | `QUALIFIED` | `VERIFIED` | `amde_v75.classic` | stdlib | `tests/test_v75_foundation.py` |
| `amde.v8.adaptive_compute` | `full` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.adaptive_compute` | stdlib | `tests/test_v8_phase_aj_ak_al_am.py` |
| `amde.v8.adaptive_discovery_engine` | `classic` | `INTEGRATION_TESTED` | `VERIFIED` | `amde_v8.discovery_engine` | `numpy`, `sklearn` | `tests/test_v8_adaptive_discovery_engine.py`, `evidence/v711_vs_v8_breakthrough_bench_v1.json` |
| `amde.v8.algo_discovery` | `aim` | `QUALIFIED` | `VERIFIED` | `amde_v8.algo_discovery` | stdlib | `tests/test_v8_slice2.py` |
| `amde.v8.algorithm_ecosystem` | `classic` | `INTEGRATION_TESTED` | `VERIFIED` | `amde_v8.algorithm_ecosystem` | stdlib | `tests/test_v8_phase_aj_ak_al_am.py` |
| `amde.v8.anmc` | `classic` | `INTEGRATION_TESTED` | `VERIFIED` | `amde_v8.anmc` | stdlib | `tests/test_v8_anmc_core_and_security.py`, `evidence/anmc_runtime_qualification_v1.json` |
| `amde.v8.artifact_signing` | `classic` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.artifact_signing` | stdlib | `tests/test_v8_artifact_signing.py` |
| `amde.v8.calibration_and_drift` | `classic` | `INTEGRATION_TESTED` | `VERIFIED` | `amde_v8.calibration` | stdlib | `tests/test_v8_stage2_stage3.py`, `tests/test_v8_calibrated_predictor.py` |
| `amde.v8.domain.ranking_recommendation` | `classic` | `INTEGRATION_TESTED` | `VERIFIED` | `amde_v8.ranking` | `numpy`, `scipy` | `tests/test_v8_survival_and_ranking_packs.py`, `evidence/external_ranking_benchmark_v1.json` |
| `amde.v8.domain.survival_analysis` | `classic` | `INTEGRATION_TESTED` | `VERIFIED` | `amde_v8.survival` | `numpy`, `scipy` | `tests/test_v8_survival_and_ranking_packs.py`, `evidence/domain_packs_survival_ranking_bench_v1.json`, `evidence/external_survival_benchmark_v1.json`, `evidence/external_survival_benchmark_v2_ext.json` |
| `amde.v8.domain.time_series_forecasting` | `classic` | `INTEGRATION_TESTED` | `VERIFIED` | `amde_v8.time_series_pack` | stdlib | `tests/test_v8_time_series_pack.py`, `evidence/external_timeseries_benchmark_v1.json` |
| `amde.v8.failure_diagnosis` | `aim` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.failure_diagnosis` | stdlib | `tests/test_v8_phase_aj_ak_al_am.py` |
| `amde.v8.failure_frontier` | `aim` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.failure_frontier` | stdlib | `tests/test_v8_three_profile_release.py` |
| `amde.v8.modality.audio` | `full` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.modalities.audio` | stdlib | `tests/test_v8_phase_ai_modalities.py` |
| `amde.v8.modality.cross_modal` | `full` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.modalities.cross_modal` | stdlib | `tests/test_v8_phase_ai_modalities.py` |
| `amde.v8.modality.graph` | `full` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.modalities.graph` | stdlib | `tests/test_v8_phase_ai_modalities.py` |
| `amde.v8.modality.image_2d` | `full` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.modalities.image_2d` | stdlib | `tests/test_v8_phase_ai_modalities.py` |
| `amde.v8.modality.optional_providers` | `full` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.modalities.optional_providers` | stdlib | `tests/test_v8_stage2_stage3.py` |
| `amde.v8.modality.spatial_3d` | `full` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.modalities.spatial_3d` | stdlib | `tests/test_v8_phase_ai_modalities.py` |
| `amde.v8.modality.spatiotemporal_4d` | `full` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.modalities.spatiotemporal_4d` | stdlib | `tests/test_v8_phase_ai_modalities.py` |
| `amde.v8.modality.text` | `full` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.modalities.text` | stdlib | `tests/test_v8_phase_ai_modalities.py` |
| `amde.v8.modality.timeseries` | `full` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.modalities.timeseries` | stdlib | `tests/test_v8_phase_ai_modalities.py` |
| `amde.v8.modality.video` | `full` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.modalities.video` | stdlib | `tests/test_v8_phase_ai_modalities.py` |
| `amde.v8.native_kernels` | `classic` | `INTEGRATION_TESTED` | `VERIFIED` | `amde_v8.native_kernels` | stdlib | `tests/test_v8_native_kernels_parity.py` |
| `amde.v8.nd_engine` | `full` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.nd_engine` | stdlib | `tests/test_v8_phase_ag_ah.py` |
| `amde.v8.nd_streaming` | `full` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.nd_data` | stdlib | `tests/test_v8_three_profile_release.py` |
| `amde.v8.neural.audio.wav2vec2` | `full` | `INTEGRATION_TESTED` | `VERIFIED` | `amde_v8.modalities.neural_providers` | `torch`, `transformers` | `tests/test_v8_neural_providers.py`, `tests/test_v8_neural_e2e.py`, `evidence/neural_provider_benchmark_v2.json`, `evidence/neural_fp32_vs_int8_eval_v1.json` |
| `amde.v8.neural.cross_modal_fusion` | `full` | `INTEGRATION_TESTED` | `VERIFIED` | `amde_v8.modalities.neural_providers` | stdlib | `tests/test_v8_neural_providers.py`, `tests/test_v8_full_canonical_integration.py` |
| `amde.v8.neural.text.hf_transformer` | `full` | `INTEGRATION_TESTED` | `VERIFIED` | `amde_v8.modalities.neural_providers` | `torch`, `transformers` | `tests/test_v8_neural_providers.py`, `tests/test_v8_neural_e2e.py`, `evidence/neural_provider_benchmark_v1.json`, `evidence/neural_provider_benchmark_v2.json`, `evidence/neural_fp32_vs_int8_eval_v1.json` |
| `amde.v8.neural.vision.pretrained` | `full` | `INTEGRATION_TESTED` | `VERIFIED` | `amde_v8.modalities.neural_providers` | `torch`, `torchvision` | `tests/test_v8_neural_providers.py`, `tests/test_v8_neural_e2e.py`, `evidence/neural_provider_benchmark_v1.json`, `evidence/neural_provider_benchmark_v2.json`, `evidence/neural_fp32_vs_int8_eval_v1.json` |
| `amde.v8.optimizer_router` | `classic` | `QUALIFIED` | `VERIFIED` | `amde_v8.optimizer_router` | stdlib | `evidence/phase_ae_results.json` |
| `amde.v8.primitive_library` | `aim` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.primitive_library` | stdlib | `tests/test_v8_phase_aj_ak_al_am.py` |
| `amde.v8.scientific_discovery` | `aim` | `QUALIFIED` | `VERIFIED` | `amde_v8.scientific` | stdlib | `tests/test_v8_slice3.py` |
| `amde.v8.sdk` | `full` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.sdk` | stdlib | `tests/test_v8_phase_aj_ak_al_am.py` |
| `amde.v8.symbolic_regression` | `aim` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.symbolic_regression` | stdlib | `tests/test_v8_stage2_stage3.py` |
| `amde.v8.task_intelligence` | `classic` | `UNIT_TESTED` | `VERIFIED` | `amde_v8.task_intelligence` | stdlib | `tests/test_v8_phase_ag_ah.py` |
| `amde.v8.unified_bridge` | `full` | `INTEGRATION_TESTED` | `VERIFIED` | `amde_v8.unified_bridge` | stdlib | `tests/test_unified_bridge.py` |
| `amde.v8.world_model` | `aim` | `QUALIFIED` | `VERIFIED` | `amde_v8.world_model` | stdlib | `evidence/phase_aa_validation_results.json` |

### Additional Non-Registry Status Classifications

| Capability / Subsystem | Classification | Location | Disclosure |
|---|---|---|---|
| AIM ULTRA SLM weights/training | `DEPRECATED` | `research/slm_deprecated/` | Removed from AIM ULTRA product scope and excluded from wheels/sdists. |
| `SECS` architecture | `NOT_IMPLEMENTED` *(V9 scope)* | `docs/roadmap/SECS_COMPATIBILITY_MAP.md` | Deferred to V9; not part of V8.0.x. |
| Rust `_amde_v75_core` prebuilt wheels | `EXPERIMENTAL` *(source/CI only)* | `rust/amde_v75_core/` | Tested via `cargo test --locked` in CI; **not shipped** in pure-Python `v8.0.0`/`v8.0.1` wheels. |
| `VOI` meta-learning probabilities | `EXPERIMENTAL` *(UNCALIBRATED)* | `src/amde_v8/voi.py` | Expected-value scores remain uncalibrated on real-world corpora. |
| `AMDEClassifier` `roc_auc`/`neg_log_loss` training objective | `NOT_IMPLEMENTED` *(V8.1 target)* | `src/amde/wrapper.py` | Currently optimizes `accuracy`, `balanced_accuracy`, or `macro_f1` only. |
| Time-invariant deterministic `AMDE4Engine` search mode | `NOT_IMPLEMENTED` *(V8.1 target)* | `src/amde/engine.py` | Wall-clock `time_budget` causes `EGADAController` drift (`rerun5` `2/5` exact, `4/5` within 1%). |
| Distributed Ray / Slurm / S3 execution backends | `NOT_IMPLEMENTED` *(contracts only)* | `src/amde_v8/distributed.py` | Status reporting and contracts only; no qualified multi-node execution. |
| Medical / clinical validity | `NOT_IMPLEMENTED` | All modules | **`medical_validity_status: NOT_ESTABLISHED`**. |

---

## 5. Documentation Dependency Map

| Tier | Documents | Authority |
|---|---|---|
| **Authoritative Product Spec** | `docs/product/AMDE_V8_MASTER_PRODUCT_SPECIFICATION.md` (this document) | Single source of truth for editions, maturity, boundaries |
| **Derived Current Public Docs** | `README.md`, `docs/README_VI.md`, `docs/GETTING_STARTED_V8.md`, `docs/user-guides/INSTALL_AND_CLI_GUIDE.md`, `docs/user-guides/V7_TO_V8_MIGRATION_GUIDE.md`, `docs/api/AMDE_V8_API_AND_CLI_REFERENCE.md`, `docs/developer-guides/DEVELOPER_GUIDE.md`, `docs/benchmarks/BENCHMARK_METHODOLOGY_V8.md`, `docs/governance/RELEASE_POLICY.md`, `docs/security/SECURITY_AND_SUPPLY_CHAIN_REPORT.md`, `web/index.html` | Must stay consistent with this spec and live code |
| **Product Readiness & Acceptance** | `docs/product/PYPI_V8_0_1_DISTRIBUTION_AND_READINESS.md`, `docs/product/INTERNAL_ACCEPTANCE_REPORT.md`, `docs/product/EXTERNAL_BETA_READINESS_PACKAGE.md`, `reports/AMDE_V8_MASTER_PRODUCT_COMPLETION_REPORT.md` | Release gate & beta readiness records |
| **Immutable Evidence & Archives** | `SHA256SUMS.txt` (`v7.1.1`), `manifests/v7.5/V7_1_1_ROOT_RELOCATIONS.json`, `manifests/v8.0.0/`, `benchmarks/v8_track_a/`, `archive/`, `docs/historical/`, `reports/historical/` | Never rewritten; preserved verbatim or via audited link relocation |
| **Historical Superseded Specs** | `docs/CONFIGURATION.md` (V4.0.2), `docs/BENCHMARK_METHODOLOGY.md` (V4.0.2), `docs/architecture/ARCHITECTURE.md` (V7.1.1) | Preserved for provenance; superseded for V8 by documents above |

---

## 6. Supported Platforms & Memory Enforcement

| Platform | Python Matrix | CI Basis | Physical RSS Enforcement |
|---|---|---|---|
| Linux x86_64 | `3.10–3.14` | `AMDE CI` + `V7.5/V8 Unified Platform CI` | Delegated systemd cgroup v2 (`ENFORCED`); unprivileged reports `MONITORED` |
| Windows x86_64 | `3.10–3.14` | `AMDE CI` + `V7.5/V8 Unified Platform CI` | Physical RSS `UNSUPPORTED`; opt-in Job Object commit limit (`ENFORCED_COMMIT_ONLY`) |
| macOS ARM64 | `3.12` | `V7.5/V8 Unified Platform CI` | `UNSUPPORTED` |

---

## 7. Roadmap Boundary (Do Not Advertise as V8.0.1)

- **V8.1.0 (planned):** `roc_auc` / `neg_log_loss` training objectives in `AMDEClassifier`; opt-in deterministic `max_evals`/time-invariant search; prebuilt native `amde-v75-core` abi3 wheels; aligning `profiles.py` metadata with `pyproject.toml`; signed Git tags enforced via `--require-signed-tag`; complete post-release SBOM `1.3.0` regeneration in release workflow.
- **V9+ (research):** `SECS` architecture, calibrated VOI meta-learning, labeled real-world multimodal/neural benchmarks, distributed execution backends, external competition/benchmark evaluations (kept outside AMDE core).
