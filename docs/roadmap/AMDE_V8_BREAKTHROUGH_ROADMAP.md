# AMDE V8 Breakthrough Architecture Roadmap (3-Level Technical Plan)

**Status:** Post-PR #54 reconciled baseline (`main @ 4e68d92427bb280df32f4202dfd27458e0974bc6`) + Level-2 expansion (`time_series_forecasting`, `artifact_signing`, wheel manifest fix, external Survival eval).
**Supersedes:** stale PR #45 snapshot status notes in [`AMDE_V8_FULL_ROADMAP.md`](AMDE_V8_FULL_ROADMAP.md) (preserved for historical record).

> [!IMPORTANT]
> Levels strictly separate **what exists and is verified today** from **next high-value engineering** and **long-term scientific frontier**. No unverified item is represented as production-ready.

---

## Level 1 — Verified V8 Foundation (Implemented, Tested, Empirically Measured)

| Component | Module / Evidence | Status |
|---|---|---|
| Canonical V7.5 foundation (`WalEventLedger`, `ArtifactRegistry`, `ExperimentStore`, `ResourceControllerV2`, Rust `amde_v75_core` locked tests) | `src/amde_v75/*`, `rust/amde_v75_core/*` | `VERIFIED` (cross-platform CI `5/5`, `AMDE CI` `12/12`, `AIM ULTRA` `8/8`) |
| **Unified `AdaptiveDiscoveryEngine` (tabular + multimodal)** | `src/amde_v8/discovery_engine.py`, `tests/test_v8_adaptive_discovery_engine.py`, `evidence/v711_vs_v8_breakthrough_bench_v1.json` | `INTEGRATION_TESTED` (newly implemented breakthrough unifying 7 V8 subsystems on canonical V7.5 stack) |
| Resource-aware Caruana OOF regression (`0` timeouts across `100/100` RA runs) + adaptive training-only budget policy | `src/amde_v8/algorithm_ecosystem.py`, `evidence/classic_regression_ensemble_eval_v2_ra.json`, `evidence/classic_adaptive_stress_bench_v1.json` | `VERIFIED` (`amde_oof_caruana_full_ra` mean rank `2.5` / `4` wins vs AutoGluon `3.9` / `3` wins) |
| Three-profile architecture (`classic`, `aim`, `full`), `CapabilityRegistry` (`33` capabilities), zero circular imports (`43/43` pre-breakthrough modules) | `src/amde_v8/capability_registry.py`, `evidence/platform_install_and_perf_v1.json` | `VERIFIED` (clean-venv wheel install with zero GBDT/torch/transformers verified; `import amde_v8` `23.44 ms`) |
| 5 real pretrained CPU neural modality backbones (`MobileNetV3-Small`, `ResNet-18`, `ViT-B/16`, `all-MiniLM-L6-v2`, `wav2vec2-base-960h`) + offline canonical multimodal E2E | `src/amde_v8/modalities/neural_providers.py`, `evidence/neural_provider_benchmark_v2.json`, `tests/test_v8_full_canonical_integration.py` | `INTEGRATION_TESTED` (latency/RSS/contract verified; labeled task accuracy/WER NOT yet verified) |
| Probability calibration & drift monitoring (`PlattCalibrator`, `CalibratedPredictor`, PSI/KS) | `src/amde_v8/calibration.py`, `tests/test_v8_calibrated_predictor.py` | `VERIFIED` (rejects calibration when Brier worsens) |
| AIM V1/V2 empirical VOI & World Model audits + OpenML V3 inventory & `CAL`-only diagnosis | `evidence/voi_world_model_calibration_v2_104plus.json`, `evidence/aim_v3_candidate_inventory_and_shortfall.json`, `evidence/aim_voi_cal_diagnosis_v1.json` | `HONEST_NEGATIVE_RESULT` (`VOI = UNCALIBRATED`; `56` independent families short of frozen V3 target) |

---

## Level 2 — High-Value V8 Expansion (Next Implementation Priorities)

Each item lists concrete prerequisites, architecture reuse, risks, and measurable acceptance criteria:

1. **Decoupled Lightweight Classic Wheel (`amde-v8-classic`)**
   - *Prerequisites:* major/minor packaging boundary keeping `amde-automl==7.1.1` backwards compatible.
   - *Architecture:* move `lightgbm`, `xgboost`, `catboost`, `pandas`, `matplotlib` into optional extras (`[gbdt]`, `[viz]`, `[v7-compat]`); retain `numpy`, `scipy`, `scikit-learn`, `psutil` as core.
   - *Expected outcome:* `pip install amde-v8-classic` installs in seconds with zero C++ GBDT wheels and dramatically smaller attack surface (removes `lightgbm` `CVE-2026-92786` from Classic default installs).
   - *Acceptance:* clean venv install on Linux/Windows/macOS Py3.10–3.14; cold CLI `< 150 ms`; full `AdaptiveDiscoveryEngine` Classic suite passing.
   - *Risks:* downstream callers assuming `import lightgbm` without extras.

2. **AIM V3 Non-OpenML Independent Corpus Expansion (`>= +56` families)**
   - *Prerequisites:* verified license + generating-family independence checks (no synthetic, no duplicate root, no V1/V2 overlap).
   - *Architecture:* curate directly from UCI ML Repository, Zenodo, and Dryad (CC-BY/CC0); record dataset SHA-256, SPDX/license terms, and schema provenance in immutable V3 manifest before running.
   - *Expected outcome:* close the `56`-family shortfall (`37` new `CAL` + `104` untouched `HOLDOUT`), then execute pre-registered comparison (`1`-feat `log_n` LogReg vs Beta-Binomial prevalence baseline).
   - *Acceptance:* Brier/ECE with binomial CI half-width `<= ±0.096` (target `±0.05` requires `385` untouched holdouts); negative results preserved untouched.
   - *Risks:* hidden sibling datasets across portals; manual provenance verification required.

3. **Labeled Natural-Image / Speech Task Accuracy & Quantization Qualification for FULL**
   - *Prerequisites:* license-verified evaluation subsets (e.g., Imagenette/CIFAR-like natural images, LibriSpeech-clean test subset) with checksums.
   - *Architecture:* evaluate `MobileNetV3-Small`, `ResNet-18`, `ViT-B/16`, `all-MiniLM-L6-v2`, `wav2vec2-base-960h` FP32 vs INT8 dynamic quantization on CPU through canonical `AdaptiveDiscoveryEngine.discover_multimodal(...)`.
   - *Expected outcome:* task accuracy / WER / latency / RSS Pareto curves enabling honest promotion of eligible FULL providers from `INTEGRATION_TESTED` → `QUALIFIED`.
   - *Acceptance:* `<= 1%` accuracy/WER degradation for quantized mode with reproducible seed/checksum artifacts.
   - *Risks:* ImageNet domain shift; CPU download/runtime cost in CI (keep outside default CI).

4. **Shared-Runner CI Flake Hardening & Cryptographic Artifact Signing**
   - *Prerequisites:* keep production regression gates intact.
   - *Architecture:* stabilize `tests/aim_ultra/test_v7_5_foundation.py::test_v75_vertical_slices_use_canonical_wal_with_jsonl_parity` (median-of-N timing or deterministic mocked latency in test only); add Sigstore/cosign signing for release wheels & manifests.
   - *Acceptance:* zero spurious Windows runner jitter failures; signed release verification CLI command.

5. **Real Neural Providers for `video`, `graph`, `spatial_3d`, and `spatiotemporal_4d` + Native `ResourceControllerV2` Enforcement**
   - *Prerequisites:* optional dependency packs (`[full-video]`, `[full-gnn]`, `[full-3d]`), container cgroup v2 delegation or Windows Job Object memory caps.
   - *Architecture:* plug into existing `ModalityProvider` SDK + `NDTensorContract` (strict `AxisRole` preservation, no silent `.reshape(B, -1)`, causal future masking).
   - *Acceptance:* end-to-end labeled task benchmark + truthful `memory_limit_enforced: true` ONLY on verified kernel-enforced paths.

---

## Level 3 — Long-Term Frontier (Requires Additional Data, Compute, or External Collaboration)

| Frontier Direction | Prerequisites | Key Risk | Measurable Gate |
|---|---|---|---|
| **Large-scale meta-learning & Bayesian/multi-fidelity warm-starting across heterogeneous families** | `>= 385` strictly independent verified dataset families + standardized cost-normalized experiment ledger | Positive/negative transfer asymmetry (`banknote`/`elevators` pattern) | Beats cold-start `AdaptiveDiscoveryEngine` + random/TPE under matched compute budgets with Holm-Bonferroni (`n >= 12` families/domain) |
| **Neuro-symbolic hypothesis & algorithmic discovery (bounded search + formal verifier)** | Proven sound rewrite contracts (E-Graph IEEE-754 parity), human-in-the-loop approval for self-modification | Speculative proposals bypassing verification authority | Zero unsound rewrites; replay-verified win over baseline without leaking holdouts |
| **Distributed / multi-GPU & accelerator-aware execution backend** | Worker lease/checkpoint protocol, fault-tolerant `WalEventLedger` coordination, GPU test cluster | Network partitions, non-deterministic reduction drift | Bitwise/tolerance parity vs single-node replay + sublinear scaling curve |
| **Continual/online learning & drift-triggered adaptation** | Calibrated `detect_distribution_shift` + rollback snapshots + forgetting audits | Catastrophic forgetting & feedback-loop contamination | Bounded regret across non-stationary stream benchmarks with zero unverified auto-promotion |
| **Cross-domain scientific discovery & federated evaluation** | Causal identifiability assumptions, privacy threat model, institutional data partnerships | Spurious correlation mislabeled as causality | Explicit DAG/backdoor verification + differential-privacy accounting where applicable |
| **Scientific foundation models & unified multimodal representation pretraining** | Large curated multi-modal scientific corpora + dedicated accelerator budget | High compute cost, opaque licensing, hallucinated hypotheses | Outperforms specialized classical/pretrained baselines on untouched scientific holdouts |
