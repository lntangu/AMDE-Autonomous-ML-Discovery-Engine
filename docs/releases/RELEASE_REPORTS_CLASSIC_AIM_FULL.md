# AMDE V8.0.0rc1 — Three-Profile Private Release Reports

**Release scope:** Private Release Candidates only (`lntangu/amde-v8-foundation`, `isPrivate: true`). **NO public release, NO PyPI upload.**
**Source code revision:** single coherent repository, version `8.0.0rc1` (native Rust core source `v7.5.1` @ `37b0eb8`, dist/ABI tag `amde_v75_core-7.5.0a1` `cp310-abi3` retained for ABI compatibility).
**Final CI run URL, merged commit SHA, tag SHAs, and wheel SHA-256s:** recorded in `evidence/v8_rc_acceptance_matrix.json` after PR #2 completes 3-OS CI.

## 1. AMDE Classic (`amde-v8-classic == 8.0.0rc1`)
- **Decision:** **`GO_WITH_LIMITATIONS` (Private RC)**
- **Dependencies:** `amde-v8-foundation[classic]==8.0.0rc1` (`numpy>=1.24`, `scikit-learn>=1.3`; optional `amde-v75-core`). **Zero AIM, LLM, SciPy, or GPU dependency.**
- **Capabilities:** `ClassicAutoMLPipeline` (`PR-003`/`PR-004`/`PR-013`), `DiscoveryPipeline` with shadow-mode `RegimeAwareOptimizerRouter` telemetry, `NDTensorContract` & streaming Welford reducer, `kaggle_readiness`, 3 `VALIDATED` Domain Packs, zero-heavy-ML CLI (`amde`, `amde-v8`, `amde-v75`).
- **Benchmarks (Phases AB–AE):** 35 unique dataset families; `norm_mom_rms` beat `sgd_tuned` 25/27 and `adam_tuned` 20/27; `RegimeAwareOptimizerRouter` achieved `0.00087` LODO mean regret (`0.00103` blind `AB→AC`), `0.1177 ms` routing latency; `norm_mom_rms` beat noisy `L-BFGS-B` 8/10 in mini-batch Regime B.
- **Limitations:** `L-BFGS-B` requires optional `[optimize]` (`scipy`); shadow routing in `DiscoveryPipeline` is observational only; `memory_limit_enforced: false`; no neural modalities; no production field logs.

## 2. AMDE AIM (`amde-v8-aim == 8.0.0rc1`)
- **Decision:** **`GO_WITH_LIMITATIONS` (Private RC)**
- **Dependencies:** `amde-v8-foundation[aim]==8.0.0rc1` (`numpy>=1.24`, `scikit-learn>=1.3`; optional `amde-v75-core`). Zero LLM or GPU dependency.
- **Capabilities:** `WorldModelEngine` (canonical `WalEventLedger`), `ScientificDiscoveryEngine` (Slice 3), `AlgorithmDiscoveryEngine` (Slice 2), `ResearchIntelligence`, `ValueOfInformationEngine`, `ControlledSelfEvolution` (proposal-only, fail-closed), `FailureFrontierStore`, `KnowledgeAtlas`, read-only `AimUltraGaAdapter` (`8122a33`).
- **Key Evidence:** `10/10` AGKTI probes PASS (incl. `PR-029`), `18/18` 0-ULP Python/Rust parity, `meta_voi` beat `lowest_cost`/`random_200`/`no_pilot` on `6/6` cells across `3` independent candidate pools.
- **Limitations:** **VOI calibration remains `INSUFFICIENT_EVIDENCE_UNCALIBRATED`** (`n~104` clusters needed for `ΔBrier=0.05`); World Model empirical predictions remain uncalibrated; no autonomous self-modification.

## 3. AMDE FULL (`amde-v8-full == 8.0.0rc1`)
- **Decision:** **`GO_WITH_LIMITATIONS` (Private RC — NOT full multimodal GA)**
- **Dependencies:** `amde-v8-foundation[full]==8.0.0rc1` (`numpy>=1.24`, `scikit-learn>=1.3`, `scipy>=1.10`, `psutil>=5.9`; optional `amde-v75-core`). Zero LLM or GPU dependency.
- **Capabilities:** Unified Classic + AIM + optional SciPy `L-BFGS-B` provider + `NDTensorContract` (10 modalities) + `FailureFrontierStore` + `kaggle_readiness` + 3 `VALIDATED` Domain Packs + unified CLI.
- **Limitations:** Video/audio/image/text/3D/4D *neural understanding models*, causal discovery, multi-GPU/distributed execution, and production field-log validation remain explicitly **`DEFERRED`**. Domain Packs remain **`VALIDATED`** (not `QUALIFIED`).

## Immutable Baselines Preserved
- `AMDE_V75_FOUNDATION`: `v7.5.0-foundation-freeze` (`980b7d56767ee24c6c7190b6ef0b4a6e98805e7b`), `v7.5.1` (`37b0eb81465aa78a4232ce1b0615f2440d1a071c`).
- `AMDE_AGKTI_WORKSPACE`: `c90abbb8b4ee5bcd8562746301da4b68d3d3a568` (`agkti-eng-pkg/1.1.0`, `af4897f3...`).
- `AIM ULTRA GA`: `aim-ultra-ga-20261224` (`8122a33`).
- Protected upstream: `05cda2582ca30300db63b6abd3bb2dc3739e3219`.
