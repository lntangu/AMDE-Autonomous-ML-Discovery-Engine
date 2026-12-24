# AIM ULTRA — Authoritative Architectural Decision Records (ADR)

## ADR-2026-12-24: Remove dedicated SLM from AIM ULTRA product scope.

`ADR: Remove dedicated SLM from AIM ULTRA product scope.`

**Status:** `ACCEPTED`  
**Date:** 2026-12-24 (UTC+07:00)  
**Product Marker:** `DEPRECATED_BY_PRODUCT_DECISION`

### Context & Rationale

AIM ULTRA's primary engineering value derives from its neuro-symbolic discovery substrate (`AlgIR v2`, E-Graph equality saturation, Rust/PyO3 native bridge), deterministic verification kernel (`IndependentVerificationAuthority`), durable hash-chained ledger (`WalEventLedger`), centralized resource governance (`ResourceControllerV2`), compositional DSE/Challenger/World-Model/Portfolio tracks, and reproducible scientific experimentation — not from carrying, training, or deploying a dedicated internally trained Small Language Model (SLM).

Carrying dedicated SLM training/bundling (`Qwen3-1.7B` / `Qwen2.5-Coder` Kaggle R8/R9 LoRA SFT & WOQ pipelines) created unnecessary compute quota drain, operational fragility (e.g., R8 crash on file-to-file `rclone check`), heavy runtime/model-weight assumptions, and release-gate coupling without strengthening core AutoML or discovery correctness.

### What Was Removed From Active Product Runtime & Packaging

1. Isolated dedicated-SLM scripts and tests out of active `scripts/aim_ultra/` and `tests/aim_ultra/` into `research/slm_deprecated/` (via `git mv`):
   - `prepare_slm_v4_bundle.py`
   - `run_kaggle_qual001.py`
   - `run_kaggle_qual001_v2.py`
   - `run_kaggle_qual001_v3_int4.py`
   - `test_slm_v4_bundle.py`
   - `test_qual001_v3_woq.py`
   - `SLM_TRAINING_AND_EVALUATION_REPORT.md`
2. Cleared the hardcoded dedicated-SLM entries (`SmolLM2-*`, `Qwen2.5-Coder-*`) from default `BASE_MODEL_CANDIDATES` in `src/amde/aim_ultra/amf/training.py` (`BASE_MODEL_CANDIDATES = ()`), keeping `recommend_base_models(..., candidates=...)` strictly caller-supplied and provider-neutral.
3. Replaced the hardcoded `Qwen2.5-Coder-0.5B-Instruct` default in `scripts/aim_ultra/kaggle_train_pipeline.py` with `"external-model-unspecified"`.
4. Added strict acceptance tests in `tests/aim_ultra/test_slm_removal_and_core_independence.py` verifying zero active imports of deprecated SLM scripts, zero mandatory `torch`/`transformers`/`peft`/`bitsandbytes`/`safetensors` core dependencies, zero tracked model weights, and offline operation with LLM/agents/GPU/network disabled.
5. R9 Kaggle training is permanently cancelled (never resumed).

### What Remains Active in Generic AMF (Provider-Neutral)

AMF (`src/amde/aim_ultra/amf/`) remains a first-class, CPU-first, optional-external-provider subsystem:
- `ModelRegistry`, `ModelCard`, `LicensePolicy` (zero fabricated SHA-256 digests)
- `ModelLifecycleController` (WAL-backed FSM + rollback slots)
- `ModelPortfolio` (constraint-aware routing)
- `AdvisoryModelAdapter` (`runtime_adapter.py`, non-verifier advisory-only wrapper for any optional external predictor)
- `AMDEBenchmarkSuite` (task-specific evaluation harness; `expanded_28` task fixture preserved verbatim so historical `QUAL001` `suite_sha256=e2ceea45...` stays reproducible)
- `OptimizationLab` & generic adaptation/pruning/quantization/checkpoint-verification contracts (`safetensors` only, zero pickle, lazy imports)

### What Was Preserved as Historical Research

- All isolated SLM scripts/tests/report under `research/slm_deprecated/` with `README.md` (`DEPRECATED_BY_PRODUCT_DECISION`) and `SHA256SUMS_DEPRECATED_SLM.txt`
- Immutable historical evidence JSONs in `docs/aim-ultra/` (`QUAL001_*`, `QUAL002_*`, `BENCHMARK_EVIDENCE_M6*`, `QUALIFICATION_REPORT*`) and `docs/quota-ops/ENGINEERING_LEDGER.json`
- WSL2 ext4 research directories (`/home/lnta/aim_ultra_kaggle/{qual001_v1,qual001_v2,qual001_v3,inspect_f35daae924,r8_drive_audit,slm_v4_bundle}`) and Drive backup (`gdrive:AIM_ULTRA/SLM/bundles/be88eff15b40`)

### Release Requirements Changed

- Dedicated SLM training/weights/R9 completion is **NO LONGER** a release requirement.
- `QUAL-001` / `MM-002` / `MM-003` historical Kaggle dual-T4 evidence remains preserved; dedicated SLM product claims are retired as `DEPRECATED_BY_PRODUCT_DECISION`.
- Generic security, integrity, `QUAL-002` (2 GiB cgroup v2), `KAG-001` (optional Kaggle provider contract), `EXT-001`, cross-platform test suites, and **`QUAL-003 / Q-10` (external independent host/operator replay)** remain mandatory.
- Release status remains **`INTERNAL_RESEARCH_CANDIDATE` / `NO_GO`** until `QUAL-003` passes externally and the owner authorizes publication.

### Measured Benchmark Impact (Windows `.venv-aim-ultra`, Py 3.12.10)

- `cli_import` (with lazy heavy imports in `cli.py`): `3,662.79 ms` (`122.96 MiB` RSS) -> **`388.15 ms` (`27.31 MiB` RSS)** (**9.44x faster, -77.8% RSS**)
- `cli_help_startup`: `3,428.27 ms` (`123.07 MiB` RSS) -> **`389.27 ms` (`27.06 MiB` RSS)** (**8.81x faster, -78.0% RSS**)
- `core_import`: `240.64 ms` (`21.85 MiB` RSS) -> **`238.54 ms` (`21.74 MiB` RSS)** (zero `torch`/`transformers`/`peft`/`bitsandbytes`/`safetensors`)
- `HybridSemanticMemoryIndex` (`500` docs, `30` queries, vectorized BLAS matvec + top-k serialization): `41.24 ms` (`p95 50.60 ms`) -> **`8.05 ms` (`p95 11.87 ms`)** (**5.12x faster**, bit-identical top-5 scores)
- `UnifiedDiscoveryEngine` (identical `seed=42, max_evals=5`): `3,941.38 ms` -> `4,042.20 ms` (parity; identical `best_verified_score=0.764153`, `5/5` verified)
- `pyproject.toml` core dependencies: `9` (unchanged; `0` SLM/torch/peft/bitsandbytes deps)

---

## Prior Preserved Architectural Decisions

- **V7.1.1 Protected Release Manifest:** Root `SHA256SUMS.txt` (`aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986`) remains byte-identical; V7.5 intentional deltas (`5` files) tracked strictly in `manifests/v7.5/V7_5_PROVENANCE_DELTA.json` and verified by `scripts/aim_ultra/verify_v7_5_provenance.py`.
- **Dual-Anchor Manifest Test Integrity:** `tests/aim_ultra/test_research_manifest.py` verifies `verify_v7_5_provenance()` passes AND simultaneously asserts strict `verify_research_manifest(verify_release_entries=True)` still flags exactly those 5 modified release files (zero weakening).
- **Retain `amde.v6`:** `24` active external callers verified across `aim_ultra`, `arena`, `preprocessing`, and `v7`; retained intact.
- **Canonical Authority Preservation:** `WalEventLedger` (`EVD-002`), `ResourceControllerV2` (`RES-002`), `IndependentVerificationAuthority` (`VER-001`), and `scripts/quota_ops/` (frozen at `45374f6`) remain unchanged in authority.
