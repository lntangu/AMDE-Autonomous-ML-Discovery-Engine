# AIM ULTRA — Authoritative File Map

**Updated:** 2026-12-24 (UTC+07:00)  
**Branch:** `amde/v7.5-foundation` (AMDE V7.5 -> V8 / AIM ULTRA)

## Core Runtime (`src/amde/aim_ultra/`)

| Path | Responsibility | Authority / Notes |
|---|---|---|
| `contracts.py` | Versioned contracts, strict RFC 8259 JSON, SHA-256 helpers, path safety | `CORE-001` |
| `resource_v2.py` | Canonical `ResourceControllerV2`, 6-metric memory, non-pooled GPU budgets | `RES-002` |
| `resources.py` | Zero-own-state legacy delegating facade | `RES-001` (deprecated) |
| `ledger_wal.py` | Canonical SQLite WAL hash-chained event ledger (`synchronous=FULL`) | `EVD-002` |
| `evidence.py` | Legacy JSONL compatibility facade | `EVD-001` (deprecated) |
| `artifacts.py` | `ArtifactStore`, `ReplayManifest` | `EVD-002`, `QUAL-003` |
| `cas_cache.py` | Provenance-aware content-addressed cache (`BLIND_HOLDOUT` bypass) | `CAS-001` |
| `failure_atlas.py` | Negative-evidence SQLite store | `FA-001` |
| `isolation.py` | Subprocess sandbox (`shell=False`, scrubbed env, Win32 JobObject / POSIX rlimit, `drain_after_limit`) | `ISO-001` |
| `ir.py` | Typed AlgIR v2 23-op AST, canonicalizer, native/NumPy backend negotiation | `SUB-001`, `SUB-002`, `SUB-003` |
| `dse_engine.py` | Compositional Discovery Space Evolution (`TypedMotif`, Type 1-5 gate) | `DSE-001`, `SUB-004` |
| `challenger.py` | Diverse synthetic optimization challenger environments | `CHAL-001` |
| `world_model.py` | Advisory-only calibrated discovery world model | `WM-001` |
| `portfolio_tracks.py` | SG-NNE, CE-OCE, WS-CPS, Meta-Search, TTA tracks | `PORT-001..005` |
| `alg_portfolio.py` | 4-domain algorithm portfolio + ablation gates | `ALG-002` |
| `discovery_loop.py` | `UnifiedDiscoveryEngine` closed-loop orchestrator | `DISC-001` |
| `verification.py` | `IndependentVerificationAuthority` (pure-Python oracle, trust boundary) | `VER-001` |
| `experiments.py` | Preregistered experiment plans & `AllOutcomeLedger` | `EXP-001` |
| `data.py`, `corpus.py` | Leakage-safe splits, fingerprints, SPDX allowlist, 8/13-gram decontamination | `DATA-001`, `DATA-002` |
| `memory.py`, `archive.py` | `ContinualKnowledgeStore`, `ArchiveContract`, `QdParetoArchive` | `MEM-001` |
| `memory_index.py` | Vectorized BLAS holdout-safe hybrid lexical+vector+procedural index (`V8-MEM-SEMANTIC`) | Prototype |
| `strategic.py` | Bounded 6-role strategic reasoner (zero authority) | `STR-001` |
| `scheduler.py` | Priority + DAG scheduler over `ResourceControllerV2` | `SCH-001` |
| `cli.py` | Control-plane CLI with lazy heavy imports (`amde-ultra`, `aim-ultra`) | `UX-001` |
| `interfaces.py` | `ControlledSelfEvolutionController` (`SECS-001`) & shared contracts | `SECS-001` |
| `providers/{base,kaggle,connectors}.py` | Optional external providers (Kaggle, HF, OpenML, GitHub, MCP) | `KAG-001`, `EXT-001` |
| `vcfe_v3/*` | Causal fault engine v3 (HMAC OS-process IPC) | `VCFE-003` (`EXPERIMENTAL`) |
| `realworld_challenger.py`, `agent_exec.py`, `cps_kernels.py`, `observability.py` | Separate V8-only prototypes | Excluded from `N=44` |

## Provider-Neutral AMF (`src/amde/aim_ultra/amf/`)

| Path | Responsibility |
|---|---|
| `__init__.py` | Public AMF exports (zero eager `torch`, zero hardcoded SLMs) |
| `registry.py` | `ModelRegistry`, `ModelCard`, `LicensePolicy` |
| `lifecycle.py` | WAL-backed `ModelLifecycleController` FSM & rollback slots |
| `portfolio.py` | `ModelPortfolio` constraint-aware router |
| `runtime_adapter.py` | Advisory-only `AdvisoryModelAdapter` with binding verification & rollback |
| `benchmark.py` | `AMDEBenchmarkSuite` (`expanded_28` fixture retained verbatim for historical rescore SHA) |
| `optimization.py` | Generic pruning/quantization metrics & interaction-risk evaluator |
| `training.py` | Generic adaptation/checkpointing/safetensors contracts (`BASE_MODEL_CANDIDATES = ()`) |
| `ingestion.py` | Strict external artifact ingestion verification gate |

## Active Scripts (`scripts/aim_ultra/`)

- `verify_research_manifest.py` — dual-domain manifest verifier (cross-OS WSL `.git` read-only translation supported)
- `verify_v7_5_provenance.py` — strict dual-anchor V7.5 provenance verifier
- `validate_qual003_receipt.py` — strict `QUAL-003` receipt validator (`--mode host-replay` vs `--mode external-operator`)
- `rclone_safe_transfer.py` — atomic SHA-256-verified rclone helper (`copyto` + `hashsum`, `--immutable`, non-fatal timeout/OSError)
- `kaggle_train_pipeline.py` — generic optional `KAG-001` Kaggle packaging/preflight/smoke pipeline (default `"external-model-unspecified"`)
- `run_full_qualification.py` — repeated-trial benchmarks, security/integrity audit & 5-stage gate evaluator
- `probe_cgroup_v2.py`, `bench_wal_ledger.py`, `run_vcfe_v3_dev_iter*.py` — qualification & research utilities

## Deprecated SLM Research Archive (`research/slm_deprecated/`)

Marked `DEPRECATED_BY_PRODUCT_DECISION` and verified via `research/slm_deprecated/SHA256SUMS_DEPRECATED_SLM.txt`:
- `README.md`
- `SLM_TRAINING_AND_EVALUATION_REPORT.md`
- `scripts/prepare_slm_v4_bundle.py`
- `scripts/run_kaggle_qual001.py`
- `scripts/run_kaggle_qual001_v2.py`
- `scripts/run_kaggle_qual001_v3_int4.py`
- `tests/test_slm_v4_bundle.py`
- `tests/test_qual001_v3_woq.py`

## Protected / Frozen References (Do Not Alter)

- `SHA256SUMS.txt` (`aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986`)
- `manifests/v7.5/V7_5_PROVENANCE_DELTA.json` (`5` intentional deltas)
- `scripts/quota_ops/` (frozen vs `45374f6`)
- `docs/aim-ultra/{QUAL001_*,QUAL002_*,BENCHMARK_EVIDENCE_M6*,QUALIFICATION_REPORT*}` (immutable historical evidence)
- `docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json` (`42ad1edc4a466c156124bb1ffe254ac002c9d32a6cd14a2accddab1d76bc3eb5`) + `docs/aim-ultra/QUAL003_EXTERNAL_REPLAY_RUNBOOK.md`
- `docs/aim-ultra/FINAL_GO_AND_GITHUB_RELEASE_REPORT.md` — authoritative GitHub publication, CI, `QUAL-003` cloud receipt & blocker summary
- `docs/quota-ops/ENGINEERING_LEDGER.json`
