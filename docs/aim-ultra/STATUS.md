# AIM ULTRA — Authoritative Platform Status

**Updated:** 2026-12-24 (UTC+07:00)  
**Branch:** `amde/v7.5-foundation` (AMDE V7.5 -> V8 / AIM ULTRA)  
**Prior Verified Base:** `be88eff15b4054d903270c3fa4e30d0840b0c079`  
**Release Gate Status:** **`INTERNAL_RESEARCH_CANDIDATE` / `NO_GO`** (awaiting external `QUAL-003 / Q-10` replay and explicit owner approval)  
**Dedicated SLM Status:** **`DEPRECATED_BY_PRODUCT_DECISION`** (`ADR-2026-12-24: Remove dedicated SLM from AIM ULTRA product scope.`)

## 1. Protected Baselines & Invariants

- Tag `v7.1.1`: object `4ea46e661f33b83a02b93173a3447ea8b40d80e6` -> commit `7b033ec7e48f44dcb48f5de8e227ae3a91621c46` (untouched)
- Root `SHA256SUMS.txt`: byte-identical **`aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986`** (`1,269/1,274` unchanged + `5` intentional V7.5 deltas verified by `scripts/aim_ultra/verify_v7_5_provenance.py`)
- `aim-ultra/m6-final-qualification`: `350a08b53ddae4250a92d8a85852ce9d60ed340d` (untouched)
- `scripts/quota_ops/`: `0` diffs vs frozen `45374f6`
- `amde.v6`: retained intact (`24` active external callers)
- Canonical authorities intact: `WalEventLedger` (`EVD-002`), `ResourceControllerV2` (`RES-002`), `IndependentVerificationAuthority` (`VER-001`)

## 2. Scope Summary (Dedicated SLM Removed; Provider-Neutral Platform Intact)

- **Removed from active product/scripts/tests & isolated in `research/slm_deprecated/`** (verified via `SHA256SUMS_DEPRECATED_SLM.txt`):
  - `prepare_slm_v4_bundle.py`, `run_kaggle_qual001.py`, `run_kaggle_qual001_v2.py`, `run_kaggle_qual001_v3_int4.py`, `test_slm_v4_bundle.py`, `test_qual001_v3_woq.py`, `SLM_TRAINING_AND_EVALUATION_REPORT.md`
- **Hardcoded SLM defaults cleared:** `BASE_MODEL_CANDIDATES = ()` in `src/amde/aim_ultra/amf/training.py`; default `base_model_id = "external-model-unspecified"` in `scripts/aim_ultra/kaggle_train_pipeline.py`.
- **Generic AMF preserved:** `ModelRegistry`, `ModelLifecycleController`, `ModelPortfolio`, `AdvisoryModelAdapter` (`runtime_adapter.py`), `AMDEBenchmarkSuite` (`expanded_28` fixture preserved verbatim for historical `QUAL001` rescore SHA), `OptimizationLab`, zero-pickle `safetensors` contracts, lazy imports.
- **Core independence verified:** Operates offline with LLM disabled, agents disabled, GPU unavailable, network blocked, zero model weights, and zero `torch`/`transformers`/`peft`/`bitsandbytes`/`safetensors` core dependencies (`9` core deps unchanged).
- **Historical evidence preserved:** `QUAL001_*`, `QUAL002_*`, `BENCHMARK_EVIDENCE_M6*`, `QUALIFICATION_REPORT*`, `docs/quota-ops/ENGINEERING_LEDGER.json`, WSL2 ext4 research directories, and Drive backup remain intact. R9 training is permanently cancelled.

## 3. Defects Resolved in This Cycle

1. **`scripts/aim_ultra/rclone_safe_transfer.py`:** Fixed all 4 prior audit `MINOR` items (non-fatal `TimeoutExpired`/`OSError` catch, leading-`-`/traversal/control validation + `--` separator, `--immutable` default preventing silent overwrite, strict 64-hex `re.fullmatch`).
2. **`scripts/aim_ultra/verify_research_manifest.py`:** Added safe, read-only cross-OS Windows `.git` worktree pointer translation (`gitdir: C:/...` -> `/mnt/c/...`) for WSL2/POSIX without modifying `.git`.
3. **`tests/aim_ultra/test_research_manifest.py`:** Reconciled live test with dual-anchor `verify_v7_5_provenance.py` while explicitly asserting strict `verify_research_manifest(verify_release_entries=True)` still catches all 5 modified V7.5 release files (zero weakening).

## 4. Measured Performance & Footprint Improvements (Windows Py 3.12.10)

| Metric | Before (`be88eff`) | After (SLM Removed + Opt) | Delta |
|---|---:|---:|---:|
| `cli_import` median | `3,662.79 ms` (`122.96 MiB` RSS) | **`388.15 ms` (`27.31 MiB` RSS)** | **9.44x faster, -77.8% RSS** |
| `cli_help_startup` median | `3,428.27 ms` (`123.07 MiB` RSS) | **`389.27 ms` (`27.06 MiB` RSS)** | **8.81x faster, -78.0% RSS** |
| `core_import` median | `240.64 ms` (`21.85 MiB` RSS) | **`238.54 ms` (`21.74 MiB` RSS)** | parity (zero heavy ML imports) |
| `HybridSemanticMemoryIndex` (`500` docs, `30` queries) | `41.24 ms` (`p95 50.60 ms`) | **`8.05 ms` (`p95 11.87 ms`)** | **5.12x faster** (bit-identical top-5) |
| `UnifiedDiscoveryEngine` (`seed=42, max_evals=5`) | `3,941.38 ms` (`0.764153`, `5/5`) | `4,042.20 ms` (`0.764153`, `5/5`) | parity |
| Core deps (`pyproject.toml`) | `9` | `9` | `0` SLM/GPU deps |
| Wheel (`amde_automl-7.1.1-py3-none-any.whl`) | — | **`1,080,552 B`** (`282` entries, `0` SLM/weight hits) | `twine --strict PASS` |

## 5. Active Blockers

- **`QUAL-003` (`Q-10`):** `BLOCKED_EXTERNAL` (independent external host/operator replay pending).
- **Publication gate:** Owner has not authorized push/merge/tag/publish; `origin/release-amde-automl` (`1c7b138`) still precedes PR `#43` branding and V7.5/AIM ULTRA commits.
- **Capability census:** `N=44` active (`42` verified, `1` `EXPERIMENTAL` [`VCFE-003`], `1` `BLOCKED` [`QUAL-003`]); no fabricated completion percentages reported.
