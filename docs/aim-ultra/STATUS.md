# AIM ULTRA — Authoritative Platform Status

**Updated:** 2026-12-24 (UTC+07:00)  
**Branch:** `amde/v7.5-foundation` (AMDE V7.5 -> V8 / AIM ULTRA)  
**Prior Verified Base:** `be88eff15b4054d903270c3fa4e30d0840b0c079`  
**Release Gate Status:** **`AIM_ULTRA_GO=YES`** (`QUAL003_VERIFIED=YES`, `QUAL003_EXTERNAL_OPERATOR_RECEIPT=VALID`; GitHub GA tag `aim-ultra-ga-20261224`, `make_latest=false`; `v7.1.1` remains Latest stable; PyPI not published; separate V7.5 greenfield workstream untouched)  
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

## 4. Measured Performance & Footprint Improvements (Windows Py 3.12.10, `63b2a27`)

| Metric | Before (`be88eff`) | After (`63b2a27`) | Delta |
|---|---:|---:|---:|
| `cli_import` median | `3,662.79 ms` (`122.96 MiB` RSS) | **`382.01 ms` (`27.07 MiB` RSS)** | **9.59x faster, -78.0% RSS** |
| `cli_help_startup` median | `3,428.27 ms` (`123.07 MiB` RSS) | **`385.73 ms` (`27.12 MiB` RSS)** | **8.89x faster, -78.0% RSS** |
| `core_import` median | `240.64 ms` (`21.85 MiB` RSS) | **`242.39 ms` (`21.84 MiB` RSS)** | parity (zero heavy ML imports) |
| `HybridSemanticMemoryIndex` (`500` docs, `30` queries) | `41.24 ms` (`p95 50.60 ms`) | **`5.22 ms` (`p95 9.73 ms`)** | **7.90x faster** (bit-identical top-5) |
| `WalEventLedger` (`200` events, `synchronous=FULL`) | — | **`357.21 ms` append, `11.37 ms` verify** | `valid=True` (`1.79 ms/event`) |
| `UnifiedDiscoveryEngine` (`seed=42, max_evals=5`) | `3,941.38 ms` (`0.764153`, `5/5`) | `4,422.9 ms` (`0.764153`, `5/5`) | parity (`peak_rss=131.35 MiB`) |
| Core deps (`pyproject.toml`) | `9` | `9` | `0` SLM/GPU deps |
| Pure wheel (`amde_automl-7.1.1-py3-none-any.whl`) | — | **`1,080,148 B`** (`BAD=[]`, `psutil`-only OK) | `twine --strict PASS` |
| Native Win wheel (`cp314-win_amd64.whl`) | — | **`1,106,260 B`** (SHA-256 `77a9a80d...`) | `twine --strict PASS` |

## 5. Qualification Closure (2026-12-24)

- **`QUAL-003` (`Q-10`):** **`QUAL003_HOST_REPLAY_VERIFIED=YES`**, **`QUAL003_VERIFIED=YES`**, **`QUAL003_EXTERNAL_OPERATOR_RECEIPT=VALID`**, **`AIM_ULTRA_GO=YES`**.
  - External independent operator receipt (`docs/aim-ultra/QUAL003_EXTERNAL_RECEIPT.json`, preserved byte-for-byte via `docs/aim-ultra/.gitattributes`): SHA-256 `b094f1472313d324c748ef823f0671d7dd8a4453a48fe47986f5b39d84042a0e`, replay package `42ad1edc4a466c156124bb1ffe254ac002c9d32a6cd14a2accddab1d76bc3eb5`, host `Windows-10-10.0.19045-SP0` / Python `3.14.5`, timestamp `2026-12-24T14:30:41Z`, `commit_sha=05d790aecfe5a555b72823e226255928cacfa2fc`.
  - Official validator (`--mode external-operator`): exit `0`, `valid=true`, `error_count=0`, `errors=[]`, `execution_kind="independent_external_operator"`, `clears_full_q10=true`. *(Note: validates contract compliance with the supplied independent-operator attestation; does not cryptographically authenticate the human operator.)*
- **CI & PR `#44` state:** Code anchor `1b0b03a` / pre-qualification HEAD `05d790a`: `58/58 PASS` (`AMDE CI` push `12/12` & PR `12/12`, `AIM ULTRA Foundation` push `8/8` & PR `8/8`, `Rust ACR` PR `16/16`, `QUAL-003` PR `1/1`, `Cloudflare Pages` PASS). PR `#44` remains OPEN & unmerged (mixed V7.5/AIM ULTRA scope). GitHub GA release tag: `aim-ultra-ga-20261224` (`make_latest=false`; preview `aim-ultra-preview-20261224` preserved). See [FINAL_GO_AND_GITHUB_RELEASE_REPORT.md](FINAL_GO_AND_GITHUB_RELEASE_REPORT.md).
- **Capability census:** `N=44` active (`43` verified incl. `QUAL-003`, `1` `EXPERIMENTAL` [`VCFE-003`]); no fabricated completion percentages reported.
