# AIM ULTRA — Authoritative Platform Status

**Updated:** 2026-12-24 (UTC+07:00)  
**Branch:** `amde/v7.5-foundation` (AMDE V7.5 -> V8 / AIM ULTRA)  
**Prior Verified Base:** `be88eff15b4054d903270c3fa4e30d0840b0c079`  
**Release Gate Status:** **`SOFTWARE_READY / RELEASE_BLOCKED_EXTERNAL`** (`NO_GO` for public release; awaiting external `QUAL-003 / Q-10` replay, release-version/CI pin reconciliation, and explicit owner approval)  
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

## 5. Active Blockers

- **`QUAL-003` (`Q-10`):** Cloud-VM host replay **PASS** (`51562389605`, receipt `c060f06e...`, `VERIFIED_MATCH`, `clears_full_q10=false`), but independent **third-party human operator attestation** remains **`BLOCKED_EXTERNAL`**.
- **Publication gate (Draft PR `#44` open):** `amde/v7.5-foundation` (`b8c7433`) passes `AIM ULTRA Foundation` `8/8` (`51562389564`), while PR merge-commit CI (`51562401105`) exposes a real dual-manifest reconciliation conflict against `origin/release-amde-automl` (`1c7b138`, `SHA256SUMS.txt` `808a3e84...` `1,278` entries vs `v7.1.1` `aedc09d1...` `1,274` entries + `README.md` hash). Release version/CI pins, branch protection, and owner sign-off also remain pending — see [FINAL_GO_AND_GITHUB_RELEASE_REPORT.md](FINAL_GO_AND_GITHUB_RELEASE_REPORT.md).
- **Capability census:** `N=44` active (`42` verified, `1` `EXPERIMENTAL` [`VCFE-003`], `1` `BLOCKED` [`QUAL-003`]); no fabricated completion percentages reported.
