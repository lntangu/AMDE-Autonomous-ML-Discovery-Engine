# AIM ULTRA — External Qualification & Continuation Handoff

**Updated:** 2026-12-24 (UTC+07:00)  
**Branch:** `amde/v7.5-foundation`  
**Release State:** `SOFTWARE_READY / RELEASE_BLOCKED_EXTERNAL` (`NO_GO` for public release)  
**Dedicated SLM State:** `DEPRECATED_BY_PRODUCT_DECISION` (`ADR-2026-12-24`)

## What Is Complete Locally

1. Dedicated SLM permanently removed from active source, scripts, tests, and packaging; isolated under `research/slm_deprecated/` with `SHA256SUMS_DEPRECATED_SLM.txt` (`8` entries).
2. Generic provider-neutral AMF (`ModelRegistry`, `ModelLifecycleController`, `ModelPortfolio`, `AdvisoryModelAdapter`, `AMDEBenchmarkSuite`, `OptimizationLab`, zero-pickle `safetensors` contracts) preserved intact with zero hardcoded SLM defaults (`BASE_MODEL_CANDIDATES = ()`).
3. Core AIM ULTRA operates offline with zero LLM, zero agents, zero GPU, zero model weights, zero network access, and zero `torch`/`transformers`/`peft`/`bitsandbytes`/`safetensors` core dependencies.
4. `rclone_safe_transfer.py` hardened (all 4 prior `MINOR` items closed).
5. `verify_research_manifest.py` supports read-only cross-OS Windows `.git` worktree pointer translation on WSL2/POSIX; `test_research_manifest.py` verifies `verify_v7_5_provenance` AND strict V7.1.1 delta detection.
6. Profiled optimizations verified: `cli_import` **9.44x faster** (`3,662.79 -> 388.15 ms`, RSS `122.96 -> 27.31 MiB`), `HybridSemanticMemoryIndex` **5.12x faster** (`41.24 -> 8.05 ms` median, bit-identical top-5).
7. Clean wheel (`1,080,552 B`) & sdist (`1,021,675 B`) contain zero SLM/weight blobs, pass `twine check --strict`, and pass isolated import + CLI `--help` smoke.

## Remaining External Blocker for `RELEASE_GO`

- **`QUAL-003` (`Q-10`) — Independent External Host/Operator Replay (`BLOCKED_EXTERNAL`):**
  - Execute `docs/aim-ultra/QUAL003_EXTERNAL_REPLAY_RUNBOOK.md` against `docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json` (SHA-256 `42ad1edc4a466c156124bb1ffe254ac002c9d32a6cd14a2accddab1d76bc3eb5`) on an independent host/OS user outside the authoring machine.
  - Record signed replay receipt & verify SHA-256 chain parity.
- **Explicit Owner Approval Required** before pushing, merging into `origin/release-amde-automl`, bumping `pyproject.toml` version (`7.1.1`), tagging, or publishing to PyPI / GitHub Releases.

## Preserved Assets (Do Not Delete)

- Tag `v7.1.1` (`4ea46e66` -> `7b033ec7`), root `SHA256SUMS.txt` (`aedc09d1...`), `aim-ultra/m6-final-qualification` (`350a08b`), frozen `scripts/quota_ops/` (`45374f6`), `.venv-aim-ultra/`, `Microsoft/`, and immutable historical evidence under `docs/aim-ultra/`.
- WSL2 ext4 preserved SLM research: `/home/lnta/aim_ultra_kaggle/{qual001_v1,qual001_v2,qual001_v3,inspect_f35daae924,r8_drive_audit,slm_v4_bundle}` (`838 GiB` ext4 free; `C:` has `11.98 GiB` free).
- Remote Drive backup: `gdrive:AIM_ULTRA/SLM/bundles/be88eff15b40`.
