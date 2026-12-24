# AIM ULTRA — Next Concrete Actions

**Updated:** 2026-12-24 (UTC+07:00)  
**Release Gate:** `SOFTWARE_READY / RELEASE_BLOCKED_EXTERNAL` (`NO_GO` pending external `QUAL-003` + CI pin/version update + owner approval)

## 1. External Gate Required for `RELEASE_GO`

- **`QUAL-003` (`Q-10`) — Independent External Host/Operator Replay (`BLOCKED_EXTERNAL`):**
  1. On a separate host / OS user outside the authoring environment, verify `docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json` and run an independent replay + hash verification.
  2. Ingest the signed external evidence receipt without modifying historical evidence files.
  3. Re-run `scripts/aim_ultra/verify_v7_5_provenance.py --json` and the release candidate gate.

## 2. Repository Consolidation (Requires Explicit Owner Authorization)

- Default remote branch `origin/release-amde-automl` (`1c7b138`) does not yet contain PR `#43` branding emblem (`assets/branding/amde-symbol.png`) or the `amde/v7.5-foundation` AIM ULTRA changes.
- Only after `QUAL-003` passes and the owner authorizes push/merge/tag/publish:
  1. Prepare clean PR / integration commit on top of the approved base branch (never force-push protected refs or `v7.1.1`).
  2. Publish PyPI / GitHub release from CI only after `RELEASE_GO`.

## 3. Do NOT Do

- **Do NOT** resume R9 Kaggle SLM training or re-introduce hardcoded dedicated SLMs into `src/amde/aim_ultra/`.
- **Do NOT** modify root `SHA256SUMS.txt` (`aedc09d1...`), tag `v7.1.1`, `aim-ultra/m6-final-qualification`, or frozen `scripts/quota_ops/`.
- **Do NOT** remove `amde.v6` (`24` active callers) or immutable historical evidence files (`QUAL001_*`, `QUAL002_*`, `BENCHMARK_EVIDENCE_M6*`).
