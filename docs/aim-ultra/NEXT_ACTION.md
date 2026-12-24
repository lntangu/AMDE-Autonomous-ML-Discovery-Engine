# AIM ULTRA — Next Concrete Actions

**Updated:** 2026-12-24 (UTC+07:00)  
**Release Gate:** `SOFTWARE_READY / RELEASE_BLOCKED_EXTERNAL` (`NO_GO` pending external `QUAL-003` + CI pin/version update + owner approval)

## 1. External Gate Required for `RELEASE_GO`

- **`QUAL-003` (`Q-10`) — Independent External Host/Operator Replay (`BLOCKED_EXTERNAL`):**
  1. On a separate host / OS user outside the authoring environment, verify `docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json` and run an independent replay + hash verification.
  2. Ingest the signed external evidence receipt without modifying historical evidence files.
  3. Re-run `scripts/aim_ultra/verify_v7_5_provenance.py --json` and the release candidate gate.

## 2. Repository Consolidation (Draft PR `#44` Open; Merge/Tag/Release Pending Approval)

- Draft PR `#44` (`amde/v7.5-foundation` -> `release-amde-automl`) is open; `push` CI `51562389564` passed `8/8`.
- Before merging PR `#44`, reconcile the dual-manifest conflict exposed by `pull_request` merge-commit CI `51562401105` (`origin/release-amde-automl` `SHA256SUMS.txt` `808a3e84...`, `1,278` entries including `4` PR #37/#38 files + `README.md` hash vs `amde/v7.5-foundation`'s `v7.1.1` anchor `aedc09d1...`, `1,274` entries).
- Also reconcile `pyproject.toml` (`7.1.1`), `publish-pypi.yml` (`v6.*`), `release-candidate-gate.cjs` (`v7.1.1`), enable branch protection on `release-amde-automl`, and obtain explicit owner approval.
- Only after `QUAL-003` third-party `Q-10` passes and the owner authorizes merge/tag/publish:
  1. Merge PR `#44` cleanly (never force-push protected refs or `v7.1.1`).
  2. Tag and publish PyPI / GitHub release from CI only after `AIM_ULTRA_GO`.

## 3. Do NOT Do

- **Do NOT** resume R9 Kaggle SLM training or re-introduce hardcoded dedicated SLMs into `src/amde/aim_ultra/`.
- **Do NOT** modify root `SHA256SUMS.txt` (`aedc09d1...`), tag `v7.1.1`, `aim-ultra/m6-final-qualification`, or frozen `scripts/quota_ops/`.
- **Do NOT** remove `amde.v6` (`24` active callers) or immutable historical evidence files (`QUAL001_*`, `QUAL002_*`, `BENCHMARK_EVIDENCE_M6*`).
