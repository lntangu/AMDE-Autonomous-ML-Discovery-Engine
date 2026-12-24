# AIM ULTRA — Next Concrete Actions

**Updated:** 2026-12-24 (UTC+07:00)  
**Release Gate:** `SOFTWARE_READY / RELEASE_BLOCKED_EXTERNAL` (`NO_GO` pending external `QUAL-003` + CI pin/version update + owner approval)

## 1. External Gate Required for `RELEASE_GO`

- **`QUAL-003` (`Q-10`) — Independent External Host/Operator Replay (`BLOCKED_EXTERNAL`):**
  1. On a separate host / OS user outside the authoring environment, verify `docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json` and run an independent replay + hash verification.
  2. Ingest the signed external evidence receipt without modifying historical evidence files.
  3. Re-run `scripts/aim_ultra/verify_v7_5_provenance.py --json` and the release candidate gate.

## 2. Repository Consolidation (All Engineering Blockers Closed; Awaiting `Q-10` & Final Approval)

- Draft PR `#44` (`amde/v7.5-foundation` -> `release-amde-automl`) is `MERGEABLE`; verified commit `1b0b03a` passes `AMDE CI` `12/12` (push & PR merge), `AIM ULTRA Foundation` `8/8` (push & PR merge), `QUAL-003` PR `1/1`, `Cloudflare Pages`, and `Rust ACR` `11/16` (`0` fail, 5 `macos-latest` queued). GitHub Rulesets `30416979` & `30416981` are active.
- Only remaining actions before merging PR `#44` and creating the GitHub Release:
  1. Execute [QUAL003_EXTERNAL_OPERATOR_PACKET.md](QUAL003_EXTERNAL_OPERATOR_PACKET.md) with an independent third-party human operator and validate via `python3 scripts/aim_ultra/validate_qual003_receipt.py --receipt <file> --mode external-operator` (`valid=true, error_count=0, clears_full_q10=true`).
  2. Confirm `AMDE V7 Rust & CUDA-Free ACR CI` (`macos-latest` cells) completes cleanly.
  3. Decide final GitHub release tag (`v7.5.x`), mark PR `#44` ready, merge (never force-push protected refs or `v7.1.1`), and publish GitHub Release only (PyPI remains opt-in `publish_to_pypi: false`).

## 3. Do NOT Do

- **Do NOT** resume R9 Kaggle SLM training or re-introduce hardcoded dedicated SLMs into `src/amde/aim_ultra/`.
- **Do NOT** modify root `SHA256SUMS.txt` (`aedc09d1...`), tag `v7.1.1`, `aim-ultra/m6-final-qualification`, or frozen `scripts/quota_ops/`.
- **Do NOT** remove `amde.v6` (`24` active callers) or immutable historical evidence files (`QUAL001_*`, `QUAL002_*`, `BENCHMARK_EVIDENCE_M6*`).
