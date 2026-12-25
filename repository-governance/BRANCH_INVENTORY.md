# AMDE V8 Pre-Governance Branch Inventory

- **Generated (UTC):** `2026-12-25T09:08:40Z`
- **Repository:** `lntangu/amde-v8-foundation` (private, default branch `main`)
- **Baseline `main` HEAD:** `74933fd25f64fddb0edff8623c5aa5cbb0abfd9d`
- **Open PRs:** `0`
- **Note:** Read-only remote ref `v75-frozen-readonly/main` (`980b7d56767ee24c6c7190b6ef0b4a6e98805e7b`) is local fetch-only provenance (`push=DISABLED_READ_ONLY_V75_FREEZE`).

| Branch | Classification | Local / Remote | HEAD SHA | Commit Date | Ahead/Behind `main` | Integrated PR | Deletion Safe? |
|---|---|---|---|---|---:|---:|---|
| `main` | `ACTIVE_DEVELOPMENT` | yes / yes | `74933fd25f64` | `2026-12-25T15:55:49+07:00` | 0/0 | — | NO |
| `phase-ae/regime-aware-router` | `INTEGRATED` | yes / yes | `fbbca20ffb06` | `2026-12-25T14:39:02+07:00` | 0/8 | PR #1 | YES |
| `release/v8.0.0-rc1-three-profile` | `RELEASE_HISTORY` | yes / yes | `4de8ee39293b` | `2026-12-25T15:34:55+07:00` | 0/4 | PR #2 | YES |
| `chore/v8-rc1-closeout` | `INTEGRATED` | yes / yes | `bf269728ee0a` | `2026-12-25T15:51:39+07:00` | 0/1 | PR #3 | YES |

## Detailed Disposition

### `main`
- **Exact HEAD:** `74933fd25f64fddb0edff8623c5aa5cbb0abfd9d`
- **Parents:** `22183207b6da69b47bd3dd03ffa891f30f4e7dc9`, `bf269728ee0a29b29a245b95cf572610eb028440`
- **Files changed vs base:** 0
- **Summary:** Integrated AMDE V8 product code, Phases AB-AE, v8.0.0rc1 three-profile release, PR #3 RC closeout.
- **Destination:** main (retained)
- **Preservation:** Live default branch + full Git bundle + version ZIPs
- **Deletion rationale:** Default permanent long-lived branch; never delete.

### `phase-ae/regime-aware-router`
- **Exact HEAD:** `fbbca20ffb060b52409a9fac10ca3ca341ba9e8f`
- **Parents:** `b19f7b030b4fcb49a744ae7a71a8f1048fe41742`
- **Files changed vs base:** 8
- **Summary:** RegimeAwareOptimizerRouter, optional lazy L-BFGS-B provider, Regime A/B/C benchmarks, 3-pool VOI pilot audit, SBOM.
- **Destination:** Already merged into main via PR #1; experiments/failures indexed in experiment & failure-knowledge branches.
- **Preservation:** Git bundle ref + backups/branch_tips/phase-ae__regime-aware-router/ + main ancestry
- **Deletion rationale:** 0 unique commits outside main; merged via PR #1 (CI 5/5 PASS); backup & recovery verified; no open PR.

### `release/v8.0.0-rc1-three-profile`
- **Exact HEAD:** `4de8ee39293bbbd4f7f0c4a396a427df15a1684e`
- **Parents:** `a494f98c04c2ebc7001d2229a8a0a4265046480f`
- **Files changed vs base:** 20
- **Summary:** Three-profile packaging (classic/aim/full), N-D contracts, failure frontier, shadow router, kaggle readiness, CLI & SECS map; tagged by 4 immutable RC tags.
- **Destination:** Already merged into main via PR #2; preserved by 4 RC tags + 4 version ZIP archives.
- **Preservation:** Git bundle ref + 4 annotated RC tags + 4 verified version ZIPs + backups/branch_tips/release__v8.0.0-rc1-three-profile/
- **Deletion rationale:** 0 unique commits outside main; merged via PR #2 (CI 5/5 PASS); 4 immutable RC tags remain on 2218320; no open PR.

### `chore/v8-rc1-closeout`
- **Exact HEAD:** `bf269728ee0a29b29a245b95cf572610eb028440`
- **Parents:** `a6a816f8f1273d4ae2a00662e1bad59577572bc5`
- **Files changed vs base:** 4
- **Summary:** Post-merge CI 51756708977 manifest, reproducible BSD-3 Kaggle example (ResourceControllerV2 Windows fix), hard-limit test, GA hold decision.
- **Destination:** Already merged into main via PR #3; CI failure FK-CI-51757841822 indexed in failure-knowledge branch.
- **Preservation:** Git bundle ref + backups/branch_tips/chore__v8-rc1-closeout/ + main ancestry
- **Deletion rationale:** 0 unique commits outside main; merged via PR #3 (CI 5/5 PASS); backup & recovery verified; no open PR.
