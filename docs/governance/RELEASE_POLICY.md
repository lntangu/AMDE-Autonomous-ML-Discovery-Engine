# AMDE V8 Release Policy

## Private vs. Public Status

- `lntangu/amde-v8-foundation` is **private**.
- Public releases, PyPI uploads, GA tags, and visibility changes require explicit owner authorization and are **not** permitted by routine governance or engineering PRs.

## Release Tagging Rules

1. Every release candidate or release tag must point to an exact commit on `main` that passed the full 5-cell cross-platform CI matrix.
2. Existing tags are **immutable** — never delete, move, or recreate:
   - `v7.5.0-foundation-freeze` → `980b7d56767ee24c6c7190b6ef0b4a6e98805e7b`
   - `v8.0.0rc1` → `22183207b6da69b47bd3dd03ffa891f30f4e7dc9`
   - `v8.0.0rc1-classic` → `22183207b6da69b47bd3dd03ffa891f30f4e7dc9`
   - `v8.0.0rc1-aim` → `22183207b6da69b47bd3dd03ffa891f30f4e7dc9`
   - `v8.0.0rc1-full` → `22183207b6da69b47bd3dd03ffa891f30f4e7dc9`
3. Separate profile tags (`-classic`, `-aim`, `-full`) are retained whenever the release distributes distinct profile meta-wheels.

## Signing & Provenance Honesty

- Current `v8.0.0rc1*` artifacts are **`UNSIGNED_PRIVATE_RC_SHA256_VERIFIED_ONLY`**.
- Never fabricate cryptographic signatures, attestations, or provenance claims.
- Every release archive lives outside Git source history under `<OFFLINE_ARCHIVE_ROOT>/versions/<version>/` with `ARCHIVE_PROVENANCE.json` and `SHA256SUMS`.
- Reconstructed source snapshots whose original wheels are unavailable must be labeled explicitly as reconstructed snapshots, never as original binary releases.

## GA Readiness Gate

All three profiles (`classic`, `aim`, `full`) remain `GO_WITH_LIMITATIONS` (Private RC) / `NO_GO` (Public GA) per [`docs/releases/V8_FINAL_RC_CLOSEOUT_AND_GA_DECISION.md`](../releases/V8_FINAL_RC_CLOSEOUT_AND_GA_DECISION.md) until open blockers (artifact signing, real-world VOI calibration, OS hard memory enforcement, plan-gated branch protection) are closed with independent evidence.
