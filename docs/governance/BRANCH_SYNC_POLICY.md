# Branch Synchronization Policy

## Merge Direction (No Silent Auto-Sync)

There is **no** automatic or silent synchronization between long-lived branches. Every cross-branch transfer is an explicit, reviewed operation.

- **Product flow:** `feature/*` | `fix/*` | `maintenance/*` → PR → `develop` → release qualification + reviewed PR → `main`.
- **Hotfix flow:** `hotfix/*` → PR → `main` → explicit back-merge PR into `develop`.
- **Research flow:** `research/*` | `experiment/*` | `benchmark/*` → PR → `experiment`. Promotion to `develop`/`main` requires reproducible evidence, negative-result preservation, and regression tests.
- **Documentation flow:** topic edits on `docs` → reviewed PR → `main` for release-essential documentation. Essential product docs remain present on `main`.
- **Failure knowledge flow:** `AMDE Engineering / CI` → `failure-knowledge` → verified root cause + regression test → verified prevention rule → reviewed import into AGKTI (canonical engineering-memory system). Unverified records never enter AGKTI automatically.

## Review, Test, and Conflict Resolution

- PRs touching `src/`, `rust/`, `packaging/`, or `.github/` require full 5-cell cross-platform CI (`ubuntu` py3.10/3.12/3.14, `windows` py3.12, `macos` arm64 py3.12).
- Governance/docs/failure-knowledge PRs must pass `python scripts/validate_governance.py`.
- Resolve merge conflicts on a short-lived branch branched from the target branch; never force-push long-lived branches to bypass conflicts.
- Never silently drop negative experimental results or historical failure records during conflict resolution.

## Staleness Review & Rollback

- Review open short-lived branches every 14 days; archive tip SHAs before deleting fully-merged or abandoned branches.
- Roll back defective merges with `git revert -m 1 <merge_sha>` via PR — never perform destructive hard resets or force-pushes on shared branches.
