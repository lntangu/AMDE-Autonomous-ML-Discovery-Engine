# V8 Foundation Repository Decommission Report

- **Target:** `lntangu/amde-v8-foundation` (private)
- **Content migration status:** `VERIFIED` (sanitized import complete inside `lntangu/AMDE-Autonomous-ML-Discovery-Engine`; exact offline bundle preserved).
- **Repository deletion status:** **`BLOCKED` (Missing GitHub Token Scope `delete_repo`)** — `gh auth status` reports scopes `'gist', 'read:org', 'repo', 'workflow'`. Permanent deletion via API requires `delete_repo` scope (or owner deletion in GitHub Settings → Danger Zone).
- **Active-development decommissioning:** Once unified `main` passes CI on GitHub, repository `lntangu/amde-v8-foundation` may be marked read-only (`archived: true`, reversible with `repo` scope) pending owner deletion.
