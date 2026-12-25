# Branch Protection and Review Policy

## Live GitHub Enforcement Status (Verified 2026-12-25)

A live check against `GET /repos/lntangu/amde-v8-foundation/branches/main/protection` returned:

- **HTTP Status:** `403 Forbidden`
- **Message:** `Upgrade to GitHub Pro or make this repository public to enable this feature.`
- **Server-side branch protection enforced:** `false`

The repository **remains private** (`visibility: private`). Server-side protection was **not** bypassed or claimed as active.

## Repository-Native Safeguards Active Now

1. **`.github/CODEOWNERS`** — designates ownership for core code, packaging, CI, governance, docs, and failure knowledge.
2. **`.github/PULL_REQUEST_TEMPLATE.md`** — requires scope, branch target, test evidence, failure/negative-result links, security/secrets confirmation, and immutable-tag confirmation.
3. **`scripts/validate_governance.py`** — runs in GitHub Actions CI on every push and PR to `main` and `develop`. Validates governance files, failure-record schema, prevention-rule evidence integrity, relative markdown links, secret patterns, absence of committed archive binaries, and protected tag targets when refs are available.
4. **Cross-platform CI gate** (`.github/workflows/ci.yml`) — 5 OS/Python cells (`ubuntu` py3.10/3.12/3.14, `windows` py3.12, `macos` arm64 py3.12).

## Manual GitHub Settings Required Once Plan Supports Rulesets

When GitHub Pro / Team / Enterprise is enabled on this private repository (without converting to public):

1. Protect `main`:
   - Require a pull request before merging (minimum 1 approving review, dismiss stale reviews).
   - Require status checks to pass (`ubuntu-latest / py3.10`, `ubuntu-latest / py3.12`, `ubuntu-latest / py3.14`, `windows-latest / py3.12`, `macos-latest / py3.12`).
   - Block force pushes and branch deletions.
2. Protect `develop`:
   - Require pull request and CI status checks; block force pushes and branch deletions.
3. Create tag ruleset for `v*`:
   - Prevent deletion and non-fast-forward updates on release and RC tags.
4. Protect `failure-knowledge` from history rewrites (block force pushes and deletion; preserve historical failure records even after resolution).
