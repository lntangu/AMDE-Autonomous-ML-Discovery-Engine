# FK-GH-BRANCH-PROT — GitHub branch protection unavailable (HTTP 403) on free-plan private repository

- **Category:** `security-findings`
- **Evidence Class:** `INFRASTRUCTURE_FAILURE`
- **Lifecycle State:** `DEFERRED`
- **Root-Cause Confidence:** `VERIFIED`
- **Affected Component / Version:** `GitHub repository settings (lntangu/amde-v8-foundation)` / `Repository governance baseline (2026-12-25)`
- **First Known Commit / Run:** `API GET /repos/lntangu/amde-v8-foundation/branches/main/protection`
- **Environment:** GitHub private repo on free plan
- **Last Reviewed:** `2026-12-25`

## Expected vs. Observed
- **Expected:** Server-side branch protection preventing force-push, deletion, and unreviewed pushes on main/develop.
- **Observed:** HTTP 403: 'Upgrade to GitHub Pro or make this repository public to enable this feature.'

## Root Cause
GitHub plan restriction for private repositories without GitHub Pro / Team / Enterprise.

## Resolution
Kept repository private; documented limitation truthfully and added repo-native safeguards (.github/CODEOWNERS, PR template, scripts/validate_governance.py in CI).

## Regression Test & Prevention Rule
- **Regression Test:** `UNAVAILABLE`
- **Prevention Rule:** `null`
- **AGKTI Reference:** `null`
- **Unavailable Reason:** External GitHub plan entitlement cannot be enforced by a local pytest unit test; manual settings checklist documented.
