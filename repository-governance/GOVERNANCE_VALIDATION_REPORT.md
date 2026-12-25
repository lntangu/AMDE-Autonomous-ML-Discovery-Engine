# AMDE V8 Governance Validation Report

- **Generated (UTC):** `2026-12-25T09:15:43Z`
- **Validator:** `scripts/validate_governance.py` (stdlib-only, deterministic)
- **Unit / Regression Tests:** `tests/test_governance_validation.py` — **6 passed in 0.17s** (including negative tests for missing fields, duplicate IDs, invalid lifecycle states, unverified prevention rules, broken relative links, secret patterns, committed archive binaries, moved protected tags, partial-clone honesty, and `refs/remotes/origin/HEAD` symbolic ref handling).
- **Lint:** `ruff check scripts/validate_governance.py tests/test_governance_validation.py --select F,B,E9` — **All checks passed**.

## Live Validation Matrix

| Check | Target | Result | Status |
|---|---|---|---|
| `git fsck --full --no-dangling` | `AMDE_V8_FOUNDATION` | 0 errors | `PASS` |
| Full Git bundle verify | `AMDE_V8_FULL_HISTORY_20261225T090453Z.bundle` | `is okay`; bare clone 9/9 refs matched | `VERIFIED` |
| Archive SHA-256 verification | `<OFFLINE_ARCHIVE_ROOT>/SHA256SUMS` | 6/6 OK (1 bundle + 5 version ZIPs) | `VERIFIED` |
| Governance validator (on `develop` with `--require-branches`) | `main`, `develop`, `experiment`, `docs`, `failure-knowledge` | `error_count=0`, tags `PASS`, branches `PASS`, binaries `PASS` | `PASS` |
| Governance validator (on `failure-knowledge` with `--require-failure-records`) | 13 records / 7 prevention rules | `error_count=0`, `records_checked=13`, `prevention_rules_checked=7` | `PASS` |
| PR #4 CI (`pull_request`) | Run `51760527370` (`d91686b`) | 5/5 OS/Python cells success | `PASS` |
| PR #4 `develop` push CI | Run `51760521204` (`d91686b`) | 5/5 OS/Python cells success | `PASS` |
| Pre-governance baseline CI (`main`) | Run `51758844000` (`74933fd`) | 5/5 OS/Python cells success | `PASS` |
| Post-merge PR #4 CI (`main`) | Run `51761112344` (`35cb499`) | Verified live before final PR merge | `IN_PROGRESS_AT_GENERATION` |
| Immutable external refs | V7.5, AGKTI, upstream, AIM ULTRA GA | Exact SHAs unchanged | `VERIFIED` |
| Server-side branch protection | `GET .../branches/main/protection` | HTTP 403 (free private plan) | `DEFERRED` |

## Bug Caught and Fixed During Validation

- Initial `scripts/validate_governance.py --require-branches` falsely reported `invalid branch names detected: ['origin']` because `git for-each-ref --format=%(refname:short)` collapses `refs/remotes/origin/HEAD` to `origin`. Fixed to query full `%(refname)` and skip `refs/remotes/origin/HEAD`, guarded by `test_check_branches_ignores_origin_head_symbolic_ref`.
