# <FAILURE_ID> — <Title>

- **Category:** `<bugs | incidents | compatibility-failures | security-findings | failed-experiments | failed-hypotheses | performance-regressions | ...>`
- **Evidence Class:** `<REAL_DEFECT | ENVIRONMENT_FAILURE | INFRASTRUCTURE_FAILURE | TEST_DEFECT | EXPECTED_LIMITATION | FALSE_POSITIVE | UNCONFIRMED | HISTORICAL_UNKNOWN>`
- **Lifecycle State:** `<OPEN | INVESTIGATING | ROOT_CAUSE_VERIFIED | FIXED | REGRESSION_VERIFIED | CLOSED | WONT_FIX | DEFERRED>`
- **Root-Cause Confidence:** `<VERIFIED | PROBABLE | UNKNOWN>`
- **Affected Component / Version:** `<component>` / `<version>`
- **First Known Commit / CI Run:** `<sha or run id>`
- **Environment:** `<OS, Python, Rust, dependencies>`
- **Last Reviewed:** `YYYY-MM-DD`

## Preconditions
<Describe exact conditions required.>

## Expected vs. Observed Behavior
- **Expected:** <expected>
- **Observed:** <observed>

## Reproduction Procedure
<Safe, deterministic command or steps; write UNAVAILABLE if not reproducible.>

## Root Cause
<Only claim VERIFIED when demonstrated by source/test/CI evidence.>

## Resolution & Related Commits / PRs
- Resolution: <fix or documented limitation>
- Commits / PRs: `<sha>`, `PR #<n>`

## Regression Test & Prevention Rule
- Regression Test: `<test path or UNAVAILABLE with reason>`
- Prevention Rule: `<rule ID or null if unverified>`
- AGKTI Reference: `<e.g. PR-029 or null>`

## Evidence Links & Hashes
- `<repo path / CI run ID / SHA-256>`
