# Prevention Rule — <RULE_ID>

> A prevention rule may only be marked VERIFIED when linked to at least one failure record with `root_cause_confidence: VERIFIED` AND either a passing regression test or an explicitly documented impossibility reason.

- **Rule ID:** `<RULE_ID>`
- **Source Failure ID(s):** `<FAILURE_ID>`
- **Status:** `<CANDIDATE | VERIFIED | PROMOTED_TO_AGKTI>`
- **Canonical AGKTI Reference:** `<AGKTI PR-xxx or null>`
- **Automated Probe / Gate:** `<script or test path>`
- **Last Reviewed:** `YYYY-MM-DD`

## Rule Statement
<Actionable, testable engineering rule.>

## Evidence Basis
- Commit(s) / Run(s): `<sha / run id>`
- Regression Test(s): `<tests/...>`

## Known Exceptions / Scope Limits
<Explicitly state where rule does NOT apply to avoid false positives.>
