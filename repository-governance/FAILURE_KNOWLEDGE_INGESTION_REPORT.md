# AMDE V8 Failure Knowledge Ingestion Report

- **Generated (UTC):** `2026-12-25T09:15:43Z`
- **Branch:** `failure-knowledge` (`06ddb793c6c912e0d929ab0a6a4b5d22b8b2b867`)
- **Base Commit:** `35cb499f76fb1d10ff48a12d47ab45a4f5fc194f`
- **Canonical AGKTI Anchor:** `c90abbb8b4ee5bcd8562746301da4b68d3d3a568` (package `1.1.0`, `prevention_rules.json` SHA-256 `8db460bc9357932b8e3760818cf3fb36849239e3dff7c916202cfa73ae3c4744`)
- **Schema Validation:** `PASS` (`scripts/validate_governance.py --require-failure-records`: 13 records, 7 prevention rules, 0 errors)

## Summary Counts

| Metric | Count |
|---|---:|
| Total verified failure records ingested | 13 |
| Verified root causes | 13 |
| Unresolved / open / deferred | 3 |
| Regression verified | 7 |
| Closed | 3 |
| Prevention rules linked | 7 |
| Excluded unverified / fabricated candidates | 0 |

## Ingested Records

| Failure ID | Category | Evidence Class | Lifecycle State | Prevention Rule | AGKTI Ref |
|---|---|---|---|---|---|
| `DEF-V75-005` | `bugs` | `REAL_DEFECT` | `REGRESSION_VERIFIED` | `AGKTI-PR-029` | `PR-029` |
| `FK-CI-51755170791` | `compatibility-failures` | `REAL_DEFECT` | `REGRESSION_VERIFIED` | `RULE-NO-SITEPACKAGES-VENDOR-ASSUMPTION` | `null` |
| `FK-CI-51755680040` | `regression-cases` | `TEST_DEFECT` | `REGRESSION_VERIFIED` | `null` | `null` |
| `FK-CI-51757841822` | `compatibility-failures` | `REAL_DEFECT` | `REGRESSION_VERIFIED` | `RULE-NO-UNCONDITIONAL-POSIX-RESOURCE-IMPORT` | `null` |
| `FK-EXP-SLICE2-458X` | `failed-hypotheses` | `REAL_DEFECT` | `CLOSED` | `RULE-NO-GEOMEAN-ONLY-HEADLINE` | `null` |
| `FK-OPT-RMSE-SKEW` | `failed-experiments` | `REAL_DEFECT` | `REGRESSION_VERIFIED` | `RULE-ASYMMETRIC-DOWNSIDE-UNCERTAINTY` | `null` |
| `FK-OPT-LBFGS-NOISY` | `failed-experiments` | `EXPECTED_LIMITATION` | `CLOSED` | `null` | `null` |
| `FK-VOI-UNCAL` | `failed-hypotheses` | `EXPECTED_LIMITATION` | `OPEN` | `null` | `null` |
| `FK-MEM-HARD-LIMIT` | `compatibility-failures` | `EXPECTED_LIMITATION` | `DEFERRED` | `null` | `null` |
| `FK-GH-BRANCH-PROT` | `security-findings` | `INFRASTRUCTURE_FAILURE` | `DEFERRED` | `null` | `null` |
| `FK-COMPAT-SKLEARN-C` | `compatibility-failures` | `REAL_DEFECT` | `REGRESSION_VERIFIED` | `null` | `null` |
| `FK-SEC-SYMLINK-PACK` | `security-findings` | `REAL_DEFECT` | `REGRESSION_VERIFIED` | `RULE-CHECK-SYMLINK-BEFORE-RESOLVE` | `null` |
| `FK-LEAK-DUP-CORPUS` | `anti-patterns` | `REAL_DEFECT` | `CLOSED` | `RULE-AUDIT-DUPLICATE-ROWS-BEFORE-SPLIT` | `PR-003` |

## Integrity Statements

- Zero fabricated failure records, zero invented root causes, zero unverified prevention rules.
- Categories with no verified records yet (`incidents`, `root-causes`, `performance-regressions`, `recovery-procedures`) contain explicit empty-state `README.md` notices rather than synthetic fillers.
- AGKTI remains the canonical engineering-memory system; `failure-knowledge` references AGKTI (`PR-029`, `PR-003`) without duplicating AGKTI's database.
