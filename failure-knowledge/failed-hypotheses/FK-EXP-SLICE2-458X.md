# FK-EXP-SLICE2-458X — Slice 2 single-run 4.58x geometric-mean headline hid 7.38x regression on heldout_shifted_quad

- **Category:** `failed-hypotheses`
- **Evidence Class:** `REAL_DEFECT`
- **Lifecycle State:** `CLOSED`
- **Root-Cause Confidence:** `VERIFIED`
- **Affected Component / Version:** `docs/benchmarks/V8_SLICE2_METRIC_AUDIT_CORRECTION.md, HYP-OPT-001` / `458d4aa (audited at f3ab197)`
- **First Known Commit / Run:** `458d4aa746be3d0e28864262f707770ead0b630b`
- **Environment:** Python numerical optimizer benchmark (2 search + 2 held-out landscapes)
- **Last Reviewed:** `2026-12-25`

## Expected vs. Observed
- **Expected:** Headline comparison reflects per-landscape regressions and multi-seed variance.
- **Observed:** hybrid_blend_a scored 154.9x better on heldout_pseudo_huber but 7.38x WORSE (0.081980 vs SGD 0.011106) on heldout_shifted_quad and 6.83x worse on search_coupled_valley; fresh Slice 3 verification refuted HYP-OPT-001 (0/10 win rate on heldout_shifted_quad).

## Root Cause
Single-seed geometric-mean aggregation masked severe landscape-specific regression (sqrt(0.1355 * 154.89) = 4.58x).

## Resolution
Retracted universal superiority claim in Phase H audit (f3ab197); enforced per-task worst-case and multi-seed CI reporting in KnowledgeAtlas.

## Regression Test & Prevention Rule
- **Regression Test:** `UNAVAILABLE`
- **Prevention Rule:** `RULE-NO-GEOMEAN-ONLY-HEADLINE`
- **AGKTI Reference:** `null`
- **Unavailable Reason:** Methodological reporting error; guarded by Phase H audit document and Slice 3 paired multi-seed hypothesis verifier (HYP-OPT-001 REFUTED).
