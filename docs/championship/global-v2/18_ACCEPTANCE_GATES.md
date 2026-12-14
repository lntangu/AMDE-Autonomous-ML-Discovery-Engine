# 18 — Acceptance & Release Qualification Gates

| Gate | Requirement | Current Status | Evidence |
|---|---|---|---|
| **G1: Protocol & Budget Integrity** | Schema validation + `1350+17=1367` + Stage A/B disjointness + attempt #1368 blocked | **PASS** | `test_gc2_protocol_budget_registry.py` |
| **G2: Competitor Eligibility Parity** | Equal rules for AMDE V7.1 & externals; V5 excluded (`HISTORICAL_REFERENCE`) | **PASS** | `test_equal_rules_eligibility_checks`, `test_amde_v7_1_adapter_runs_classification_and_regression` |
| **G3: Scientific & Statistical Validity** | Scale-invariant regression skill, BT-MLE order-invariance, 6 verdicts, anti-survival bias | **PASS** | `test_gc2_statistics_and_adaptive.py` |
| **G4: Security & Provenance** | Secret/path scrubbing, read-only `405`, CSP headers, path traversal `400`, SHA-256 hash chain & tamper detection | **PASS** | `test_gc2_security_reliability_store.py`, `test_observatory_api_readonly_sse_security_and_concurrency` |
| **G5: Observatory API & UI** | SSE replay, concurrent reads, desktop/mobile render, zero console errors, 2D/3D & fallback, `DEMO — NON-OFFICIAL` label | **PASS (Demo Slice)** | `test_observatory_static_csp_and_playwright_live_render` |
| **G6: V2.1 & V7.1 Non-Regression** | Existing V2.1 Arena tests, `verify_v7_1_public_surface.py`, `verify_web_pwa.py` | **PASS** | `36 passed` + `verify_v7_1_public_surface.py` PASS + `verify_web_pwa.py` PASS |
| **G7: Independent Read-Only Review** | Separate fresh-context auditor verdict with zero unresolved Critical/High findings | **PASS (Pass-2 `CONDITIONAL PASS`: 0 Critical, 0 High)** | Pass-1 `FAIL` (`bc92e25`) -> Pass-2 `CONDITIONAL PASS` (`3391d15`); 2 residual Medium + 4 Low items also resolved & re-verified before Draft PR |
| **G8: Live 1,367 Official Campaign** | All 10 per-entrant Linux containers + 62 staged datasets + `OFFICIAL_SANDBOXED` execution | **NOT_YET_RUN (Infra Pending)** | Requires Linux Docker fleet & external AutoML builds |
