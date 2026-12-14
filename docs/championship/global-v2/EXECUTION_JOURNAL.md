# Execution Journal — AMDE Global Championship II (`AMDE-GC2-ULTIMATE-001`)

## Phase 0–1: Baseline Verification & Forensic Audit
- **Completed:** Audited `v7.1.0` (`6289f3021ad5c7666b2d2522c030b33641661139`), created an isolated research worktree on branch `research/amde-global-championship-ii`.
- **Evidence:** `38 passed in 206.10s` (V2.1 Arena + web + public surface tests); `9/9` official bundles verified; `verify_v7_1_public_surface.py` & `verify_web_pwa.py` passed.
- **Decisions:** Preserved `release-amde-automl`, `results/arena/*`, and `web/index.html`; calculated `33.64%` effective net savings (`150.0 PD`) refuting `45%` hypothesis.

## Phase 2–4: Global Competitor Intelligence, 1,367 Protocol & SAP
- **Completed:** Created 6 machine-readable schemas/specs (`protocol_version_draft.json`, `competitor_registry.schema.json`, `competitor_registry_draft.json`, `benchmark_campaign_1367.yaml`, `observatory_event_schema.json`, `reuse_matrix.json`).
- **Evidence:** Ran non-central-$t$ power simulations + measured empirical V2 variance ratio (`r=0.648` from `official_automl_qual_v2/results.json`), validating `30 × 2` superiority over `12 × 5` / `6 × 10` under 600-run cap while documenting `<45%` Holm-9 power for small effects.

## Phase 5–8: GC2 Backend, Observatory UI, Audit Remediation & Verification
- **Completed:** Implemented `src/amde/arena/gc2/` (`protocol.py`, `budget.py`, `registry.py`, `statistics.py`, `adaptive.py`, `store.py`, `api.py`, `cli.py`) and `web/observatory/` (`index.html`, `observatory.css`, `viz2d.js`, `viz3d.js`, `observatory.js`, `data/demo_snapshot.json`).
- **Pass-1 Independent Review (`bc92e25`):** Subagent `f3e314ba-73ff-4b92-a3d5-0cb80aa3f268` issued `FAIL` citing 6 High and 6 Medium findings (Stage A verdict separation, `CANCELLED` run inclusion, host path leak in `demo_snapshot.json`, SQL metadata column parity in `verify_event_chain()`, `compute_fair_budget_allocation(10)` off-by-one, `AMDEv71AutoMLAdapter` `budget_ledger_`, `-0.05` failure floor, `15_RESOURCE_AND_COST_MODEL.md` tier math, composite non-substitution, `BEGIN IMMEDIATE`, and reduced-motion sync).
- **Remediation & Re-Verification:** Fixed all 6 High + 6 Medium findings, regenerated scrubbed `demo_snapshot.json`, added regression tests, and verified `14 passed in 30.54s` (GC2 incl. Playwright Chromium) + `36 passed in 14.75s` (V2.1/V7.1) + `verify_v7_1_public_surface.py` + `verify_web_pwa.py` + CLI validators.
- **Pass-2 Independent Review (`3391d15`):** Fresh-context read-only auditor `60ae0401-ca96-4c9f-bf34-e6b6d7241d1e` verified all Pass-1 fixes and issued **`CONDITIONAL PASS`** (`0` Critical, `0` High; `2` residual Medium doc/fallback items and `4` Low polish items; Phase 7–8 `NOT_YET_RUN`).
- **Final Polish & Verification:** Resolved Pass-2's 2 Medium + 4 Low items (`statistics.py` Stage C-only `INCOMPLETE` and `-0.05` missing-cell floor, doc `-0.05`/`~18.8h` sync, `store.py` `event_hash` parity & `--official-only` verify guard, Observatory UI live SSE & RAF polish), re-ran full test/surface/PWA/CLI gates, committed, and opened Draft PR targeting `release-amde-automl`.
