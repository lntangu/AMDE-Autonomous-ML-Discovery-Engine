# Execution Journal — AMDE Global Championship II (`AMDE-GC2-ULTIMATE-001`)

## Phase 0–1: Baseline Verification & Forensic Audit
- **Completed:** Audited `v7.1.0` (`6289f3021ad5c7666b2d2522c030b33641661139`), created isolated worktree `C:\Users\Admin\Downloads\AMDE_GLOBAL_CHAMPIONSHIP_II` on branch `research/amde-global-championship-ii`.
- **Evidence:** `38 passed in 206.10s` (V2.1 Arena + web + public surface tests); `9/9` official bundles verified; `verify_v7_1_public_surface.py` & `verify_web_pwa.py` passed.
- **Decisions:** Preserved `release-amde-automl`, `results/arena/*`, and `web/index.html`; calculated `33.64%` effective net savings (`150.0 PD`) refuting `45%` hypothesis.

## Phase 2–4: Global Competitor Intelligence, 1,367 Protocol & SAP
- **Completed:** Created 6 machine-readable schemas/specs (`protocol_version_draft.json`, `competitor_registry.schema.json`, `competitor_registry_draft.json`, `benchmark_campaign_1367.yaml`, `observatory_event_schema.json`, `reuse_matrix.json`).
- **Evidence:** Ran non-central-$t$ power simulations + measured empirical V2 variance ratio (`r=0.648` from `official_automl_qual_v2/results.json`), validating `30 × 2` superiority over `12 × 5` / `6 × 10` under 600-run cap while documenting `<45%` Holm-9 power for small effects.

## Phase 5–8: GC2 Backend, Observatory UI & Verification
- **Completed:** Implemented `src/amde/arena/gc2/` (`protocol.py`, `budget.py`, `registry.py`, `statistics.py`, `adaptive.py`, `store.py`, `api.py`, `cli.py`) and `web/observatory/` (`index.html`, `observatory.css`, `viz2d.js`, `viz3d.js`, `observatory.js`, `data/demo_snapshot.json`).
- **Next Action:** Complete final test run, author Master Report, run full regression gates, commit, and execute independent read-only review.
