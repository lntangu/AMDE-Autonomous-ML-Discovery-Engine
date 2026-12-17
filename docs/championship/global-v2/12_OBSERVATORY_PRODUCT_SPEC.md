# 12 — AMDE Global Championship Observatory Product Specification

**Implementation:** `web/observatory/index.html`, `observatory.css`, `observatory.js`, `viz2d.js`, `viz3d.js`

## 1. Required Views Implemented
1. **Global Overview:** Eligible systems, active/queued/completed/failed job counts, budget consumption (`N / 1,367`), protocol `2.0.0`, provisional statistical verdict, and top standings.
2. **Live Center:** Live SSE status pill, active job cards showing **observable execution stage only** (never invented progress percentages), CPU/RAM/GPU/VRAM/elapsed/budget, and searchable/filterable text feed `[timestamp] [run_id] [system] [dataset] [event] [state]`.
3. **Leaderboard:** Interactive selector across all **8 leaderboards**, sortable semantic table, 95% CIs, Bradley-Terry rating, completion rate, runtime, and verification label.
4. **Competitor Explorer:** Track-filterable cards with pinned version, license, Python compatibility, rationale, and JSON inspection.
5. **Dataset Explorer:** Stage A (`32`) vs Stage B (`30`) disjoint catalog with category, split policy, primary metric, and tier.
6. **Run Explorer:** Filterable run table with native `<dialog>` JSON inspector.
7. **Statistical Analysis & 2D:** Pareto frontier (`score` vs `train_time_s`), 95% CI / Reliability toggle chart, and Holm-Bonferroni paired comparison table.
8. **3D Lab:** Interactive **3D Benchmark Universe** `(Quality, Compute Efficiency, Generalization)` and **3D Live Computational Activity** (state-driven real nodes only, zero fake decorative nodes), both with 2D fallback toggles and keyboard/reduced-motion controls.
9. **Evidence & Governance:** Write-once SHA-256 bundle integrity verifier, hash-chain health, and open governance summary.

## 2. Demo-Data Honesty
All synthetic/development records display a persistent `DEMO — NON-OFFICIAL` banner and are strictly isolated from official championship tables.
