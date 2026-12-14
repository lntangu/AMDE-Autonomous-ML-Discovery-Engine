# 17 — Implementation Roadmap (Foundation to Live 1,367 Campaign)

| Phase | Scope | Current Status |
|---|---|---|
| **Phase 0–1: Forensic Audit, CI Fix & Statistics Redesign** | V2.1 audit (`9/9` official bundles), lazy optional web/parquet deps, `SHA256SUMS.txt` completeness, fixed pre-registered skill baselines & non-substituted composite | **Completed & Verified** |
| **Phase 2–4: 10+2 Adapters, Dataset Staging & Container Specs** | `10/10` Main Track + `TabICL` Track B adapters (`adapters.py`), `62` real disjoint OpenML datasets with Parquet + dtype schema JSON (`datasets.py`), `11` hardened non-root Dockerfiles (`docker/gc2/*`) | **Completed & Qualified (Linux container builds blocked on host Docker daemon)** |
| **Phase 5–7: Containerized Runner, Complete Observatory & Governance** | 10-gate fail-closed `GC2CampaignRunner` + `gc2_container_worker.py`, official-only default API (`include_demo=False`), CSV/SSE/2D/3D Observatory, synchronized `00`–`18` governance suite | **Completed & Verified** |
| **Phase 8–9: Independent Audit, Remediation & Qualification** | Pass-1..Pass-6 exact-SHA independent read-only audits (`G10: PASS` on `32a8928b`) and full [`GC2_FINAL_COMPLETION_REPORT.md`](./GC2_FINAL_COMPLETION_REPORT.md) | **Completed (`G10: PASS`; Verdict: `CONDITIONAL — SPECIFIC BLOCKERS REMAIN`)** |
| **Phase 10: Live Official Campaign (`1,367` Cap)** | Stage A (`640`) -> Freeze -> Stage B (`600`) -> Stage C (`80`) -> Stage D (`30`) (`51.02h` pure fit / `~56.72h` with container overhead / `~14.2h` at 4 workers per `15_RESOURCE_AND_COST_MODEL.md`) | **Blocked on Host Linux Docker Daemon (`G6` -> `G11`, `G12`)** |
