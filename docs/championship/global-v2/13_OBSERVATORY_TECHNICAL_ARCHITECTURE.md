# 13 — Observatory Technical Architecture

## 1. Real-Time Transport Trade-Off Analysis
- **Selected:** **Server-Sent Events (SSE)** (`GET /api/v2/events/stream`) backed by SQLite WAL + `Last-Event-ID` / `since_seq` replay cursor, paired with static JSON snapshot fallback (`./data/demo_snapshot.json`).
- **Rejected:** WebSockets (unnecessary bidirectional complexity for a strictly read-only frontend; higher proxy/CDN friction) and pure short-polling (higher redundant payload overhead).
- **Rationale:** SSE works over standard HTTP `GET`, natively supports automatic reconnect + `Last-Event-ID` cursor resumption, and shares the same read-only FastAPI process.

## 2. Read-Only API Contract (`src/amde/arena/gc2/api.py`)
- `GET /api/v2/health`, `/overview`, `/leaderboards`, `/statistics`, `/competitors`, `/competitors/{entrant_id}`, `/datasets`, `/runs`, `/runs/{run_id}`, `/evidence`, `/evidence/{bundle_id}/verify`, `/events`, `/events/stream`, `/governance`.
- Enforces `405` on all write verbs, `400` on invalid/traversal IDs, strict RFC 8259 JSON, and strict CSP headers.

## 3. Modern Web & Accessibility Architecture
- Native `<dialog closedby="any">` with pointer fallback, `overscroll-behavior: contain`, and `returnValue` reset.
- Semantic sortable `<table>` with `commandfor`/`command="--sort"` + click fallback, `aria-sort` on active `<th>`, `moveBefore`/DOM row reordering, and single `role="status"` polite live region.
- `:root { color-scheme: light dark; }` with `light-dark()` + `prefers-color-scheme` fallback tokens, `@container` responsive tables, `:focus-visible` outlines, and `@media (prefers-reduced-motion: reduce)` default-paused 3D motion.
