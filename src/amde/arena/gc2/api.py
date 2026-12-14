"""Read-only FastAPI backend and SSE telemetry stream for AMDE Global Championship Observatory."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any, AsyncIterator

try:
    from fastapi import FastAPI, HTTPException, Query, Request
    from fastapi.responses import JSONResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles
except ImportError as exc:
    raise ImportError(
        "Observatory API requires optional dependencies: pip install 'amde-automl[observatory]'"
    ) from exc

from ..artifacts.hashing import safe_json_dumps, sanitize_rfc8259
from .protocol import GC2_PROTOCOL_VERSION
from .store import ObservatoryStore, scrub_secrets


_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")

_SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; manifest-src 'self'; object-src 'none'; base-uri 'self'; "
        "frame-ancestors 'none'; form-action 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "geolocation=(), camera=(), microphone=(), payment=(), usb=()",
}


def _validate_id(value: str, label: str) -> str:
    if not _SAFE_ID_RE.match(value) or ".." in value:
        raise HTTPException(status_code=400, detail=f"Invalid {label} identifier.")
    return value


def _strict_json_response(payload: Any, status_code: int = 200) -> JSONResponse:
    body = scrub_secrets(sanitize_rfc8259(payload))
    return JSONResponse(content=body, status_code=status_code)


def create_observatory_app(
    store: ObservatoryStore,
    *,
    static_dir: Path | None = None,
    include_demo: bool = True,
) -> FastAPI:
    """Create a strictly read-only FastAPI app exposing Observatory JSON + SSE endpoints."""
    app = FastAPI(
        title="AMDE Global Championship II Observatory API",
        version=GC2_PROTOCOL_VERSION,
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/v2/openapi.json",
    )

    @app.middleware("http")
    async def enforce_readonly_and_csp(request: Request, call_next: Any) -> Any:
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            return _strict_json_response({"error": "Observatory API is strictly read-only."}, status_code=405)
        response = await call_next(request)
        for hk, hv in _SECURITY_HEADERS.items():
            response.headers[hk] = hv
        return response

    @app.get("/api/v2/health")
    def get_health() -> JSONResponse:
        chain = store.verify_event_chain()
        return _strict_json_response(
            {
                "status": "ok" if chain["valid"] else "degraded",
                "protocol_version": GC2_PROTOCOL_VERSION,
                "read_only": True,
                "event_chain": chain,
            }
        )

    @app.get("/api/v2/overview")
    def get_overview() -> JSONResponse:
        return _strict_json_response(store.get_overview(include_demo=include_demo))

    @app.get("/api/v2/leaderboards")
    def get_leaderboards() -> JSONResponse:
        return _strict_json_response(store.compute_leaderboards_and_statistics(include_demo=include_demo))

    @app.get("/api/v2/statistics")
    def get_statistics() -> JSONResponse:
        res = store.compute_leaderboards_and_statistics(include_demo=include_demo)
        return _strict_json_response(
            {
                "officiality": res.get("officiality"),
                "verdict": res.get("verdict"),
                "exploratory_only": res.get("exploratory_only", False),
                "reason": res.get("reason"),
                "leader": res.get("leader"),
                "runner_up": res.get("runner_up"),
                "alpha": res.get("alpha"),
                "rope_delta": res.get("rope_delta"),
                "min_rank_gap": res.get("min_rank_gap"),
                "n_datasets": res.get("n_datasets"),
                "min_seeds_observed": res.get("min_seeds_observed"),
                "pairwise_vs_leader": res.get("pairwise_vs_leader", {}),
                "predictive_quality": res.get("leaderboards", {}).get("predictive_quality", []),
            }
        )

    @app.get("/api/v2/competitors")
    def get_competitors(track: str | None = Query(default=None)) -> JSONResponse:
        if track is not None:
            _validate_id(track, "track")
        items = store.list_competitors(track=track)
        return _strict_json_response({"count": len(items), "entrants": items})

    @app.get("/api/v2/competitors/{entrant_id}")
    def get_competitor_detail(entrant_id: str) -> JSONResponse:
        eid = _validate_id(entrant_id, "entrant_id")
        ent = store.get_competitor(eid)
        if ent is None:
            raise HTTPException(status_code=404, detail=f"Entrant {eid!r} not found.")
        runs = store.list_runs(include_demo=include_demo, entrant_id=eid, limit=200)
        return _strict_json_response({"entrant": ent, "runs": runs["runs"]})

    @app.get("/api/v2/datasets")
    def get_datasets(stage: str | None = Query(default=None), category: str | None = Query(default=None)) -> JSONResponse:
        if stage is not None:
            _validate_id(stage, "stage")
        if category is not None:
            _validate_id(category, "category")
        items = store.list_datasets(stage=stage, category=category)
        return _strict_json_response({"count": len(items), "datasets": items})

    @app.get("/api/v2/runs")
    def get_runs(
        stage: str | None = Query(default=None),
        state: str | None = Query(default=None),
        entrant_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> JSONResponse:
        if stage is not None:
            _validate_id(stage, "stage")
        if state is not None:
            _validate_id(state, "state")
        if entrant_id is not None:
            _validate_id(entrant_id, "entrant_id")
        return _strict_json_response(
            store.list_runs(
                include_demo=include_demo,
                stage=stage,
                state=state,
                entrant_id=entrant_id,
                limit=limit,
                offset=offset,
            )
        )

    @app.get("/api/v2/runs/{run_id}")
    def get_run_detail(run_id: str) -> JSONResponse:
        rid = _validate_id(run_id, "run_id")
        rec = store.get_run(rid, include_demo=include_demo)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Run {rid!r} not found.")
        return _strict_json_response(rec)

    @app.get("/api/v2/evidence")
    def get_evidence() -> JSONResponse:
        bundles = store.list_evidence_bundles(include_demo=include_demo)
        chain = store.verify_event_chain()
        return _strict_json_response({"bundles": bundles, "event_chain": chain})

    @app.get("/api/v2/evidence/{bundle_id}/verify")
    def get_evidence_verify(bundle_id: str) -> JSONResponse:
        bid = _validate_id(bundle_id, "bundle_id")
        rep = store.verify_evidence_bundle(bid, include_demo=include_demo)
        if rep is None:
            raise HTTPException(status_code=404, detail=f"Evidence bundle {bid!r} not found.")
        return _strict_json_response(rep)

    @app.get("/api/v2/events")
    def get_events(
        since_seq: int = Query(default=0, ge=0),
        limit: int = Query(default=200, ge=1, le=1000),
        entrant_id: str | None = Query(default=None),
        state: str | None = Query(default=None),
        q: str | None = Query(default=None),
    ) -> JSONResponse:
        if entrant_id is not None:
            _validate_id(entrant_id, "entrant_id")
        if state is not None:
            _validate_id(state, "state")
        events = store.list_events(
            include_demo=include_demo,
            since_seq=since_seq,
            limit=limit,
            entrant_id=entrant_id,
            state=state,
            query=q,
        )
        return _strict_json_response({"count": len(events), "events": events})

    @app.get("/api/v2/events/stream")
    async def stream_events(
        request: Request,
        since_seq: int = Query(default=0, ge=0),
        max_events: int | None = Query(default=None, ge=1, le=1000),
        poll_interval_s: float = Query(default=0.5, ge=0.05, le=10.0),
    ) -> StreamingResponse:
        last_id_hdr = request.headers.get("last-event-id")
        cursor = int(last_id_hdr) if (last_id_hdr and last_id_hdr.isascii() and last_id_hdr.isdigit()) else int(since_seq)

        async def _event_generator() -> AsyncIterator[str]:
            nonlocal cursor
            sent = 0
            while True:
                if await request.is_disconnected():
                    break
                batch = store.list_events(include_demo=include_demo, since_seq=cursor, limit=100)
                for ev in batch:
                    cursor = int(ev["seq"])
                    payload_str = safe_json_dumps(ev, indent=None)
                    yield f"id: {cursor}\nevent: {ev['event_type']}\ndata: {payload_str}\n\n"
                    sent += 1
                    if max_events is not None and sent >= max_events:
                        return
                if max_events is not None and not batch:
                    # Emit terminal comment when max_events bounded and caught up
                    yield ": end-of-replay\n\n"
                    return
                if not batch:
                    yield ": keepalive\n\n"
                await asyncio.sleep(poll_interval_s)

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/v2/governance")
    def get_governance() -> JSONResponse:
        return _strict_json_response(
            {
                "protocol_version": GC2_PROTOCOL_VERSION,
                "open_by_default": True,
                "tracks": [
                    "main_complete_automl",
                    "track_b_tabular_foundation_models",
                    "track_c_model_only_baselines",
                    "track_d_discovery_systems",
                ],
                "budget_cap": 1367,
                "budget_breakdown": {"stage_a": 640, "stage_b": 600, "stage_c": 80, "stage_d": 30, "contingency": 17},
                "verdicts": ["VERIFIED_WINNER", "VERIFIED_TIE", "INCONCLUSIVE", "INCOMPLETE", "NOT_ELIGIBLE", "INVALIDATED"],
                "demo_isolation_rule": "DEMO_NON_OFFICIAL records are visibly watermarked and strictly separated from OFFICIAL_SANDBOXED tables.",
            }
        )

    if static_dir is not None and static_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="observatory-static")

    return app
