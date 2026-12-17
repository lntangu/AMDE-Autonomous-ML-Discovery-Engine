"""Read-only FastAPI backend and SSE telemetry stream for AMDE Global Championship Observatory."""

from __future__ import annotations

import asyncio
import csv
import hmac
import io
import json
import re
import threading
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

try:
    from fastapi import FastAPI, HTTPException, Query, Request
    from fastapi.responses import JSONResponse, Response, StreamingResponse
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


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _sanitize_csv_cell(val: Any) -> Any:
    """Neutralize spreadsheet formula-injection prefixes on string cells while leaving numbers intact."""
    if isinstance(val, str) and val and val[0] in _FORMULA_PREFIXES:
        return "'" + val
    return val


def _strict_json_response(payload: Any, status_code: int = 200, cache_seconds: int = 0) -> JSONResponse:
    body = scrub_secrets(sanitize_rfc8259(payload))
    cc = f"public, max-age={int(cache_seconds)}" if cache_seconds > 0 else "no-store"
    return JSONResponse(content=body, status_code=status_code, headers={"Cache-Control": cc})


_VALID_BOARDS: frozenset[str] = frozenset(
    {
        "predictive_quality",
        "classification",
        "regression",
        "generalization",
        "compute_efficiency",
        "reliability",
        "robustness",
        "overall_complete_automl",
    }
)


def create_observatory_app(
    store: ObservatoryStore,
    *,
    static_dir: Path | None = None,
    include_demo: bool = False,
    repo_root: Path | None = None,
    rate_limit_per_min: int = 600,
    max_sse_connections: int = 32,
    cors_origins: Sequence[str] = (),
    control_token: str | None = None,
    official_control_token: str | None = None,
) -> FastAPI:
    """Create a strictly read-only FastAPI app exposing Observatory JSON + SSE endpoints."""
    from .cluster import (
        BudgetExhaustedError,
        ClusterTaskRegistry,
        DuplicateSubmissionError,
        WorkerAuthorizationError,
    )

    cluster_registry = ClusterTaskRegistry(store)
    resolved_root = (repo_root or Path(__file__).resolve().parents[4]).resolve()
    allowed_origins = frozenset(str(o).strip().rstrip("/") for o in cors_origins if str(o).strip())
    rate_lock = threading.Lock()
    rate_buckets: dict[str, deque[float]] = defaultdict(deque)
    sse_lock = threading.Lock()
    active_sse_streams = 0
    app = FastAPI(
        title="AMDE Global Championship II Observatory API",
        version=GC2_PROTOCOL_VERSION,
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/v2/openapi.json",
    )

    @app.middleware("http")
    async def enforce_readonly_and_csp(request: Request, call_next: Any) -> Any:
        is_control_post = (
            ((control_token is not None and len(control_token) > 0) or (official_control_token is not None and len(official_control_token) > 0))
            and request.method == "POST"
            and request.url.path.startswith("/api/v2/control/")
        )
        if request.method not in ("GET", "HEAD", "OPTIONS") and not is_control_post:
            resp = _strict_json_response({"error": "Observatory API is strictly read-only."}, status_code=405)
            for hk, hv in _SECURITY_HEADERS.items():
                resp.headers[hk] = hv
            return resp
        if is_control_post:
            auth_hdr = request.headers.get("authorization") or ""
            is_demo_auth = bool(control_token) and auth_hdr.startswith("Bearer ") and hmac.compare_digest(auth_hdr, f"Bearer {control_token}")
            is_off_auth = bool(official_control_token) and auth_hdr.startswith("Bearer ") and hmac.compare_digest(auth_hdr, f"Bearer {official_control_token}")
            if not (is_demo_auth or is_off_auth):
                resp = _strict_json_response({"error": "Unauthorized control plane request."}, status_code=401)
                for hk, hv in _SECURITY_HEADERS.items():
                    resp.headers[hk] = hv
                return resp
            request.state.is_official_control_auth = is_off_auth or (official_control_token is None and is_demo_auth)
        if rate_limit_per_min > 0 and request.url.path.startswith("/api/"):
            client_ip = (request.client.host if request.client else None) or "unknown"
            now = time.monotonic()
            cutoff = now - 60.0
            with rate_lock:
                dq = rate_buckets[client_ip]
                while dq and dq[0] < cutoff:
                    dq.popleft()
                if len(rate_buckets) > 1024:
                    stale_ips = [ip for ip, bq in rate_buckets.items() if ip != client_ip and (not bq or bq[-1] < cutoff)]
                    for ip in stale_ips:
                        del rate_buckets[ip]
                    if len(rate_buckets) > 4096:
                        oldest_ip = min((ip for ip in rate_buckets if ip != client_ip), key=lambda ip: rate_buckets[ip][-1] if rate_buckets[ip] else 0.0)
                        del rate_buckets[oldest_ip]
                if len(dq) >= rate_limit_per_min:
                    resp = _strict_json_response({"error": "Rate limit exceeded."}, status_code=429)
                    resp.headers["Retry-After"] = "60"
                    for hk, hv in _SECURITY_HEADERS.items():
                        resp.headers[hk] = hv
                    return resp
                dq.append(now)
        origin = (request.headers.get("origin") or "").rstrip("/")
        if request.method == "OPTIONS" and origin in allowed_origins:
            resp = Response(status_code=204)
        else:
            resp = await call_next(request)
        for hk, hv in _SECURITY_HEADERS.items():
            resp.headers[hk] = hv
        if request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").lower() == "https":
            resp.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        if origin and origin in allowed_origins:
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Access-Control-Allow-Methods"] = "GET, HEAD, OPTIONS"
            resp.headers["Access-Control-Allow-Headers"] = "Accept, Last-Event-ID"
            resp.headers["Vary"] = "Origin"
        return resp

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
        return _strict_json_response(store.get_overview(include_demo=include_demo), cache_seconds=15)

    @app.get("/api/v2/campaigns")
    def get_campaigns() -> JSONResponse:
        items = store.list_campaigns(include_demo=include_demo)
        return _strict_json_response({"count": len(items), "campaigns": items}, cache_seconds=15)

    @app.get("/api/v2/campaigns/{campaign_id}")
    def get_campaign_detail(campaign_id: str) -> JSONResponse:
        cid = _validate_id(campaign_id, "campaign_id")
        rec = store.get_campaign(cid, include_demo=include_demo)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Campaign {cid!r} not found.")
        return _strict_json_response(rec, cache_seconds=15)

    @app.get("/api/v2/leaderboards")
    def get_leaderboards() -> JSONResponse:
        return _strict_json_response(store.compute_leaderboards_and_statistics(include_demo=include_demo), cache_seconds=15)

    @app.get("/api/v2/export/{board}.csv")
    def export_leaderboard_csv(board: str) -> Response:
        bkey = _validate_id(board, "board")
        if bkey not in _VALID_BOARDS:
            raise HTTPException(status_code=404, detail=f"Unknown leaderboard {bkey!r}.")
        res = store.compute_leaderboards_and_statistics(include_demo=include_demo)
        rows = res.get("leaderboards", {}).get(bkey, [])
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(["rank", "entrant_id", "mean_score", "ci_low", "ci_high", "completion_rate", "mean_train_time_s", "composite_status", "verdict", "officiality"])
        for row in rows:
            writer.writerow(
                [
                    _sanitize_csv_cell(row.get("rank")),
                    _sanitize_csv_cell(row.get("entrant_id")),
                    _sanitize_csv_cell(row.get("mean_score")),
                    _sanitize_csv_cell(row.get("ci_low")),
                    _sanitize_csv_cell(row.get("ci_high")),
                    _sanitize_csv_cell(row.get("completion_rate")),
                    _sanitize_csv_cell(row.get("mean_train_time_s")),
                    _sanitize_csv_cell(row.get("composite_status")),
                    _sanitize_csv_cell(res.get("verdict")),
                    _sanitize_csv_cell(res.get("officiality")),
                ]
            )
        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="gc2_{bkey}.csv"',
                "Cache-Control": "public, max-age=15",
            },
        )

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
        if not items:
            m_path = resolved_root / "docs" / "championship" / "global-v2" / "dataset_staging_manifest.json"
            if m_path.exists():
                raw_ds = json.loads(m_path.read_text(encoding="utf-8")).get("datasets", [])
                items = [
                    d
                    for d in raw_ds
                    if (stage is None or d.get("stage") == stage) and (category is None or d.get("category") == category)
                ]
        return _strict_json_response({"count": len(items), "datasets": items}, cache_seconds=15)

    @app.get("/api/v2/datasets/{dataset_id}")
    def get_dataset_detail(dataset_id: str) -> JSONResponse:
        did = _validate_id(dataset_id, "dataset_id")
        rec = store.get_dataset(did)
        if rec is None:
            m_path = resolved_root / "docs" / "championship" / "global-v2" / "dataset_staging_manifest.json"
            if m_path.exists():
                for d in json.loads(m_path.read_text(encoding="utf-8")).get("datasets", []):
                    if d.get("dataset_id") == did:
                        rec = d
                        break
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Dataset {did!r} not found.")
        return _strict_json_response({"dataset": rec}, cache_seconds=15)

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
        if await request.is_disconnected():
            raise HTTPException(status_code=499, detail="Client disconnected before SSE stream start.")

        nonlocal active_sse_streams
        with sse_lock:
            if active_sse_streams >= max(1, int(max_sse_connections)):
                raise HTTPException(status_code=503, detail="Maximum concurrent SSE stream capacity reached.")
            active_sse_streams += 1

        last_id_hdr = request.headers.get("last-event-id")
        cursor = int(last_id_hdr) if (last_id_hdr and last_id_hdr.isascii() and last_id_hdr.isdigit()) else int(since_seq)

        async def _event_generator() -> AsyncIterator[str]:
            nonlocal cursor, active_sse_streams
            sent = 0
            try:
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
            finally:
                with sse_lock:
                    active_sse_streams = max(0, active_sse_streams - 1)

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/v2/historical")
    def get_historical() -> JSONResponse:
        off_root = resolved_root / "results" / "arena" / "official"
        runs_meta: list[dict[str, Any]] = []
        if off_root.is_dir():
            for d in sorted(off_root.iterdir()):
                mp = d / "manifest.json"
                if d.is_dir() and mp.exists():
                    try:
                        m = json.loads(mp.read_text(encoding="utf-8"))
                        runs_meta.append(
                            {
                                "archive_id": d.name,
                                "championship": m.get("championship"),
                                "officiality": m.get("officiality"),
                                "protocol_version": m.get("protocol_version"),
                                "immutable": True,
                            }
                        )
                    except (OSError, ValueError):
                        runs_meta.append({"archive_id": d.name, "immutable": True})
        return _strict_json_response(
            {
                "immutable_baseline_tag": "v7.1.1",
                "immutable_baseline_commit": "7b033ec7e48f44dcb48f5de8e227ae3a91621c46",
                "historical_eras": ["Championship Arena V1", "Championship Arena V2", "Championship Arena V2.1", "AMDE V6 Campaign 2", "AMDE V7 Alpha", "AMDE V7.1.0", "AMDE V7.1.1"],
                "official_archives": runs_meta,
            },
            cache_seconds=15,
        )

    @app.get("/api/v2/releases")
    def get_releases() -> JSONResponse:
        sums_path = resolved_root / "SHA256SUMS.txt"
        sha_count = len([ln for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]) if sums_path.exists() else 0
        proto_path = resolved_root / "docs" / "championship" / "global-v2" / "protocol_version_draft.json"
        proto = json.loads(proto_path.read_text(encoding="utf-8")) if proto_path.exists() else {}
        return _strict_json_response(
            {
                "protocol_version": proto.get("protocol_version", GC2_PROTOCOL_VERSION),
                "baseline_release": {"tag": "v7.1.1", "branch": "release-amde-automl", "commit": "7b033ec7e48f44dcb48f5de8e227ae3a91621c46"},
                "sha256sums_entry_count": sha_count,
                "open_governance": True,
                "protocol_metadata": proto.get("statistical_thresholds", {}),
            },
            cache_seconds=15,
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
                "demo_isolation_rule": "DEMO_NON_OFFICIAL records are visibly watermarked and excluded from default official API queries.",
            },
            cache_seconds=15,
        )

    @app.get("/api/v2/cluster/status")
    def get_cluster_status(campaign_id: str | None = Query(default=None)) -> JSONResponse:
        clean_cid = _validate_id(campaign_id, "campaign_id") if campaign_id else None
        return _strict_json_response(
            cluster_registry.get_cluster_status(campaign_id=clean_cid, include_demo=include_demo),
            cache_seconds=5,
        )

    if control_token or official_control_token:
        @app.post("/api/v2/control/workers/register")
        async def post_register_worker(request: Request) -> JSONResponse:
            body = await request.json()
            if body.get("official_auth") == "OFFICIAL_AUTHORIZED" and not getattr(request.state, "is_official_control_auth", False):
                return _strict_json_response({"error": "OFFICIAL_AUTHORIZED registration requires official-scope control token."}, status_code=403)
            try:
                res = cluster_registry.register_worker(**body)
            except WorkerAuthorizationError as exc:
                return _strict_json_response({"error": str(exc)}, status_code=403)
            except (TypeError, ValueError) as exc:
                return _strict_json_response({"error": str(exc)}, status_code=400)
            return _strict_json_response(res)

        @app.post("/api/v2/control/tasks/lease")
        async def post_lease_task(request: Request) -> JSONResponse:
            body = await request.json()
            if body.get("officiality") == "OFFICIAL_SANDBOXED" and not getattr(request.state, "is_official_control_auth", False):
                return _strict_json_response({"error": "OFFICIAL_SANDBOXED lease requires official-scope control token."}, status_code=403)
            try:
                task = cluster_registry.lease_next_task(**body)
            except WorkerAuthorizationError as exc:
                return _strict_json_response({"error": str(exc)}, status_code=403)
            except (TypeError, ValueError) as exc:
                return _strict_json_response({"error": str(exc)}, status_code=400)
            return _strict_json_response({"task": task})

        @app.post("/api/v2/control/workers/heartbeat")
        async def post_heartbeat_worker(request: Request) -> JSONResponse:
            body = await request.json()
            try:
                res = cluster_registry.heartbeat_worker(**body)
            except WorkerAuthorizationError as exc:
                return _strict_json_response({"error": str(exc)}, status_code=403)
            except (TypeError, ValueError) as exc:
                return _strict_json_response({"error": str(exc)}, status_code=400)
            return _strict_json_response(res)

        @app.post("/api/v2/control/tasks/artifact")
        async def post_submit_artifact(request: Request) -> JSONResponse:
            body = await request.json()
            try:
                res = cluster_registry.submit_worker_prediction_artifact(**body)
            except DuplicateSubmissionError as exc:
                return _strict_json_response({"error": str(exc)}, status_code=409)
            except WorkerAuthorizationError as exc:
                return _strict_json_response({"error": str(exc)}, status_code=403)
            except KeyError as exc:
                return _strict_json_response({"error": str(exc)}, status_code=404)
            except (TypeError, ValueError) as exc:
                return _strict_json_response({"error": str(exc)}, status_code=400)
            return _strict_json_response(res)

        @app.post("/api/v2/control/tasks/result")
        async def post_submit_result(request: Request) -> JSONResponse:
            body = await request.json()
            if body.get("referee_evaluated") and not getattr(request.state, "is_official_control_auth", False):
                return _strict_json_response({"error": "Referee-evaluated submission requires official/referee control token."}, status_code=403)
            try:
                res = cluster_registry.submit_task_result(**body)
            except DuplicateSubmissionError as exc:
                return _strict_json_response({"error": str(exc)}, status_code=409)
            except BudgetExhaustedError as exc:
                return _strict_json_response({"error": str(exc)}, status_code=409)
            except WorkerAuthorizationError as exc:
                return _strict_json_response({"error": str(exc)}, status_code=403)
            except KeyError as exc:
                return _strict_json_response({"error": str(exc)}, status_code=404)
            except (TypeError, ValueError) as exc:
                return _strict_json_response({"error": str(exc)}, status_code=400)
            return _strict_json_response(res)

    if static_dir is not None and static_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="observatory-static")

    return app
