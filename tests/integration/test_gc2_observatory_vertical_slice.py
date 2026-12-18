"""End-to-end integration tests for GC2 vertical slice, FastAPI read-only API, SSE, and Observatory UI."""

from __future__ import annotations

import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import uvicorn
from fastapi.testclient import TestClient

from amde.arena.gc2.api import _sanitize_csv_cell, create_observatory_app
from amde.arena.gc2.store import ObservatoryStore, seed_demo_vertical_slice


ROOT = Path(__file__).resolve().parents[2]
GC2_DOCS = ROOT / "docs" / "championship" / "global-v2"
OBS_WEB = ROOT / "web" / "observatory"


def _seed_tmp_app(tmp_path: Path):
    db = tmp_path / "obs_slice.db"
    ev_root = tmp_path / "evidence"
    seed_demo_vertical_slice(
        db_path=db,
        evidence_root=ev_root,
        registry_path=GC2_DOCS / "competitor_registry_draft.json",
        campaign_yaml_path=GC2_DOCS / "benchmark_campaign_1367.yaml",
        event_schema_path=GC2_DOCS / "observatory_event_schema.json",
    )
    store = ObservatoryStore(db)
    app = create_observatory_app(store, static_dir=OBS_WEB, include_demo=True)
    return store, app, ev_root


def test_observatory_default_official_only_excludes_demo_records(tmp_path: Path) -> None:
    db = tmp_path / "obs_official_default.db"
    ev_root = tmp_path / "evidence"
    seed_demo_vertical_slice(
        db_path=db,
        evidence_root=ev_root,
        registry_path=GC2_DOCS / "competitor_registry_draft.json",
        campaign_yaml_path=GC2_DOCS / "benchmark_campaign_1367.yaml",
        event_schema_path=GC2_DOCS / "observatory_event_schema.json",
    )
    store = ObservatoryStore(db)
    # Default include_demo=False must exclude all DEMO_NON_OFFICIAL records
    app_official = create_observatory_app(store, static_dir=OBS_WEB, repo_root=ROOT)
    client = TestClient(app_official)
    assert client.get("/api/v2/runs").json()["total"] == 0
    assert client.get("/api/v2/events").json()["count"] == 0
    assert client.get("/api/v2/campaigns").json()["count"] == 0
    ov = client.get("/api/v2/overview").json()
    assert ov["completed_jobs"] == 0
    assert ov["officiality"] == "NO_OFFICIAL_RUNS_RECORDED"
    assert "OFFICIAL MODE" in ov["officiality_label"]

    # CSV formula injection sanitizer must prefix dangerous leading characters
    assert _sanitize_csv_cell("=CMD()") == "'=CMD()"
    assert _sanitize_csv_cell("+1+1") == "'+1+1"
    assert _sanitize_csv_cell("@SUM(A1)") == "'@SUM(A1)"
    assert _sanitize_csv_cell(-0.125) == -0.125


def test_observatory_api_readonly_sse_security_and_concurrency(tmp_path: Path) -> None:
    _, app, ev_root = _seed_tmp_app(tmp_path)
    client = TestClient(app)

    # 1. Read-only enforcement on mutations
    for method in ("post", "put", "delete", "patch"):
        r = getattr(client, method)("/api/v2/runs")
        assert r.status_code == 405

    # 2. Path traversal and invalid identifier rejection
    for bad_id in ("..%2Fetc", "a..b", "bad$id"):
        r = client.get(f"/api/v2/runs/{bad_id}")
        assert r.status_code in (400, 404)

    # 3. Security headers & CSP on all endpoints
    t0 = time.perf_counter()
    ov = client.get("/api/v2/overview")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert ov.status_code == 200
    assert elapsed_ms < 500.0
    assert "default-src 'self'" in ov.headers["content-security-policy"]
    assert ov.headers["x-frame-options"] == "DENY"
    ov_data = ov.json()
    assert ov_data["officiality"] == "DEMO_NON_OFFICIAL"
    assert "DEMO" in ov_data["officiality_label"]

    # 4. All 8 leaderboards populated & statistics valid
    lb = client.get("/api/v2/leaderboards").json()
    assert len(lb["leaderboards"]) == 8
    assert lb["officiality"] == "DEMO_NON_OFFICIAL"

    # 5. Evidence verification + tamper detection
    evid = client.get("/api/v2/evidence").json()
    assert evid["event_chain"]["valid"] is True
    bid = evid["bundles"][0]["bundle_id"]
    ver = client.get(f"/api/v2/evidence/{bid}/verify").json()
    assert ver["passed"] is True

    # Tamper with results.json inside bundle and verify API catches corruption
    (ev_root / bid / "results.json").write_text('{"tampered": true}\n', encoding="utf-8")
    ver_tampered = client.get(f"/api/v2/evidence/{bid}/verify").json()
    assert ver_tampered["passed"] is False

    # 6. SSE stream & Last-Event-ID replay
    with client.stream("GET", "/api/v2/events/stream?since_seq=0&max_events=3") as stream_resp:
        assert stream_resp.status_code == 200
        assert "text/event-stream" in stream_resp.headers["content-type"]
        body = "".join(stream_resp.iter_text())
        assert "id: 1" in body and "id: 3" in body and "data: " in body

    with client.stream(
        "GET",
        "/api/v2/events/stream?max_events=2",
        headers={"Last-Event-ID": "3"},
    ) as resume_resp:
        body2 = "".join(resume_resp.iter_text())
        assert "id: 4" in body2 and "id: 5" in body2
        assert "id: 1\n" not in body2

    # 7. New read-only campaign, dataset detail, historical, releases, and CSV export endpoints
    camps = client.get("/api/v2/campaigns")
    assert camps.status_code == 200
    assert camps.json()["count"] >= 1
    assert "max-age=" in camps.headers["cache-control"]
    cid = camps.json()["campaigns"][0]["campaign_id"]
    assert client.get(f"/api/v2/campaigns/{cid}").status_code == 200

    ds_list = client.get("/api/v2/datasets").json()
    assert ds_list["count"] > 0
    did0 = ds_list["datasets"][0]["dataset_id"]
    ds_det = client.get(f"/api/v2/datasets/{did0}")
    assert ds_det.status_code == 200
    assert ds_det.json()["dataset"]["dataset_id"] == did0

    hist = client.get("/api/v2/historical")
    assert hist.status_code == 200
    assert hist.json()["immutable_baseline_tag"] == "v7.1.1"
    assert len(hist.json()["official_archives"]) >= 1

    rel = client.get("/api/v2/releases")
    assert rel.status_code == 200
    assert rel.json()["protocol_version"] == "2.0.0"
    assert rel.json()["sha256sums_entry_count"] >= 1000

    csv_resp = client.get("/api/v2/export/predictive_quality.csv")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    assert "rank,entrant_id,mean_score" in csv_resp.text
    assert client.get("/api/v2/export/not_a_board.csv").status_code == 404

    # 8. Concurrent read clients
    endpoints = ["/api/v2/overview", "/api/v2/leaderboards", "/api/v2/competitors", "/api/v2/datasets", "/api/v2/runs", "/api/v2/health"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda ep: client.get(ep).status_code, endpoints * 3))
    assert all(code == 200 for code in results)


def test_observatory_rate_limit_and_cors_allowlist(tmp_path: Path) -> None:
    store, _, _ = _seed_tmp_app(tmp_path)
    app_rl = create_observatory_app(
        store,
        static_dir=OBS_WEB,
        include_demo=False,
        rate_limit_per_min=3,
        cors_origins=("https://obs.example.com",),
    )
    client = TestClient(app_rl)
    for _ in range(3):
        r = client.get("/api/v2/health", headers={"Origin": "https://obs.example.com"})
        assert r.status_code == 200
        assert r.headers.get("access-control-allow-origin") == "https://obs.example.com"
    blocked = client.get("/api/v2/health")
    assert blocked.status_code == 429
    assert blocked.headers.get("retry-after") == "60"
    assert "default-src 'self'" in blocked.headers["content-security-policy"]


def test_observatory_static_csp_and_playwright_live_render(tmp_path: Path) -> None:
    # Verify static CSP hygiene on Observatory HTML/CSS/JS
    html = (OBS_WEB / "index.html").read_text(encoding="utf-8")
    assert 'style="' not in html
    assert "<script>" not in html
    assert "DEMO — NON-OFFICIAL" in html
    assert "skip-link" in html

    snapshot_txt = (OBS_WEB / "data" / "demo_snapshot.json").read_text(encoding="utf-8")
    assert "C:\\\\" not in snapshot_txt and "/home/" not in snapshot_txt and "AppData" not in snapshot_txt
    snapshot = json.loads(snapshot_txt)
    assert snapshot["officiality"] == "DEMO_NON_OFFICIAL"
    assert len(snapshot["leaderboards"]["leaderboards"]) == 8

    # Probe Playwright Chromium availability; run full desktop + mobile + a11y + 2D/3D browser test if available
    playwright_sync = pytest.importorskip("playwright.sync_api")

    _, app, _ = _seed_tmp_app(tmp_path)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(40):
        if server.started:
            break
        time.sleep(0.1)

    try:
        with playwright_sync.sync_playwright() as p:
            try:
                browser = p.chromium.launch(headless=True)
            except Exception as exc:
                pytest.skip(f"Playwright Chromium browser binary unavailable locally: {exc}")
                return

            console_errors: list[str] = []
            page_errors: list[str] = []
            context = browser.new_context(viewport={"width": 1280, "height": 800}, reduced_motion="reduce")
            page = context.new_page()
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            assert "DEMO — NON-OFFICIAL" in page.locator("#officiality-badge").inner_text()
            assert "PROVISIONAL — NOT FINAL" in page.locator("#provisional-status-badge").inner_text()
            assert "Provisional" in page.locator("#ov-standings-title").inner_text()
            assert "NOT FINAL" in page.locator("#ov-standings-title").inner_text()
            assert page.locator("#kpi-eligible").inner_text() == "10"
            assert page.locator("#motion-toggle-btn").get_attribute("aria-pressed") == "true"
            assert "Resume Motion" in page.locator("#motion-toggle-btn").inner_text()

            # Switch across tabs, test sortable leaderboard, dialog modal, 2D and 3D canvases
            page.click("#tab-leaderboard")
            assert page.locator("#board-select").input_value() == "predictive_quality"
            assert "Overall Composite — Provisional / Incomplete" in page.locator("#opt-overall-board").inner_text()
            assert "PROVISIONAL — NOT FINAL" in page.locator("#leaderboard-cohort-banner").inner_text()
            assert page.locator("#leaderboard-tbody tr").count() == 10
            page.click("#tab-statistics")
            box_2d = page.locator("#canvas-pareto-2d").bounding_box()
            assert box_2d is not None and box_2d["width"] > 200
            page.click("#tab-datasets")
            ds_text = page.locator("#datasets-tbody").inner_text()
            assert "undefined" not in ds_text.lower()

            page.click("#tab-3d")
            box_3d = page.locator("#canvas-universe-3d").bounding_box()
            assert box_3d is not None and box_3d["width"] > 200
            js_src = (OBS_WEB / "observatory.js").read_text(encoding="utf-8")
            assert "?? 0.5" not in js_src
            assert 'd.source_suite || d.source || "OpenML"' in js_src
            assert page.locator("#viz3d-tbody tr").count() == 10
            page.click("#universe-fallback-btn")
            assert page.locator("#universe-fallback-btn").get_attribute("aria-pressed") == "true"

            page.click("#tab-runs")
            page.locator("#runs-tbody button").first.click()
            assert page.locator("#json-inspector-dialog").get_attribute("open") is not None
            page.keyboard.press("Escape")
            assert page.locator("#json-inspector-dialog").get_attribute("open") is None

            # Responsive mobile layout check (390x844)
            page.set_viewport_size({"width": 390, "height": 844})
            page.click("#tab-overview")
            overflow = page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 2")
            assert overflow is True

            assert console_errors == [], f"Console errors: {console_errors}"
            assert page_errors == [], f"Page errors: {page_errors}"
            browser.close()
    finally:
        server.should_exit = True
        th.join(timeout=3.0)
