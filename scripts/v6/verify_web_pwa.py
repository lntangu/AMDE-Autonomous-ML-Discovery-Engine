"""Verify the static AMDE V7.1 Stable (7.1.1) PWA bundle over local HTTP."""

from __future__ import annotations

import functools
import hashlib
import http.server
import json
import re
import socketserver
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def _reject_nonfinite_json(token: str) -> None:
    raise ValueError(f"Non-RFC8259 JSON constant forbidden in browser bundles: {token}")


def main() -> int:
    handler = functools.partial(_QuietHandler, directory=str(WEB))
    with socketserver.TCPServer(("127.0.0.1", 0), handler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            routes = [
                "/index.html",
                "/styles.css",
                "/app.js",
                "/manifest.webmanifest",
                "/sw.js",
                "/robots.txt",
                "/sitemap.xml",
                "/404.html",
                "/_headers",
                "/icons/icon.svg",
                "/icons/icon-192.png",
                "/icons/icon-512.png",
                "/assets/architecture.svg",
                "/assets/og-card.png",
                "/data/research_results.json",
                "/data/arena_display.json",
                "/data/arena_leaderboard.json",
                "/data/demo_runs.json",
                "/data/v7_1_confirmatory.json",
            ]
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            fetched: dict[str, bytes] = {}
            for route in routes:
                with opener.open(base + route, timeout=5) as resp:
                    assert resp.status == 200, f"Unexpected HTTP {resp.status} for {route}"
                    fetched[route] = resp.read()

            html = fetched["/index.html"].decode("utf-8")
            html_404 = fetched["/404.html"].decode("utf-8")
            css = fetched["/styles.css"].decode("utf-8")
            js_txt = fetched["/app.js"].decode("utf-8")
            sw_txt = fetched["/sw.js"].decode("utf-8")
            headers_txt = fetched["/_headers"].decode("utf-8")
            manifest = json.loads(
                fetched["/manifest.webmanifest"].decode("utf-8"),
                parse_constant=_reject_nonfinite_json,
            )
            data = json.loads(
                fetched["/data/research_results.json"].decode("utf-8"),
                parse_constant=_reject_nonfinite_json,
            )
            arena_display = json.loads(
                fetched["/data/arena_display.json"].decode("utf-8"),
                parse_constant=_reject_nonfinite_json,
            )
            arena_data = json.loads(
                fetched["/data/arena_leaderboard.json"].decode("utf-8"),
                parse_constant=_reject_nonfinite_json,
            )
            demo_data = json.loads(
                fetched["/data/demo_runs.json"].decode("utf-8"),
                parse_constant=_reject_nonfinite_json,
            )
            v71_data = json.loads(
                fetched["/data/v7_1_confirmatory.json"].decode("utf-8"),
                parse_constant=_reject_nonfinite_json,
            )

            # Verify PNG and SVG signatures
            assert fetched["/icons/icon-192.png"][:8] == b"\x89PNG\r\n\x1a\n"
            assert fetched["/icons/icon-512.png"][:8] == b"\x89PNG\r\n\x1a\n"
            assert fetched["/assets/og-card.png"][:8] == b"\x89PNG\r\n\x1a\n"
            assert "<svg" in fetched["/assets/architecture.svg"].decode("utf-8")
            assert demo_data["execution_disclosure"] == "PRECOMPUTED_REAL_AMDE_EXECUTION_ZERO_SERVER_PYTHON"
            assert demo_data["version"] == "7.1.1", f"Unexpected demo_runs version: {demo_data['version']}"
            assert v71_data["schema"] == "amde-v7-1-confirmatory-display-v1"
            assert v71_data["version"] == "7.1.1", f"Unexpected v7_1_confirmatory version: {v71_data['version']}"
            assert v71_data["cuda_used"] is False
            assert len(v71_data["human_baselines"]) == 9
            src_v71 = ROOT / "reports" / "v7" / "omega_confirmatory_v2_frozen_lr.json"
            assert v71_data["source_provenance"]["source_sha256"] == hashlib.sha256(
                src_v71.read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            for section_key in ("tabular_quickstart_run", "tabular_regression_quickstart_run"):
                pareto_preview = demo_data[section_key]["pareto_frontier_preview"]
                assert isinstance(pareto_preview, list) and len(pareto_preview) >= 1, f"Expected valid Pareto preview for {section_key}"
                for idx, p in enumerate(pareto_preview):
                    fam = str(p.get("family") or "").strip().lower()
                    assert fam and fam not in {"unknown", "none", "null"}, f"Placeholder Pareto family at {idx}: {p}"
                    assert float(p["latency_ms"]) > 0.0 and float(p["memory_mb"]) > 0.0, f"Invalid zero Pareto row at {idx}: {p}"

            # Verify compact browser Arena display dataset and zero 8.7 MiB precache bloat
            assert len(fetched["/data/arena_display.json"]) < 150_000, "arena_display.json exceeded 150 KB compact cap"
            expected_lb_sha = hashlib.sha256(fetched["/data/arena_leaderboard.json"]).hexdigest()
            assert arena_display["source_provenance"]["arena_leaderboard_sha256"] == expected_lb_sha
            assert "./data/arena_display.json" in sw_txt and "arena_leaderboard.json" not in sw_txt
            assert "./data/v7_1_confirmatory.json" in sw_txt
            assert "amde-v7-1-" in sw_txt, "Service worker cache name must be bumped for V7.1"
            assert 'fetch("./data/arena_display.json")' in js_txt and 'fetch("./data/arena_leaderboard.json")' not in js_txt
            assert 'fetch("./data/v7_1_confirmatory.json")' in js_txt
            assert "amde-automl==7.1.1" in html and "amde-automl==6.0.0" not in html

            # Verify manifest fields
            assert manifest["display"] == "standalone"
            assert len(manifest["icons"]) == 3

            # Verify strict CSP / zero-tracking / zero-remote-exec security headers and valid _headers syntax
            assert "Content-Security-Policy:" in headers_txt
            assert "X-Frame-Options: DENY" in headers_txt
            assert "object-src 'none'" in headers_txt
            assert "*/" not in headers_txt, "Invalid comment terminator '*/' in _headers"
            assert "Cache-Control: no-cache" in headers_txt
            assert 'style="' not in html, "Inline style attribute violates CSP style-src 'self' in index.html"
            assert 'style="' not in html_404, "Inline style attribute violates CSP style-src 'self' in 404.html"

            # Verify all required UI sections & responsive/a11y rules
            required_ids = [
                'id="landing"',
                'id="overview"',
                'id="v7-1-confirmatory"',
                'id="dashboard"',
                'id="experiments"',
                'id="arena"',
                'id="arena-official-automl-iid-tbody"',
                'id="arena-official-discovery-tbody"',
                'id="arena-official-novelty-tbody"',
                'id="arena-v1-historical-tbody"',
                'id="sample-explorer"',
                'id="architecture"',
                'id="docs"',
                'id="install"',
                'id="assistant"',
                'id="devices"',
                'id="limitations"',
                'id="privacy"',
            ]
            for marker in required_ids:
                assert marker in html, f"Missing required section marker: {marker}"
            assert "min-height: 44px" in css
            assert "@media (min-width: 720px)" in css
            assert "prefers-reduced-motion" in css
            assert "max-width: 100%" in css
            assert "[hidden]" in css and "display: none !important" in css

            # Verify no local filesystem leaks or secrets inside any served text asset
            for route, raw in fetched.items():
                if route.endswith((".png",)):
                    continue
                txt = raw.decode("utf-8")
                assert "/mnt/" not in txt, f"Local mount path leaked in {route}"
                assert "/home/" not in txt, f"Home path leaked in {route}"
                assert not re.search(r"ghp_[A-Za-z0-9]{10,}", txt), f"Token pattern in {route}"

            # Verify data integrity matches Campaign 2 manifest
            assert len(data["experiment1"]["methods"]) == 8
            assert len(data["experiment2"]["baselines_ood"]) == 9
            assert data["experiment3"]["meta_gate_status"] == "REJECTED_ROLLBACK"
            assert data["data_provenance"]["ledger_verified"] is True
            for champ in ("automl", "discovery", "novelty"):
                sec = arena_data["official_championships"][champ]
                if sec["official_run_count"] == 0:
                    assert sec["status"] == "NO OFFICIAL CHAMPIONSHIP RESULTS YET", (champ, sec["status"])
                else:
                    assert sec["status"] == "OFFICIAL_SANDBOXED_VERIFIED", (champ, sec["status"])
                    assert sec.get("verdict") in (
                        "VERIFIED_WINNER",
                        "VERIFIED_TIE",
                        "INCONCLUSIVE",
                        "INCOMPLETE",
                    ), (champ, sec.get("verdict"))

            display_kb = (
                sum(len(v) for k, v in fetched.items() if k != "/data/arena_leaderboard.json") / 1024
            )
            print(
                f"WEB_PWA_VERIFY PASS: {len(routes)} routes HTTP 200, "
                f"browser_display_bundle_kb={display_kb:.1f} KiB, "
                f"total_repo_web_kb={sum(len(v) for v in fetched.values()) / 1024:.1f} KiB"
            )
        finally:
            httpd.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
