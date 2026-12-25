"""V8-OBS-WEB: Read-only, loopback-only observability snapshot & stdlib HTTP dashboard.

Projects canonical `cli.py` read-only views (`WalEventLedger`, `FailureAtlas`, `ModelRegistry`,
`ResourceControllerV2`, `ExternalProviderRegistry`, `KaggleProviderAdapter`), plus optional
in-process `ArchiveContract` and `HybridSemanticMemoryIndex` stats, with zero external
dependencies and zero eager `torch` imports.

Security invariants:
- Strictly refuses non-loopback bind hosts (only `127.0.0.1` and `::1` accepted).
- Enforces `Host`-header allowlist (`127.0.0.1`, `localhost`, `[::1]`) against DNS rebinding.
- Permits `GET` and `HEAD` only (`405 Method Not Allowed` for all mutating HTTP verbs).
- Strict CSP (`default-src 'none'; style-src 'unsafe-inline'; ...`) with ZERO JavaScript.
- Every dynamic HTML value passes through `html.escape(..., quote=True)`.
- Every JSON snapshot passes through `scan_forbidden_keys(...)` and strict RFC 8259 JSON.
- Never creates missing SQLite databases or mutates workspace state.
"""

from __future__ import annotations

import html
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import socket
from typing import Any, Mapping
from urllib.parse import parse_qs, urlparse

from .cli import (
    project_amf,
    project_failures,
    project_kaggle,
    project_ledger,
    project_providers,
    project_resources,
    project_status,
    validate_cli_path,
)
from .contracts import (
    ContractValidationError,
    SCHEMA_VERSION,
    TamperDetectedError,
    scan_forbidden_keys,
    strict_canonical_json,
    utc_now_iso,
)
from .interfaces import ArchiveContract
from .memory_index import HybridSemanticMemoryIndex
import sqlite3

_LOOPBACK_BIND_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1"})
_ALLOWED_HOST_HEADER_RE = re.compile(
    r"^(127\.0\.0\.1|localhost|\[::1\])(?::([0-9]{1,5}))?$",
    re.IGNORECASE,
)

_CSP_HEADER = (
    "default-src 'none'; "
    "style-src 'unsafe-inline'; "
    "base-uri 'none'; "
    "form-action 'none'; "
    "frame-ancestors 'none'"
)


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _validate_limit(raw_vals: list[str] | None, *, default: int = 20, max_val: int = 200) -> int:
    if not raw_vals:
        return default
    if len(raw_vals) != 1:
        raise ContractValidationError("Duplicate 'limit' query parameter rejected")
    txt = raw_vals[0].strip()
    if not re.fullmatch(r"[0-9]+", txt):
        raise ContractValidationError(f"Invalid 'limit' value: {raw_vals[0]!r}")
    num = int(txt)
    if num < 1 or num > max_val:
        raise ContractValidationError(f"'limit' out of range 1..{max_val}: {num}")
    return num


def build_observability_snapshot(
    work_dir: str | Path,
    *,
    catalog_path: str | Path | None = None,
    ledger_limit: int = 20,
    failure_limit: int = 50,
    verify_ledger: bool = False,
    archive: ArchiveContract | None = None,
    semantic_index: HybridSemanticMemoryIndex | None = None,
) -> dict[str, Any]:
    """Assemble a strictly read-only, secret-scanned observability snapshot."""
    root = validate_cli_path(str(work_dir), field_name="work_dir", must_exist=False, expect_kind="dir")
    status = project_status(root, verify=bool(verify_ledger))
    ledger = project_ledger(root, limit=ledger_limit, verify=bool(verify_ledger))
    failures = project_failures(root, limit=failure_limit)
    amf = project_amf(catalog_path=catalog_path, work_dir=root)
    resources = project_resources()
    providers = project_providers()
    kaggle = project_kaggle()

    snapshot: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "view": "aim_ultra_observability_snapshot",
        "captured_at": utc_now_iso(),
        "read_only": True,
        "work_dir": str(root),
        "status": status,
        "ledger": ledger,
        "failures": failures,
        "amf": amf,
        "resources": resources,
        "providers": providers,
        "kaggle": kaggle,
        "archive": archive.stats() if archive is not None else None,
        "semantic_index": semantic_index.stats() if semantic_index is not None else None,
    }
    scan_forbidden_keys(snapshot)
    # Validate strict RFC 8259 serializability (rejects NaN/Inf).
    strict_canonical_json(snapshot)
    return snapshot


def _render_kv_rows(pairs: list[tuple[str, Any]]) -> str:
    return "\n".join(
        f"<tr><th scope=\"row\">{_esc(k)}</th><td>{_esc(v)}</td></tr>"
        for k, v in pairs
    )


def render_observability_html(snapshot: Mapping[str, Any]) -> str:
    """Render semantic, zero-JS, dark/light-aware HTML5 dashboard from a verified snapshot."""
    status = snapshot.get("status") or {}
    ledger = snapshot.get("ledger") or {}
    failures = snapshot.get("failures") or {}
    resources = snapshot.get("resources") or {}
    kaggle = snapshot.get("kaggle") or {}
    providers = snapshot.get("providers") or {}
    archive = snapshot.get("archive")
    sem_idx = snapshot.get("semantic_index")

    ledger_head = (status.get("ledger") or {}).get("fast_head") or {}
    fail_sum = failures.get("summary") or {}
    host = resources.get("host_resources") or {}
    auth = kaggle.get("auth_status") or {}
    prov_raw = providers.get("providers") or {}
    events = ledger.get("events") or []

    overview_rows = _render_kv_rows(
        [
            ("Work dir", snapshot.get("work_dir", "")),
            ("Captured at (UTC)", snapshot.get("captured_at", "")),
            ("WAL ledger present", (status.get("ledger") or {}).get("present", False)),
            ("WAL head seq", ledger_head.get("head_seq", "—")),
            ("Failure Atlas total", fail_sum.get("total", 0)),
            ("Host logical CPUs", host.get("logical_cpus", "—")),
            ("Host free RAM (GiB)", host.get("free_ram_gib", "—")),
            ("Kaggle live status", kaggle.get("live_execution_status", "UNKNOWN")),
            ("Kaggle configured", auth.get("configured", False)),
            ("Archive size", archive.get("size", 0) if isinstance(archive, Mapping) else "not attached"),
            (
                "Semantic index size",
                f"{sem_idx.get('size', 0)} ({sem_idx.get('embedding_backend', '')})"
                if isinstance(sem_idx, Mapping)
                else "not attached",
            ),
        ]
    )

    event_rows = "\n".join(
        f"<tr><th scope=\"row\">{_esc(ev.get('seq', ''))}</th>"
        f"<td>{_esc(ev.get('event_type', ''))}</td>"
        f"<td>{_esc(ev.get('actor_role', ''))}</td>"
        f"<td>{_esc(ev.get('ts', ''))}</td></tr>"
        for ev in events[:50]
    ) or '<tr><th scope="row">—</th><td colspan="3">No ledger events recorded</td></tr>'

    if isinstance(prov_raw, Mapping):
        provider_rows = "\n".join(
            f"<tr><th scope=\"row\">{_esc(pid)}</th>"
            f"<td>{_esc(info.get('configured', False) if isinstance(info, Mapping) else False)}</td>"
            f"<td>{_esc(info.get('cli_available', False) if isinstance(info, Mapping) else False)}</td>"
            f"<td>{_esc(info.get('sdk_available', False) if isinstance(info, Mapping) else False)}</td>"
            f"<td>{_esc(info.get('detail', '') if isinstance(info, Mapping) else info)}</td></tr>"
            for pid, info in sorted(prov_raw.items())
        ) or '<tr><th scope="row">—</th><td colspan="4">No providers reported</td></tr>'
    else:
        provider_rows = '<tr><th scope="row">—</th><td colspan="4">No providers reported</td></tr>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>AIM ULTRA — Read-Only Observability</title>
<style>
:root {{
  --bg-light: #f8fafc;
  --bg-dark: #0f172a;
  --surface-light: #ffffff;
  --surface-dark: #1e293b;
  --fg-light: #0f172a;
  --fg-dark: #e2e8f0;
  --muted-light: #475569;
  --muted-dark: #94a3b8;
  --border-light: #cbd5e1;
  --border-dark: #334155;
  --accent-light: #1d4ed8;
  --accent-dark: #60a5fa;
  --bg: var(--bg-light);
  --surface: var(--surface-light);
  --fg: var(--fg-light);
  --muted: var(--muted-light);
  --border: var(--border-light);
  --accent: var(--accent-light);
  color-scheme: light dark;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: var(--bg-dark);
    --surface: var(--surface-dark);
    --fg: var(--fg-dark);
    --muted: var(--muted-dark);
    --border: var(--border-dark);
    --accent: var(--accent-dark);
  }}
}}
@supports (color: light-dark(white, black)) {{
  :root {{
    --bg: light-dark(var(--bg-light), var(--bg-dark));
    --surface: light-dark(var(--surface-light), var(--surface-dark));
    --fg: light-dark(var(--fg-light), var(--fg-dark));
    --muted: light-dark(var(--muted-light), var(--muted-dark));
    --border: light-dark(var(--border-light), var(--border-dark));
    --accent: light-dark(var(--accent-light), var(--accent-dark));
  }}
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  font-family: system-ui, -apple-system, Segoe UI, sans-serif;
  background: var(--bg);
  color: var(--fg);
  line-height: 1.5;
}}
header, main {{ max-inline-size: 72rem; margin-inline: auto; padding: 1.25rem; }}
h1 {{ margin: 0 0 0.25rem; font-size: 1.5rem; }}
.subtitle {{ margin: 0; color: var(--muted); font-size: 0.9rem; }}
nav a {{ color: var(--accent); margin-inline-end: 1rem; }}
section {{ margin-block: 1.5rem; background: var(--surface); border: 1px solid var(--border); border-radius: 0.5rem; padding: 1rem; }}
h2 {{ margin-block: 0 0.75rem; font-size: 1.125rem; }}
.table-wrapper {{ overflow: auto; max-inline-size: 100%; max-block-size: min(500px, 80vh); container-type: inline-size; }}
table {{ inline-size: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.9rem; }}
caption {{ text-align: start; font-weight: 600; padding-block-end: 0.5rem; color: var(--muted); }}
th, td {{ padding: 0.5rem 0.75rem; border-block-end: 1px solid var(--border); text-align: start; vertical-align: top; }}
thead {{ position: sticky; inset-block-start: 0; z-index: 1; background: var(--surface); }}
tbody th {{ position: sticky; inset-inline-start: 0; background: var(--surface); font-weight: 600; }}
@container (width < 600px) {{
  table, thead, tbody, tr, th, td {{ display: block; }}
  thead {{ display: none; }}
  tr {{ margin-block-end: 1rem; border: 1px solid var(--border); border-radius: 0.375rem; }}
  tbody th {{ position: sticky; inset-block-start: 0; z-index: 2; border-block-end: 1px solid var(--border); }}
  .events-table {{ --label-2: "Event Type"; --label-3: "Actor Role"; --label-4: "Timestamp"; }}
  .events-table td:nth-child(2)::before {{ content: var(--label-2) ": "; font-weight: 600; }}
  .events-table td:nth-child(3)::before {{ content: var(--label-3) ": "; font-weight: 600; }}
  .events-table td:nth-child(4)::before {{ content: var(--label-4) ": "; font-weight: 600; }}
  .providers-table {{ --label-2: "Configured"; --label-3: "CLI"; --label-4: "SDK"; --label-5: "Detail"; }}
  .providers-table td:nth-child(2)::before {{ content: var(--label-2) ": "; font-weight: 600; }}
  .providers-table td:nth-child(3)::before {{ content: var(--label-3) ": "; font-weight: 600; }}
  .providers-table td:nth-child(4)::before {{ content: var(--label-4) ": "; font-weight: 600; }}
  .providers-table td:nth-child(5)::before {{ content: var(--label-5) ": "; font-weight: 600; }}
}}
</style>
</head>
<body>
<header>
  <h1>AIM ULTRA — Read-Only Observability</h1>
  <p class="subtitle">Loopback-only local telemetry view (no mutations, zero JS, strict CSP).</p>
  <nav aria-label="JSON endpoints">
    <a href="/api/snapshot">/api/snapshot</a>
    <a href="/api/ledger?limit=20">/api/ledger</a>
    <a href="/api/failures?limit=50">/api/failures</a>
    <a href="/api/health">/api/health</a>
  </nav>
</header>
<main>
  <section>
    <h2>Platform Overview</h2>
    <div tabindex="0" role="region" aria-labelledby="overview-caption" class="table-wrapper">
      <table>
        <caption id="overview-caption">Live read-only control-plane metrics</caption>
        <thead><tr><th scope="col">Metric</th><th scope="col">Value</th></tr></thead>
        <tbody>{overview_rows}</tbody>
      </table>
    </div>
  </section>
  <section>
    <h2>Recent WAL Ledger Events</h2>
    <div tabindex="0" role="region" aria-labelledby="events-caption" class="table-wrapper">
      <table class="events-table">
        <caption id="events-caption">Latest hash-chained event records</caption>
        <thead><tr><th scope="col">Seq</th><th scope="col">Event Type</th><th scope="col">Actor Role</th><th scope="col">Timestamp</th></tr></thead>
        <tbody>{event_rows}</tbody>
      </table>
    </div>
  </section>
  <section>
    <h2>External Providers</h2>
    <div tabindex="0" role="region" aria-labelledby="providers-caption" class="table-wrapper">
      <table class="providers-table">
        <caption id="providers-caption">Read-only connector readiness (no credentials exposed)</caption>
        <thead><tr><th scope="col">Provider</th><th scope="col">Configured</th><th scope="col">CLI</th><th scope="col">SDK</th><th scope="col">Detail</th></tr></thead>
        <tbody>{provider_rows}</tbody>
      </table>
    </div>
  </section>
</main>
</body>
</html>
"""


def create_observability_server(
    work_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    catalog_path: str | Path | None = None,
    archive: ArchiveContract | None = None,
    semantic_index: HybridSemanticMemoryIndex | None = None,
) -> ThreadingHTTPServer:
    """Create a loopback-only, read-only `ThreadingHTTPServer` serving AIM ULTRA observability views."""
    if host not in _LOOPBACK_BIND_HOSTS:
        raise ContractValidationError(
            f"Refusing non-loopback bind host {host!r}; allowed={sorted(_LOOPBACK_BIND_HOSTS)}"
        )
    if isinstance(port, bool) or not isinstance(port, int) or port < 0 or port > 65535:
        raise ContractValidationError(f"Invalid port: {port!r}")
    root = validate_cli_path(str(work_dir), field_name="work_dir", must_exist=False, expect_kind="dir")

    class _ReadOnlyObsHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 10.0

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep stderr clean and avoid logging request URLs/headers.

        def _send_bytes(
            self,
            status: HTTPStatus,
            body: bytes,
            content_type: str,
            *,
            extra_headers: Mapping[str, str] | None = None,
            head_only: bool = False,
            force_close: bool = False,
        ) -> None:
            self.send_response(int(status))
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Security-Policy", _CSP_HEADER)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            if force_close or int(status) >= 400:
                self.send_header("Connection", "close")
                self.close_connection = True
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.end_headers()
            if not head_only:
                self.wfile.write(body)

        def _send_json(
            self,
            status: HTTPStatus,
            obj: Mapping[str, Any],
            *,
            extra_headers: Mapping[str, str] | None = None,
            head_only: bool = False,
            force_close: bool = False,
        ) -> None:
            scan_forbidden_keys(obj)
            raw = (strict_canonical_json(dict(obj)) + "\n").encode("utf-8")
            self._send_bytes(
                status,
                raw,
                "application/json; charset=utf-8",
                extra_headers=extra_headers,
                head_only=head_only,
                force_close=force_close,
            )

        def _check_host(self) -> bool:
            all_hosts = self.headers.get_all("Host") or []
            if len(all_hosts) != 1:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden_host_header"}, force_close=True)
                return False
            m = _ALLOWED_HOST_HEADER_RE.fullmatch(all_hosts[0].strip())
            if m is None:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden_host_header"}, force_close=True)
                return False
            port_str = m.group(2)
            if port_str is not None:
                hdr_port = int(port_str)
                if hdr_port < 1 or hdr_port > 65535 or hdr_port != self.server.server_address[1]:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden_host_header"}, force_close=True)
                    return False
            return True

        def _reject_method(self) -> None:
            self._send_json(
                HTTPStatus.METHOD_NOT_ALLOWED,
                {"error": "read_only_server_method_not_allowed"},
                extra_headers={"Allow": "GET, HEAD"},
                force_close=True,
            )

        def _dispatch(self, *, head_only: bool) -> None:
            if not self._check_host():
                return
            parsed = urlparse(self.path)
            route = parsed.path
            qs = parse_qs(parsed.query, keep_blank_values=True)
            try:
                if route == "/api/health":
                    self._send_json(
                        HTTPStatus.OK,
                        {"ok": True, "read_only": True, "view": "aim_ultra_obs_web"},
                        head_only=head_only,
                    )
                    return
                if route == "/api/snapshot":
                    snap = build_observability_snapshot(
                        root,
                        catalog_path=catalog_path,
                        archive=archive,
                        semantic_index=semantic_index,
                    )
                    self._send_json(HTTPStatus.OK, snap, head_only=head_only)
                    return
                if route == "/api/ledger":
                    lim = _validate_limit(qs.get("limit"), default=20, max_val=200)
                    data = project_ledger(root, limit=lim, verify=False)
                    self._send_json(HTTPStatus.OK, data, head_only=head_only)
                    return
                if route == "/api/failures":
                    lim = _validate_limit(qs.get("limit"), default=50, max_val=200)
                    data = project_failures(root, limit=lim)
                    self._send_json(HTTPStatus.OK, data, head_only=head_only)
                    return
                if route == "/":
                    snap = build_observability_snapshot(
                        root,
                        catalog_path=catalog_path,
                        archive=archive,
                        semantic_index=semantic_index,
                    )
                    page = render_observability_html(snap).encode("utf-8")
                    self._send_bytes(
                        HTTPStatus.OK,
                        page,
                        "text/html; charset=utf-8",
                        head_only=head_only,
                    )
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"}, head_only=head_only)
            except ContractValidationError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}, head_only=head_only, force_close=True)
            except (sqlite3.Error, OSError, TamperDetectedError) as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"projection_error:{type(exc).__name__}"},
                    head_only=head_only,
                    force_close=True,
                )

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch(head_only=False)

        def do_HEAD(self) -> None:  # noqa: N802
            self._dispatch(head_only=True)

        def do_POST(self) -> None:  # noqa: N802
            self._reject_method()

        def do_PUT(self) -> None:  # noqa: N802
            self._reject_method()

        def do_PATCH(self) -> None:  # noqa: N802
            self._reject_method()

        def do_DELETE(self) -> None:  # noqa: N802
            self._reject_method()

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._reject_method()

        def do_TRACE(self) -> None:  # noqa: N802
            self._reject_method()

    class _ObsHTTPServer(ThreadingHTTPServer):
        daemon_threads = True

    class _ObsIPv6HTTPServer(_ObsHTTPServer):
        address_family = socket.AF_INET6

    if host == "::1":
        return _ObsIPv6HTTPServer((host, port), _ReadOnlyObsHandler)
    return _ObsHTTPServer((host, port), _ReadOnlyObsHandler)


__all__ = [
    "build_observability_snapshot",
    "create_observability_server",
    "render_observability_html",
]
