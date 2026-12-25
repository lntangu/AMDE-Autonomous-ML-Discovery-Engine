"""Tests for V8-OBS-WEB read-only loopback observability snapshot and HTTP server."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.error
import urllib.request

import pytest

from amde.aim_ultra.archive import QdParetoArchive
from amde.aim_ultra.contracts import AuthorityRole, ContractValidationError, SplitRole
from amde.aim_ultra.interfaces import ArchiveEntry
from amde.aim_ultra.ledger_wal import WalEventLedger
from amde.aim_ultra.memory_index import HybridSemanticMemoryIndex, IndexedRecord
from amde.aim_ultra.observability import (
    build_observability_snapshot,
    create_observability_server,
    render_observability_html,
)


def _fetch(url: str, *, method: str = "GET", headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()


def test_observability_refuses_non_loopback_hosts(tmp_path: Path) -> None:
    for bad in ("0.0.0.0", "192.168.1.1", "example.com", ""):
        with pytest.raises(ContractValidationError, match="non-loopback"):
            create_observability_server(tmp_path, host=bad, port=0)


def test_observability_snapshot_html_escaping_and_read_only_http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    monkeypatch.setenv("HOME", str(empty_home))
    monkeypatch.setenv("USERPROFILE", str(empty_home))
    for k in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "GITHUB_TOKEN", "GH_TOKEN", "OPENML_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    wal_dir = tmp_path / "ledger"
    wal_dir.mkdir(parents=True, exist_ok=True)
    wal = WalEventLedger(wal_dir / "aim_ultra_events.sqlite")
    try:
        wal.append(
            "<script>alert(1)</script>",
            {"note": "safe"},
            actor_role=AuthorityRole.VERIFIER,
        )
    finally:
        wal.close()

    arch = QdParetoArchive("obs_arch", max_entries=4)
    arch.insert(
        ArchiveEntry(
            entry_id="e1",
            niche_key=(0,),
            descriptor=(0.1,),
            fitness=0.9,
            complexity=3.0,
            payload={"op": "add"},
            generator_family="quad",
            split_role=SplitRole.TRAIN.value,
            source_role=AuthorityRole.VERIFIER,
        )
    )
    sem = HybridSemanticMemoryIndex("obs_idx", embedding_dim=16)
    sem.index_record(
        IndexedRecord(
            record_id="r1",
            source_kind="knowledge_entry",
            kind="verified_fact",
            text="test fact",
            generator_family="quad",
            split_role=SplitRole.TRAIN.value,
            source_role=AuthorityRole.VERIFIER,
            verified=True,
        )
    )

    snap = build_observability_snapshot(tmp_path, archive=arch, semantic_index=sem)
    assert snap["read_only"] is True
    assert snap["archive"]["size"] == 1
    assert snap["semantic_index"]["size"] == 1
    page = render_observability_html(snap)
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "No Kaggle credentials detected" in page
    assert 'name="color-scheme" content="light dark"' in page
    assert "@container (width < 600px)" in page

    srv = create_observability_server(tmp_path, host="127.0.0.1", port=0, archive=arch, semantic_index=sem)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        st, hdrs, body = _fetch(f"{base}/")
        assert st == 200
        assert "default-src 'none'" in hdrs.get("Content-Security-Policy", "")
        assert hdrs.get("X-Content-Type-Options") == "nosniff"
        assert b"&lt;script&gt;alert(1)&lt;/script&gt;" in body

        st_j, _, body_j = _fetch(f"{base}/api/snapshot")
        assert st_j == 200
        parsed = json.loads(body_j.decode("utf-8"))
        assert parsed["read_only"] is True and parsed["archive"]["size"] == 1

        st_l, _, _ = _fetch(f"{base}/api/ledger?limit=5")
        assert st_l == 200
        st_bad_lim, _, _ = _fetch(f"{base}/api/ledger?limit=99999")
        assert st_bad_lim == 400
        for bad_q in ("?limit=0", "?limit=abc", "?limit=", "?limit=1&limit=2"):
            st_bq, _, _ = _fetch(f"{base}/api/ledger{bad_q}")
            assert st_bq == 400, bad_q
        st_404, _, _ = _fetch(f"{base}/unknown")
        assert st_404 == 404
        st_head, _, body_h = _fetch(f"{base}/api/health", method="HEAD")
        assert st_head == 200 and body_h == b""
        st_post, hdrs_p, _ = _fetch(f"{base}/api/snapshot", method="POST")
        assert st_post == 405 and "GET, HEAD" in hdrs_p.get("Allow", "")
        assert hdrs_p.get("Connection") == "close"
        st_trace, hdrs_t, _ = _fetch(f"{base}/api/health", method="TRACE")
        assert st_trace == 405 and "GET, HEAD" in hdrs_t.get("Allow", "")
        # DNS rebinding, wrong-port, and duplicate Host header checks over raw socket
        import socket as _sock
        st_host, _, _ = _fetch(f"{base}/api/health", headers={"Host": "evil.example:80"})
        assert st_host == 403
        st_port, _, _ = _fetch(f"{base}/api/health", headers={"Host": "127.0.0.1:9999"})
        assert st_port == 403
        with _sock.create_connection(("127.0.0.1", port), timeout=5.0) as s:
            s.sendall(
                f"GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nHost: evil.example\r\nConnection: close\r\n\r\n".encode("ascii")
            )
            raw_resp = s.recv(4096)
        assert b"403 Forbidden" in raw_resp
        # POST with body must close cleanly with 405
        with _sock.create_connection(("127.0.0.1", port), timeout=5.0) as s:
            s.sendall(
                f"POST /api/snapshot HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: 4\r\n\r\ntest".encode("ascii")
            )
            raw_post = s.recv(4096)
        assert b"405 Method Not Allowed" in raw_post and b"Connection: close" in raw_post
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=3.0)

    # IPv6 loopback check (skip cleanly only if host lacks ::1 socket support)
    try:
        srv6 = create_observability_server(tmp_path, host="::1", port=0)
    except OSError:
        return
    port6 = srv6.server_address[1]
    t6 = threading.Thread(target=srv6.serve_forever, daemon=True)
    t6.start()
    try:
        st6, _, _ = _fetch(f"http://[::1]:{port6}/api/health")
        assert st6 == 200
    finally:
        srv6.shutdown()
        srv6.server_close()
        t6.join(timeout=3.0)
