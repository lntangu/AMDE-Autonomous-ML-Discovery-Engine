"""V7.5 Foundation regression tests: C6 CLI entrypoints, job taskkill timeout, legacy import hygiene, and WAL slices."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import tomllib
from unittest.mock import patch

import pytest

from amde.aim_ultra import cli as ultra_cli
from amde.aim_ultra.evidence import AppendOnlyEventLedger, ArtifactStore as LegacyArtifactStore
from amde.aim_ultra.artifacts import ArtifactStore as CanonicalArtifactStore
from amde.aim_ultra.resources import CentralResourceController
from amde.aim_ultra.resource_v2 import ResourceControllerV2
from amde.aim_ultra.workflows import run_amf_vertical_slice, run_discovery_vertical_slice
from amde.runtime import job as runtime_job

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_c6_pyproject_registers_ultra_cli_entrypoints() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = pyproject["project"]["scripts"]
    assert scripts["amde-ultra"] == "amde.aim_ultra.cli:main"
    assert scripts["aim-ultra"] == "amde.aim_ultra.cli:main"
    assert scripts["amde"] == "amde.cli:main"

    with pytest.raises(SystemExit) as exc:
        ultra_cli.main(["--help"])
    assert exc.value.code == 0


def test_v75_runtime_job_taskkill_has_bounded_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    real_os = runtime_job.os

    class _FakeNtOs:
        name = "nt"

        def __getattr__(self, attr: str) -> object:
            return getattr(real_os, attr)

    monkeypatch.setattr(runtime_job, "os", _FakeNtOs())
    monkeypatch.setattr(runtime_job, "default_pid_alive", lambda pid: True)
    monkeypatch.setattr(runtime_job, "validate_process_identity", lambda *a, **kw: (True, "ok"))

    seen_kwargs: list[dict[str, object]] = []

    def _fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen_kwargs.append({"cmd": cmd, **kwargs})
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=float(kwargs["timeout"]))  # type: ignore[arg-type]

    with patch.object(runtime_job.subprocess, "run", side_effect=_fake_run):
        res = runtime_job.terminate_process_tree(pid=999999, timeout=1.5)

    assert len(seen_kwargs) == 1
    assert seen_kwargs[0]["cmd"][:3] == ["taskkill", "/PID", "999999"]
    assert isinstance(seen_kwargs[0]["timeout"], float)
    assert float(seen_kwargs[0]["timeout"]) == 2.0
    assert any("taskkill timeout" in err for err in res["errors"])
    assert res["success"] is False

    # Upper clamp (timeout=30.0 -> 10.0) and explicit OSError recording
    seen_kwargs.clear()

    def _fake_oserr(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen_kwargs.append({"cmd": cmd, **kwargs})
        raise OSError("access denied")

    with patch.object(runtime_job.subprocess, "run", side_effect=_fake_oserr):
        res_hi = runtime_job.terminate_process_tree(pid=999998, timeout=30.0)
    assert len(seen_kwargs) == 1
    assert float(seen_kwargs[0]["timeout"]) == 10.0
    assert any("taskkill os error" in err for err in res_hi["errors"])
    assert res_hi["success"] is False


def test_v75_connectors_block_https_downgrade_and_oversized_body() -> None:
    import io
    import urllib.request
    from amde.aim_ultra.contracts import ContractValidationError
    from amde.aim_ultra.providers.base import ProviderError
    from amde.aim_ultra.providers.connectors import _HttpsOnlyRedirectHandler, _read_bounded_bytes

    handler = _HttpsOnlyRedirectHandler()
    req = urllib.request.Request("https://example.com/start", method="GET")
    with pytest.raises(ContractValidationError):
        handler.redirect_request(req, None, 302, "Found", {}, "http://example.com/downgrade")

    with pytest.raises(ProviderError, match="exceeded bounded cap"):
        _read_bounded_bytes(io.BytesIO(b"x" * 16), 8, "https://example.com/big")
    assert _read_bounded_bytes(io.BytesIO(b"ok"), 8, "https://example.com/ok") == b"ok"


def test_v75_cli_amf_reads_canonical_amf_wal_sqlite(tmp_path: Path) -> None:
    a_root = tmp_path / "amf_cli"
    res = run_amf_vertical_slice(a_root)
    assert res["passed"] is True
    proj = ultra_cli.project_amf(work_dir=a_root)
    assert proj["work_dir_amf"]["wal_amf_event_count"] > 0
    assert proj["work_dir_amf"]["amf_jsonl_present"] is True


def test_active_aim_ultra_modules_have_no_top_level_legacy_imports() -> None:
    checked_modules = (
        "src/amde/aim_ultra/workflows.py",
        "src/amde/aim_ultra/verification.py",
        "src/amde/aim_ultra/discovery_loop.py",
        "src/amde/aim_ultra/memory.py",
        "src/amde/aim_ultra/amf/lifecycle.py",
        "src/amde/aim_ultra/isolation.py",
        "src/amde/aim_ultra/vcfe_v3/isolation_ipc.py",
    )
    for rel in checked_modules:
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                mod_tail = node.module.split(".")[-1]
                assert mod_tail not in {"evidence", "resources"}, (
                    f"{rel}:{node.lineno} still imports deprecated {node.module} at module top level"
                )


def test_v75_backward_compatibility_aliases_intact() -> None:
    assert LegacyArtifactStore is CanonicalArtifactStore
    ctrl = CentralResourceController()
    assert isinstance(ctrl.canonical_controller, ResourceControllerV2)
    assert callable(AppendOnlyEventLedger)


def test_v75_vertical_slices_use_canonical_wal_with_jsonl_parity(tmp_path: Path) -> None:
    d_root = tmp_path / "disc"
    d_res = run_discovery_vertical_slice(d_root)
    assert d_res["passed"] is True, d_res
    assert d_res["ledger_chain"]["valid"] is True
    assert d_res["ledger_chain"]["jsonl_parity_verified"] is True
    assert (d_root / "ledger" / "aim_ultra_events.sqlite").is_file()
    assert (d_root / "ledger" / "events.jsonl").is_file()

    a_root = tmp_path / "amf"
    a_res = run_amf_vertical_slice(a_root)
    assert a_res["passed"] is True, a_res
    assert a_res["ledger_chain"]["valid"] is True
    assert a_res["ledger_chain"]["jsonl_parity_verified"] is True
    assert (a_root / "amf_ledger" / "amf_events.sqlite").is_file()
    assert (a_root / "amf_ledger" / "events.jsonl").is_file()
