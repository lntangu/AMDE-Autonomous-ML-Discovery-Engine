"""Focused tests for unified V7.5/V8 bridge, repo-aware GA adapter, and backward compatibility."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from amde_v75 import AIM_ULTRA_GA_COMMIT, AIM_ULTRA_GA_TAG
from amde_v75.adapters.aim_ultra_ga import AimUltraGaAdapter, ENV_GIT_DIR, resolve_default_git_dir
from amde_v8.cli import main as v8_main
from amde_v8.unified_bridge import (
    UNIFIED_STATUS_SCHEMA,
    build_unified_platform_status,
    detect_layer_availability,
)


def test_ga_adapter_default_git_dir_has_no_machine_specific_windows_path(monkeypatch) -> None:
    import inspect
    from amde_v75.adapters.aim_ultra_ga import _resolve_default_git_dir_with_source

    monkeypatch.delenv(ENV_GIT_DIR, raising=False)
    src = inspect.getsource(_resolve_default_git_dir_with_source)
    assert "/mnt/c/Users/" not in src
    assert "C:\\" not in src
    resolved = resolve_default_git_dir()
    assert "/mnt/c/Users/" not in str(resolved)
    repo_git = Path(__file__).resolve().parents[1] / ".git"
    if repo_git.exists():
        assert resolved.resolve() == repo_git.resolve()
    assert resolved.exists()
    ad = AimUltraGaAdapter()
    res = ad.verify_ga_anchor()
    assert res.ok is True
    assert res.upstream_tag == AIM_ULTRA_GA_TAG
    assert res.upstream_commit == AIM_ULTRA_GA_COMMIT
    assert res.payload["replay_package_matched"] is True


def test_ga_adapter_env_override_and_missing_git_dir(monkeypatch, tmp_path: Path) -> None:
    missing = tmp_path / "no_such_repo.git"
    monkeypatch.setenv(ENV_GIT_DIR, str(missing))
    assert resolve_default_git_dir() == missing
    res = AimUltraGaAdapter().verify_ga_anchor()
    assert res.ok is False
    assert res.error_class == "UpstreamUnavailable"


def test_unified_bridge_status_contracts_and_honesty() -> None:
    status = build_unified_platform_status()
    assert status["schema_version"] == UNIFIED_STATUS_SCHEMA
    assert status["package_authority"] == "amde-automl"
    assert status["verification_boundary"]["aim_proposal_role"] == "PROPOSAL_ONLY"
    assert status["verification_boundary"]["independent_verifier_role"] == "AUTHORITATIVE"
    assert status["verification_boundary"]["regime_router_mode"] == "SHADOW_MODE_ONLY"
    assert status["verification_boundary"]["voi_calibration_status"] == "INSUFFICIENT_EVIDENCE_UNCALIBRATED"
    assert status["verification_boundary"]["aim_ultra_ga_commit"] == AIM_ULTRA_GA_COMMIT
    assert status["agkti"]["verified"] is True
    assert status["agkti"]["pin_matched"] is True
    assert status["aim_ultra_ga"]["ok"] is True
    assert status["domain_packs"]["all_valid"] is True
    assert status["domain_packs"]["count"] >= 3
    live_mem = status["resource_contract"]["live_report"]
    assert isinstance(live_mem["memory_limit_enforced"], bool)
    assert live_mem["enforcement_level"] in {"ENFORCED", "MONITORED", "ESTIMATED", "UNSUPPORTED"}
    assert set(status["profiles"].keys()) == {"classic", "aim", "full"}
    assert status["profiles"]["classic"]["requires_aim"] is False

    layers = detect_layer_availability()
    for mod in ("amde", "amde.aim_ultra", "amde_v75", "amde_v8", "amde_v8.unified_bridge"):
        assert layers[mod] is True


def test_unified_status_cli_and_zero_eager_heavy_ml(capsys) -> None:
    rc = v8_main(["unified-status"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == UNIFIED_STATUS_SCHEMA
    assert payload["aim_ultra_ga"]["ok"] is True

    # Fresh interpreter check verifies zero eager heavy-ML / psutil imports on bridge import
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        f"import sys; sys.path.insert(0, {repo_src!r}); "
        "from amde_v8.unified_bridge import build_unified_platform_status; "
        "s = build_unified_platform_status(); "
        "assert s['heavy_ml_loaded'] is False; "
        "assert 'psutil' not in sys.modules; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"
