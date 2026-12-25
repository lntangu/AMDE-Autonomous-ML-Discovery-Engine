"""Adversarial unit tests for `scripts/aim_ultra/validate_qual003_receipt.py`."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "aim_ultra" / "validate_qual003_receipt.py"


def _load():
    spec = importlib.util.spec_from_file_location("validate_qual003_receipt", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _base_receipt() -> dict:
    return {
        "schema_version": "aim_ultra.qual003_external_receipt.v1",
        "qualification_gate": "QUAL-003",
        "package_sha256": "42ad1edc4a466c156124bb1ffe254ac002c9d32a6cd14a2accddab1d76bc3eb5",
        "commit_sha": "f683827ffc3c1eb542d512ba4c2f57b08b016a91",
        "timestamp_utc": "2026-12-24T10:00:00Z",
        "operator_host_fingerprint_non_pii": "Linux-6.8.0-ubuntu-22.04-x86_64",
        "python_version": "3.12.8",
        "execution_kind": "github_hosted_runner",
        "github_run_id": "1234567890",
        "github_run_url": "https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/1234567890",
        "replay_result": {
            "outcome": "VERIFIED_MATCH",
            "bundle_id": "discovery_slice_001",
            "bundle_files_verified": True,
            "digest_matched": True,
            "value_matched": True,
            "max_abs_diff": 0.0,
            "actual_final_loss": 1.7705939446673966,
            "expected_final_loss": 1.7705939446673966,
        },
    }


def _run_cli(receipt_path: Path, mode: str = "external-operator") -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--receipt", str(receipt_path), "--mode", mode],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, json.loads(proc.stdout)


def test_github_hosted_runner_passes_host_replay_but_never_clears_external_operator() -> None:
    mod = _load()
    r = _base_receipt()
    host_rep = mod.validate_receipt(r, mode="host-replay")
    assert host_rep["valid"] is True and host_rep["clears_full_q10"] is False

    ext_rep = mod.validate_receipt(r, mode="external-operator")
    assert ext_rep["valid"] is False
    assert any("external_operator_required_got" in e for e in ext_rep["errors"])


def test_independent_external_operator_clears_full_q10() -> None:
    mod = _load()
    r = _base_receipt()
    r["execution_kind"] = "independent_external_operator"
    r["operator_attestation"] = "Verified independently on separate non-author Linux host and user account."
    rep = mod.validate_receipt(r, mode="external-operator")
    assert rep["valid"] is True and rep["clears_full_q10"] is True


def test_rejects_author_host_tamper_bool_and_secrets() -> None:
    mod = _load()

    for fp in ("Windows-11-10.0.26300-SP0", "Windows-11-10.0.26300-SP0 (custom)"):
        r_author = _base_receipt()
        r_author["operator_host_fingerprint_non_pii"] = fp
        assert any("author_host_self_certification_rejected" in e for e in mod.validate_receipt(r_author, mode="host-replay")["errors"])

    r_diff = copy.deepcopy(_base_receipt())
    r_diff["replay_result"]["max_abs_diff"] = 1e-12
    assert any("max_abs_diff_nonzero" in e for e in mod.validate_receipt(r_diff, mode="host-replay")["errors"])

    r_bool = copy.deepcopy(_base_receipt())
    r_bool["replay_result"]["max_abs_diff"] = False
    assert any("max_abs_diff_nonzero" in e for e in mod.validate_receipt(r_bool, mode="host-replay")["errors"])

    r_exp = copy.deepcopy(_base_receipt())
    r_exp["replay_result"]["expected_final_loss"] = 999.0
    assert any("expected_final_loss_mismatch" in e for e in mod.validate_receipt(r_exp, mode="host-replay")["errors"])

    r_ts = _base_receipt()
    r_ts["timestamp_utc"] = "2026-99-99T99:99:99Z"
    assert any("invalid_timestamp_utc" in e for e in mod.validate_receipt(r_ts, mode="host-replay")["errors"])

    r_url = _base_receipt()
    r_url["github_run_url"] = "https://github.com/"
    assert any("invalid_github_run_url" in e for e in mod.validate_receipt(r_url, mode="host-replay")["errors"])

    r_extra = _base_receipt()
    r_extra["clears_full_q10"] = True
    assert any("unexpected_top_level_key:clears_full_q10" in e for e in mod.validate_receipt(r_extra, mode="host-replay")["errors"])

    r_pkg = copy.deepcopy(_base_receipt())
    r_pkg["package_sha256"] = "0" * 64
    assert any("package_sha256_mismatch" in e for e in mod.validate_receipt(r_pkg, mode="host-replay")["errors"])

    r_sec = copy.deepcopy(_base_receipt())
    r_sec["api_key"] = "should_never_exist"
    assert any("forbidden_key" in e for e in mod.validate_receipt(r_sec, mode="host-replay")["errors"])


def test_cli_rejects_duplicate_keys_nan_infinity_and_malformed_json(tmp_path: Path) -> None:
    ext_base = _base_receipt()
    ext_base["execution_kind"] = "independent_external_operator"
    ext_base["operator_attestation"] = "Verified independently on separate non-author Linux host and user account."

    ok_path = tmp_path / "ok.json"
    ok_path.write_text(json.dumps(ext_base), encoding="utf-8")
    rc, rep = _run_cli(ok_path, mode="external-operator")
    assert rc == 0 and rep["valid"] is True and rep["clears_full_q10"] is True

    dup_raw = (
        '{\n'
        '  "execution_kind": "github_hosted_runner",\n'
        '  "execution_kind": "independent_external_operator",\n'
        + json.dumps({k: v for k, v in ext_base.items() if k != "execution_kind"})[1:]
    )
    dup_path = tmp_path / "dup.json"
    dup_path.write_text(dup_raw, encoding="utf-8")
    rc, rep = _run_cli(dup_path, mode="external-operator")
    assert rc == 1 and rep["valid"] is False
    assert any("duplicate_json_key:execution_kind" in e for e in rep["errors"])

    for token in ("NaN", "Infinity", "-Infinity"):
        bad_num = json.dumps(ext_base)[:-1] + f', "note": {token}}}'
        p = tmp_path / f"bad_{token}.json"
        p.write_text(bad_num, encoding="utf-8")
        rc, rep = _run_cli(p, mode="external-operator")
        assert rc == 1 and rep["valid"] is False
        assert any("non_rfc8259_constant" in e for e in rep["errors"])

    malformed = tmp_path / "malformed.json"
    malformed.write_text("{not valid json", encoding="utf-8")
    rc, rep = _run_cli(malformed, mode="external-operator")
    assert rc == 1 and rep["valid"] is False
    assert any("invalid_receipt_json" in e for e in rep["errors"])


def test_cli_rejects_symlink_receipt_and_ancestor_symlink(tmp_path: Path) -> None:
    ext_base = _base_receipt()
    ext_base["execution_kind"] = "independent_external_operator"
    ext_base["operator_attestation"] = "Verified independently on separate non-author Linux host and user account."
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    real_file = real_dir / "receipt.json"
    real_file.write_text(json.dumps(ext_base), encoding="utf-8")

    sym_file = tmp_path / "link.json"
    sym_dir = tmp_path / "linkdir"
    try:
        sym_file.symlink_to(real_file)
        sym_dir.symlink_to(real_dir, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this Windows host.")

    rc, rep = _run_cli(sym_file, mode="external-operator")
    assert rc == 1 and rep["valid"] is False
    assert any("receipt_missing_or_symlink" in e for e in rep["errors"])

    rc, rep = _run_cli(sym_dir / "receipt.json", mode="external-operator")
    assert rc == 1 and rep["valid"] is False
    assert any("receipt_missing_or_symlink" in e for e in rep["errors"])
