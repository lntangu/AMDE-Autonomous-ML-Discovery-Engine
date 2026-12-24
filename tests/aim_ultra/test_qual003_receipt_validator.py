"""Adversarial unit tests for `scripts/aim_ultra/validate_qual003_receipt.py`."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys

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

    r_author = _base_receipt()
    r_author["operator_host_fingerprint_non_pii"] = "Windows-11-10.0.26300-SP0"
    assert any("author_host_self_certification_rejected" in e for e in mod.validate_receipt(r_author, mode="host-replay")["errors"])

    r_diff = copy.deepcopy(_base_receipt())
    r_diff["replay_result"]["max_abs_diff"] = 1e-12
    assert any("max_abs_diff_nonzero" in e for e in mod.validate_receipt(r_diff, mode="host-replay")["errors"])

    r_bool = copy.deepcopy(_base_receipt())
    r_bool["replay_result"]["max_abs_diff"] = False
    assert any("max_abs_diff_nonzero" in e for e in mod.validate_receipt(r_bool, mode="host-replay")["errors"])

    r_pkg = copy.deepcopy(_base_receipt())
    r_pkg["package_sha256"] = "0" * 64
    assert any("package_sha256_mismatch" in e for e in mod.validate_receipt(r_pkg, mode="host-replay")["errors"])

    r_sec = copy.deepcopy(_base_receipt())
    r_sec["api_key"] = "should_never_exist"
    assert any("forbidden_key" in e for e in mod.validate_receipt(r_sec, mode="host-replay")["errors"])
