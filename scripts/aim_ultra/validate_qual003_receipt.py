#!/usr/bin/env python3
"""Strict, deterministic validator for QUAL-003 (Q-10) replay receipts.

Distinguishes strictly between:
- `--mode host-replay`: accepts either `github_hosted_runner` (fresh cloud VM,
  requires run ID/URL) or `independent_external_operator`.
- `--mode external-operator`: accepts ONLY `independent_external_operator` with
  non-empty `operator_attestation` (never lets a repo-owner GitHub-hosted run
  masquerade as full third-party Q-10 sign-off).

Zero third-party dependencies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PACKAGE_PATH = REPO_ROOT / "docs" / "aim-ultra" / "QUAL003_REPLAY_PACKAGE.json"

RECEIPT_SCHEMA = "aim_ultra.qual003_external_receipt.v1"
EXPECTED_PACKAGE_SHA256 = "71609d84232aa5600d5bab681b4d5fecdbef1b39be71eb5bcd477f255fda267f"
AUTHOR_HOST_FINGERPRINTS: frozenset[str] = frozenset({"windows-11-10.0.26300-sp0"})
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")
_FORBIDDEN_KEY_SUBSTRS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "access_token",
    "auth_token",
    "private_key",
    "kaggle_key",
    "bearer",
    "cookie",
)


def _scan_forbidden_keys(obj: Any, path: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            kl = str(k).lower()
            for sub in _FORBIDDEN_KEY_SUBSTRS:
                if sub in kl:
                    hits.append(f"forbidden_key:{path}.{k}")
                    break
            hits.extend(_scan_forbidden_keys(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_scan_forbidden_keys(item, f"{path}[{idx}]"))
    return hits


def validate_receipt(
    receipt: Mapping[str, Any],
    *,
    package_path: Path = DEFAULT_PACKAGE_PATH,
    mode: str = "external-operator",
) -> dict[str, Any]:
    """Validate a QUAL-003 receipt mapping without raising on ordinary contract violations."""
    errors: list[str] = []
    if mode not in ("host-replay", "external-operator"):
        return {"valid": False, "mode": mode, "errors": [f"unsupported_mode:{mode}"]}

    if not isinstance(receipt, Mapping):
        return {"valid": False, "mode": mode, "errors": ["receipt_must_be_object"]}

    errors.extend(_scan_forbidden_keys(receipt))

    if not package_path.is_file() or package_path.is_symlink():
        return {"valid": False, "mode": mode, "errors": [f"package_missing_or_symlink:{package_path}"]}
    pkg_bytes = package_path.read_bytes()
    pkg_sha = hashlib.sha256(pkg_bytes).hexdigest()
    if pkg_sha != EXPECTED_PACKAGE_SHA256:
        errors.append(f"live_package_sha256_mismatch: expected={EXPECTED_PACKAGE_SHA256} actual={pkg_sha}")
    pkg = json.loads(pkg_bytes.decode("utf-8"))
    rm = pkg["replay_manifest"]

    if receipt.get("schema_version") != RECEIPT_SCHEMA:
        errors.append(f"invalid_schema_version:{receipt.get('schema_version')!r}")
    if receipt.get("qualification_gate") != "QUAL-003":
        errors.append(f"invalid_qualification_gate:{receipt.get('qualification_gate')!r}")
    rec_pkg_sha = receipt.get("package_sha256")
    if not isinstance(rec_pkg_sha, str) or not _HEX64_RE.fullmatch(rec_pkg_sha) or rec_pkg_sha != pkg_sha:
        errors.append(f"package_sha256_mismatch:{rec_pkg_sha!r}")

    commit_sha = receipt.get("commit_sha")
    if not isinstance(commit_sha, str) or not _HEX40_RE.fullmatch(commit_sha):
        errors.append(f"invalid_commit_sha:{commit_sha!r}")

    ts = receipt.get("timestamp_utc")
    if not isinstance(ts, str) or not _ISO_UTC_RE.fullmatch(ts):
        errors.append(f"invalid_timestamp_utc:{ts!r}")

    host_fp = receipt.get("operator_host_fingerprint_non_pii")
    if not isinstance(host_fp, str) or not host_fp.strip():
        errors.append("missing_operator_host_fingerprint_non_pii")
    elif host_fp.strip().lower() in AUTHOR_HOST_FINGERPRINTS:
        errors.append(f"author_host_self_certification_rejected:{host_fp!r}")

    py_ver = receipt.get("python_version")
    if not isinstance(py_ver, str) or not py_ver.strip():
        errors.append("missing_python_version")

    exec_kind = receipt.get("execution_kind")
    if mode == "external-operator":
        if exec_kind != "independent_external_operator":
            errors.append(f"external_operator_required_got:{exec_kind!r}")
        att = receipt.get("operator_attestation")
        if not isinstance(att, str) or len(att.strip()) < 16:
            errors.append("missing_or_short_operator_attestation")
    else:
        if exec_kind not in ("github_hosted_runner", "independent_external_operator"):
            errors.append(f"invalid_execution_kind:{exec_kind!r}")
        elif exec_kind == "github_hosted_runner":
            if not isinstance(receipt.get("github_run_id"), str) or not receipt["github_run_id"].strip():
                errors.append("missing_github_run_id")
            run_url = receipt.get("github_run_url")
            if not isinstance(run_url, str) or not run_url.startswith("https://github.com/"):
                errors.append("invalid_github_run_url")
        else:
            att = receipt.get("operator_attestation")
            if not isinstance(att, str) or len(att.strip()) < 16:
                errors.append("missing_or_short_operator_attestation")

    rr = receipt.get("replay_result")
    if not isinstance(rr, Mapping):
        errors.append("missing_replay_result")
    else:
        if rr.get("outcome") != "VERIFIED_MATCH":
            errors.append(f"replay_outcome_not_verified_match:{rr.get('outcome')!r}")
        if rr.get("bundle_id") != rm["bundle_id"]:
            errors.append(f"bundle_id_mismatch:{rr.get('bundle_id')!r}")
        if rr.get("bundle_files_verified") is not True:
            errors.append("bundle_files_verified_must_be_true")
        if rr.get("digest_matched") is not True:
            errors.append("digest_matched_must_be_true")
        if rr.get("value_matched") is not True:
            errors.append("value_matched_must_be_true")

        max_diff = rr.get("max_abs_diff")
        if isinstance(max_diff, bool) or not isinstance(max_diff, (int, float)) or not math.isfinite(max_diff) or float(max_diff) != 0.0:
            errors.append(f"max_abs_diff_nonzero_or_invalid:{max_diff!r}")

        act_loss = rr.get("actual_final_loss")
        exp_loss = float(rm["expected_final_loss"])
        if isinstance(act_loss, bool) or not isinstance(act_loss, (int, float)) or not math.isfinite(act_loss) or float(act_loss) != exp_loss:
            errors.append(f"actual_final_loss_mismatch:{act_loss!r}!={exp_loss!r}")

    return {
        "valid": len(errors) == 0,
        "mode": mode,
        "execution_kind": exec_kind,
        "clears_full_q10": (len(errors) == 0 and exec_kind == "independent_external_operator"),
        "package_sha256": pkg_sha,
        "error_count": len(errors),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate a QUAL-003 (Q-10) replay receipt JSON.")
    ap.add_argument("--receipt", type=Path, required=True, help="Path to receipt JSON file.")
    ap.add_argument("--package", type=Path, default=DEFAULT_PACKAGE_PATH)
    ap.add_argument("--mode", choices=("host-replay", "external-operator"), default="external-operator")
    args = ap.parse_args(argv)
    if not args.receipt.is_file() or args.receipt.is_symlink():
        print(json.dumps({"valid": False, "errors": [f"receipt_missing_or_symlink:{args.receipt}"]}, indent=2))
        return 1
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    rep = validate_receipt(receipt, package_path=args.package, mode=args.mode)
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
