"""Optional future coordinator contract interfaces (OFFLINE ONLY — no backend deployed).

Defines strict validation rules for signed versioned manifests and submission envelopes.
A signed manifest NEVER authorizes arbitrary code execution: task IDs must still belong
to `amde_actn.tasks.TASK_REGISTRY`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from amde_actn import SCHEMA_VERSION
from amde_actn.tasks import TASK_REGISTRY


@dataclass(frozen=True)
class SignedManifestContract:
    schema_version: str
    manifest_id: str
    issued_at: str
    expires_at: str
    nonce: str
    allowed_task_ids: tuple[str, ...]
    signature_alg: str
    signature_b64: str


def _parse_utc(ts: str) -> datetime:
    if not isinstance(ts, str) or not ts.strip():
        raise ValueError("Timestamp must be a non-empty ISO-8601 string")
    raw = ts.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        raise ValueError("Timestamp must include UTC timezone offset")
    return dt.astimezone(timezone.utc)


def validate_future_manifest_envelope(
    manifest: dict[str, Any],
    *,
    seen_nonces: set[str] | None = None,
    now_utc: datetime | None = None,
) -> tuple[bool, list[str]]:
    """Validate structure, expiry, anti-replay nonce, and task allowlist for a future manifest.

    Note: Cryptographic signature verification requires a configured trusted public key
    when a remote coordinator is deployed in a future phase. No remote coordinator exists today.
    """
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return False, ["Manifest must be a JSON object"]
    required = ("schema_version", "manifest_id", "issued_at", "expires_at", "nonce", "allowed_task_ids", "signature_alg", "signature_b64")
    for k in required:
        if k not in manifest:
            errors.append(f"Missing manifest field: {k}")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"Unsupported manifest schema_version: {manifest.get('schema_version')!r}")
    nonce = manifest.get("nonce")
    if not isinstance(nonce, str) or len(nonce) < 12:
        errors.append("nonce must be a string with length >= 12")
    elif seen_nonces is not None and nonce in seen_nonces:
        errors.append(f"Replayed manifest nonce rejected: {nonce}")
    try:
        issued = _parse_utc(str(manifest.get("issued_at", "")))
        expires = _parse_utc(str(manifest.get("expires_at", "")))
        now = now_utc or datetime.now(timezone.utc)
        if expires <= issued:
            errors.append("expires_at must be later than issued_at")
        if now >= expires:
            errors.append("Manifest is expired")
    except ValueError as exc:
        errors.append(f"Invalid manifest timestamps: {exc}")

    tids = manifest.get("allowed_task_ids")
    if not isinstance(tids, list) or not tids:
        errors.append("allowed_task_ids must be a non-empty list")
    else:
        for tid in tids:
            if not isinstance(tid, str) or tid not in TASK_REGISTRY:
                errors.append(f"Disallowed task_id in manifest: {tid!r}")

    if not isinstance(manifest.get("signature_b64"), str) or len(str(manifest.get("signature_b64")).strip()) < 16:
        errors.append("signature_b64 must be present (unsigned manifests are rejected)")
    return len(errors) == 0, errors
