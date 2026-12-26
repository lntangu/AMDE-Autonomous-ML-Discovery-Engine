"""Optional Ed25519 Cryptographic Artifact Signing & Verification (`amde-ed25519-sig/1.0.0`).

Never equates SHA-256 digests with cryptographic signatures:
- Unsigned payloads report `UNSIGNED_SHA256_VERIFIED_ONLY`.
- Signed envelopes require `cryptography` (lazy-imported per PR-010) and verify both
  exact SHA-256 content digest AND detached Ed25519 signature (`ED25519_VERIFIED`).
"""

from __future__ import annotations

import base64
import hashlib
from typing import Any, Mapping

from amde_v75.core import utc_now_iso

SIGNATURE_SCHEMA = "amde-ed25519-sig/1.0.0"


def _load_ed25519() -> tuple[Any, Any]:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519

    return ed25519, serialization


def generate_ed25519_keypair() -> tuple[bytes, bytes]:
    """Return `(private_pem_bytes, public_pem_bytes)` (PKCS8 unencrypted, SPKI)."""
    ed25519, serialization = _load_ed25519()
    priv = ed25519.Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return priv_pem, pub_pem


def sign_artifact_bytes(
    data: bytes,
    private_pem: bytes,
    *,
    key_id: str,
    artifact_name: str = "artifact",
) -> dict[str, Any]:
    """Sign raw artifact bytes with Ed25519 over the SHA-256 digest payload."""
    _, serialization = _load_ed25519()
    digest = hashlib.sha256(data).hexdigest()
    priv = serialization.load_pem_private_key(private_pem, password=None)
    message = f"{SIGNATURE_SCHEMA}|{artifact_name}|{digest}".encode("utf-8")
    sig_bytes = priv.sign(message)
    return {
        "schema": SIGNATURE_SCHEMA,
        "algorithm": "Ed25519",
        "key_id": str(key_id),
        "artifact_name": str(artifact_name),
        "sha256": digest,
        "size_bytes": len(data),
        "signature_b64": base64.b64encode(sig_bytes).decode("ascii"),
        "signed_at_utc": utc_now_iso(),
    }


def verify_artifact_signature(
    data: bytes,
    envelope: Mapping[str, Any] | None,
    public_pem: bytes | None = None,
) -> dict[str, Any]:
    """Verify detached Ed25519 signature envelope truthfully against raw artifact bytes."""
    actual_sha = hashlib.sha256(data).hexdigest()
    if envelope is None:
        return {"verified": False, "signing_status": "UNSIGNED_SHA256_VERIFIED_ONLY", "sha256": actual_sha}
    if envelope.get("schema") != SIGNATURE_SCHEMA or envelope.get("algorithm") != "Ed25519":
        return {"verified": False, "signing_status": "SIGNATURE_SCHEMA_INVALID", "sha256": actual_sha}
    if envelope.get("sha256") != actual_sha:
        return {"verified": False, "signing_status": "CONTENT_DIGEST_MISMATCH", "expected_sha256": envelope.get("sha256"), "actual_sha256": actual_sha}
    if public_pem is None:
        return {"verified": False, "signing_status": "PUBLIC_KEY_REQUIRED", "sha256": actual_sha}
    try:
        from cryptography.exceptions import InvalidSignature

        _, serialization = _load_ed25519()
    except ImportError:
        return {"verified": False, "signing_status": "CRYPTOGRAPHY_UNAVAILABLE", "sha256": actual_sha}
    try:
        pub = serialization.load_pem_public_key(public_pem)
        sig_bytes = base64.b64decode(str(envelope["signature_b64"]), validate=True)
        message = f"{SIGNATURE_SCHEMA}|{envelope.get('artifact_name', 'artifact')}|{actual_sha}".encode("utf-8")
        pub.verify(sig_bytes, message)
        return {"verified": True, "signing_status": "ED25519_VERIFIED", "key_id": envelope.get("key_id"), "sha256": actual_sha}
    except (InvalidSignature, ValueError, KeyError, TypeError):
        return {"verified": False, "signing_status": "SIGNATURE_INVALID", "sha256": actual_sha}


__all__ = [
    "SIGNATURE_SCHEMA",
    "generate_ed25519_keypair",
    "sign_artifact_bytes",
    "verify_artifact_signature",
]
