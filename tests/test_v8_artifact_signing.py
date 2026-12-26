"""Unit tests for optional Ed25519 cryptographic artifact signing & verification."""

from __future__ import annotations

import subprocess
import sys

import pytest

from amde_v8.artifact_signing import (
    generate_ed25519_keypair,
    sign_artifact_bytes,
    verify_artifact_signature,
)


def test_artifact_signing_lazy_import() -> None:
    res = subprocess.run(
        [sys.executable, "-c", "import sys; import amde_v8.artifact_signing; print('cryptography' in sys.modules)"],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert res.stdout.strip() == "False"


def test_ed25519_sign_verify_tamper_wrong_key_and_unsigned() -> None:
    pytest.importorskip("cryptography")
    payload = b'{"model":"amde_v8","status":"verified"}'

    # Unsigned payload MUST NEVER report verified=True!
    u_res = verify_artifact_signature(payload, None)
    assert u_res["verified"] is False
    assert u_res["signing_status"] == "UNSIGNED_SHA256_VERIFIED_ONLY"

    priv1, pub1 = generate_ed25519_keypair()
    _, pub2 = generate_ed25519_keypair()
    env = sign_artifact_bytes(payload, priv1, key_id="ci-test-1", artifact_name="manifest.json")

    ok = verify_artifact_signature(payload, env, pub1)
    assert ok["verified"] is True and ok["signing_status"] == "ED25519_VERIFIED"

    tampered = verify_artifact_signature(payload + b" ", env, pub1)
    assert tampered["verified"] is False and tampered["signing_status"] == "CONTENT_DIGEST_MISMATCH"

    wrong_key = verify_artifact_signature(payload, env, pub2)
    assert wrong_key["verified"] is False and wrong_key["signing_status"] == "SIGNATURE_INVALID"
