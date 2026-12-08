"""Immutable artifact integrity utilities for AMDE Championship Arena."""

from __future__ import annotations

from .hashing import (
    canonical_json_sha256,
    safe_json_dumps,
    safe_json_loads,
    sanitize_rfc8259,
    sha256_file,
    write_rfc8259_json,
)
from .manifest import ImmutableBundlePaths, build_default_run_id, write_immutable_run_bundle
from .schema import (
    REQUIRED_SUBMISSION_FIELDS,
    SchemaValidationError,
    SubmissionValidationResult,
    validate_submission_file,
    validate_submission_mapping,
)
from .verifier import REQUIRED_BUNDLE_FILES, VerificationReport, verify_run_bundle

__all__ = [
    "ImmutableBundlePaths",
    "REQUIRED_BUNDLE_FILES",
    "REQUIRED_SUBMISSION_FIELDS",
    "SchemaValidationError",
    "SubmissionValidationResult",
    "VerificationReport",
    "build_default_run_id",
    "canonical_json_sha256",
    "safe_json_dumps",
    "safe_json_loads",
    "sanitize_rfc8259",
    "sha256_file",
    "validate_submission_file",
    "validate_submission_mapping",
    "verify_run_bundle",
    "write_immutable_run_bundle",
    "write_rfc8259_json",
]
