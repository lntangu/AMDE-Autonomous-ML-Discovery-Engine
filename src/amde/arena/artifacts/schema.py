"""Submission and artifact schemas with strict validation for AMDE Championship Arena."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from ..config import load_structured_file
from ..protocol import ARENA_PROTOCOL_VERSION, ChampionshipType, EntrantCategory


class SchemaValidationError(ValueError):
    """Raised when a competitor submission or result artifact violates schema rules."""


_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{1,62}[a-z0-9]$")

REQUIRED_SUBMISSION_FIELDS: tuple[str, ...] = (
    "schema_version",
    "entrant_id",
    "entrant_name",
    "championship",
    "category",
    "source_repository",
    "version",
    "commit_sha",
    "license",
    "compute_requirements",
    "dependencies",
    "reproduction_instructions",
    "known_limitations",
    "external_api_disclosure",
)


@dataclass
class SubmissionValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    normalized: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "normalized": self.normalized,
        }


def validate_submission_mapping(raw: Mapping[str, Any]) -> SubmissionValidationResult:
    """Validate an external or internal competitor submission manifest without executing code."""
    errors: list[str] = []
    warnings: list[str] = []

    for key in REQUIRED_SUBMISSION_FIELDS:
        if key not in raw or raw[key] in (None, ""):
            errors.append(f"Missing required field: {key}")

    entrant_id = str(raw.get("entrant_id", ""))
    if entrant_id and not _SLUG_RE.match(entrant_id):
        errors.append("entrant_id must be 3-64 lowercase alphanumeric/._- characters starting/ending alphanumeric.")

    if "championship" in raw:
        try:
            champ = ChampionshipType(str(raw["championship"]))
        except Exception:
            errors.append(f"Invalid championship {raw.get('championship')!r}; expected one of automl, discovery, novelty.")
            champ = None
    else:
        champ = None

    if "category" in raw:
        try:
            cat = EntrantCategory(str(raw["category"]))
        except Exception:
            errors.append(f"Invalid category {raw.get('category')!r}.")
            cat = None
    else:
        cat = None

    if champ == ChampionshipType.AUTOML and cat not in (
        EntrantCategory.AUTOML_SYSTEM,
        EntrantCategory.MODEL_ONLY,
        EntrantCategory.FOUNDATION_MODEL,
    ):
        errors.append("AutoML championship submission must use category: complete_automl_system, model_only, or tabular_foundation_model.")
    elif champ == ChampionshipType.DISCOVERY and cat != EntrantCategory.DISCOVERY_SYSTEM:
        errors.append("Discovery championship submission must use category: discovery_system.")
    elif champ == ChampionshipType.NOVELTY and cat != EntrantCategory.ALGORITHM_ARTIFACT:
        errors.append("Novelty championship submission must use category: algorithm_artifact.")

    commit_sha = str(raw.get("commit_sha", ""))
    if commit_sha and not re.match(r"^(local-builtin|[0-9a-fA-F]{7,40})$", commit_sha):
        errors.append("commit_sha must be a 7-40 hex SHA or 'local-builtin'.")

    src_repo = str(raw.get("source_repository", ""))
    if src_repo and not (src_repo.startswith("https://") or src_repo == "builtin://amde"):
        errors.append("source_repository must be an https:// URL (or builtin://amde for built-ins).")

    deps = raw.get("dependencies")
    if deps is not None and (not isinstance(deps, list) or not all(isinstance(d, str) and d.strip() for d in deps)):
        errors.append("dependencies must be a list of pinned package specifiers.")

    compute_req = raw.get("compute_requirements")
    if compute_req is not None and not isinstance(compute_req, Mapping):
        errors.append("compute_requirements must be a mapping specifying cpu_cores, ram_mb, gpu_required.")
    elif isinstance(compute_req, Mapping):
        for req_k in ("cpu_cores", "ram_mb", "gpu_required"):
            if req_k not in compute_req:
                errors.append(f"compute_requirements missing field: {req_k}")

    api_disc = raw.get("external_api_disclosure")
    if api_disc is not None and not isinstance(api_disc, Mapping):
        errors.append("external_api_disclosure must be a mapping with uses_external_api boolean.")
    elif isinstance(api_disc, Mapping):
        if "uses_external_api" not in api_disc or not isinstance(api_disc["uses_external_api"], bool):
            errors.append("external_api_disclosure.uses_external_api must be a boolean.")
        elif api_disc["uses_external_api"] and not api_disc.get("models"):
            errors.append("external_api_disclosure.models is required when uses_external_api is true.")

    if champ == ChampionshipType.NOVELTY:
        if "artifact" not in raw or not isinstance(raw["artifact"], Mapping):
            errors.append("Novelty submission requires 'artifact' payload with algorithm representation and parent metadata.")
        elif "format" not in raw["artifact"] or "program" not in raw["artifact"]:
            errors.append("Novelty artifact payload requires 'format' and 'program'.")

    if str(raw.get("license", "")).lower() in ("proprietary", "unknown", ""):
        warnings.append("Open-source OSI license strongly recommended for public verification.")

    if not errors and str(raw.get("schema_version")) != ARENA_PROTOCOL_VERSION:
        warnings.append(f"Submission schema_version {raw.get('schema_version')!r} differs from protocol {ARENA_PROTOCOL_VERSION}.")

    return SubmissionValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        normalized=dict(raw) if not errors else {},
    )


def validate_submission_file(path: str | Path) -> SubmissionValidationResult:
    """Load and validate a YAML/JSON competitor submission file."""
    try:
        raw = load_structured_file(path)
    except Exception as exc:
        return SubmissionValidationResult(valid=False, errors=[str(exc)])
    return validate_submission_mapping(raw)
