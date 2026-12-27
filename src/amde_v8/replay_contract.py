"""Canonical independent replay & truthful verification contracts (AMDE V8 A#3).

Provides a single, lightweight, zero-heavy-ML contract shared across:
- `amde_v8.verifier.ReplayIndependentVerifier`
- `amde_v8.pipeline.DiscoveryPipeline`
- `amde_v8.discovery_engine.AdaptiveDiscoveryEngine`
- `amde_v8.aim_integration.ClosedLoopDomainDiscoveryController`

And hash-compatible (`amde.verification_receipt/1.0`, canonical RFC-8259 JSON
with `sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True`)
with `amde.aim_ultra.verification.IndependentVerificationAuthority` without
creating an upward dependency from `amde.aim_ultra` to `amde_v8`.

Hard guarantees:
- `TruthfulVerificationStatus.VERIFIED` is NEVER assigned without a valid,
  integrity-verified `VerificationReceipt` whose `source_role == "VERIFIER"`,
  `verdict == "VERIFIED"`, `within_tolerance is True`, all checks passed,
  and `spec_sha256` matches the active `TaskReplaySpec`.
- Bare worker success, advisory World Model predictions, stale receipts from
  changed inputs/splits/seeds/budgets/preprocessing/adapter versions, or
  tampered digests all fail closed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import hmac
import json
import math
import platform
import sys
from typing import Any, Mapping, Sequence

from amde_v75.core import ValidationError

REPLAY_SPEC_SCHEMA_VERSION = "amde.replay_spec/1.0"
VERIFICATION_RECEIPT_SCHEMA_VERSION = "amde.verification_receipt/1.0"

_HEX_CHARS = frozenset("0123456789abcdef")
_ALLOWED_TOLERANCE_MODES = frozenset({"exact", "deterministic_fp", "nondeterministic_bounded"})
_ALLOWED_RECEIPT_VERDICTS = frozenset({"VERIFIED", "REJECTED", "UNVERIFIED", "ERROR"})
_ALLOWED_DIRECTIONS = frozenset({"maximize", "minimize"})


class TruthfulVerificationStatus(str, Enum):
    """Canonical truthful verification state across all discovery orchestrators."""

    PROPOSED = "PROPOSED"
    EVALUATED_UNVERIFIED = "EVALUATED_UNVERIFIED"
    VERIFIED = "VERIFIED"
    REJECTED = "REJECTED"
    INCOMPLETE = "INCOMPLETE"
    ERROR = "ERROR"


ALLOWED_STATUS_TRANSITIONS: Mapping[TruthfulVerificationStatus, frozenset[TruthfulVerificationStatus]] = {
    TruthfulVerificationStatus.PROPOSED: frozenset(
        {
            TruthfulVerificationStatus.EVALUATED_UNVERIFIED,
            TruthfulVerificationStatus.REJECTED,
            TruthfulVerificationStatus.INCOMPLETE,
            TruthfulVerificationStatus.ERROR,
        }
    ),
    TruthfulVerificationStatus.EVALUATED_UNVERIFIED: frozenset(
        {
            TruthfulVerificationStatus.VERIFIED,
            TruthfulVerificationStatus.REJECTED,
            TruthfulVerificationStatus.INCOMPLETE,
            TruthfulVerificationStatus.ERROR,
        }
    ),
    TruthfulVerificationStatus.INCOMPLETE: frozenset(
        {
            TruthfulVerificationStatus.EVALUATED_UNVERIFIED,
            TruthfulVerificationStatus.REJECTED,
            TruthfulVerificationStatus.ERROR,
        }
    ),
    TruthfulVerificationStatus.VERIFIED: frozenset(
        {
            TruthfulVerificationStatus.REJECTED,
            TruthfulVerificationStatus.ERROR,
        }
    ),
    TruthfulVerificationStatus.REJECTED: frozenset(),
    TruthfulVerificationStatus.ERROR: frozenset(),
}


def validate_status_transition(
    current: TruthfulVerificationStatus | str,
    target: TruthfulVerificationStatus | str,
) -> None:
    cur = current if isinstance(current, TruthfulVerificationStatus) else TruthfulVerificationStatus(str(current))
    nxt = target if isinstance(target, TruthfulVerificationStatus) else TruthfulVerificationStatus(str(target))
    if cur == nxt:
        return
    if nxt not in ALLOWED_STATUS_TRANSITIONS[cur]:
        raise ValidationError(f"Illegal verification status transition: {cur.value} -> {nxt.value}")


def canonical_digest_json(obj: Any) -> str:
    """RFC-8259 canonical JSON shared verbatim with `amde.aim_ultra.verification`."""
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Non-canonical or non-finite JSON rejected: {exc}") from exc


def canonical_digest_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_digest_json(obj).encode("utf-8")).hexdigest()


def _require_hex64(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(ch not in _HEX_CHARS for ch in value):
        raise ValidationError(f"{name} must be a 64-character lowercase hex SHA-256 string")
    return value


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} must be a non-empty string")
    return value


def _require_non_bool_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} must be an int (bool rejected)")
    return value


def _require_finite_float(value: Any, name: str, *, min_value: float | None = None, max_value: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a finite number (bool rejected)")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValidationError(f"{name} must be finite")
    if min_value is not None and fv < min_value:
        raise ValidationError(f"{name} must be >= {min_value}")
    if max_value is not None and fv > max_value:
        raise ValidationError(f"{name} must be <= {max_value}")
    return fv


def _clone_json_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValidationError(f"{name} must be a mapping")
    raw = canonical_digest_json(dict(value))
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValidationError(f"{name} did not serialize as a JSON object")
    return parsed


def default_environment_fingerprint(*, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build lightweight environment fingerprint without eagerly importing heavy ML libraries."""
    import importlib.metadata

    pkg_versions: dict[str, str | None] = {}
    for pkg in ("numpy", "scipy", "scikit-learn"):
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = None
    fp: dict[str, Any] = {
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "platform": platform.system(),
        "machine": platform.machine(),
        "packages": pkg_versions,
    }
    if extra:
        fp["extra"] = _clone_json_mapping(extra, "environment_fingerprint.extra")
    return fp


@dataclass(frozen=True)
class TolerancePolicy:
    """Explicit numeric replay tolerance policy (distinguishes exact vs deterministic FP vs bounded nondet)."""

    mode: str = "deterministic_fp"
    abs_tol: float = 1e-12
    rel_tol: float = 1e-12
    max_nondet_tol: float | None = None
    justification: str = ""

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.mode not in _ALLOWED_TOLERANCE_MODES:
            raise ValidationError(f"Unsupported tolerance mode: {self.mode!r}")
        abs_t = _require_finite_float(self.abs_tol, "tolerance_policy.abs_tol", min_value=0.0)
        rel_t = _require_finite_float(self.rel_tol, "tolerance_policy.rel_tol", min_value=0.0)
        if not isinstance(self.justification, str):
            raise ValidationError("tolerance_policy.justification must be a string")
        if self.mode == "exact":
            if abs_t != 0.0 or rel_t != 0.0 or self.max_nondet_tol is not None:
                raise ValidationError("exact tolerance mode requires abs_tol=0.0, rel_tol=0.0, max_nondet_tol=None")
        elif self.mode == "deterministic_fp":
            if abs_t > 1e-5 or rel_t > 1e-5:
                raise ValidationError("deterministic_fp tolerance must be <= 1e-5; use nondeterministic_bounded with justification")
            if self.max_nondet_tol is not None:
                raise ValidationError("deterministic_fp mode must not set max_nondet_tol")
        else:
            if self.max_nondet_tol is None:
                raise ValidationError("nondeterministic_bounded mode requires explicit max_nondet_tol")
            cap = _require_finite_float(self.max_nondet_tol, "tolerance_policy.max_nondet_tol", min_value=0.0, max_value=0.05)
            if abs_t > cap:
                raise ValidationError("tolerance_policy.abs_tol cannot exceed max_nondet_tol")
            if not self.justification.strip():
                raise ValidationError("nondeterministic_bounded mode requires non-empty justification")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "abs_tol": float(self.abs_tol),
            "rel_tol": float(self.rel_tol),
            "max_nondet_tol": None if self.max_nondet_tol is None else float(self.max_nondet_tol),
            "justification": self.justification,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TolerancePolicy":
        if not isinstance(data, Mapping):
            raise ValidationError("tolerance_policy must be a mapping")
        raw_just = data.get("justification", "")
        if not isinstance(raw_just, str):
            raise ValidationError("tolerance_policy.justification must be a string")
        return cls(
            mode=str(data.get("mode", "")),
            abs_tol=data.get("abs_tol", 0.0),  # type: ignore[arg-type]
            rel_tol=data.get("rel_tol", 0.0),  # type: ignore[arg-type]
            max_nondet_tol=data.get("max_nondet_tol"),
            justification=raw_just,
        )


def compare_metric_with_tolerance(reported: float, replayed: float, policy: TolerancePolicy) -> tuple[bool, float]:
    policy.validate()
    r0 = _require_finite_float(reported, "reported_metric")
    r1 = _require_finite_float(replayed, "replayed_metric")
    diff = abs(r1 - r0)
    if policy.mode == "exact":
        return diff == 0.0, diff
    if policy.mode == "deterministic_fp":
        tol = policy.abs_tol + policy.rel_tol * max(1.0, abs(r0), abs(r1))
        return diff <= tol, diff
    assert policy.max_nondet_tol is not None
    return diff <= policy.max_nondet_tol, diff


@dataclass(frozen=True)
class TaskReplaySpec:
    """Canonical immutable specification binding everything required for faithful independent replay."""

    orchestrator_id: str
    task_id: str
    objective: str
    adapter_id: str
    adapter_version: str
    input_digest_sha256: str
    preprocessing_spec: dict[str, Any]
    split_spec: dict[str, Any]
    seed: int
    resource_budget: dict[str, Any]
    search_space: dict[str, Any]
    constraints: dict[str, Any]
    environment_fingerprint: dict[str, Any]
    output_contract: dict[str, Any]
    tolerance_policy: TolerancePolicy
    schema_version: str = REPLAY_SPEC_SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.schema_version != REPLAY_SPEC_SCHEMA_VERSION:
            raise ValidationError(f"Unsupported replay spec schema_version: {self.schema_version!r}")
        _require_non_empty_str(self.orchestrator_id, "orchestrator_id")
        _require_non_empty_str(self.task_id, "task_id")
        _require_non_empty_str(self.objective, "objective")
        _require_non_empty_str(self.adapter_id, "adapter_id")
        _require_non_empty_str(self.adapter_version, "adapter_version")
        _require_hex64(self.input_digest_sha256, "input_digest_sha256")
        _require_non_bool_int(self.seed, "seed")
        _clone_json_mapping(self.preprocessing_spec, "preprocessing_spec")
        split_d = _clone_json_mapping(self.split_spec, "split_spec")
        budget_d = _clone_json_mapping(self.resource_budget, "resource_budget")
        _clone_json_mapping(self.search_space, "search_space")
        _clone_json_mapping(self.constraints, "constraints")
        _clone_json_mapping(self.environment_fingerprint, "environment_fingerprint")
        out_d = _clone_json_mapping(self.output_contract, "output_contract")
        if not isinstance(self.tolerance_policy, TolerancePolicy):
            raise ValidationError("tolerance_policy must be a TolerancePolicy instance")
        self.tolerance_policy.validate()

        if "n_splits" in split_d:
            ns = _require_non_bool_int(split_d["n_splits"], "split_spec.n_splits")
            if ns < 2:
                raise ValidationError("split_spec.n_splits must be >= 2")
        if "cv_folds" in split_d:
            cf = _require_non_bool_int(split_d["cv_folds"], "split_spec.cv_folds")
            if cf < 2:
                raise ValidationError("split_spec.cv_folds must be >= 2")
        for bkey in ("max_evaluations", "steps", "max_threads"):
            if bkey in budget_d and budget_d[bkey] is not None:
                bv = _require_non_bool_int(budget_d[bkey], f"resource_budget.{bkey}")
                if bv < 1:
                    raise ValidationError(f"resource_budget.{bkey} must be >= 1")
        for fkey in ("time_budget_s", "max_wall_seconds"):
            if fkey in budget_d and budget_d[fkey] is not None:
                fv = _require_finite_float(budget_d[fkey], f"resource_budget.{fkey}")
                if fv <= 0.0:
                    raise ValidationError(f"resource_budget.{fkey} must be > 0")
        if "direction" in out_d:
            if out_d["direction"] not in _ALLOWED_DIRECTIONS:
                raise ValidationError(f"output_contract.direction must be one of {sorted(_ALLOWED_DIRECTIONS)}")
        _require_non_empty_str(out_d.get("metric_id"), "output_contract.metric_id")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "orchestrator_id": self.orchestrator_id,
            "task_id": self.task_id,
            "objective": self.objective,
            "adapter_id": self.adapter_id,
            "adapter_version": self.adapter_version,
            "input_digest_sha256": self.input_digest_sha256,
            "preprocessing_spec": _clone_json_mapping(self.preprocessing_spec, "preprocessing_spec"),
            "split_spec": _clone_json_mapping(self.split_spec, "split_spec"),
            "seed": self.seed,
            "resource_budget": _clone_json_mapping(self.resource_budget, "resource_budget"),
            "search_space": _clone_json_mapping(self.search_space, "search_space"),
            "constraints": _clone_json_mapping(self.constraints, "constraints"),
            "environment_fingerprint": _clone_json_mapping(self.environment_fingerprint, "environment_fingerprint"),
            "output_contract": _clone_json_mapping(self.output_contract, "output_contract"),
            "tolerance_policy": self.tolerance_policy.to_dict(),
        }

    def spec_sha256(self) -> str:
        return canonical_digest_sha256(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TaskReplaySpec":
        if not isinstance(data, Mapping):
            raise ValidationError("TaskReplaySpec payload must be a mapping")
        return cls(
            schema_version=str(data.get("schema_version", "")),
            orchestrator_id=data.get("orchestrator_id"),  # type: ignore[arg-type]
            task_id=data.get("task_id"),  # type: ignore[arg-type]
            objective=data.get("objective"),  # type: ignore[arg-type]
            adapter_id=data.get("adapter_id"),  # type: ignore[arg-type]
            adapter_version=data.get("adapter_version"),  # type: ignore[arg-type]
            input_digest_sha256=data.get("input_digest_sha256"),  # type: ignore[arg-type]
            preprocessing_spec=_clone_json_mapping(data.get("preprocessing_spec"), "preprocessing_spec"),
            split_spec=_clone_json_mapping(data.get("split_spec"), "split_spec"),
            seed=data.get("seed"),  # type: ignore[arg-type]
            resource_budget=_clone_json_mapping(data.get("resource_budget"), "resource_budget"),
            search_space=_clone_json_mapping(data.get("search_space"), "search_space"),
            constraints=_clone_json_mapping(data.get("constraints"), "constraints"),
            environment_fingerprint=_clone_json_mapping(data.get("environment_fingerprint"), "environment_fingerprint"),
            output_contract=_clone_json_mapping(data.get("output_contract"), "output_contract"),
            tolerance_policy=TolerancePolicy.from_dict(data.get("tolerance_policy")),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class VerificationReceipt:
    """Tamper-evident independent replay receipt bound to a `TaskReplaySpec` and candidate digest."""

    receipt_id: str
    spec_sha256: str
    candidate_id: str
    candidate_digest_sha256: str
    artifact_digest_sha256: str | None
    verifier_id: str
    verifier_version: str
    verdict: str
    reported_metric: float | None
    replayed_metric: float | None
    abs_diff: float | None
    within_tolerance: bool
    tolerance_mode: str
    checks: tuple[dict[str, Any], ...]
    reason: str
    source_role: str
    isolated_replay: bool
    receipt_sha256: str
    schema_version: str = VERIFICATION_RECEIPT_SCHEMA_VERSION

    def _unsigned_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "receipt_id": self.receipt_id,
            "spec_sha256": self.spec_sha256,
            "candidate_id": self.candidate_id,
            "candidate_digest_sha256": self.candidate_digest_sha256,
            "artifact_digest_sha256": self.artifact_digest_sha256,
            "verifier_id": self.verifier_id,
            "verifier_version": self.verifier_version,
            "verdict": self.verdict,
            "reported_metric": self.reported_metric,
            "replayed_metric": self.replayed_metric,
            "abs_diff": self.abs_diff,
            "within_tolerance": self.within_tolerance,
            "tolerance_mode": self.tolerance_mode,
            "checks": [dict(c) for c in self.checks],
            "reason": self.reason,
            "source_role": self.source_role,
            "isolated_replay": self.isolated_replay,
        }

    def to_dict(self) -> dict[str, Any]:
        out = self._unsigned_dict()
        out["receipt_sha256"] = self.receipt_sha256
        return out

    def verify_integrity(
        self,
        expected_spec: TaskReplaySpec | str | None = None,
        *,
        expected_candidate_digest: str | None = None,
        expected_artifact_digest: str | None = None,
        require_isolated: bool = False,
    ) -> tuple[bool, str]:
        if self.schema_version != VERIFICATION_RECEIPT_SCHEMA_VERSION:
            return False, f"unsupported_receipt_schema:{self.schema_version!r}"
        if self.verdict not in _ALLOWED_RECEIPT_VERDICTS:
            return False, f"invalid_verdict:{self.verdict!r}"
        if self.source_role != "VERIFIER":
            return False, f"unauthorized_source_role:{self.source_role!r}"
        try:
            _require_hex64(self.spec_sha256, "spec_sha256")
            _require_hex64(self.candidate_digest_sha256, "candidate_digest_sha256")
            _require_hex64(self.receipt_sha256, "receipt_sha256")
            if self.artifact_digest_sha256 is not None:
                _require_hex64(self.artifact_digest_sha256, "artifact_digest_sha256")
            expected_hash = canonical_digest_sha256(self._unsigned_dict())
        except ValidationError as exc:
            return False, f"malformed_receipt:{exc}"
        if not hmac.compare_digest(expected_hash, self.receipt_sha256):
            return False, "receipt_sha256_mismatch"
        if not isinstance(self.within_tolerance, bool) or not isinstance(self.isolated_replay, bool):
            return False, "non_bool_receipt_flag"
        if expected_spec is not None:
            want_spec_sha = expected_spec.spec_sha256() if isinstance(expected_spec, TaskReplaySpec) else expected_spec
            if not isinstance(want_spec_sha, str) or not want_spec_sha.isascii():
                return False, "spec_sha256_mismatch"
            if not hmac.compare_digest(self.spec_sha256, want_spec_sha):
                return False, "spec_sha256_mismatch"
        if expected_candidate_digest is not None:
            if not isinstance(expected_candidate_digest, str) or not expected_candidate_digest.isascii():
                return False, "candidate_digest_mismatch"
            if not hmac.compare_digest(self.candidate_digest_sha256, expected_candidate_digest):
                return False, "candidate_digest_mismatch"
        if expected_artifact_digest is not None:
            if (
                self.artifact_digest_sha256 is None
                or not isinstance(expected_artifact_digest, str)
                or not expected_artifact_digest.isascii()
                or not hmac.compare_digest(self.artifact_digest_sha256, expected_artifact_digest)
            ):
                return False, "artifact_digest_mismatch"
        if self.abs_diff is not None:
            if isinstance(self.abs_diff, bool) or not math.isfinite(float(self.abs_diff)) or float(self.abs_diff) < 0.0:
                return False, "invalid_abs_diff"
        if self.verdict == "VERIFIED":
            if not self.within_tolerance:
                return False, "verified_without_tolerance_match"
            if self.reported_metric is None or self.replayed_metric is None or self.abs_diff is None:
                return False, "verified_missing_metric_evidence"
            if isinstance(self.reported_metric, bool) or isinstance(self.replayed_metric, bool):
                return False, "verified_bool_metric"
            if not (
                math.isfinite(self.reported_metric)
                and math.isfinite(self.replayed_metric)
                and math.isfinite(self.abs_diff)
            ):
                return False, "verified_non_finite_metric"
            true_diff = abs(float(self.replayed_metric) - float(self.reported_metric))
            if abs(float(self.abs_diff) - true_diff) > 1e-12 * max(1.0, true_diff):
                return False, "verified_abs_diff_inconsistent"
            if isinstance(expected_spec, TaskReplaySpec):
                if self.tolerance_mode != expected_spec.tolerance_policy.mode:
                    return False, "verified_tolerance_mode_mismatch"
                tol_ok, _ = compare_metric_with_tolerance(
                    float(self.reported_metric),
                    float(self.replayed_metric),
                    expected_spec.tolerance_policy,
                )
                if not tol_ok:
                    return False, "verified_metric_exceeds_spec_tolerance"
            if not self.checks or any(not isinstance(c, Mapping) or c.get("ok") is not True for c in self.checks):
                return False, "verified_with_missing_or_failed_check"
            if require_isolated and not self.isolated_replay:
                return False, "isolated_replay_required"
        return True, "ok"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VerificationReceipt":
        if not isinstance(data, Mapping):
            raise ValidationError("VerificationReceipt payload must be a mapping")
        raw_checks = data.get("checks", ())
        if not isinstance(raw_checks, Sequence) or isinstance(raw_checks, (str, bytes)):
            raise ValidationError("VerificationReceipt.checks must be a sequence")
        checks_t = tuple(_clone_json_mapping(c, "receipt.check") for c in raw_checks)

        def _opt_num(val: Any, name: str, *, min_value: float | None = None) -> int | float | None:
            if val is None:
                return None
            fv = _require_finite_float(val, name, min_value=min_value)
            # Preserve exact int vs float representation so canonical receipt_sha256 matches verbatim.
            if isinstance(val, int) and not isinstance(val, bool):
                return val
            return fv

        return cls(
            schema_version=str(data.get("schema_version", "")),
            receipt_id=_require_non_empty_str(data.get("receipt_id"), "receipt_id"),
            spec_sha256=_require_hex64(data.get("spec_sha256"), "spec_sha256"),
            candidate_id=_require_non_empty_str(data.get("candidate_id"), "candidate_id"),
            candidate_digest_sha256=_require_hex64(data.get("candidate_digest_sha256"), "candidate_digest_sha256"),
            artifact_digest_sha256=(
                None
                if data.get("artifact_digest_sha256") is None
                else _require_hex64(data.get("artifact_digest_sha256"), "artifact_digest_sha256")
            ),
            verifier_id=_require_non_empty_str(data.get("verifier_id"), "verifier_id"),
            verifier_version=_require_non_empty_str(data.get("verifier_version"), "verifier_version"),
            verdict=_require_non_empty_str(data.get("verdict"), "verdict"),
            reported_metric=_opt_num(data.get("reported_metric"), "reported_metric"),
            replayed_metric=_opt_num(data.get("replayed_metric"), "replayed_metric"),
            abs_diff=_opt_num(data.get("abs_diff"), "abs_diff", min_value=0.0),
            within_tolerance=bool(data.get("within_tolerance", False))
            if isinstance(data.get("within_tolerance"), bool)
            else (_ for _ in ()).throw(ValidationError("within_tolerance must be bool")),
            tolerance_mode=_require_non_empty_str(data.get("tolerance_mode"), "tolerance_mode"),
            checks=checks_t,
            reason=str(data.get("reason", "")),
            source_role=_require_non_empty_str(data.get("source_role"), "source_role"),
            isolated_replay=bool(data.get("isolated_replay", False))
            if isinstance(data.get("isolated_replay"), bool)
            else (_ for _ in ()).throw(ValidationError("isolated_replay must be bool")),
            receipt_sha256=_require_hex64(data.get("receipt_sha256"), "receipt_sha256"),
        )


def make_verification_receipt(
    *,
    receipt_id: str,
    spec: TaskReplaySpec,
    candidate_id: str,
    candidate_digest_sha256: str,
    artifact_digest_sha256: str | None = None,
    verifier_id: str,
    verifier_version: str = "1.0.0",
    verdict: str,
    reported_metric: float | None,
    replayed_metric: float | None,
    abs_diff: float | None,
    within_tolerance: bool,
    checks: Sequence[Mapping[str, Any]],
    reason: str = "",
    source_role: str = "VERIFIER",
    isolated_replay: bool = False,
) -> VerificationReceipt:
    spec.validate()
    _require_non_empty_str(receipt_id, "receipt_id")
    _require_non_empty_str(candidate_id, "candidate_id")
    _require_hex64(candidate_digest_sha256, "candidate_digest_sha256")
    if artifact_digest_sha256 is not None:
        _require_hex64(artifact_digest_sha256, "artifact_digest_sha256")
    _require_non_empty_str(verifier_id, "verifier_id")
    _require_non_empty_str(verifier_version, "verifier_version")
    if verdict not in _ALLOWED_RECEIPT_VERDICTS:
        raise ValidationError(f"Invalid verdict: {verdict!r}")
    if not isinstance(within_tolerance, bool) or not isinstance(isolated_replay, bool):
        raise ValidationError("within_tolerance and isolated_replay must be bool")
    rep_m = None if reported_metric is None else _require_finite_float(reported_metric, "reported_metric")
    rpl_m = None if replayed_metric is None else _require_finite_float(replayed_metric, "replayed_metric")
    diff_m = None if abs_diff is None else _require_finite_float(abs_diff, "abs_diff", min_value=0.0)
    checks_t = tuple(_clone_json_mapping(c, "check") for c in checks)
    unsigned = {
        "schema_version": VERIFICATION_RECEIPT_SCHEMA_VERSION,
        "receipt_id": receipt_id,
        "spec_sha256": spec.spec_sha256(),
        "candidate_id": candidate_id,
        "candidate_digest_sha256": candidate_digest_sha256,
        "artifact_digest_sha256": artifact_digest_sha256,
        "verifier_id": verifier_id,
        "verifier_version": verifier_version,
        "verdict": verdict,
        "reported_metric": rep_m,
        "replayed_metric": rpl_m,
        "abs_diff": diff_m,
        "within_tolerance": within_tolerance,
        "tolerance_mode": spec.tolerance_policy.mode,
        "checks": [dict(c) for c in checks_t],
        "reason": str(reason),
        "source_role": source_role,
        "isolated_replay": isolated_replay,
    }
    digest = canonical_digest_sha256(unsigned)
    receipt = VerificationReceipt(
        receipt_id=receipt_id,
        spec_sha256=unsigned["spec_sha256"],
        candidate_id=candidate_id,
        candidate_digest_sha256=candidate_digest_sha256,
        artifact_digest_sha256=artifact_digest_sha256,
        verifier_id=verifier_id,
        verifier_version=verifier_version,
        verdict=verdict,
        reported_metric=rep_m,
        replayed_metric=rpl_m,
        abs_diff=diff_m,
        within_tolerance=within_tolerance,
        tolerance_mode=spec.tolerance_policy.mode,
        checks=checks_t,
        reason=str(reason),
        source_role=source_role,
        isolated_replay=isolated_replay,
        receipt_sha256=digest,
    )
    if verdict == "VERIFIED":
        ok, msg = receipt.verify_integrity(spec, expected_candidate_digest=candidate_digest_sha256)
        if not ok:
            raise ValidationError(f"Refusing to emit contradictory VERIFIED receipt: {msg}")
    return receipt


def resolve_truthful_status(
    *,
    eval_ok: bool,
    receipt: VerificationReceipt | None,
    expected_spec: TaskReplaySpec | str | None = None,
    expected_candidate_digest: str | None = None,
    expected_artifact_digest: str | None = None,
    require_isolated: bool = False,
    incomplete: bool = False,
    error: bool = False,
) -> tuple[TruthfulVerificationStatus, str]:
    """Fail-closed status resolver: NEVER returns VERIFIED without a valid matching receipt."""
    if error:
        return TruthfulVerificationStatus.ERROR, "execution_or_verifier_error"
    if incomplete:
        return TruthfulVerificationStatus.INCOMPLETE, "budget_or_replay_incomplete"
    if not eval_ok:
        return TruthfulVerificationStatus.REJECTED, "candidate_evaluation_failed"
    if receipt is None:
        return TruthfulVerificationStatus.EVALUATED_UNVERIFIED, "missing_independent_replay_receipt"
    ok, msg = receipt.verify_integrity(
        expected_spec,
        expected_candidate_digest=expected_candidate_digest,
        expected_artifact_digest=expected_artifact_digest,
        require_isolated=require_isolated,
    )
    if not ok:
        return TruthfulVerificationStatus.REJECTED, f"invalid_receipt:{msg}"
    if receipt.verdict == "ERROR":
        return TruthfulVerificationStatus.ERROR, receipt.reason or "verifier_error"
    if receipt.verdict == "UNVERIFIED":
        return TruthfulVerificationStatus.EVALUATED_UNVERIFIED, receipt.reason or "replay_unverified"
    if receipt.verdict != "VERIFIED":
        return TruthfulVerificationStatus.REJECTED, receipt.reason or "verifier_rejected"
    return TruthfulVerificationStatus.VERIFIED, "verified"


__all__ = [
    "ALLOWED_STATUS_TRANSITIONS",
    "REPLAY_SPEC_SCHEMA_VERSION",
    "TaskReplaySpec",
    "TolerancePolicy",
    "TruthfulVerificationStatus",
    "VERIFICATION_RECEIPT_SCHEMA_VERSION",
    "VerificationReceipt",
    "canonical_digest_json",
    "canonical_digest_sha256",
    "compare_metric_with_tolerance",
    "default_environment_fingerprint",
    "make_verification_receipt",
    "resolve_truthful_status",
    "validate_status_transition",
]
