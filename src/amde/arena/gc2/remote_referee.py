"""Remote prediction artifact transport and trusted referee evaluation client for GC2."""

from __future__ import annotations

import hashlib
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..artifacts.hashing import safe_json_loads
from .canonical import (
    canonical_ecmascript_json_bytes,
    canonical_ecmascript_sha256,
    raw_bytes_sha256,
)
from .datasets import load_staged_dataset_splits
from .protocol import (
    GC2_PROTOCOL_VERSION,
    DataOfficiality,
    FailureClass,
    RunLifecycleState,
)
from .runner import (
    compute_prediction_artifact_sha256,
    referee_score_prediction_artifact,
)
from .store import scrub_secrets

MAX_INLINE_ARTIFACT_BYTES = 32 * 1024
MAX_REMOTE_ARTIFACT_BYTES = 64 * 1024 * 1024
_FORBIDDEN_WORKER_ARTIFACT_KEYS = frozenset(
    {"score", "skill_score", "baseline_score", "referee_evaluated", "y_test", "y_train"}
)
_HEX64_RE = re.compile(r"^[a-f0-9]{64}$")
_DIGEST_RE = re.compile(r"^sha256:[a-f0-9]{64}$")
_IDEM_RE = re.compile(r"^[A-Za-z0-9_.:-]{8,128}$")


class RemoteArtifactIntegrityError(ValueError):
    """Raised when retrieved artifact bytes, digest, size, or binding fail verification."""


class RemoteLeakageViolationError(RuntimeError):
    """Raised when worker artifact or dataset hash check fails holdout integrity."""


def _http_call(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str],
    json_body: Mapping[str, Any] | None = None,
    raw_bytes: bytes | None = None,
    timeout_s: float = 30.0,
) -> tuple[int, bytes, dict[str, str]]:
    """Execute HTTP request via httpx if installed, falling back to stdlib urllib cleanly."""
    if json_body is not None and raw_bytes is not None:
        raise ValueError("Specify at most one of json_body or raw_bytes.")
    body_bytes = canonical_ecmascript_json_bytes(json_body) if json_body is not None else raw_bytes
    req_headers = dict(headers)
    if json_body is not None:
        req_headers.setdefault("Content-Type", "application/json")
    try:
        import httpx

        with httpx.Client(timeout=timeout_s) as client:
            resp = client.request(
                method.upper(),
                url,
                headers=req_headers,
                content=body_bytes,
            )
            return int(resp.status_code), bytes(resp.content), {k.lower(): v for k, v in resp.headers.items()}
    except ImportError:
        pass

    req = urllib.request.Request(url, data=body_bytes, headers=req_headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), bytes(resp.read()), resp_headers
    except urllib.error.HTTPError as exc:
        err_bytes = exc.read() if exc.fp is not None else b""
        resp_headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else ())}
        return int(exc.code), bytes(err_bytes), resp_headers


def _raise_for_control_status(status: int, raw: bytes) -> dict[str, Any]:
    from .cluster import DuplicateSubmissionError, WorkerAuthorizationError

    text = scrub_secrets(raw.decode("utf-8", errors="replace"))
    if status == 409:
        raise DuplicateSubmissionError(text)
    if status in (401, 403):
        raise WorkerAuthorizationError(text)
    if status >= 400:
        raise RuntimeError(f"Control plane HTTP {status}: {text}")
    if not raw:
        return {}
    parsed = safe_json_loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object response from control plane.")
    return parsed


def build_canonical_prediction_artifact_bytes(
    artifact: Mapping[str, Any],
    *,
    officiality: str | None = None,
    strip_forbidden_keys: bool = False,
) -> tuple[bytes, str, str, dict[str, Any]]:
    """Serialize artifact deterministically using ECMAScript canonical JSON & compute digests.

    Returns ``(artifact_bytes, artifact_sha256, prediction_artifact_sha256, clean_artifact)``.
    """
    raw_dict = dict(artifact)
    present_forbidden = sorted(_FORBIDDEN_WORKER_ARTIFACT_KEYS & set(raw_dict.keys()))
    if present_forbidden and not strip_forbidden_keys:
        raise ValueError(
            f"Worker prediction artifact contains forbidden referee/label keys: {present_forbidden}"
        )
    if strip_forbidden_keys:
        for fk in _FORBIDDEN_WORKER_ARTIFACT_KEYS:
            raw_dict.pop(fk, None)
    clean_art = scrub_secrets(raw_dict)
    if str(officiality or clean_art.get("officiality") or "") == DataOfficiality.OFFICIAL_SANDBOXED.value:
        if clean_art.get("execution_kind") == "SYNTHETIC_CONNECTIVITY_PING" or clean_art.get("synthetic_demo_only"):
            raise PermissionError("Synthetic telemetry cannot be serialized as an official prediction artifact.")

    pred_art_sha = compute_prediction_artifact_sha256(clean_art)
    clean_art["prediction_artifact_sha256"] = pred_art_sha
    artifact_bytes = canonical_ecmascript_json_bytes(clean_art)
    if len(artifact_bytes) > MAX_REMOTE_ARTIFACT_BYTES:
        raise ValueError(
            f"Prediction artifact ({len(artifact_bytes)} bytes) exceeds max allowed {MAX_REMOTE_ARTIFACT_BYTES} bytes."
        )
    return artifact_bytes, raw_bytes_sha256(artifact_bytes), pred_art_sha, clean_art


def upload_prediction_artifact_remote(
    *,
    control_plane_url: str,
    worker_token: str | None,
    worker_id: str,
    task_id: str,
    attempt_number: int,
    artifact: Mapping[str, Any],
    transport: str = "auto",
    http_fn: Any = _http_call,
) -> dict[str, Any]:
    """Upload prediction artifact via two-step private R2 flow or bounded inline fallback."""
    base_url = control_plane_url.rstrip("/")
    officiality = str(artifact.get("officiality") or "")
    art_bytes, art_sha256, pred_sha256, clean_art = build_canonical_prediction_artifact_bytes(
        artifact,
        officiality=officiality,
        strip_forbidden_keys=False,
    )
    size_bytes = len(art_bytes)
    lease_id = str(clean_art.get("lease_id") or "")
    if not lease_id:
        raise ValueError("Prediction artifact missing lease_id.")

    headers: dict[str, str] = {"Accept": "application/json", "Content-Type": "application/json"}
    if worker_token:
        headers["Authorization"] = f"Bearer {worker_token}"

    decl_body: dict[str, Any] = {
        "task_id": task_id,
        "worker_id": worker_id,
        "lease_id": lease_id,
        "attempt_number": int(attempt_number),
        "artifact_format": "application/json",
        "size_bytes": size_bytes,
        "artifact_sha256": art_sha256,
        "prediction_artifact_sha256": pred_sha256,
        "artifact_metadata": {
            "entrant_id": clean_art.get("entrant_id"),
            "dataset_id": clean_art.get("dataset_id"),
            "dataset_content_sha256": clean_art.get("dataset_content_sha256"),
            "seed": clean_art.get("seed"),
            "execution_kind": clean_art.get("execution_kind"),
            "docker_runtime": clean_art.get("docker_runtime"),
            "image_digest": clean_art.get("image_digest"),
            "y_test_absent_verified": clean_art.get("y_test_absent_verified"),
        },
    }
    if clean_art.get("image_digest") is not None:
        decl_body["approved_image_digest"] = clean_art.get("image_digest")

    include_inline = transport == "inline" or (transport == "auto" and size_bytes <= MAX_INLINE_ARTIFACT_BYTES)
    if transport == "inline" and size_bytes > MAX_INLINE_ARTIFACT_BYTES:
        raise ValueError(
            f"Inline artifact exceeds {MAX_INLINE_ARTIFACT_BYTES} bytes ({size_bytes} bytes); two-step R2 upload required."
        )
    if include_inline:
        decl_body["artifact"] = clean_art

    st, raw, _ = http_fn(
        "POST",
        f"{base_url}/api/v2/control/tasks/artifact",
        headers=headers,
        json_body=decl_body,
        timeout_s=30.0,
    )
    if st == 413 or (transport == "r2" and st >= 400):
        _raise_for_control_status(st, raw)
    resp = _raise_for_control_status(st, raw)

    upload_url = resp.get("upload_url") or resp.get("upload_path")
    upload_id = resp.get("upload_id")
    if upload_url or upload_id:
        rel_or_abs = str(upload_url or f"/api/v2/control/tasks/artifact/{upload_id}")
        put_url = rel_or_abs if rel_or_abs.startswith("https://") or rel_or_abs.startswith("http://") else f"{base_url}/{rel_or_abs.lstrip('/')}"
        put_headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-GC2-Artifact-SHA256": art_sha256,
        }
        if worker_token:
            put_headers["Authorization"] = f"Bearer {worker_token}"
        p_st, p_raw, _ = http_fn("PUT", put_url, headers=put_headers, raw_bytes=art_bytes, timeout_s=60.0)
        final_resp = _raise_for_control_status(p_st, p_raw)
        if final_resp.get("artifact_sha256") and str(final_resp["artifact_sha256"]).lower() != art_sha256:
            raise RemoteArtifactIntegrityError(
                f"Uploaded R2 artifact SHA-256 mismatch: expected={art_sha256}, got={final_resp.get('artifact_sha256')!r}"
            )
        if final_resp.get("size_bytes") is not None and int(final_resp["size_bytes"]) != size_bytes:
            raise RemoteArtifactIntegrityError(
                f"Uploaded R2 size mismatch: expected={size_bytes}, got={final_resp.get('size_bytes')!r}"
            )
        return final_resp

    if size_bytes > MAX_INLINE_ARTIFACT_BYTES:
        raise RemoteArtifactIntegrityError(
            "Server did not issue two-step upload_url for >32 KiB prediction artifact; failing closed."
        )
    return resp


def resolve_referee_token(*, explicit_token: str | None = None, env_var: str = "GC2_REFEREE_TOKEN") -> str:
    """Resolve referee-only credential without accepting worker or admin secrets."""
    tok = explicit_token or os.environ.get(env_var) or os.environ.get("GC2_REFEREE_OIDC_TOKEN")
    if not tok:
        raise PermissionError(
            f"Referee credential missing; set {env_var!r} or 'GC2_REFEREE_OIDC_TOKEN'. Worker/admin tokens are not accepted."
        )
    worker_tok = os.environ.get("GC2_WORKER_TOKEN")
    admin_tok = os.environ.get("GC2_ADMIN_TOKEN")
    if (worker_tok and tok == worker_tok) or (admin_tok and tok == admin_tok):
        raise PermissionError("Refusing referee execution with worker or admin token.")
    return tok


class RemoteRefereeClient:
    """Trusted remote referee client pulling staged artifacts, scoring against protected y_test, and submitting referee results."""

    def __init__(
        self,
        *,
        control_plane_url: str,
        referee_token: str,
        repo_root: Path,
        staging_dir: Path | None = None,
        evidence_root: Path | None = None,
        referee_id: str = "gc2_remote_referee",
        http_fn: Any = _http_call,
    ) -> None:
        self.control_plane_url = control_plane_url.rstrip("/")
        self.referee_token = str(referee_token or "").strip()
        if not self.referee_token:
            raise ValueError("RemoteRefereeClient requires a non-empty referee_token.")
        self.repo_root = Path(repo_root).resolve()
        self.staging_dir = Path(staging_dir) if staging_dir is not None else None
        self.evidence_root = Path(evidence_root) if evidence_root is not None else None
        self.referee_id = referee_id
        self._http_fn = http_fn

    def _auth_headers(self, *, content_type: str | None = "application/json") -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.referee_token}",
        }
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    def claim_next_task(
        self,
        *,
        task_id: str | None = None,
        campaign_id: str | None = None,
        officiality: str | None = None,
        lease_ttl_s: float = 300.0,
    ) -> dict[str, Any] | None:
        body: dict[str, Any] = {
            "referee_id": self.referee_id,
            "lease_ttl_s": float(lease_ttl_s),
        }
        if task_id:
            body["task_id"] = task_id
        if campaign_id:
            body["campaign_id"] = campaign_id
        if officiality:
            body["officiality"] = DataOfficiality(officiality).value
        st, raw, _ = self._http_fn(
            "POST",
            f"{self.control_plane_url}/api/v2/control/referee/claim",
            headers=self._auth_headers(),
            json_body=body,
            timeout_s=30.0,
        )
        data = _raise_for_control_status(st, raw)
        task = data.get("task") if "task" in data else (data if data.get("task_id") else None)
        if not task:
            return None
        required = ("task_id", "campaign_id", "officiality", "entrant_id", "dataset_id", "seed", "worker_id", "lease_id", "attempt_number")
        missing = [k for k in required if task.get(k) is None or task.get(k) == ""]
        if missing:
            raise RemoteArtifactIntegrityError(f"Referee claim missing required fields: {missing}")
        off = str(task["officiality"])
        if off == DataOfficiality.OFFICIAL_SANDBOXED.value:
            digest = str(task.get("approved_image_digest") or "").lower()
            if not _DIGEST_RE.match(digest):
                raise RemoteArtifactIntegrityError(
                    f"OFFICIAL_SANDBOXED referee claim missing canonical approved_image_digest: {digest!r}"
                )
        return dict(task)

    def fetch_prediction_artifact(self, *, task: Mapping[str, Any]) -> tuple[bytes, dict[str, Any], str]:
        tid = str(task["task_id"])
        params: dict[str, str] = {
            "attempt_number": str(int(task["attempt_number"])),
            "lease_id": str(task["lease_id"]),
        }
        if task.get("referee_claim_id"):
            params["referee_claim_id"] = str(task["referee_claim_id"])
        if task.get("artifact_id"):
            params["artifact_id"] = str(task["artifact_id"])
        qs = urllib.parse.urlencode(params)
        url = f"{self.control_plane_url}/api/v2/control/referee/artifacts/{urllib.parse.quote(tid)}?{qs}"

        st, raw_bytes, _ = self._http_fn(
            "GET",
            url,
            headers=self._auth_headers(content_type=None),
            timeout_s=60.0,
        )
        if st >= 400:
            _raise_for_control_status(st, raw_bytes)
        if not raw_bytes or len(raw_bytes) > MAX_REMOTE_ARTIFACT_BYTES:
            raise RemoteArtifactIntegrityError(
                f"Retrieved artifact byte length out of bounds: {len(raw_bytes)} bytes."
            )

        actual_bytes_sha = raw_bytes_sha256(raw_bytes)
        claimed_bytes_sha = str(task.get("artifact_sha256") or "").lower()
        if claimed_bytes_sha:
            if not _HEX64_RE.match(claimed_bytes_sha) or actual_bytes_sha != claimed_bytes_sha:
                raise RemoteArtifactIntegrityError(
                    f"Artifact byte SHA-256 mismatch: expected={claimed_bytes_sha}, actual={actual_bytes_sha}"
                )
        if task.get("size_bytes") is not None and int(task["size_bytes"]) != len(raw_bytes):
            raise RemoteArtifactIntegrityError(
                f"Artifact size mismatch: expected={task['size_bytes']}, actual={len(raw_bytes)}"
            )

        try:
            parsed = safe_json_loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise RemoteArtifactIntegrityError(f"Malformed artifact JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise RemoteArtifactIntegrityError("Prediction artifact payload must decode to a JSON object.")

        return raw_bytes, parsed, actual_bytes_sha

    def _build_fail_closed_result(
        self,
        *,
        task: Mapping[str, Any],
        error_class: str,
        error_summary: str,
        artifact_sha256: str | None,
        prediction_artifact_sha256: str | None,
        leakage_audit_passed: bool,
    ) -> dict[str, Any]:
        err = scrub_secrets(error_summary)
        pred_sha = prediction_artifact_sha256 or artifact_sha256 or ("0" * 64)
        ev_payload = scrub_secrets(
            {
                "task_id": str(task["task_id"]),
                "campaign_id": str(task["campaign_id"]),
                "worker_id": str(task["worker_id"]),
                "lease_id": str(task["lease_id"]),
                "attempt_number": int(task["attempt_number"]),
                "entrant_id": str(task["entrant_id"]),
                "dataset_id": str(task["dataset_id"]),
                "seed": int(task["seed"]),
                "state": RunLifecycleState.FAILED.value,
                "error_class": error_class,
                "error_summary": err,
                "leakage_audit_passed": leakage_audit_passed,
                "artifact_sha256": artifact_sha256,
                "prediction_artifact_sha256": pred_sha,
                "referee_evaluated": True,
                "referee_id": self.referee_id,
                "protocol_version": GC2_PROTOCOL_VERSION,
            }
        )
        bundle_sha = canonical_ecmascript_sha256(ev_payload)
        idem = f"ref_{task['task_id']}_a{int(task['attempt_number'])}_{pred_sha[:12]}_fail"
        idem = re.sub(r"[^A-Za-z0-9_.:-]", "_", idem)[:128]
        return {
            "task_id": str(task["task_id"]),
            "worker_id": str(task["worker_id"]),
            "lease_id": str(task["lease_id"]),
            "attempt_number": int(task["attempt_number"]),
            "referee_claim_id": task.get("referee_claim_id"),
            "prediction_artifact_sha256": pred_sha,
            "artifact_sha256": artifact_sha256 or pred_sha,
            "idempotency_key": idem,
            "state": RunLifecycleState.FAILED.value,
            "score": None,
            "skill_score": None,
            "baseline_score": None,
            "metric": str(task.get("primary_metric") or "roc_auc"),
            "metric_version": GC2_PROTOCOL_VERSION,
            "train_time_s": 0.0,
            "peak_rss_mb": 0.0,
            "cpu_pct": 0.0,
            "error_class": error_class,
            "error_summary": err,
            "bundle_sha256": bundle_sha,
            "evidence_payload": ev_payload,
        }

    def validate_and_score_claimed_artifact(
        self,
        *,
        task: Mapping[str, Any],
        artifact: Mapping[str, Any],
        artifact_bytes_sha256: str,
    ) -> dict[str, Any]:
        """Validate binding/provenance/schema, load protected staged labels, and score independently."""
        for fk in _FORBIDDEN_WORKER_ARTIFACT_KEYS:
            if fk in artifact:
                raise RemoteLeakageViolationError(
                    f"Worker artifact illegally supplied protected key {fk!r}."
                )

        # Verify task, worker, lease, attempt, entrant, dataset, seed binding inside artifact
        checks = [
            ("task_id", str(task["task_id"]), str(artifact.get("task_id") or "")),
            ("worker_id", str(task["worker_id"]), str(artifact.get("worker_id") or "")),
            ("lease_id", str(task["lease_id"]), str(artifact.get("lease_id") or "")),
            ("entrant_id", str(task["entrant_id"]), str(artifact.get("entrant_id") or "")),
            ("dataset_id", str(task["dataset_id"]), str(artifact.get("dataset_id") or "")),
            ("attempt_number", str(int(task["attempt_number"])), str(artifact.get("attempt_number") or "")),
            ("seed", str(int(task["seed"])), str(artifact.get("seed") or "")),
        ]
        for field_name, exp_v, got_v in checks:
            if got_v != exp_v:
                raise RemoteArtifactIntegrityError(
                    f"Artifact {field_name} binding mismatch: expected={exp_v!r}, got={got_v!r}"
                )

        declared_pred_sha = str(artifact.get("prediction_artifact_sha256") or "").lower()
        computed_pred_sha = compute_prediction_artifact_sha256(artifact)
        if not _HEX64_RE.match(declared_pred_sha) or declared_pred_sha != computed_pred_sha:
            raise RemoteArtifactIntegrityError(
                f"Internal prediction_artifact_sha256 mismatch: declared={declared_pred_sha!r}, computed={computed_pred_sha!r}"
            )
        claimed_pred_sha = str(task.get("prediction_artifact_sha256") or "").lower()
        if claimed_pred_sha and declared_pred_sha != claimed_pred_sha:
            raise RemoteArtifactIntegrityError(
                f"Claimed prediction_artifact_sha256 mismatch: claim={claimed_pred_sha!r}, artifact={declared_pred_sha!r}"
            )

        officiality = str(task["officiality"])
        if officiality == DataOfficiality.OFFICIAL_SANDBOXED.value:
            if artifact.get("execution_kind") != "REAL_GVISOR_CONTAINER" or artifact.get("docker_runtime") != "runsc":
                raise RemoteArtifactIntegrityError(
                    f"Official artifact must use REAL_GVISOR_CONTAINER + runsc, got {artifact.get('execution_kind')!r}/{artifact.get('docker_runtime')!r}"
                )
            if artifact.get("y_test_absent_verified") is not True:
                raise RemoteLeakageViolationError("Official artifact failed y_test_absent_verified=True check.")
            exp_img = str(task.get("approved_image_digest") or "").lower()
            got_img = str(artifact.get("image_digest") or "").lower()
            if not _DIGEST_RE.match(exp_img) or got_img != exp_img:
                raise RemoteArtifactIntegrityError(
                    f"Official image_digest mismatch: expected={exp_img!r}, got={got_img!r}"
                )

        ds_manifest = self.repo_root / "docs" / "championship" / "global-v2" / "dataset_staging_manifest.json"
        ds_data = load_staged_dataset_splits(
            str(task["dataset_id"]),
            staging_dir=self.staging_dir,
            manifest_path=ds_manifest if ds_manifest.is_file() else None,
            seed=int(task["seed"]),
            verify_hash=True,
        )
        if artifact.get("dataset_content_sha256") and str(artifact["dataset_content_sha256"]).lower() != str(ds_data["content_sha256"]).lower():
            raise RemoteLeakageViolationError(
                f"Dataset split content SHA-256 mismatch: staged={ds_data['content_sha256']}, artifact={artifact.get('dataset_content_sha256')}"
            )

        scored = referee_score_prediction_artifact(
            artifact,
            y_test=ds_data["y_test"],
            y_train=ds_data["y_train"],
            repo_root=self.repo_root,
            evidence_root=self.evidence_root,
            referee_id=self.referee_id,
        )
        # Recompute canonical ECMAScript SHA-256 over evidence_payload (without embedded expected_sha256)
        raw_ev = dict(scored.get("evidence_payload") or {})
        raw_ev.pop("expected_sha256", None)
        raw_ev["artifact_sha256"] = artifact_bytes_sha256
        raw_ev["dataset_content_sha256"] = ds_data["content_sha256"]
        if task.get("referee_claim_id"):
            raw_ev["referee_claim_id"] = str(task["referee_claim_id"])
        clean_ev = scrub_secrets(raw_ev)
        ev_bytes = canonical_ecmascript_json_bytes(clean_ev)
        if len(ev_bytes) > MAX_INLINE_ARTIFACT_BYTES:
            raise RemoteArtifactIntegrityError(f"Referee evidence payload exceeds {MAX_INLINE_ARTIFACT_BYTES} bytes.")
        bundle_sha = raw_bytes_sha256(ev_bytes)

        idem = f"ref_{task['task_id']}_a{int(task['attempt_number'])}_{declared_pred_sha[:12]}"
        idem = re.sub(r"[^A-Za-z0-9_.:-]", "_", idem)[:128]
        if not _IDEM_RE.match(idem):
            idem = f"ref_{hashlib.sha256(idem.encode()).hexdigest()[:24]}"

        metric_name = str(task.get("primary_metric") or artifact.get("primary_metric") or ds_data["primary_metric"])
        return {
            "task_id": str(task["task_id"]),
            "worker_id": str(task["worker_id"]),
            "lease_id": str(task["lease_id"]),
            "attempt_number": int(task["attempt_number"]),
            "referee_claim_id": task.get("referee_claim_id"),
            "prediction_artifact_sha256": declared_pred_sha,
            "artifact_sha256": artifact_bytes_sha256,
            "idempotency_key": idem,
            "state": scored["state"],
            "score": scored.get("score"),
            "skill_score": scored.get("skill_score"),
            "baseline_score": scored.get("baseline_score"),
            "metric": metric_name,
            "metric_version": GC2_PROTOCOL_VERSION,
            "train_time_s": float(scored.get("train_time_s", 0.0)),
            "peak_rss_mb": float(scored.get("peak_rss_mb", 0.0)),
            "cpu_pct": float(scored.get("cpu_pct", 0.0)),
            "error_class": scored.get("error_class"),
            "error_summary": scored.get("error_summary"),
            "bundle_sha256": bundle_sha,
            "evidence_payload": clean_ev,
        }

    def submit_referee_result(self, *, evaluation_result: Mapping[str, Any]) -> dict[str, Any]:
        payload = {k: v for k, v in evaluation_result.items() if v is not None or k in ("score", "skill_score", "baseline_score", "error_class", "error_summary")}
        payload.pop("officiality", None)
        st, raw, _ = self._http_fn(
            "POST",
            f"{self.control_plane_url}/api/v2/control/tasks/referee-evaluate",
            headers=self._auth_headers(),
            json_body=payload,
            timeout_s=30.0,
        )
        return _raise_for_control_status(st, raw)

    def evaluate_claimed_task(self, *, task: Mapping[str, Any]) -> dict[str, Any]:
        """Fetch artifact, verify & score against protected labels, and submit referee decision (failing closed)."""
        claimed_art_sha = str(task.get("artifact_sha256") or "").lower() or None
        claimed_pred_sha = str(task.get("prediction_artifact_sha256") or "").lower() or None
        try:
            raw_bytes, artifact, bytes_sha = self.fetch_prediction_artifact(task=task)
            del raw_bytes
            eval_res = self.validate_and_score_claimed_artifact(
                task=task,
                artifact=artifact,
                artifact_bytes_sha256=bytes_sha,
            )
        except RemoteLeakageViolationError as exc:
            eval_res = self._build_fail_closed_result(
                task=task,
                error_class=FailureClass.LEAKAGE_VIOLATION.value,
                error_summary=str(exc),
                artifact_sha256=claimed_art_sha,
                prediction_artifact_sha256=claimed_pred_sha,
                leakage_audit_passed=False,
            )
        except RemoteArtifactIntegrityError as exc:
            eval_res = self._build_fail_closed_result(
                task=task,
                error_class=FailureClass.INVALID_ARTIFACT.value,
                error_summary=str(exc),
                artifact_sha256=claimed_art_sha,
                prediction_artifact_sha256=claimed_pred_sha,
                leakage_audit_passed=True,
            )
        return self.submit_referee_result(evaluation_result=eval_res)

    def run_until_empty(
        self,
        *,
        task_id: str | None = None,
        campaign_id: str | None = None,
        officiality: str | None = None,
        max_tasks: int = 10,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        limit = 1 if task_id else max(1, int(max_tasks))
        for _ in range(limit):
            task = self.claim_next_task(
                task_id=task_id,
                campaign_id=campaign_id,
                officiality=officiality,
            )
            if task is None:
                break
            results.append(self.evaluate_claimed_task(task=task))
        return results
