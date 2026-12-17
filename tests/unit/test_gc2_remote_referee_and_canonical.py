"""Cross-language canonical hashing and remote referee contract tests (local mock HTTP fixture)."""

from __future__ import annotations

import decimal
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression

from amde.arena.artifacts.hashing import canonical_json_sha256
from amde.arena.gc2 import cli
from amde.arena.gc2.canonical import (
    canonical_ecmascript_json_bytes,
    canonical_ecmascript_json_str,
    canonical_ecmascript_sha256,
    raw_bytes_sha256,
)
from amde.arena.gc2.cluster import (
    DuplicateSubmissionError,
    FederatedWorkerClient,
    OfficialExecutionAuth,
    ProviderAuthState,
    RuntimeQualificationState,
    WorkerAuthorizationError,
)
from amde.arena.gc2.datasets import serialize_dataframe_preserving_dtypes
from amde.arena.gc2.protocol import DataOfficiality, FailureClass, RunLifecycleState
from amde.arena.gc2.remote_referee import (
    MAX_INLINE_ARTIFACT_BYTES,
    RemoteArtifactIntegrityError,
    RemoteLeakageViolationError,
    RemoteRefereeClient,
    RemoteTransportError,
    _http_call,
    build_canonical_prediction_artifact_bytes,
    exchange_referee_oidc_session,
    resolve_referee_session_token,
    resolve_referee_token,
    upload_prediction_artifact_remote,
)
from amde.arena.gc2.runner import (
    GC2CampaignRunner,
    compute_prediction_artifact_sha256,
    referee_score_prediction_artifact,
)


ROOT = Path(__file__).resolve().parents[2]
VECTORS_PATH = ROOT / "tests" / "fixtures" / "gc2_canonical_vectors.json"


class _MockControlPlaneState:
    """LOCAL_HTTP_MOCK_FIXTURE — simulates Codex's D1 + R2 two-step artifact & referee contract."""

    def __init__(self, *, worker_token: str, referee_token: str) -> None:
        self.mock_label = "LOCAL_HTTP_MOCK_FIXTURE_NOT_PRODUCTION_QUALIFICATION"
        self.worker_token = worker_token
        self.referee_token = referee_token
        self.referee_oidc_token: str | None = None
        self.used_oidc_jtis: set[str] = set()
        self.tasks: dict[str, dict[str, Any]] = {}
        self.pending_uploads: dict[str, dict[str, Any]] = {}
        self.r2_blobs: dict[str, bytes] = {}
        self.artifacts: dict[str, dict[str, Any]] = {}
        self.idempotency: dict[str, tuple[str, dict[str, Any]]] = {}
        self.results: list[dict[str, Any]] = []
        self.session_exchanges: list[dict[str, Any]] = []
        self.reject_r2_upload = False
        self.tamper_r2_bytes_on_fetch = False
        self.expire_claim = False
        self.lock = threading.Lock()


def _start_mock_server(state: _MockControlPlaneState) -> tuple[ThreadingHTTPServer, str]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = canonical_ecmascript_json_bytes(payload)
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(length) if length > 0 else b""

        def _bearer(self) -> str:
            auth = self.headers.get("Authorization") or ""
            return auth[7:] if auth.startswith("Bearer ") else ""

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            raw = self._read_body()
            body = json.loads(raw.decode("utf-8")) if raw else {}
            tok = self._bearer()

            with state.lock:
                if path == "/api/v2/control/referee/session":
                    if not state.referee_oidc_token or tok != state.referee_oidc_token:
                        self._send_json(403, {"error": "Invalid referee OIDC JWT"})
                        return
                    if tok in state.used_oidc_jtis:
                        self._send_json(401, {"error": "OIDC JWT jti replay rejected"})
                        return
                    state.used_oidc_jtis.add(tok)
                    state.session_exchanges.append(dict(body))
                    self._send_json(
                        200,
                        {
                            "referee_token": state.referee_token,
                            "token_type": "Bearer",
                            "expires_epoch": 1999999999,
                            "actions": ["claim", "artifact_read", "result"],
                        },
                    )
                    return

                if path == "/api/v2/control/tasks/artifact":
                    if tok != state.worker_token:
                        self._send_json(403, {"error": "Worker token required"})
                        return
                    tid = str(body["task_id"])
                    t = state.tasks.get(tid)
                    if t is None:
                        self._send_json(404, {"error": "Unknown task"})
                        return
                    if any(k in body for k in ("score", "skill_score", "referee_evaluated")):
                        self._send_json(400, {"error": "Scores forbidden"})
                        return
                    if t["lease_id"] != body["lease_id"] or int(t["attempt_number"]) != int(body["attempt_number"]):
                        self._send_json(409, {"error": "Stale lease"})
                        return
                    if "artifact" in body and int(body["size_bytes"]) <= MAX_INLINE_ARTIFACT_BYTES and state.reject_r2_upload:
                        art_bytes = canonical_ecmascript_json_bytes(body["artifact"])
                        art_sha = raw_bytes_sha256(art_bytes)
                        art_id = f"art_{tid}_a{t['attempt_number']}"
                        state.r2_blobs[art_id] = art_bytes
                        state.artifacts[tid] = {
                            "artifact_id": art_id,
                            "artifact_sha256": art_sha,
                            "prediction_artifact_sha256": body["prediction_artifact_sha256"],
                            "size_bytes": len(art_bytes),
                            "lease_id": t["lease_id"],
                            "attempt_number": t["attempt_number"],
                        }
                        t["state"] = "EVALUATING"
                        self._send_json(202, {"accepted": True, "state": "EVALUATING", "task_id": tid, "artifact_id": art_id})
                        return
                    if state.reject_r2_upload:
                        self._send_json(413, {"error": "Payload exceeds inline bound and R2 disabled"})
                        return
                    uid = f"up_{tid}_a{t['attempt_number']}"
                    state.pending_uploads[uid] = {
                        "task_id": tid,
                        "lease_id": t["lease_id"],
                        "attempt_number": t["attempt_number"],
                        "artifact_sha256": body["artifact_sha256"],
                        "prediction_artifact_sha256": body["prediction_artifact_sha256"],
                        "size_bytes": int(body["size_bytes"]),
                    }
                    self._send_json(202, {"upload_id": uid, "upload_url": f"/api/v2/control/tasks/artifact/{uid}"})
                    return

                if path == "/api/v2/control/referee/claim":
                    if tok != state.referee_token:
                        self._send_json(403, {"error": "Referee token required"})
                        return
                    target_tid = body.get("task_id")
                    claimed = None
                    for tid, t in state.tasks.items():
                        if target_tid and tid != target_tid:
                            continue
                        if t["state"] == "EVALUATING" and not t.get("referee_claim_id"):
                            cid = f"claim_{tid}_a{t['attempt_number']}"
                            t["referee_claim_id"] = cid
                            art = state.artifacts[tid]
                            claimed = {**t, **art, "referee_claim_id": cid}
                            break
                    self._send_json(200, {"task": claimed})
                    return

                if path == "/api/v2/control/tasks/referee-evaluate":
                    if tok != state.referee_token:
                        self._send_json(403, {"error": "Referee token required"})
                        return
                    if "officiality" in body:
                        self._send_json(400, {"error": "officiality must not be in body"})
                        return
                    expected_bundle = canonical_ecmascript_sha256(body["evidence_payload"])
                    if body.get("bundle_sha256") != expected_bundle:
                        self._send_json(400, {"error": "bundle_sha256 mismatch against JS canonicalSort"})
                        return
                    idem = str(body["idempotency_key"])
                    sem_hash = canonical_ecmascript_sha256(
                        {
                            "task_id": body["task_id"],
                            "attempt_number": body["attempt_number"],
                            "state": body["state"],
                            "score": body.get("score"),
                            "bundle_sha256": body["bundle_sha256"],
                        }
                    )
                    if idem in state.idempotency:
                        prev_h, prev_resp = state.idempotency[idem]
                        if prev_h != sem_hash:
                            self._send_json(409, {"error": "Conflicting idempotency replay"})
                            return
                        rep = dict(prev_resp)
                        rep["already_recorded"] = True
                        self._send_json(200, rep)
                        return
                    tid = str(body["task_id"])
                    t = state.tasks.get(tid)
                    if t is None:
                        self._send_json(404, {"error": "Unknown task_id"})
                        return
                    if t["state"] != "EVALUATING" or state.expire_claim:
                        self._send_json(409, {"error": "Stale/expired claim or already terminal"})
                        return
                    if t["lease_id"] != body["lease_id"] or int(t["attempt_number"]) != int(body["attempt_number"]):
                        self._send_json(409, {"error": "Attempt/lease mismatch"})
                        return
                    if t.get("referee_claim_id") and body.get("referee_claim_id") != t.get("referee_claim_id"):
                        self._send_json(409, {"error": "Wrong referee_claim_id"})
                        return
                    t["state"] = body["state"]
                    t["score"] = body.get("score")
                    t["skill_score"] = body.get("skill_score")
                    resp = {
                        "accepted": True,
                        "already_recorded": False,
                        "task_id": tid,
                        "state": body["state"],
                        "score": body.get("score"),
                        "skill_score": body.get("skill_score"),
                        "mock_fixture": state.mock_label,
                    }
                    state.idempotency[idem] = (sem_hash, resp)
                    state.results.append(dict(body))
                    self._send_json(200, resp)
                    return

                self._send_json(404, {"error": f"Unknown route {path}"})

        def do_PUT(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            raw = self._read_body()
            tok = self._bearer()
            with state.lock:
                if tok != state.worker_token:
                    self._send_json(403, {"error": "Worker token required"})
                    return
                uid = path.rsplit("/", 1)[-1]
                pending = state.pending_uploads.pop(uid, None)
                if pending is None:
                    self._send_json(404, {"error": "Unknown upload_id"})
                    return
                actual_sha = raw_bytes_sha256(raw)
                if actual_sha != pending["artifact_sha256"] or len(raw) != pending["size_bytes"]:
                    self._send_json(400, {"error": "Uploaded R2 byte SHA/size mismatch"})
                    return
                tid = pending["task_id"]
                t = state.tasks[tid]
                art_id = f"r2_{tid}_a{t['attempt_number']}"
                state.r2_blobs[art_id] = raw
                state.artifacts[tid] = {
                    "artifact_id": art_id,
                    "artifact_sha256": actual_sha,
                    "prediction_artifact_sha256": pending["prediction_artifact_sha256"],
                    "size_bytes": len(raw),
                    "lease_id": t["lease_id"],
                    "attempt_number": t["attempt_number"],
                }
                t["state"] = "EVALUATING"
                self._send_json(
                    202,
                    {
                        "accepted": True,
                        "task_id": tid,
                        "attempt_number": t["attempt_number"],
                        "state": "EVALUATING",
                        "artifact_id": art_id,
                        "artifact_sha256": actual_sha,
                        "size_bytes": len(raw),
                    },
                )

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            tok = self._bearer()
            with state.lock:
                if tok != state.referee_token:
                    self._send_json(403, {"error": "Referee token required"})
                    return
                if path.startswith("/api/v2/control/referee/artifacts/"):
                    tid = path.rsplit("/", 1)[-1]
                    art = state.artifacts.get(tid)
                    if art is None:
                        self._send_json(404, {"error": "Artifact not found"})
                        return
                    if qs.get("lease_id", [""])[0] != art["lease_id"]:
                        self._send_json(409, {"error": "Lease mismatch"})
                        return
                    blob = state.r2_blobs[art["artifact_id"]]
                    if state.tamper_r2_bytes_on_fetch:
                        blob = blob[:-2] + b" }"
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
                    return
                self._send_json(404, {"error": f"Unknown GET {path}"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://{host}:{port}"


class GC2RemoteRefereeAndCanonicalTests(unittest.TestCase):
    """Tests cross-language Python/JS canonical JSON vectors and remote R2 worker->referee contract."""

    def _build_staged_fixture(self, tmp_path: Path, dataset_id: str = "oml_kr_vs_kp", n_samples: int = 120) -> tuple[Path, Path, dict[str, Any]]:
        from amde.arena.gc2.datasets import load_staged_dataset_splits

        repo_root = tmp_path / "repo"
        gc2_docs = repo_root / "docs" / "championship" / "global-v2"
        gc2_docs.mkdir(parents=True, exist_ok=True)
        staging_dir = tmp_path / "staged"

        X, y = make_classification(n_samples=n_samples, n_features=6, n_informative=4, random_state=42)
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
        df["class"] = [int(v) for v in y]
        info = serialize_dataframe_preserving_dtypes(df, staging_dir / dataset_id, name="data")
        manifest = {
            "schema_version": "gc2_dataset_staging_manifest_v1",
            "protocol_version": "2.0.0",
            "datasets": [
                {
                    "dataset_id": dataset_id,
                    "stage": "stage_a_screening",
                    "category": "iid_classification",
                    "task_type": "binary",
                    "target_column": "class",
                    "primary_metric": "roc_auc",
                    "dataset_family_key": "kr-vs-kp",
                    "budget_tier": "medium",
                    "content_sha256": info["content_sha256"],
                }
            ],
        }
        mpath = gc2_docs / "dataset_staging_manifest.json"
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
        splits = load_staged_dataset_splits(dataset_id, staging_dir=staging_dir, manifest_path=mpath, seed=303, verify_hash=True)
        return repo_root, staging_dir, splits

    def test_cross_language_canonical_vectors_and_malformed_rejections(self) -> None:
        doc = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
        vectors = doc["vectors"]
        self.assertGreaterEqual(len(vectors), 8)

        for vec in vectors:
            parsed = json.loads(vec["json_literal"])
            py_str = canonical_ecmascript_json_str(parsed)
            py_sha = canonical_ecmascript_sha256(parsed)
            self.assertEqual(py_str, vec["canonical_json"], msg=vec["name"])
            self.assertEqual(py_sha, vec["sha256"], msg=vec["name"])

        # Explicit demonstration of why plain canonical_json_sha256 diverges from JS on .0 floats & Unicode
        self.assertNotEqual(
            canonical_json_sha256({"v": 1.0, "u": "café 🚀"}),
            canonical_ecmascript_sha256({"v": 1.0, "u": "café 🚀"}),
        )

        # Verify missing vs null remain distinct
        self.assertNotEqual(canonical_ecmascript_sha256({}), canonical_ecmascript_sha256({"score": None}))

        # Reject NaN / Infinity / unsupported bytes cleanly
        with self.assertRaises(ValueError):
            canonical_ecmascript_json_bytes({"bad": float("nan")})
        with self.assertRaises(ValueError):
            canonical_ecmascript_json_bytes({"bad": float("inf")})
        with self.assertRaises(TypeError):
            canonical_ecmascript_json_bytes({"bad": b"raw"})

        # If node is installed, verify live subprocess JS match too
        node_bin = shutil.which("node")
        if node_bin:
            js_code = (
                "const fs=require('fs'),c=require('crypto');"
                "function s(o){if(o===null||typeof o!=='object')return o;if(Array.isArray(o))return o.map(s);"
                "const out={};for(const k of Object.keys(o).sort())out[k]=s(o[k]);return out;}"
                "const arr=JSON.parse(fs.readFileSync(0,'utf8'));"
                "console.log(JSON.stringify(arr.map(x=>c.createHash('sha256').update(Buffer.from(JSON.stringify(s(x)),'utf8')).digest('hex'))));"
            )
            literals = "[" + ",".join(v["json_literal"] for v in vectors) + "]"
            proc = subprocess.run([node_bin, "-e", js_code], input=literals, text=True, capture_output=True, check=True)
            node_hashes = json.loads(proc.stdout)
            for vec, nh in zip(vectors, node_hashes, strict=True):
                self.assertEqual(canonical_ecmascript_sha256(json.loads(vec["json_literal"])), nh)

    def test_end_to_end_two_step_r2_upload_and_remote_referee_scoring_mock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo_root, staging_dir, splits = self._build_staged_fixture(tmp_path)
            img_digest = "sha256:" + "a" * 64
            manifest_dir = repo_root / "docker" / "gc2"
            manifest_dir.mkdir(parents=True, exist_ok=True)
            (manifest_dir / "image_manifest.json").write_text(
                json.dumps(
                    {
                        "images": [
                            {
                                "entrant_id": "flaml_automl",
                                "image_tag": "amde/gc2-flaml_automl:2.0.0",
                                "image_digest": img_digest,
                                "container_smoke_passed": True,
                                "predictive_qualified": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            mock_state = _MockControlPlaneState(worker_token="tok_worker_only", referee_token="tok_referee_oidc")
            task_id = "tsk_r2_remote_1"
            lease_id = "lease_0123456789abcdef"
            mock_state.tasks[task_id] = {
                "task_id": task_id,
                "campaign_id": "cmp_staging_mock",
                "officiality": DataOfficiality.OFFICIAL_SANDBOXED.value,
                "stage": "stage_a_screening",
                "entrant_id": "flaml_automl",
                "dataset_id": "oml_kr_vs_kp",
                "task_type": "binary",
                "primary_metric": "roc_auc",
                "split_kind": "iid",
                "tier": "medium",
                "seed": 303,
                "worker_id": "w_gha_1",
                "lease_id": lease_id,
                "attempt_number": 1,
                "approved_image_digest": img_digest,
                "state": "RUNNING",
            }
            server, base_url = _start_mock_server(mock_state)
            try:
                y_test = splits["y_test"]
                probs = [[0.05, 0.95] if int(v) == 1 else [0.95, 0.05] for v in y_test]
                art = {
                    "task_id": task_id,
                    "campaign_id": "cmp_staging_mock",
                    "officiality": "OFFICIAL_SANDBOXED",
                    "stage": "stage_a_screening",
                    "entrant_id": "flaml_automl",
                    "dataset_id": "oml_kr_vs_kp",
                    "task_type": "binary",
                    "primary_metric": "roc_auc",
                    "seed": 303,
                    "attempt_number": 1,
                    "worker_id": "w_gha_1",
                    "lease_id": lease_id,
                    "execution_kind": "REAL_GVISOR_CONTAINER",
                    "docker_runtime": "runsc",
                    "image_ref": img_digest,
                    "image_digest": img_digest,
                    "y_test_absent_verified": True,
                    "dataset_content_sha256": splits["content_sha256"],
                    "host_wall_time_s": 2.0,
                    "reported_train_time_s": 1.5,
                    "peak_rss_mb": 128.0,
                    "cpu_pct": 50.0,
                    "status": "ok",
                    "y_test_pred": y_test.tolist(),
                    "y_test_proba": probs,
                }
                art["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(art)

                client = FederatedWorkerClient(
                    worker_id="w_gha_1",
                    provider="github_actions",
                    auth_state=ProviderAuthState.AUTHENTICATED,
                    runtime_qualification=RuntimeQualificationState.QUALIFIED_GVISOR_SANDBOXED,
                    official_auth=OfficialExecutionAuth.OFFICIAL_AUTHORIZED,
                    control_plane_url=base_url,
                    control_token="tok_worker_only",
                    allow_insecure_http=True,
                )
                up_resp = client.submit_prediction_artifact(task_id=task_id, attempt_number=1, artifact=art, transport="r2")
                self.assertEqual(up_resp["state"], "EVALUATING")
                self.assertTrue(up_resp["artifact_id"].startswith("r2_"))
                self.assertEqual(mock_state.tasks[task_id]["state"], "EVALUATING")

                # Worker credential must be rejected on referee endpoints
                bad_ref = RemoteRefereeClient(
                    control_plane_url=base_url,
                    referee_token="tok_worker_only",
                    repo_root=repo_root,
                    staging_dir=staging_dir,
                    allow_insecure_http=True,
                )
                with self.assertRaises(WorkerAuthorizationError):
                    bad_ref.claim_next_task(task_id=task_id)

                # Execute real CLI referee-evaluate against remote mock control plane
                env_backup = os.environ.get("GC2_REFEREE_TOKEN")
                os.environ["GC2_REFEREE_TOKEN"] = "tok_referee_oidc"
                try:
                    rc = cli.main(
                        [
                            "referee-evaluate",
                            "--control-plane-url",
                            base_url,
                            "--task-id",
                            task_id,
                            "--repo-root",
                            str(repo_root),
                            "--staging-dir",
                            str(staging_dir),
                            "--referee-id",
                            "gha_referee_test",
                            "--allow-insecure-http",
                        ]
                    )
                finally:
                    if env_backup is None:
                        os.environ.pop("GC2_REFEREE_TOKEN", None)
                    else:
                        os.environ["GC2_REFEREE_TOKEN"] = env_backup

                self.assertEqual(rc, 0)
                self.assertEqual(mock_state.tasks[task_id]["state"], "COMPLETED")
                self.assertGreater(float(mock_state.tasks[task_id]["score"]), 0.99)
                self.assertGreater(float(mock_state.tasks[task_id]["skill_score"]), 0.98)
                self.assertEqual(len(mock_state.results), 1)
                self.assertNotIn("officiality", mock_state.results[0])

                # Replay with same idempotency_key succeeds idempotently (already_recorded=True)
                ref = RemoteRefereeClient(
                    control_plane_url=base_url,
                    referee_token="tok_referee_oidc",
                    repo_root=repo_root,
                    staging_dir=staging_dir,
                    allow_insecure_http=True,
                )
                replay = ref.submit_referee_result(evaluation_result=mock_state.results[0])
                self.assertTrue(replay["already_recorded"])

                # Conflicting score under same idempotency_key -> 409 DuplicateSubmissionError
                conflict = dict(mock_state.results[0])
                conflict["score"] = 0.50
                with self.assertRaises(DuplicateSubmissionError):
                    ref.submit_referee_result(evaluation_result=conflict)
            finally:
                server.shutdown()
                server.server_close()

    def test_large_45k_row_artifact_requires_r2_and_refuses_inline_truncation(self) -> None:
        # 45,000 rows mirrors largest frozen dataset split (009 contract requirement > 32 KiB)
        large_art = {
            "task_id": "tsk_large_45k",
            "campaign_id": "cmp_large",
            "officiality": "OFFICIAL_SANDBOXED",
            "stage": "stage_b_confirmatory",
            "entrant_id": "amde_v7_1_automl",
            "dataset_id": "oml_covertype",
            "seed": 303,
            "attempt_number": 1,
            "worker_id": "w1",
            "lease_id": "lease_abcdef0123456789",
            "execution_kind": "REAL_GVISOR_CONTAINER",
            "docker_runtime": "runsc",
            "image_digest": "sha256:" + "b" * 64,
            "y_test_absent_verified": True,
            "status": "ok",
            "y_test_pred": [0] * 45000,
        }
        art_bytes, art_sha, _, clean_art = build_canonical_prediction_artifact_bytes(large_art)
        self.assertGreater(len(art_bytes), MAX_INLINE_ARTIFACT_BYTES)
        self.assertRegex(art_sha, re.compile(r"^[a-f0-9]{64}$"))

        mock_state = _MockControlPlaneState(worker_token="tok_w", referee_token="tok_r")
        mock_state.tasks["tsk_large_45k"] = {
            "task_id": "tsk_large_45k",
            "campaign_id": "cmp_large",
            "officiality": "OFFICIAL_SANDBOXED",
            "entrant_id": "amde_v7_1_automl",
            "dataset_id": "oml_covertype",
            "seed": 303,
            "worker_id": "w1",
            "lease_id": "lease_abcdef0123456789",
            "attempt_number": 1,
            "state": "RUNNING",
        }
        mock_state.reject_r2_upload = True
        server, base_url = _start_mock_server(mock_state)
        try:
            with self.assertRaises(RemoteTransportError):
                upload_prediction_artifact_remote(
                    control_plane_url=base_url,
                    worker_token="tok_w",
                    worker_id="w1",
                    task_id="tsk_large_45k",
                    attempt_number=1,
                    artifact=clean_art,
                    transport="auto",
                    allow_insecure_http=True,
                )
            mock_state.reject_r2_upload = False
            up = upload_prediction_artifact_remote(
                control_plane_url=base_url,
                worker_token="tok_w",
                worker_id="w1",
                task_id="tsk_large_45k",
                attempt_number=1,
                artifact=clean_art,
                transport="auto",
                allow_insecure_http=True,
            )
            self.assertEqual(up["state"], "EVALUATING")
            self.assertEqual(up["size_bytes"], len(art_bytes))
            self.assertEqual(up["artifact_sha256"], art_sha)
        finally:
            server.shutdown()
            server.server_close()

    def test_referee_fails_closed_on_tamper_wrong_lease_smuggled_score_and_dataset_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo_root, staging_dir, splits = self._build_staged_fixture(tmp_path)
            img_digest = "sha256:" + "c" * 64
            (repo_root / "docker" / "gc2").mkdir(parents=True, exist_ok=True)
            (repo_root / "docker" / "gc2" / "image_manifest.json").write_text(
                json.dumps(
                    {
                        "images": [
                            {
                                "entrant_id": "flaml_automl",
                                "image_tag": "amde/gc2-flaml_automl:2.0.0",
                                "image_digest": img_digest,
                                "container_smoke_passed": True,
                                "predictive_qualified": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            mock_state = _MockControlPlaneState(worker_token="tok_w", referee_token="tok_r")
            server, base_url = _start_mock_server(mock_state)
            ref = RemoteRefereeClient(
                control_plane_url=base_url,
                referee_token="tok_r",
                repo_root=repo_root,
                staging_dir=staging_dir,
                allow_insecure_http=True,
            )
            try:
                y_test = splits["y_test"]
                base_art = {
                    "task_id": "t_sec",
                    "campaign_id": "cmp_sec",
                    "officiality": "OFFICIAL_SANDBOXED",
                    "stage": "stage_a_screening",
                    "entrant_id": "flaml_automl",
                    "dataset_id": "oml_kr_vs_kp",
                    "task_type": "binary",
                    "primary_metric": "roc_auc",
                    "seed": 303,
                    "attempt_number": 1,
                    "worker_id": "w_sec",
                    "lease_id": "lease_1111222233334444",
                    "execution_kind": "REAL_GVISOR_CONTAINER",
                    "docker_runtime": "runsc",
                    "image_digest": img_digest,
                    "y_test_absent_verified": True,
                    "dataset_content_sha256": splits["content_sha256"],
                    "status": "ok",
                    "y_test_pred": y_test.tolist(),
                    "y_test_proba": [[0.1, 0.9]] * len(y_test),
                }

                # 1. Worker upload rejects smuggled score / referee_evaluated
                with self.assertRaises(ValueError):
                    build_canonical_prediction_artifact_bytes({**base_art, "score": 0.999})
                with self.assertRaises(ValueError):
                    build_canonical_prediction_artifact_bytes({**base_art, "referee_evaluated": True})

                # 2. Tampered R2 bytes trigger FAILED / INVALID_ARTIFACT referee verdict (never passes score)
                art_bytes, art_sha, pred_sha, _ = build_canonical_prediction_artifact_bytes(base_art)
                mock_state.tasks["t_sec"] = {
                    "task_id": "t_sec",
                    "campaign_id": "cmp_sec",
                    "officiality": "OFFICIAL_SANDBOXED",
                    "stage": "stage_a_screening",
                    "entrant_id": "flaml_automl",
                    "dataset_id": "oml_kr_vs_kp",
                    "task_type": "binary",
                    "primary_metric": "roc_auc",
                    "seed": 303,
                    "worker_id": "w_sec",
                    "lease_id": "lease_1111222233334444",
                    "attempt_number": 1,
                    "approved_image_digest": img_digest,
                    "artifact_sha256": art_sha,
                    "prediction_artifact_sha256": pred_sha,
                    "size_bytes": len(art_bytes),
                    "state": "EVALUATING",
                }
                mock_state.r2_blobs["r2_t_sec"] = art_bytes
                mock_state.artifacts["t_sec"] = {
                    "artifact_id": "r2_t_sec",
                    "artifact_sha256": art_sha,
                    "prediction_artifact_sha256": pred_sha,
                    "size_bytes": len(art_bytes),
                    "lease_id": "lease_1111222233334444",
                    "attempt_number": 1,
                }
                mock_state.tamper_r2_bytes_on_fetch = True
                tamper_out = ref.run_until_empty(task_id="t_sec")
                self.assertEqual(tamper_out[0]["state"], RunLifecycleState.FAILED.value)
                self.assertIsNone(mock_state.tasks["t_sec"]["score"])
                self.assertEqual(mock_state.results[-1]["error_class"], FailureClass.INVALID_ARTIFACT.value)
                mock_state.tamper_r2_bytes_on_fetch = False

                # 3. Dataset content_sha256 mismatch -> FAILED / LEAKAGE_VIOLATION
                bad_ds_art = {**base_art, "dataset_content_sha256": "0" * 64}
                with self.assertRaises(Exception):
                    ref.validate_and_score_claimed_artifact(
                        task=mock_state.tasks["t_sec"],
                        artifact={**bad_ds_art, "prediction_artifact_sha256": compute_prediction_artifact_sha256(bad_ds_art)},
                        artifact_bytes_sha256=art_sha,
                    )

                # 4. Wrong lease inside artifact -> RemoteArtifactIntegrityError
                wrong_lease_art = {**base_art, "lease_id": "lease_9999999999999999"}
                wrong_lease_art["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(wrong_lease_art)
                with self.assertRaises(RemoteArtifactIntegrityError):
                    ref.validate_and_score_claimed_artifact(
                        task=mock_state.tasks["t_sec"],
                        artifact=wrong_lease_art,
                        artifact_bytes_sha256=art_sha,
                    )

                # 5. Expired claim rejected with 409 DuplicateSubmissionError
                mock_state.tasks["t_sec"]["state"] = "EVALUATING"
                mock_state.tasks["t_sec"].pop("referee_claim_id", None)
                claimed = ref.claim_next_task(task_id="t_sec")
                assert claimed is not None
                scored = ref.validate_and_score_claimed_artifact(
                    task=claimed,
                    artifact={**base_art, "prediction_artifact_sha256": pred_sha},
                    artifact_bytes_sha256=art_sha,
                )
                mock_state.expire_claim = True
                with self.assertRaises(DuplicateSubmissionError):
                    ref.submit_referee_result(evaluation_result=scored)

                # 6. resolve_referee_token rejects GC2_WORKER_TOKEN reuse
                os.environ["GC2_WORKER_TOKEN"] = "same_tok"
                os.environ["GC2_REFEREE_TOKEN"] = "same_tok"
                try:
                    with self.assertRaises(PermissionError):
                        resolve_referee_token()
                finally:
                    os.environ.pop("GC2_WORKER_TOKEN", None)
                    os.environ.pop("GC2_REFEREE_TOKEN", None)
            finally:
                server.shutdown()
                server.server_close()


def _make_fake_httpx_module(
    *,
    status_code: int,
    headers: Mapping[str, str],
    chunks: list[bytes],
    seen_kwargs: list[dict[str, Any]],
) -> types.ModuleType:
    """Build an in-process fake ``httpx`` module to verify client.stream + follow_redirects=False."""
    mod = types.ModuleType("httpx")

    class TimeoutException(Exception):
        pass

    class TransportError(Exception):
        pass

    class RemoteProtocolError(TransportError):
        pass

    class DecodingError(TransportError):
        pass

    class _FakeStreamResp:
        def __init__(self) -> None:
            self.status_code = status_code
            self.headers = dict(headers)
            self.closed = False

        def __enter__(self) -> _FakeStreamResp:
            return self

        def __exit__(self, *args: Any) -> None:
            self.closed = True

        def iter_bytes(self, chunk_size: int = 65536):
            del chunk_size
            for ch in chunks:
                yield ch

        iter_raw = iter_bytes

    class Client:
        def __init__(self, **kwargs: Any) -> None:
            seen_kwargs.append({"init": dict(kwargs)})

        def __enter__(self) -> Client:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def stream(self, method: str, url: str, **kwargs: Any) -> _FakeStreamResp:
            seen_kwargs.append({"stream": (method, url, dict(kwargs))})
            return _FakeStreamResp()

    mod.Client = Client  # type: ignore[attr-defined]
    mod.TimeoutException = TimeoutException  # type: ignore[attr-defined]
    mod.TransportError = TransportError  # type: ignore[attr-defined]
    mod.RemoteProtocolError = RemoteProtocolError  # type: ignore[attr-defined]
    mod.DecodingError = DecodingError  # type: ignore[attr-defined]
    return mod


class GC2RefereeSecurityHardeningTests(unittest.TestCase):
    """Adversarial regression tests for Findings A-G and OIDC session exchange."""

    @staticmethod
    def _build_staged_task_fixture(
        tmp_path: Path,
        *,
        dataset_id: str = "ds_custom_bin",
        stage: str = "stage_a_screening",
        task_type: str = "binary",
        primary_metric: str = "roc_auc",
        category: str = "iid_classification",
    ) -> tuple[Path, Path, dict[str, Any], str]:
        from amde.arena.gc2.datasets import load_staged_dataset_splits

        repo_root = tmp_path / "repo"
        gc2_docs = repo_root / "docs" / "championship" / "global-v2"
        gc2_docs.mkdir(parents=True, exist_ok=True)
        img_dir = repo_root / "docker" / "gc2"
        img_dir.mkdir(parents=True, exist_ok=True)
        staging_dir = tmp_path / "staged"

        if task_type == "regression":
            X, y = make_regression(n_samples=100, n_features=5, noise=0.2, random_state=17)
            df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
            df["target"] = [float(v) for v in y]
            tcol = "target"
        else:
            X, y = make_classification(n_samples=100, n_features=6, n_informative=3, random_state=17)
            df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
            df["class"] = [int(v) for v in y]
            tcol = "class"

        info = serialize_dataframe_preserving_dtypes(df, staging_dir / dataset_id, name="data")
        mpath = gc2_docs / "dataset_staging_manifest.json"
        mpath.write_text(
            json.dumps(
                {
                    "schema_version": "gc2_dataset_staging_manifest_v1",
                    "protocol_version": "2.0.0",
                    "datasets": [
                        {
                            "dataset_id": dataset_id,
                            "stage": stage,
                            "category": category,
                            "task_type": task_type,
                            "target_column": tcol,
                            "primary_metric": primary_metric,
                            "dataset_family_key": dataset_id,
                            "budget_tier": "medium",
                            "content_sha256": info["content_sha256"],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        img_digest = "sha256:" + "d" * 64
        (img_dir / "image_manifest.json").write_text(
            json.dumps(
                {
                    "images": [
                        {
                            "entrant_id": "flaml_automl",
                            "image_tag": "amde/gc2-flaml_automl:2.0.0",
                            "image_digest": img_digest,
                            "container_smoke_passed": True,
                            "predictive_qualified": True,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        splits = load_staged_dataset_splits(dataset_id, staging_dir=staging_dir, manifest_path=mpath, seed=303, verify_hash=True)
        return repo_root, staging_dir, splits, img_digest

    def test_differential_canonical_json_worker_index_mjs_5000_floats_and_edge_cases(self) -> None:
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "Node.js is required to verify live JS Worker parity")

        index_mjs = (ROOT / "infra" / "cloudflare-gc2" / "src" / "index.mjs").read_text(encoding="utf-8")
        m = re.search(r"function canonicalSort\(obj\)\s*\{.*?\n\}", index_mjs, flags=re.DOTALL)
        self.assertIsNotNone(m, "Failed to locate canonicalSort in index.mjs")
        canonical_sort_fn = m.group(0)

        js_driver = (
            canonical_sort_fn
            + "\nconst fs = require('fs'), c = require('crypto');\n"
            + "const lines = fs.readFileSync(0, 'utf8').split('\\n').filter(Boolean);\n"
            + "for (const line of lines) {\n"
            + "  const s = JSON.stringify(canonicalSort(JSON.parse(line)));\n"
            + "  const h = c.createHash('sha256').update(Buffer.from(s, 'utf8')).digest('hex');\n"
            + "  process.stdout.write(JSON.stringify({s, h}) + '\\n');\n"
            + "}\n"
        )

        # 1. Non-string keys, duplicate key coercion, unsafe integers, non-finite rejection
        for bad_map in ({1: "a", "1": "b"}, {1: "a"}, {True: "t"}, {None: "n"}):
            with self.assertRaises(TypeError):
                canonical_ecmascript_json_bytes(bad_map)
        for bad_int in (2**53, 2**53 + 1, -(2**53), -(2**53 + 1)):
            with self.assertRaises(ValueError):
                canonical_ecmascript_json_bytes({"big": bad_int})
        for bad_f in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                canonical_ecmascript_json_bytes({"f": bad_f})

        # Safe integer boundaries and caller Decimal context isolation (prec=6 and prec=1)
        self.assertEqual(canonical_ecmascript_json_str({"max": 2**53 - 1, "min": -(2**53 - 1)}), '{"max":9007199254740991,"min":-9007199254740991}')
        orig_prec = decimal.getcontext().prec
        try:
            for low_prec in (1, 6, 12):
                decimal.getcontext().prec = low_prec
                self.assertEqual(canonical_ecmascript_json_str({"x": 1.2345678901234567}), '{"x":1.2345678901234567}')
        finally:
            decimal.getcontext().prec = orig_prec

        # Lone surrogates serialize byte-for-byte identically to ES2019 JSON.stringify without UnicodeEncodeError
        surrogate_val = {chr(0xD800): 1, chr(0xDFFF): 2, "a": 3, "🚀": 4, "v": "\ud800x\udfff"}
        py_surr_bytes = canonical_ecmascript_json_bytes(surrogate_val)
        proc_surr = subprocess.run(
            [str(node_bin), "-e", js_driver],
            input=py_surr_bytes.decode("utf-8") + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
        js_surr = json.loads(proc_surr.stdout.strip())
        self.assertEqual(py_surr_bytes.decode("utf-8"), js_surr["s"])
        self.assertEqual(raw_bytes_sha256(py_surr_bytes), js_surr["h"])

        # 2. 250 deterministic random nested objects with array-index keys, unicode, and edge floats
        import random

        rng = random.Random(20261217)

        def gen_val(depth: int = 0) -> Any:
            if depth >= 3:
                return rng.choice(
                    [
                        None,
                        True,
                        False,
                        0,
                        -0.0,
                        1.0,
                        rng.uniform(-1e22, 1e22),
                        rng.uniform(-1e-8, 1e-5),
                        "hi 🚀",
                        "\x01\n\"",
                        rng.randint(-(2**53 - 1), 2**53 - 1),
                    ]
                )
            kind = rng.choice(["dict", "list", "scalar"])
            if kind == "dict":
                keys = rng.sample(
                    ["a", "b", "0", "1", "2", "10", "4294967294", "4294967295", "", "🚀", "\uffff", "-1", "01", "x_y"],
                    k=rng.randint(0, 6),
                )
                return {k: gen_val(depth + 1) for k in keys}
            if kind == "list":
                return [gen_val(depth + 1) for _ in range(rng.randint(0, 5))]
            return gen_val(3)

        rand_vals = [gen_val() for _ in range(250)]
        rand_inp = "\n".join(json.dumps(v, ensure_ascii=True) for v in rand_vals) + "\n"
        res_rand = subprocess.run([str(node_bin), "-e", js_driver], input=rand_inp, text=True, capture_output=True, check=True)
        node_rand = [json.loads(line) for line in res_rand.stdout.split("\n") if line]
        for idx, (val, nr) in enumerate(zip(rand_vals, node_rand, strict=True)):
            self.assertEqual(canonical_ecmascript_json_str(val), nr["s"], msg=f"random vector {idx}")
            self.assertEqual(canonical_ecmascript_sha256(val), nr["h"], msg=f"random hash {idx}")

        # 3. >5,000 IEEE-754 float64 edge & random bit patterns vs Node.js JSON.stringify
        float_vals: list[float] = [
            0.0, -0.0, 1.0, -1.0, 1e-6, 1e-7, 9.999999999999999e-7, 1e20, 1e21,
            5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, 0.1 + 0.2,
        ]
        for exp in range(-323, 309):
            for mant in (1.0, 1.5, 9.999999999999998):
                fv = float(f"{mant}e{exp}")
                if np.isfinite(fv):
                    float_vals.extend([fv, -fv])
        bit_rng = random.Random(42)
        while len(float_vals) < 5300:
            raw_bits = bit_rng.getrandbits(64)
            fv = struct.unpack("!d", struct.pack("!Q", raw_bits))[0]
            if np.isfinite(fv):
                float_vals.append(fv)

        float_inp = "\n".join(json.dumps(v, ensure_ascii=True) for v in float_vals) + "\n"
        res_f = subprocess.run([str(node_bin), "-e", js_driver], input=float_inp, text=True, capture_output=True, check=True)
        node_floats = [json.loads(line) for line in res_f.stdout.split("\n") if line]
        for idx, (fv, nr) in enumerate(zip(float_vals, node_floats, strict=True)):
            # Preserve negative-zero equality (JSON.dumps(-0.0) in Python is "-0.0" -> JS JSON.parse("-0.0") is -0 -> JSON.stringify is "0")
            self.assertEqual(canonical_ecmascript_json_str(fv), nr["s"], msg=f"float index {idx}: {fv!r}")

    def test_authoritative_task_type_metric_and_manifest_conflict_blocks_hijack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            repo_root, staging_dir, splits, img_digest = self._build_staged_task_fixture(
                tp, dataset_id="ds_bin_auth", task_type="binary", primary_metric="roc_auc"
            )
            y_test = splits["y_test"]
            task_bin = {
                "task_id": "t_auth",
                "campaign_id": "cmp_auth",
                "officiality": "OFFICIAL_SANDBOXED",
                "stage": "stage_a_screening",
                "entrant_id": "flaml_automl",
                "dataset_id": "ds_bin_auth",
                "task_type": "binary",
                "primary_metric": "roc_auc",
                "seed": 303,
                "worker_id": "w1",
                "lease_id": "lease_aaaa1111bbbb2222",
                "attempt_number": 1,
                "approved_image_digest": img_digest,
                "artifact_sha256": "a" * 64,
                "prediction_artifact_sha256": "b" * 64,
                "size_bytes": 100,
                "referee_claim_id": "claim_1",
            }
            base_art = {
                "task_id": "t_auth",
                "campaign_id": "cmp_auth",
                "officiality": "OFFICIAL_SANDBOXED",
                "stage": "stage_a_screening",
                "entrant_id": "flaml_automl",
                "dataset_id": "ds_bin_auth",
                "task_type": "binary",
                "primary_metric": "roc_auc",
                "seed": 303,
                "attempt_number": 1,
                "worker_id": "w1",
                "lease_id": "lease_aaaa1111bbbb2222",
                "execution_kind": "REAL_GVISOR_CONTAINER",
                "docker_runtime": "runsc",
                "image_digest": img_digest,
                "y_test_absent_verified": True,
                "dataset_content_sha256": splits["content_sha256"],
                "status": "ok",
                "y_test_pred": [int(v) for v in y_test],
                "y_test_proba": None,
            }

            # Case 1: Worker changes binary/roc_auc to regression/norm_rmse_skill with missing y_test_proba
            # Case 2: Worker changes roc_auc to accuracy or binary metric mismatch
            for bad_mut in (
                {"task_type": "regression", "primary_metric": "norm_rmse_skill"},
                {"primary_metric": "accuracy"},
                {"primary_metric": "norm_rmse_skill"},
            ):
                art = {**base_art, **bad_mut}
                art["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(art)
                raw = canonical_ecmascript_json_bytes(art)
                t_case = {
                    **task_bin,
                    "artifact_sha256": raw_bytes_sha256(raw),
                    "prediction_artifact_sha256": art["prediction_artifact_sha256"],
                    "size_bytes": len(raw),
                }
                submitted: list[dict[str, Any]] = []

                def _http(m: str, url: str, *, headers: Any, json_body: Any = None, raw_bytes: Any = None, timeout_s: float = 30.0):
                    del m, headers, raw_bytes, timeout_s
                    if "/referee/artifacts/" in url:
                        return 200, raw, {}
                    submitted.append(dict(json_body))
                    return 200, b'{"accepted":true}', {}

                client = RemoteRefereeClient(
                    control_plane_url="https://control.example",
                    referee_token="ref_tok",
                    repo_root=repo_root,
                    staging_dir=staging_dir,
                    http_fn=_http,
                )
                client.evaluate_claimed_task(task=t_case)
                self.assertEqual(submitted[0]["state"], RunLifecycleState.FAILED.value)
                self.assertIsNone(submitted[0]["score"])
                self.assertEqual(submitted[0]["error_class"], FailureClass.INVALID_ARTIFACT.value)

            # Case 3: Regression task spoofed to classification fails closed cleanly
            repo_reg, stg_reg, splits_reg, reg_digest = self._build_staged_task_fixture(
                tp / "reg",
                dataset_id="ds_reg_auth",
                task_type="regression",
                primary_metric="norm_rmse_skill",
                category="iid_regression",
            )
            art_reg_spoof = {
                **base_art,
                "dataset_id": "ds_reg_auth",
                "image_digest": reg_digest,
                "dataset_content_sha256": splits_reg["content_sha256"],
                "task_type": "binary",
                "primary_metric": "accuracy",
                "y_test_pred": [0] * len(splits_reg["y_test"]),
            }
            art_reg_spoof["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(art_reg_spoof)
            raw_reg = canonical_ecmascript_json_bytes(art_reg_spoof)
            t_reg = {
                **task_bin,
                "dataset_id": "ds_reg_auth",
                "task_type": "regression",
                "primary_metric": "norm_rmse_skill",
                "approved_image_digest": reg_digest,
                "artifact_sha256": raw_bytes_sha256(raw_reg),
                "prediction_artifact_sha256": art_reg_spoof["prediction_artifact_sha256"],
                "size_bytes": len(raw_reg),
            }
            sub_reg: list[dict[str, Any]] = []
            cli_reg = RemoteRefereeClient(
                control_plane_url="https://control.example",
                referee_token="ref_tok",
                repo_root=repo_reg,
                staging_dir=stg_reg,
                http_fn=lambda m, u, *, headers, json_body=None, raw_bytes=None, timeout_s=30.0: (
                    (200, raw_reg, {})
                    if "/referee/artifacts/" in u
                    else (sub_reg.append(dict(json_body)) or (200, b'{"accepted":true}', {}))
                ),
            )
            cli_reg.evaluate_claimed_task(task=t_reg)
            self.assertEqual(sub_reg[0]["state"], RunLifecycleState.FAILED.value)
            self.assertEqual(sub_reg[0]["error_class"], FailureClass.INVALID_ARTIFACT.value)

            # Case 4: Direct referee_score_prediction_artifact rejects conflicting authoritative args & injected scores
            with self.assertRaises(PermissionError):
                referee_score_prediction_artifact(
                    {**base_art, "score": 0.99, "prediction_artifact_sha256": "0" * 64},
                    y_test=y_test,
                    y_train=splits["y_train"],
                    repo_root=repo_root,
                )
            with self.assertRaises(ValueError):
                referee_score_prediction_artifact(
                    {**base_art, "prediction_artifact_sha256": compute_prediction_artifact_sha256(base_art)},
                    y_test=y_test,
                    y_train=splits["y_train"],
                    repo_root=repo_root,
                    expected_primary_metric="accuracy",
                )

            # Case 5: Conflicting GC2_CURATED_CATALOG vs dataset_staging_manifest.json fails closed as LEAKAGE_VIOLATION
            repo_cat, stg_cat, splits_cat, cat_digest = self._build_staged_task_fixture(
                tp / "cat_conflict",
                dataset_id="oml_kr_vs_kp",
                stage="stage_b_confirmatory",  # conflicts with GC2_CURATED_CATALOG stage_a_screening!
                task_type="binary",
                primary_metric="roc_auc",
            ) if False else (None, None, None, None)
            del repo_cat, stg_cat, splits_cat, cat_digest
            from amde.arena.gc2.datasets import load_staged_dataset_splits

            conflict_manifest = repo_root / "docs" / "championship" / "global-v2" / "dataset_staging_manifest.json"
            m_doc = json.loads(conflict_manifest.read_text(encoding="utf-8"))
            shutil.copytree(staging_dir / "ds_bin_auth", staging_dir / "oml_kr_vs_kp")
            m_doc["datasets"].append(
                {
                    **m_doc["datasets"][0],
                    "dataset_id": "oml_kr_vs_kp",
                    "stage": "stage_b_confirmatory",
                }
            )
            conflict_manifest.write_text(json.dumps(m_doc), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_staged_dataset_splits("oml_kr_vs_kp", staging_dir=staging_dir, manifest_path=conflict_manifest, seed=303, verify_hash=True)

            art_cat = {
                **base_art,
                "dataset_id": "oml_kr_vs_kp",
                "stage": "stage_b_confirmatory",
                "y_test_proba": [[0.1, 0.9]] * len(y_test),
            }
            art_cat["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(art_cat)
            raw_cat = canonical_ecmascript_json_bytes(art_cat)
            sub_cat: list[dict[str, Any]] = []
            cli_cat = RemoteRefereeClient(
                control_plane_url="https://control.example",
                referee_token="ref_tok",
                repo_root=repo_root,
                staging_dir=staging_dir,
                http_fn=lambda m, u, *, headers, json_body=None, raw_bytes=None, timeout_s=30.0: (
                    (200, raw_cat, {})
                    if "/referee/artifacts/" in u
                    else (sub_cat.append(dict(json_body)) or (200, b'{"accepted":true}', {}))
                ),
            )
            cli_cat.evaluate_claimed_task(
                task={
                    **task_bin,
                    "dataset_id": "oml_kr_vs_kp",
                    "stage": "stage_b_confirmatory",
                    "artifact_sha256": raw_bytes_sha256(raw_cat),
                    "prediction_artifact_sha256": art_cat["prediction_artifact_sha256"],
                    "size_bytes": len(raw_cat),
                }
            )
            self.assertEqual(sub_cat[0]["state"], RunLifecycleState.FAILED.value)
            self.assertEqual(sub_cat[0]["error_class"], FailureClass.LEAKAGE_VIOLATION.value)

    def test_upload_url_security_presigned_r2_policy_and_zero_credential_leaks(self) -> None:
        art = {
            "task_id": "t_up1",
            "campaign_id": "c1",
            "officiality": "OFFICIAL_SANDBOXED",
            "stage": "stage_a_screening",
            "entrant_id": "flaml_automl",
            "dataset_id": "ds1",
            "task_type": "binary",
            "primary_metric": "roc_auc",
            "seed": 1,
            "attempt_number": 2,
            "worker_id": "w1",
            "lease_id": "lease_1234567890abcdef",
            "execution_kind": "REAL_GVISOR_CONTAINER",
            "docker_runtime": "runsc",
            "image_digest": "sha256:" + "a" * 64,
            "y_test_absent_verified": True,
            "status": "ok",
            "y_test_pred": [0, 1] * 12000,
        }
        worker_secret = "SECRET_WORKER_JWT_999"

        # 1. Default HTTPS requirement rejects http://, userinfo, and fragments
        for bad_cp in (
            "http://control.example",
            "http://127.0.0.1:8787",
            "https://user:pass@control.example",
            "https://control.example#frag",
        ):
            with self.assertRaises((PermissionError, ValueError)):
                upload_prediction_artifact_remote(
                    control_plane_url=bad_cp,
                    worker_token=worker_secret,
                    worker_id="w1",
                    task_id="t_up1",
                    attempt_number=2,
                    artifact=art,
                )

        # 2. Untrusted upload_url destinations rejected BEFORE transmitting PUT / worker Bearer token
        for hostile_url in (
            "https://evil-attacker.example.com/t_up1/2?X-Amz-Signature=x&X-Amz-Expires=60",
            "http://control.example/api/v2/control/tasks/artifact/up1",
            "https://user:pw@r2.allowed.example/t_up1/2?X-Amz-Signature=x&X-Amz-Expires=60",
            "https://r2.allowed.example/t_up1/2?X-Amz-Signature=x&X-Amz-Expires=60#frag",
            "https://r2.allowed.example/wrong_task/99?X-Amz-Signature=x&X-Amz-Expires=60",
            "https://r2.allowed.example/t_up1/2",  # missing presigned query params
        ):
            put_calls: list[tuple[str, str]] = []

            def _mock_hostile(m: str, u: str, *, headers: Any, json_body: Any = None, raw_bytes: Any = None, timeout_s: float = 30.0):
                del json_body, raw_bytes, timeout_s
                if m == "POST":
                    return 202, json.dumps({"upload_id": "up_bad", "upload_url": hostile_url}).encode(), {}
                put_calls.append((u, headers.get("Authorization", "")))
                return 200, b"{}", {}

            with self.assertRaises((PermissionError, RemoteArtifactIntegrityError)) as ctx:
                upload_prediction_artifact_remote(
                    control_plane_url="https://control.example",
                    worker_token=worker_secret,
                    worker_id="w1",
                    task_id="t_up1",
                    attempt_number=2,
                    artifact=art,
                    http_fn=_mock_hostile,
                    allowed_r2_hosts=("r2.allowed.example",),
                )
            self.assertEqual(put_calls, [], msg=f"Hostile URL received PUT: {hostile_url}")
            self.assertNotIn("X-Amz-Signature", str(ctx.exception))
            self.assertNotIn(worker_secret, str(ctx.exception))

        # 3. Trusted cross-origin presigned R2 URL: strips Bearer Authorization and unsafe headers, signs commit
        r2_seen: list[tuple[str, str, dict[str, str]]] = []
        art_bytes, art_sha, _, _ = build_canonical_prediction_artifact_bytes(art)

        def _mock_presigned(m: str, u: str, *, headers: Any, json_body: Any = None, raw_bytes: Any = None, timeout_s: float = 30.0):
            del json_body, raw_bytes, timeout_s
            r2_seen.append((m, u, dict(headers)))
            if u.endswith("/api/v2/control/tasks/artifact"):
                return (
                    202,
                    json.dumps(
                        {
                            "upload_id": "up_r2_1",
                            "object_key": "gc2/t_up1/a2/up_r2_1.json",
                            "upload_url": "https://r2.allowed.example/bucket/gc2/t_up1/a2/up_r2_1.json?X-Amz-Signature=deadbeef&X-Amz-Expires=120",
                            "upload_headers": {
                                "Authorization": "Bearer ATTACKER_OVERRIDE",
                                "Cookie": "session=bad",
                                "x-amz-content-sha256": art_sha,
                            },
                        }
                    ).encode(),
                    {},
                )
            if "r2.allowed.example" in u:
                return 200, b"", {}
            if u.endswith("/api/v2/control/tasks/artifact/commit"):
                return 202, json.dumps({"accepted": True, "state": "EVALUATING", "artifact_sha256": art_sha, "size_bytes": len(art_bytes)}).encode(), {}
            raise AssertionError(u)

        up_ok = upload_prediction_artifact_remote(
            control_plane_url="https://control.example",
            worker_token=worker_secret,
            worker_id="w1",
            task_id="t_up1",
            attempt_number=2,
            artifact=art,
            http_fn=_mock_presigned,
            allowed_r2_hosts=("r2.allowed.example",),
        )
        self.assertEqual(up_ok["state"], "EVALUATING")
        put_req = [item for item in r2_seen if item[0] == "PUT"]
        self.assertEqual(len(put_req), 1)
        self.assertNotIn("Authorization", put_req[0][2])
        self.assertNotIn("Cookie", put_req[0][2])
        self.assertEqual(put_req[0][2].get("x-amz-content-sha256"), art_sha)

    def test_redirects_301_302_303_307_308_rejected_without_forwarding_credentials_urllib_and_httpx(self) -> None:
        target_hits: list[tuple[str, str | None]] = []
        redirect_code_box = [302]

        class _TargetHandler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                del a

            def do_GET(self) -> None:  # noqa: N802
                target_hits.append(("GET", self.headers.get("Authorization")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def do_PUT(self) -> None:  # noqa: N802
                target_hits.append(("PUT", self.headers.get("Authorization")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

        class _BounceHandler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                del a

            def _bounce(self) -> None:
                self.send_response(redirect_code_box[0])
                self.send_header("Location", f"http://127.0.0.1:{target_port}/steal")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                self._bounce()

            def do_PUT(self) -> None:  # noqa: N802
                self._bounce()

        target_srv = ThreadingHTTPServer(("127.0.0.1", 0), _TargetHandler)
        target_port = target_srv.server_address[1]
        bounce_srv = ThreadingHTTPServer(("127.0.0.1", 0), _BounceHandler)
        bounce_port = bounce_srv.server_address[1]
        threading.Thread(target=target_srv.serve_forever, daemon=True).start()
        threading.Thread(target=bounce_srv.serve_forever, daemon=True).start()

        try:
            for code in (301, 302, 303, 307, 308):
                redirect_code_box[0] = code
                for method in ("GET", "PUT"):
                    with self.assertRaises(PermissionError):
                        _http_call(
                            method,
                            f"http://127.0.0.1:{bounce_port}/obj",
                            headers={"Authorization": "Bearer TOP_SECRET_CRED"},
                            raw_bytes=(b"{}" if method == "PUT" else None),
                            allow_insecure_http=True,
                        )
            self.assertEqual(target_hits, [])

            # Also test RemoteRefereeClient fails closed (does NOT mask redirect as valid empty result)
            redirect_code_box[0] = 302
            with tempfile.TemporaryDirectory() as tmp:
                cli = RemoteRefereeClient(
                    control_plane_url=f"http://127.0.0.1:{bounce_port}",
                    referee_token="ref_secret_tok",
                    repo_root=Path(tmp),
                    allow_insecure_http=True,
                )
                with self.assertRaises(PermissionError):
                    cli.fetch_prediction_artifact(
                        task={
                            "task_id": "t1",
                            "officiality": "DEMO_NON_OFFICIAL",
                            "attempt_number": 1,
                            "lease_id": "lease_0123456789abcdef",
                        }
                    )
            self.assertEqual(target_hits, [])

            # Exercise httpx path with fake httpx module verifying follow_redirects=False
            seen: list[dict[str, Any]] = []
            fake_httpx = _make_fake_httpx_module(
                status_code=307,
                headers={"Location": "https://evil.example/leak"},
                chunks=[b""],
                seen_kwargs=seen,
            )
            with patch.dict(sys.modules, {"httpx": fake_httpx}):
                with self.assertRaises(PermissionError):
                    _http_call(
                        "GET",
                        "https://control.example/art",
                        headers={"Authorization": "Bearer REF_SECRET"},
                    )
            self.assertEqual(seen[0]["init"].get("follow_redirects"), False)
        finally:
            target_srv.shutdown()
            target_srv.server_close()
            bounce_srv.shutdown()
            bounce_srv.server_close()

    def test_bounded_http_response_streaming_limits_truncation_and_secret_scrubbing(self) -> None:
        # 1. Local HTTP streaming tests for urllib backend
        mode_box: dict[str, Any] = {"mode": "exact", "limit": 128}
        read_bytes_counter = [0]

        class _StreamHandler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                del a

            def do_GET(self) -> None:  # noqa: N802
                m = mode_box["mode"]
                lim = mode_box["limit"]
                if m == "exact":
                    body = b"{" + b'"a":"' + b"x" * (lim - 8) + b'"}'
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif m == "declared_plus_one":
                    self.send_response(200)
                    self.send_header("Content-Length", str(lim + 1))
                    self.end_headers()
                    self.wfile.write(b"x" * (lim + 1))
                elif m == "chunked_overflow":
                    self.send_response(200)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    chunk = b"y" * 2048
                    for _ in range(8):
                        try:
                            self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                            self.wfile.flush()
                            read_bytes_counter[0] += len(chunk)
                        except OSError:
                            break
                    try:
                        self.wfile.write(b"0\r\n\r\n")
                    except OSError:
                        pass
                elif m == "truncated":
                    self.send_response(200)
                    self.send_header("Content-Length", "100")
                    self.end_headers()
                    self.wfile.write(b'{"partial":true}')
                elif m == "misleading_cl":
                    # HTTP/1.1 Content-Length: 10 limits wire read to 10 bytes even if server tries to send more;
                    # verify fetch_prediction_artifact rejects mismatch against claimed size_bytes.
                    self.send_response(200)
                    self.send_header("Content-Length", "10")
                    self.end_headers()
                    self.wfile.write(b'{"a":"1"} ')
                elif m == "empty":
                    self.send_response(200)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                elif m == "malformed_json":
                    self.send_response(200)
                    self.send_header("Content-Length", "5")
                    self.end_headers()
                    self.wfile.write(b"{bad!")

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _StreamHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{port}/test"
            mode_box["mode"] = "exact"
            st, data, _ = _http_call("GET", url, headers={}, max_response_bytes=128, allow_insecure_http=True)
            self.assertEqual(st, 200)
            self.assertEqual(len(data), 128)

            mode_box["mode"] = "declared_plus_one"
            with self.assertRaises(RemoteArtifactIntegrityError):
                _http_call("GET", url, headers={}, max_response_bytes=128, allow_insecure_http=True)

            mode_box["mode"] = "chunked_overflow"
            with self.assertRaises(RemoteArtifactIntegrityError):
                _http_call("GET", url, headers={}, max_response_bytes=128, allow_insecure_http=True)

            mode_box["mode"] = "truncated"
            with self.assertRaises(RemoteArtifactIntegrityError):
                _http_call("GET", url, headers={}, max_response_bytes=128, allow_insecure_http=True)

            mode_box["mode"] = "misleading_cl"
            with tempfile.TemporaryDirectory() as tmp_cl:
                cli_cl = RemoteRefereeClient(
                    control_plane_url=f"http://127.0.0.1:{port}",
                    referee_token="REF_SUPER_SECRET",
                    repo_root=Path(tmp_cl),
                    allow_insecure_http=True,
                )
                with self.assertRaises(RemoteArtifactIntegrityError):
                    cli_cl.fetch_prediction_artifact(
                        task={
                            "task_id": "t1",
                            "officiality": "DEMO_NON_OFFICIAL",
                            "attempt_number": 1,
                            "lease_id": "lease_1234567890abcdef",
                            "size_bytes": 120,
                        }
                    )

            with tempfile.TemporaryDirectory() as tmp:
                cli = RemoteRefereeClient(
                    control_plane_url=f"http://127.0.0.1:{port}",
                    referee_token="REF_SUPER_SECRET",
                    repo_root=Path(tmp),
                    allow_insecure_http=True,
                )
                task_meta = {
                    "task_id": "t1",
                    "officiality": "DEMO_NON_OFFICIAL",
                    "attempt_number": 1,
                    "lease_id": "lease_1234567890abcdef",
                }
                mode_box["mode"] = "empty"
                with self.assertRaises(RemoteArtifactIntegrityError):
                    cli.fetch_prediction_artifact(task=task_meta)
                mode_box["mode"] = "malformed_json"
                with self.assertRaises(RemoteArtifactIntegrityError):
                    cli.fetch_prediction_artifact(task=task_meta)

            # 2. Verify httpx streaming branch bounds memory and handles timeout without leaking query/auth
            seen_overflow: list[dict[str, Any]] = []
            fake_httpx_big = _make_fake_httpx_module(
                status_code=200,
                headers={},
                chunks=[b"a" * 64, b"b" * 65],
                seen_kwargs=seen_overflow,
            )
            with patch.dict(sys.modules, {"httpx": fake_httpx_big}):
                with self.assertRaises(RemoteArtifactIntegrityError):
                    _http_call(
                        "GET",
                        "https://cp.example/blob?X-Amz-Signature=secret_sig",
                        headers={"Authorization": "Bearer TOP_SECRET"},
                        max_response_bytes=128,
                    )

            seen_timeout: list[dict[str, Any]] = []
            fake_httpx_to = _make_fake_httpx_module(status_code=200, headers={}, chunks=[], seen_kwargs=seen_timeout)

            class _TimeoutClient(fake_httpx_to.Client):  # type: ignore[misc]
                def stream(self, method: str, url: str, **kwargs: Any) -> Any:
                    del method, url, kwargs
                    raise fake_httpx_to.TimeoutException("timed out contacting https://cp.example/blob?X-Amz-Signature=sig123 Bearer TOP_SECRET")  # type: ignore[attr-defined]

            fake_httpx_to.Client = _TimeoutClient  # type: ignore[attr-defined]
            with patch.dict(sys.modules, {"httpx": fake_httpx_to}):
                with self.assertRaises(RemoteTransportError) as t_ctx:
                    _http_call(
                        "GET",
                        "https://cp.example/blob?X-Amz-Signature=sig123",
                        headers={"Authorization": "Bearer TOP_SECRET"},
                    )
            self.assertNotIn("sig123", str(t_ctx.exception))
            self.assertNotIn("TOP_SECRET", str(t_ctx.exception))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_mandatory_claim_digests_full_binding_and_no_zero_digest_fabrication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            repo_root, staging_dir, splits, img_digest = self._build_staged_task_fixture(
                tp, dataset_id="ds_bind", task_type="binary", primary_metric="roc_auc"
            )
            art_base = {
                "task_id": "t_bind",
                "campaign_id": "cmp_real",
                "officiality": "OFFICIAL_SANDBOXED",
                "stage": "stage_a_screening",
                "entrant_id": "flaml_automl",
                "dataset_id": "ds_bind",
                "task_type": "binary",
                "primary_metric": "roc_auc",
                "seed": 303,
                "attempt_number": 1,
                "worker_id": "w_real",
                "lease_id": "lease_aaaa1111bbbb2222",
                "execution_kind": "REAL_GVISOR_CONTAINER",
                "docker_runtime": "runsc",
                "image_digest": img_digest,
                "y_test_absent_verified": True,
                "dataset_content_sha256": splits["content_sha256"],
                "status": "ok",
                "y_test_pred": [int(v) for v in splits["y_test"]],
                "y_test_proba": [[0.1, 0.9]] * len(splits["y_test"]),
            }
            art_bytes, art_sha, pred_sha, clean_art = build_canonical_prediction_artifact_bytes(art_base)
            valid_task = {
                "task_id": "t_bind",
                "campaign_id": "cmp_real",
                "officiality": "OFFICIAL_SANDBOXED",
                "stage": "stage_a_screening",
                "entrant_id": "flaml_automl",
                "dataset_id": "ds_bind",
                "task_type": "binary",
                "primary_metric": "roc_auc",
                "seed": 303,
                "worker_id": "w_real",
                "lease_id": "lease_aaaa1111bbbb2222",
                "attempt_number": 1,
                "approved_image_digest": img_digest,
                "artifact_sha256": art_sha,
                "prediction_artifact_sha256": pred_sha,
                "size_bytes": len(art_bytes),
                "referee_claim_id": "claim_bind",
            }

            # 1. claim_next_task rejects claims omitting prediction_artifact_sha256, artifact_sha256, size_bytes, stage, task_type, primary_metric
            for omit_key in ("prediction_artifact_sha256", "artifact_sha256", "size_bytes", "stage", "task_type", "primary_metric"):
                bad_claim = dict(valid_task)
                bad_claim.pop(omit_key)
                cli = RemoteRefereeClient(
                    control_plane_url="https://cp.example",
                    referee_token="ref_tok",
                    repo_root=repo_root,
                    staging_dir=staging_dir,
                    http_fn=lambda m, u, *, headers, json_body=None, raw_bytes=None, timeout_s=30.0, bc=bad_claim: (
                        200,
                        json.dumps({"task": bc}).encode(),
                        {},
                    ),
                )
                with self.assertRaises(RemoteArtifactIntegrityError, msg=f"Allowed claim missing {omit_key}"):
                    cli.claim_next_task()

            # 2. _build_fail_closed_result refuses missing prediction_artifact_sha256 (never fabricates "0"*64)
            cli_base = RemoteRefereeClient(
                control_plane_url="https://cp.example",
                referee_token="ref_tok",
                repo_root=repo_root,
                staging_dir=staging_dir,
            )
            with self.assertRaises(RemoteArtifactIntegrityError):
                cli_base._build_fail_closed_result(
                    task=valid_task,
                    error_class=FailureClass.INVALID_ARTIFACT.value,
                    error_summary="bad",
                    artifact_sha256=None,
                    prediction_artifact_sha256=None,
                    leakage_audit_passed=True,
                )

            # 3. Missing dataset_content_sha256 in OFFICIAL_SANDBOXED fails closed as LEAKAGE_VIOLATION
            no_ds_art = dict(art_base)
            no_ds_art.pop("dataset_content_sha256")
            no_ds_art["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(no_ds_art)
            task_no_ds = {**valid_task, "prediction_artifact_sha256": no_ds_art["prediction_artifact_sha256"]}
            with self.assertRaises(RemoteLeakageViolationError):
                cli_base.validate_and_score_claimed_artifact(
                    task=task_no_ds,
                    artifact=no_ds_art,
                    artifact_bytes_sha256=art_sha,
                )

            # 4. Mismatched campaign_id, stage, officiality, worker_id, attempt_number, image_digest fail closed
            for mut in (
                {"campaign_id": "cmp_WRONG"},
                {"stage": "stage_b_confirmatory"},
                {"officiality": "DEMO_NON_OFFICIAL"},
                {"worker_id": "w_WRONG"},
                {"attempt_number": 99},
                {"image_digest": "sha256:" + "f" * 64},
            ):
                bad_art = {**art_base, **mut}
                bad_art["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(bad_art)
                task_for_mut = {**valid_task, "prediction_artifact_sha256": bad_art["prediction_artifact_sha256"]}
                with self.assertRaises(RemoteArtifactIntegrityError, msg=f"Mutation not rejected: {mut}"):
                    cli_base.validate_and_score_claimed_artifact(
                        task=task_for_mut,
                        artifact=bad_art,
                        artifact_bytes_sha256=art_sha,
                    )

            # Sanity check: valid clean_art passes full validation
            scored = cli_base.validate_and_score_claimed_artifact(
                task=valid_task,
                artifact=clean_art,
                artifact_bytes_sha256=art_sha,
            )
            self.assertEqual(scored["state"], RunLifecycleState.COMPLETED.value)

    def test_oidc_session_exchange_and_token_whitespace_isolation(self) -> None:
        # Whitespace, empty, and worker/admin tokens rejected cleanly
        os.environ["GC2_WORKER_TOKEN"] = "w_secret"
        os.environ["GC2_ADMIN_TOKEN"] = "a_secret"
        try:
            for bad in ("", "   ", "\tw_secret\n", "a_secret"):
                os.environ["GC2_REFEREE_TOKEN"] = bad
                with self.assertRaises(PermissionError):
                    resolve_referee_token()
            os.environ["GC2_REFEREE_TOKEN"] = "  scoped_ref_ok  "
            self.assertEqual(resolve_referee_token(), "scoped_ref_ok")
        finally:
            os.environ.pop("GC2_WORKER_TOKEN", None)
            os.environ.pop("GC2_ADMIN_TOKEN", None)
            os.environ.pop("GC2_REFEREE_TOKEN", None)

        # Single-use OIDC JWT exchange mints scoped session token; OIDC JWT is never sent to claim/fetch/evaluate
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            repo_root, staging_dir, splits, img_digest = self._build_staged_task_fixture(
                tp, dataset_id="ds_oidc", task_type="binary", primary_metric="roc_auc"
            )
            mock_state = _MockControlPlaneState(worker_token="w_tok", referee_token="sess_ref_scoped_1")
            mock_state.referee_oidc_token = "oidc_single_use_jwt_1"
            art = {
                "task_id": "t_oidc",
                "campaign_id": "cmp_oidc",
                "officiality": "OFFICIAL_SANDBOXED",
                "stage": "stage_a_screening",
                "entrant_id": "flaml_automl",
                "dataset_id": "ds_oidc",
                "task_type": "binary",
                "primary_metric": "roc_auc",
                "seed": 303,
                "attempt_number": 1,
                "worker_id": "w_o",
                "lease_id": "lease_1111111122222222",
                "execution_kind": "REAL_GVISOR_CONTAINER",
                "docker_runtime": "runsc",
                "image_digest": img_digest,
                "y_test_absent_verified": True,
                "dataset_content_sha256": splits["content_sha256"],
                "status": "ok",
                "y_test_pred": [int(v) for v in splits["y_test"]],
                "y_test_proba": [[0.05, 0.95] if int(v) == 1 else [0.95, 0.05] for v in splits["y_test"]],
            }
            art_bytes, art_sha, pred_sha, _ = build_canonical_prediction_artifact_bytes(art)
            mock_state.tasks["t_oidc"] = {
                "task_id": "t_oidc",
                "campaign_id": "cmp_oidc",
                "officiality": "OFFICIAL_SANDBOXED",
                "stage": "stage_a_screening",
                "entrant_id": "flaml_automl",
                "dataset_id": "ds_oidc",
                "task_type": "binary",
                "primary_metric": "roc_auc",
                "seed": 303,
                "worker_id": "w_o",
                "lease_id": "lease_1111111122222222",
                "attempt_number": 1,
                "approved_image_digest": img_digest,
                "state": "EVALUATING",
            }
            mock_state.r2_blobs["r2_t_oidc"] = art_bytes
            mock_state.artifacts["t_oidc"] = {
                "artifact_id": "r2_t_oidc",
                "artifact_sha256": art_sha,
                "prediction_artifact_sha256": pred_sha,
                "size_bytes": len(art_bytes),
                "lease_id": "lease_1111111122222222",
                "attempt_number": 1,
            }
            server, base_url = _start_mock_server(mock_state)
            try:
                os.environ["GC2_REFEREE_OIDC_TOKEN"] = "oidc_single_use_jwt_1"
                try:
                    rc = cli.main(
                        [
                            "referee-evaluate",
                            "--control-plane-url",
                            base_url,
                            "--task-id",
                            "t_oidc",
                            "--campaign-id",
                            "cmp_oidc",
                            "--officiality",
                            "OFFICIAL_SANDBOXED",
                            "--repo-root",
                            str(repo_root),
                            "--staging-dir",
                            str(staging_dir),
                            "--allow-insecure-http",
                        ]
                    )
                    self.assertEqual(rc, 0)
                    self.assertEqual(mock_state.tasks["t_oidc"]["state"], "COMPLETED")
                    self.assertEqual(len(mock_state.session_exchanges), 1)

                    # Replaying same OIDC JWT fails with WorkerAuthorizationError (401)
                    with self.assertRaises(WorkerAuthorizationError):
                        resolve_referee_session_token(
                            control_plane_url=base_url,
                            allow_insecure_http=True,
                        )
                finally:
                    os.environ.pop("GC2_REFEREE_OIDC_TOKEN", None)

                # Echoed OIDC JWT from misbehaving server must be rejected
                with self.assertRaises(PermissionError):
                    exchange_referee_oidc_session(
                        control_plane_url="https://cp.example",
                        oidc_token="same_jwt",
                        http_fn=lambda m, u, *, headers, json_body=None, raw_bytes=None, timeout_s=30.0: (
                            200,
                            json.dumps({"referee_token": "same_jwt"}).encode(),
                            {},
                        ),
                    )
            finally:
                server.shutdown()
                server.server_close()

    def test_fail_closed_exception_handling_and_container_crash_preserves_image_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            repo_root, staging_dir, splits, img_digest = self._build_staged_task_fixture(
                tp, dataset_id="ds_fail", task_type="binary", primary_metric="roc_auc"
            )
            runner = GC2CampaignRunner(
                repo_root=repo_root,
                store=tp / "worker.sqlite",
                campaign_id="cmp_fail",
                officiality=DataOfficiality.OFFICIAL_SANDBOXED,
                staging_dir=staging_dir,
            )
            runner._assert_mode_authorized = lambda: None  # isolated unit override; never weakens official path

            def _boom(**kwargs: Any) -> Any:
                del kwargs
                raise TimeoutError("gVisor sandbox timed out at budget limit")

            runner._execute_in_official_container = _boom  # type: ignore[method-assign]
            task = {
                "task_id": "t_crash",
                "campaign_id": "cmp_fail",
                "officiality": "OFFICIAL_SANDBOXED",
                "stage": "stage_a_screening",
                "entrant_id": "flaml_automl",
                "dataset_id": "ds_fail",
                "task_type": "binary",
                "primary_metric": "roc_auc",
                "seed": 303,
                "attempt_number": 1,
                "lease_id": "lease_abcdef0123456789",
                "approved_image_digest": img_digest,
            }
            executed = runner.execute_worker_task(task, worker_id="w_crash")
            crash_art = executed["artifact"]
            self.assertEqual(crash_art["status"], "failed")
            self.assertEqual(crash_art["error_class"], FailureClass.TIMEOUT.value)
            self.assertEqual(crash_art["image_digest"], img_digest)
            self.assertIs(crash_art["container_executed"], False)
            self.assertIs(crash_art["container_failure"], True)

            # Referee scores container crash truthfully as FAILED / TIMEOUT (NOT INVALID_ARTIFACT!)
            scored_crash = referee_score_prediction_artifact(
                crash_art,
                y_test=executed["y_test"],
                y_train=executed["y_train"],
                repo_root=repo_root,
                expected_task_type="binary",
                expected_primary_metric="roc_auc",
            )
            self.assertEqual(scored_crash["state"], RunLifecycleState.FAILED.value)
            self.assertEqual(scored_crash["error_class"], FailureClass.TIMEOUT.value)

            # Falsified status='ok' on container_executed=False is rejected
            forged_ok = {**crash_art, "status": "ok", "y_test_pred": [0] * len(splits["y_test"])}
            forged_ok["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(forged_ok)
            with self.assertRaises(PermissionError):
                referee_score_prediction_artifact(
                    forged_ok,
                    y_test=executed["y_test"],
                    y_train=executed["y_train"],
                    repo_root=repo_root,
                )

            # Local repo manifest digest PermissionError inside evaluate_claimed_task fails closed cleanly
            different_digest = "sha256:" + "e" * 64
            art_diff = {
                **crash_art,
                "status": "ok",
                "container_executed": True,
                "container_failure": False,
                "image_digest": different_digest,
                "worker_id": "w_crash",
                "y_test_pred": [int(v) for v in splits["y_test"]],
                "y_test_proba": [[0.1, 0.9]] * len(splits["y_test"]),
            }
            art_diff["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(art_diff)
            raw_diff = canonical_ecmascript_json_bytes(art_diff)
            sub_diff: list[dict[str, Any]] = []
            cli_diff = RemoteRefereeClient(
                control_plane_url="https://cp.example",
                referee_token="ref_tok",
                repo_root=repo_root,
                staging_dir=staging_dir,
                http_fn=lambda m, u, *, headers, json_body=None, raw_bytes=None, timeout_s=30.0: (
                    (200, raw_diff, {})
                    if "/referee/artifacts/" in u
                    else (sub_diff.append(dict(json_body)) or (200, b'{"accepted":true}', {}))
                ),
            )
            cli_diff.evaluate_claimed_task(
                task={
                    **task,
                    "worker_id": "w_crash",
                    "approved_image_digest": different_digest,
                    "artifact_sha256": raw_bytes_sha256(raw_diff),
                    "prediction_artifact_sha256": art_diff["prediction_artifact_sha256"],
                    "size_bytes": len(raw_diff),
                }
            )
            self.assertEqual(sub_diff[0]["state"], RunLifecycleState.FAILED.value)
            self.assertEqual(sub_diff[0]["error_class"], FailureClass.INVALID_ARTIFACT.value)

    def test_real_httpx_and_urllib_compression_decompression_expansion_and_redirects(self) -> None:
        import gzip
        import importlib.util
        import zlib

        has_real_httpx = importlib.util.find_spec("httpx") is not None
        if os.environ.get("CI") or os.environ.get("GC2_REQUIRE_REAL_HTTPX"):
            self.assertTrue(has_real_httpx, "Real httpx must be installed and exercised in CI")

        backends = ["urllib", "httpx"] if has_real_httpx else ["urllib"]
        timeout_release = threading.Event()
        mode_box: dict[str, Any] = {"mode": "json_identity", "seen_accept_enc": None, "redir_code": 302}
        leak_hits: list[tuple[str, str | None]] = []

        class _RedirectSink(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                del a

            def do_GET(self) -> None:  # noqa: N802
                leak_hits.append(("GET", self.headers.get("Authorization")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

        class _RealHttpHandler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                del a

            def do_GET(self) -> None:  # noqa: N802
                mode_box["seen_accept_enc"] = self.headers.get("Accept-Encoding")
                m = mode_box["mode"]
                if m == "json_identity":
                    raw = b'{"ok":true,"msg":"plain"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif m == "gzip_valid":
                    # Compressed wire (~70B) is much smaller than decoded payload (~400B)
                    plain = json.dumps({"status": "ok", "pad": "A" * 380}).encode("utf-8")
                    gz = gzip.compress(plain)
                    self.send_response(200)
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Content-Length", str(len(gz)))
                    self.end_headers()
                    self.wfile.write(gz)
                elif m == "deflate_zlib":
                    plain = b'{"encoding":"deflate_zlib","pad":"' + b"B" * 300 + b'"}'
                    comp = zlib.compress(plain)
                    self.send_response(200)
                    self.send_header("Content-Encoding", "deflate")
                    self.send_header("Content-Length", str(len(comp)))
                    self.end_headers()
                    self.wfile.write(comp)
                elif m == "deflate_raw":
                    plain = b'{"encoding":"deflate_raw","pad":"' + b"C" * 300 + b'"}'
                    cobj = zlib.compressobj(level=6, wbits=-zlib.MAX_WBITS)
                    comp = cobj.compress(plain) + cobj.flush()
                    self.send_response(200)
                    self.send_header("Content-Encoding", "deflate")
                    self.send_header("Content-Length", str(len(comp)))
                    self.end_headers()
                    self.wfile.write(comp)
                elif m == "gzip_bomb":
                    # ~60B gzip expanding to >8000B decoded, exceeding max_response_bytes=512
                    bomb = gzip.compress(b"Z" * 8192)
                    self.send_response(200)
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Content-Length", str(len(bomb)))
                    self.end_headers()
                    self.wfile.write(bomb)
                elif m == "gzip_malformed":
                    bad = b"\x1f\x8b\x08\x00not_valid_gzip_stream!!"
                    self.send_response(200)
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Content-Length", str(len(bad)))
                    self.end_headers()
                    self.wfile.write(bad)
                elif m == "gzip_truncated_chunked":
                    gz = gzip.compress(b'{"partial":"stream"}')
                    part = gz[:-6]  # strip trailing CRC32/ISIZE
                    self.send_response(200)
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self.wfile.write(f"{len(part):x}\r\n".encode() + part + b"\r\n0\r\n\r\n")
                elif m == "gzip_wire_truncated":
                    gz = gzip.compress(b'{"truncated_wire":true,"pad":"' + b"D" * 200 + b'"}')
                    self.send_response(200)
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Content-Length", str(len(gz) + 20))
                    self.end_headers()
                    self.wfile.write(gz)
                elif m == "unsupported_br":
                    raw = b"br_compressed_bytes"
                    self.send_response(200)
                    self.send_header("Content-Encoding", "br")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif m == "chunked_oversized":
                    self.send_response(200)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    ch = b"X" * 300
                    for _ in range(4):
                        try:
                            self.wfile.write(f"{len(ch):x}\r\n".encode() + ch + b"\r\n")
                            self.wfile.flush()
                        except OSError:
                            break
                    try:
                        self.wfile.write(b"0\r\n\r\n")
                    except OSError:
                        pass
                elif m == "timeout":
                    timeout_release.wait(timeout=3.0)
                    try:
                        self.send_response(200)
                        self.end_headers()
                        self.wfile.write(b"{}")
                    except OSError:
                        pass
                elif m == "redirect":
                    self.send_response(int(mode_box["redir_code"]))
                    self.send_header("Location", f"http://127.0.0.1:{sink_port}/exfil")
                    self.end_headers()

        sink_srv = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectSink)
        sink_port = sink_srv.server_address[1]
        main_srv = ThreadingHTTPServer(("127.0.0.1", 0), _RealHttpHandler)
        main_port = main_srv.server_address[1]
        threading.Thread(target=sink_srv.serve_forever, daemon=True).start()
        threading.Thread(target=main_srv.serve_forever, daemon=True).start()

        try:
            url = f"http://127.0.0.1:{main_port}/data?X-Amz-Signature=SIG_SECRET_XYZ"
            secret = "BEARER_SECRET_TOKEN_ABC"
            for backend in backends:
                # 1. Default Accept-Encoding is identity & ordinary JSON works
                mode_box["mode"] = "json_identity"
                st, body, _ = _http_call(
                    "GET",
                    url,
                    headers={"Authorization": f"Bearer {secret}"},
                    max_response_bytes=512,
                    allow_insecure_http=True,
                    _transport=backend,
                )
                self.assertEqual(st, 200)
                self.assertEqual(json.loads(body.decode("utf-8")), {"ok": True, "msg": "plain"})
                self.assertEqual(mode_box["seen_accept_enc"], "identity")

                # 2. Compressed gzip & deflate succeed when decoded payload > wire Content-Length but <= max_response_bytes
                for comp_mode in ("gzip_valid", "deflate_zlib", "deflate_raw"):
                    mode_box["mode"] = comp_mode
                    st_c, body_c, _ = _http_call(
                        "GET",
                        url,
                        headers={"Authorization": f"Bearer {secret}", "Accept-Encoding": "gzip, deflate"},
                        max_response_bytes=1024,
                        allow_insecure_http=True,
                        _transport=backend,
                    )
                    self.assertEqual(st_c, 200, msg=f"{backend}:{comp_mode}")
                    self.assertGreater(len(body_c), 300)

                # 3. Decompression expansion (>max_response_bytes), malformed, truncated, unsupported br, chunked overflow
                for fail_mode in (
                    "gzip_bomb",
                    "gzip_malformed",
                    "gzip_truncated_chunked",
                    "gzip_wire_truncated",
                    "unsupported_br",
                    "chunked_oversized",
                ):
                    mode_box["mode"] = fail_mode
                    with self.assertRaises(RemoteArtifactIntegrityError, msg=f"{backend}:{fail_mode}"):
                        _http_call(
                            "GET",
                            url,
                            headers={"Authorization": f"Bearer {secret}", "Accept-Encoding": "gzip, deflate, br"},
                            max_response_bytes=512,
                            allow_insecure_http=True,
                            _transport=backend,
                        )

                # 4. Timeout raises RemoteTransportError without leaking token or signed query string
                mode_box["mode"] = "timeout"
                with self.assertRaises(RemoteTransportError) as to_ctx:
                    _http_call(
                        "GET",
                        url,
                        headers={"Authorization": f"Bearer {secret}"},
                        timeout_s=0.1,
                        max_response_bytes=512,
                        allow_insecure_http=True,
                        _transport=backend,
                    )
                self.assertNotIn(secret, str(to_ctx.exception))
                self.assertNotIn("SIG_SECRET_XYZ", str(to_ctx.exception))

                # 5. Real 301/302/303/307/308 redirects refused cleanly on real httpx and urllib
                mode_box["mode"] = "redirect"
                for code in (301, 302, 303, 307, 308):
                    mode_box["redir_code"] = code
                    with self.assertRaises(PermissionError, msg=f"{backend}:redirect_{code}"):
                        _http_call(
                            "GET",
                            url,
                            headers={"Authorization": f"Bearer {secret}"},
                            max_response_bytes=512,
                            allow_insecure_http=True,
                            _transport=backend,
                        )
                self.assertEqual(leak_hits, [])
        finally:
            timeout_release.set()
            sink_srv.shutdown()
            sink_srv.server_close()
            main_srv.shutdown()
            main_srv.server_close()

    def test_artifact_and_prediction_digest_separation_and_unavailable_pre_fetch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            repo_root, staging_dir, splits, img_digest = self._build_staged_task_fixture(
                tp, dataset_id="ds_dig", task_type="binary", primary_metric="roc_auc"
            )
            art = {
                "task_id": "t_dig",
                "campaign_id": "cmp_dig",
                "officiality": "OFFICIAL_SANDBOXED",
                "stage": "stage_a_screening",
                "entrant_id": "flaml_automl",
                "dataset_id": "ds_dig",
                "task_type": "binary",
                "primary_metric": "roc_auc",
                "seed": 303,
                "attempt_number": 1,
                "worker_id": "w_dig",
                "lease_id": "lease_aaaa1111bbbb2222",
                "execution_kind": "REAL_GVISOR_CONTAINER",
                "docker_runtime": "runsc",
                "image_digest": img_digest,
                "y_test_absent_verified": True,
                "dataset_content_sha256": splits["content_sha256"],
                "status": "ok",
                "y_test_pred": [int(v) for v in splits["y_test"]],
                "y_test_proba": [[0.1, 0.9]] * len(splits["y_test"]),
            }
            art_bytes, art_sha, pred_sha, clean_art = build_canonical_prediction_artifact_bytes(art)
            self.assertNotEqual(art_sha, pred_sha)

            valid_task = {
                "task_id": "t_dig",
                "campaign_id": "cmp_dig",
                "officiality": "OFFICIAL_SANDBOXED",
                "stage": "stage_a_screening",
                "entrant_id": "flaml_automl",
                "dataset_id": "ds_dig",
                "task_type": "binary",
                "primary_metric": "roc_auc",
                "seed": 303,
                "worker_id": "w_dig",
                "lease_id": "lease_aaaa1111bbbb2222",
                "attempt_number": 1,
                "approved_image_digest": img_digest,
                "artifact_sha256": art_sha,
                "prediction_artifact_sha256": pred_sha,
                "size_bytes": len(art_bytes),
                "referee_claim_id": "rc_" + "0" * 32,
            }

            cli = RemoteRefereeClient(
                control_plane_url="https://cp.example",
                referee_token="ref_tok",
                repo_root=repo_root,
                staging_dir=staging_dir,
            )

            # 1. Missing raw artifact_sha256 MUST fail closed (never substitute prediction_artifact_sha256)
            with self.assertRaises(RemoteArtifactIntegrityError):
                cli._build_fail_closed_result(
                    task=valid_task,
                    error_class=FailureClass.INVALID_ARTIFACT.value,
                    error_summary="missing raw digest",
                    artifact_sha256=None,
                    prediction_artifact_sha256=pred_sha,
                    leakage_audit_passed=True,
                )

            # 2. Missing prediction_artifact_sha256 or equal/invalid digests fail closed
            with self.assertRaises(RemoteArtifactIntegrityError):
                cli._build_fail_closed_result(
                    task=valid_task,
                    error_class=FailureClass.INVALID_ARTIFACT.value,
                    error_summary="missing pred digest",
                    artifact_sha256=art_sha,
                    prediction_artifact_sha256=None,
                    leakage_audit_passed=True,
                )
            with self.assertRaises(RemoteArtifactIntegrityError):
                cli._build_fail_closed_result(
                    task=valid_task,
                    error_class=FailureClass.INVALID_ARTIFACT.value,
                    error_summary="substituted digest",
                    artifact_sha256=pred_sha,
                    prediction_artifact_sha256=pred_sha,
                    leakage_audit_passed=True,
                )
            with self.assertRaises(RemoteArtifactIntegrityError):
                cli._build_fail_closed_result(
                    task=valid_task,
                    error_class=FailureClass.INVALID_ARTIFACT.value,
                    error_summary="bad hex",
                    artifact_sha256="not_hex",
                    prediction_artifact_sha256=pred_sha,
                    leakage_audit_passed=True,
                )

            # 3. validate_and_score_claimed_artifact rejects equal/mismatched raw bytes digest vs claimed artifact_sha256
            with self.assertRaises(RemoteArtifactIntegrityError):
                cli.validate_and_score_claimed_artifact(
                    task=valid_task,
                    artifact=clean_art,
                    artifact_bytes_sha256=pred_sha,
                )
            with self.assertRaises(RemoteArtifactIntegrityError):
                cli.validate_and_score_claimed_artifact(
                    task={**valid_task, "artifact_sha256": "f" * 64},
                    artifact=clean_art,
                    artifact_bytes_sha256=art_sha,
                )

            # 4. Artifact unavailable before retrieval (404 / 503) propagates RemoteTransportError without fabricating terminal digests
            for status_code in (404, 503):
                submitted_unavail: list[dict[str, Any]] = []
                cli_unavail = RemoteRefereeClient(
                    control_plane_url="https://cp.example",
                    referee_token="ref_tok",
                    repo_root=repo_root,
                    staging_dir=staging_dir,
                    http_fn=lambda m, u, *, headers, json_body=None, raw_bytes=None, timeout_s=30.0, sc=status_code: (
                        (sc, b'{"error":"Private artifact object is unavailable."}', {})
                        if "/referee/artifacts/" in u
                        else (submitted_unavail.append(dict(json_body)) or (200, b"{}", {}))
                    ),
                )
                with self.assertRaises(RemoteTransportError):
                    cli_unavail.evaluate_claimed_task(task=valid_task)
                self.assertEqual(submitted_unavail, [])

            # 5. Fetched but corrupted R2 bytes submit BOTH distinct claimed digests accurately
            submitted_corrupt: list[dict[str, Any]] = []
            corrupt_bytes = art_bytes[:-2] + b"XX"
            cli_corrupt = RemoteRefereeClient(
                control_plane_url="https://cp.example",
                referee_token="ref_tok",
                repo_root=repo_root,
                staging_dir=staging_dir,
                http_fn=lambda m, u, *, headers, json_body=None, raw_bytes=None, timeout_s=30.0: (
                    (200, corrupt_bytes, {})
                    if "/referee/artifacts/" in u
                    else (submitted_corrupt.append(dict(json_body)) or (200, b'{"accepted":true}', {}))
                ),
            )
            cli_corrupt.evaluate_claimed_task(task=valid_task)
            self.assertEqual(submitted_corrupt[0]["state"], RunLifecycleState.FAILED.value)
            self.assertEqual(submitted_corrupt[0]["error_class"], FailureClass.INVALID_ARTIFACT.value)
            self.assertEqual(submitted_corrupt[0]["artifact_sha256"], art_sha)
            self.assertEqual(submitted_corrupt[0]["prediction_artifact_sha256"], pred_sha)
            self.assertNotEqual(submitted_corrupt[0]["artifact_sha256"], submitted_corrupt[0]["prediction_artifact_sha256"])

            # 6. Valid official artifact preserves both distinct digests cleanly through scoring
            scored_valid = cli.validate_and_score_claimed_artifact(
                task=valid_task,
                artifact=clean_art,
                artifact_bytes_sha256=art_sha,
            )
            self.assertEqual(scored_valid["state"], RunLifecycleState.COMPLETED.value)
            self.assertEqual(scored_valid["artifact_sha256"], art_sha)
            self.assertEqual(scored_valid["prediction_artifact_sha256"], pred_sha)
            self.assertNotEqual(scored_valid["artifact_sha256"], scored_valid["prediction_artifact_sha256"])
