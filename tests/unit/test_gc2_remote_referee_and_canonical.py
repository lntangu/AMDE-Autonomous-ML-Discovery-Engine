"""Cross-language canonical hashing and remote referee contract tests (local mock HTTP fixture)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pandas as pd
from sklearn.datasets import make_classification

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
    RemoteRefereeClient,
    build_canonical_prediction_artifact_bytes,
    resolve_referee_token,
    upload_prediction_artifact_remote,
)
from amde.arena.gc2.runner import compute_prediction_artifact_sha256


ROOT = Path(__file__).resolve().parents[2]
VECTORS_PATH = ROOT / "tests" / "fixtures" / "gc2_canonical_vectors.json"


class _MockControlPlaneState:
    """LOCAL_HTTP_MOCK_FIXTURE — simulates Codex's D1 + R2 two-step artifact & referee contract."""

    def __init__(self, *, worker_token: str, referee_token: str) -> None:
        self.mock_label = "LOCAL_HTTP_MOCK_FIXTURE_NOT_PRODUCTION_QUALIFICATION"
        self.worker_token = worker_token
        self.referee_token = referee_token
        self.tasks: dict[str, dict[str, Any]] = {}
        self.pending_uploads: dict[str, dict[str, Any]] = {}
        self.r2_blobs: dict[str, bytes] = {}
        self.artifacts: dict[str, dict[str, Any]] = {}
        self.idempotency: dict[str, tuple[str, dict[str, Any]]] = {}
        self.results: list[dict[str, Any]] = []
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
                    "stage": "stage_b_confirmatory",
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
                "stage": "stage_b_confirmatory",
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
                    "stage": "stage_b_confirmatory",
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
            with self.assertRaises(RuntimeError):
                upload_prediction_artifact_remote(
                    control_plane_url=base_url,
                    worker_token="tok_w",
                    worker_id="w1",
                    task_id="tsk_large_45k",
                    attempt_number=1,
                    artifact=clean_art,
                    transport="auto",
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
            )
            try:
                y_test = splits["y_test"]
                base_art = {
                    "task_id": "t_sec",
                    "campaign_id": "cmp_sec",
                    "officiality": "OFFICIAL_SANDBOXED",
                    "stage": "stage_b_confirmatory",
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
                    "stage": "stage_b_confirmatory",
                    "entrant_id": "flaml_automl",
                    "dataset_id": "oml_kr_vs_kp",
                    "task_type": "binary",
                    "primary_metric": "roc_auc",
                    "seed": 303,
                    "worker_id": "w_sec",
                    "lease_id": "lease_1111222233334444",
                    "attempt_number": 1,
                    "approved_image_digest": img_digest,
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
