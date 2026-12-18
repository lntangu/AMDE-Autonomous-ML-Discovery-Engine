"""Cross-language E2E integration test: real Python clients vs actual Worker index.mjs (local SQLite D1 + R2).

LOCAL_NODE_SQLITE_R2_BRIDGE_INTEGRATION:
Exercises the actual ``infra/cloudflare-gc2/src/index.mjs`` fetch handler over local HTTP, backed by
``node:sqlite`` applying ``migrations/0001..0003`` and a byte-verified local R2 object store.
Does NOT represent live Cloudflare production D1/R2 deployment or live gVisor execution.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.datasets import make_classification

from amde.arena.artifacts.hashing import canonical_json_sha256
from amde.arena.gc2.adaptive import SCHEDULER_VERSION, AdaptiveBenchmarkController
from amde.arena.gc2.cluster import (
    DuplicateSubmissionError,
    FederatedWorkerClient,
    OfficialExecutionAuth,
    ProviderAuthState,
    RuntimeQualificationState,
    WorkerAuthorizationError,
)
from amde.arena.gc2.datasets import (
    load_staged_dataset_splits,
    serialize_dataframe_preserving_dtypes,
)
from amde.arena.gc2.protocol import DataOfficiality, RunLifecycleState
from amde.arena.gc2.remote_referee import (
    RemoteRefereeClient,
    RemoteTransportError,
    resolve_referee_session_token,
)
from amde.arena.gc2.runner import compute_prediction_artifact_sha256

ROOT = Path(__file__).resolve().parents[2]
CF_DIR = ROOT / "infra" / "cloudflare-gc2"

_NODE_BRIDGE_JS = r"""
import http from "node:http";
import { DatabaseSync } from "node:sqlite";
import { createHash, generateKeyPairSync, randomUUID, sign } from "node:crypto";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const [cfDir, imgDigest] = process.argv.slice(2);
const workerMod = await import(pathToFileURL(`${cfDir}/src/index.mjs`).href);
const worker = workerMod.default;

class LocalD1 {
  constructor() {
    this.sqlite = new DatabaseSync(":memory:");
    for (const mig of [
      "migrations/0001_init.sql",
      "migrations/0002_security_reservations.sql",
      "migrations/0003_private_referee_artifacts.sql",
      "migrations/0004_self_hosted_local_canary_and_leaderboards.sql",
    ]) {
      this.sqlite.exec(readFileSync(`${cfDir}/${mig}`, "utf8"));
    }
  }
  prepare(sql) {
    const db = this;
    let params = [];
    return {
      bind(...values) { params = values; return this; },
      first(...values) { if (values.length) params = values; return db.sqlite.prepare(sql).get(...params) ?? null; },
      get(...values) { if (values.length) params = values; return db.sqlite.prepare(sql).get(...params) ?? null; },
      all(...values) { if (values.length) params = values; return { results: db.sqlite.prepare(sql).all(...params) }; },
      run(...values) { if (values.length) params = values; const r = db.sqlite.prepare(sql).run(...params); return { meta: { changes: Number(r.changes) } }; },
      execute() { return this.run(); },
    };
  }
  async batch(statements) {
    this.sqlite.exec("BEGIN IMMEDIATE");
    try {
      const out = statements.map((s) => s.execute());
      this.sqlite.exec("COMMIT");
      return out;
    } catch (err) {
      this.sqlite.exec("ROLLBACK");
      throw err;
    }
  }
}

class LocalR2 {
  constructor() { this.objects = new Map(); }
  async head(key) {
    const item = this.objects.get(key);
    return item ? { key, size: item.bytes.byteLength, httpMetadata: item.httpMetadata, customMetadata: item.customMetadata } : null;
  }
  async get(key) {
    const item = this.objects.get(key);
    if (!item) return null;
    return {
      key,
      size: item.bytes.byteLength,
      httpMetadata: item.httpMetadata,
      customMetadata: item.customMetadata,
      async arrayBuffer() { return item.bytes.buffer.slice(item.bytes.byteOffset, item.bytes.byteOffset + item.bytes.byteLength); },
    };
  }
  async put(key, value, opts = {}) {
    const bytes = value instanceof Uint8Array ? new Uint8Array(value) : new TextEncoder().encode(String(value));
    this.objects.set(key, { bytes, httpMetadata: opts.httpMetadata || {}, customMetadata: opts.customMetadata || {} });
    return { key, size: bytes.byteLength };
  }
  async delete(key) {
    if (Array.isArray(key)) { for (const k of key) this.objects.delete(k); }
    else this.objects.delete(key);
  }
  async list({ prefix = "" } = {}) {
    const objects = [];
    for (const [key, item] of this.objects.entries()) {
      if (key.startsWith(prefix)) objects.push({ key, size: item.bytes.byteLength });
    }
    return { objects, truncated: false };
  }
}

const repo = "lntangu/AMDE-Autonomous-ML-Discovery-Engine";
const protectedRef = "refs/heads/research/amde-global-championship-ii";
const workflowSha = "a".repeat(40);
const reusableSha = "b".repeat(40);
const workerWorkflow = `${repo}/.github/workflows/gc2-federated-worker.yml@${protectedRef}`;
const refereeCallerWorkflow = `${repo}/.github/workflows/gc2-referee-dispatch.yml@${protectedRef}`;
const refereeReusableWorkflow = `lntangu/AMDE-GC2-Assurance/.github/workflows/referee-evaluate.yml@${reusableSha}`;
const qualWorkflow = `${repo}/.github/workflows/gc2-container-qualification.yml@${protectedRef}`;

const { privateKey, publicKey } = generateKeyPairSync("rsa", { modulusLength: 2048 });
const jwk = { ...publicKey.export({ format: "jwk" }), kid: "gc2-e2e-kid", alg: "RS256", use: "sig" };
const origFetch = globalThis.fetch;
globalThis.fetch = async (url, init) => {
  if (String(url) === "https://token.actions.githubusercontent.com/.well-known/jwks") {
    return new Response(JSON.stringify({ keys: [jwk] }), { status: 200, headers: { "content-type": "application/json" } });
  }
  return origFetch(url, init);
};

function makeJwt(opts) {
  const now = Math.floor(Date.now() / 1000);
  const claims = {
    iss: "https://token.actions.githubusercontent.com",
    aud: "https://amde-gc2-control-plane",
    sub: `repo:${repo}:environment:${opts.environment}`,
    repository: repo,
    workflow_ref: opts.workflowRef,
    job_workflow_ref: opts.jobWorkflowRef || opts.workflowRef,
    job_workflow_sha: opts.jobWorkflowSha || workflowSha,
    workflow_sha: workflowSha,
    sha: workflowSha,
    ref: protectedRef,
    environment: opts.environment,
    exp: now + 300,
    iat: now,
    nbf: now - 1,
    run_id: String(800000 + Math.floor(Math.random() * 100000)),
    run_attempt: "1",
    jti: `jti-${randomUUID()}`,
  };
  const head = Buffer.from(JSON.stringify({ alg: "RS256", typ: "JWT", kid: jwk.kid })).toString("base64url");
  const body = Buffer.from(JSON.stringify(claims)).toString("base64url");
  const inp = `${head}.${body}`;
  return `${inp}.${sign("RSA-SHA256", Buffer.from(inp), privateKey).toString("base64url")}`;
}

const db = new LocalD1();
const r2 = new LocalR2();
const adminToken = "e2e-admin-secret-012345";
const env = {
  GC2_DB: db,
  GC2_ARTIFACTS: r2,
  GC2_ADMIN_TOKEN: adminToken,
  GC2_GITHUB_REPOSITORY: repo,
  GC2_PROTECTED_REF: protectedRef,
  GC2_APPROVED_WORKFLOW_SHA: workflowSha,
  GC2_WORKER_WORKFLOW_REF: workerWorkflow,
  GC2_QUALIFICATION_WORKFLOW_REF: qualWorkflow,
  GC2_QUALIFICATION_WORKFLOW_SHA: workflowSha,
  GC2_REFEREE_CALLER_WORKFLOW_REF: refereeCallerWorkflow,
  GC2_REFEREE_REUSABLE_WORKFLOW_REF: refereeReusableWorkflow,
  GC2_REFEREE_REUSABLE_WORKFLOW_SHA: reusableSha,
  GC2_IMAGE_REGISTRY_HOSTS: "ghcr.io",
  GC2_OFFICIAL_DISPATCH_OPEN: "1",
};

const qualJwt = makeJwt({ environment: "gc2-qualification", workflowRef: qualWorkflow });
const workerOidc = makeJwt({ environment: "gc2-official", workflowRef: workerWorkflow });
const refereeOidc = makeJwt({
  environment: "gc2-referee",
  workflowRef: refereeCallerWorkflow,
  jobWorkflowRef: refereeReusableWorkflow,
  jobWorkflowSha: reusableSha,
});

// Register image qualification via protected OIDC endpoint
const qualReport = {
  qualification_status: "QUALIFIED_GVISOR_SANDBOXED",
  github_actions_gvisor_verified: true,
  images: [{
    entrant_id: "flaml_automl",
    image_ref: `ghcr.io/lntangu/amde-gc2-flaml_automl@${imgDigest}`,
    image_digest: imgDigest,
    runtime_used: "runsc",
    container_smoke_passed: true,
    predictive_qualified: true,
  }],
};
const qr = await worker.fetch(new Request("https://control.local/api/v2/control/qualifications/register", {
  method: "POST",
  headers: { "Content-Type": "application/json", "Authorization": `Bearer ${qualJwt}` },
  body: JSON.stringify({ report: qualReport }),
}), env);
if (qr.status !== 201) throw new Error(`qual failed: ${qr.status} ${await qr.text()}`);

const server = http.createServer(async (req, res) => {
  try {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    const body = chunks.length ? Buffer.concat(chunks) : undefined;
    const url = `http://127.0.0.1:${server.address().port}${req.url}`;
    const headers = new Headers();
    for (const [k, v] of Object.entries(req.headers)) {
      if (Array.isArray(v)) headers.set(k, v.join(", "));
      else if (v !== undefined) headers.set(k, v);
    }
    const webReq = new Request(url, {
      method: req.method,
      headers,
      body: ["GET", "HEAD"].includes(req.method) ? undefined : body,
    });
    const webResp = await worker.fetch(webReq, env);
    const respBuf = Buffer.from(await webResp.arrayBuffer());
    const outHeaders = {};
    webResp.headers.forEach((v, k) => { outHeaders[k] = v; });
    res.writeHead(webResp.status, outHeaders);
    res.end(respBuf);
  } catch (err) {
    res.writeHead(500, { "content-type": "application/json" });
    res.end(JSON.stringify({ error: String(err) }));
  }
});

server.listen(0, "127.0.0.1", () => {
  process.stdout.write(JSON.stringify({
    port: server.address().port,
    adminToken,
    workerOidc,
    refereeOidc,
    tamperTestControl: true,
  }) + "\n");
});
process.stdin.on("data", (line) => {
  if (String(line).trim() === "CORRUPT_R2") {
    for (const [k, v] of r2.objects.entries()) {
      const bad = new Uint8Array(v.bytes);
      bad[bad.length - 2] = 0x58;
      v.bytes = bad;
    }
    process.stdout.write("CORRUPTED\n");
  }
});
"""


def _http_json(method: str, url: str, *, token: str | None = None, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


class GC2WorkerPythonR2EndToEndTests(unittest.TestCase):
    """Real cross-language integration: Python clients <-> actual index.mjs Worker + SQLite D1 + R2."""

    def test_official_worker_r2_upload_oidc_session_referee_scoring_and_d1_evidence_e2e(self) -> None:
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("Node.js is required for Worker index.mjs integration bridge")
        sqlite_chk = subprocess.run([node_bin, "-e", "import('node:sqlite')"], capture_output=True, check=False)
        if sqlite_chk.returncode != 0:
            self.skipTest("Node.js >= 22 with node:sqlite is required for Worker integration bridge")

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            repo_root = tp / "repo"
            (repo_root / "docs" / "championship" / "global-v2").mkdir(parents=True)
            (repo_root / "docker" / "gc2").mkdir(parents=True)
            staging_dir = tp / "staged"

            X, y = make_classification(n_samples=120, n_features=6, n_informative=3, random_state=42)
            df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
            df["class"] = [int(v) for v in y]
            info = serialize_dataframe_preserving_dtypes(df, staging_dir / "oml_kr_vs_kp", name="data")
            mpath = repo_root / "docs" / "championship" / "global-v2" / "dataset_staging_manifest.json"
            mpath.write_text(
                json.dumps(
                    {
                        "schema_version": "gc2_dataset_staging_manifest_v1",
                        "protocol_version": "2.0.0",
                        "datasets": [
                            {
                                "dataset_id": "oml_kr_vs_kp",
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
                ),
                encoding="utf-8",
            )
            img_digest = "sha256:" + "d" * 64
            (repo_root / "docker" / "gc2" / "image_manifest.json").write_text(
                json.dumps(
                    {
                        "images": [
                            {
                                "entrant_id": "flaml_automl",
                                "image_tag": "amde/gc2-flaml_automl@sha256:" + "d" * 64,
                                "image_digest": img_digest,
                                "container_smoke_passed": True,
                                "predictive_qualified": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            splits = load_staged_dataset_splits("oml_kr_vs_kp", staging_dir=staging_dir, manifest_path=mpath, seed=303, verify_hash=True)

            bridge_js = tp / "worker_bridge.mjs"
            bridge_js.write_text(_NODE_BRIDGE_JS, encoding="utf-8")
            proc = subprocess.Popen(
                [node_bin, str(bridge_js), str(CF_DIR), img_digest],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                assert proc.stdout is not None
                boot_line = proc.stdout.readline().strip()
                if not boot_line:
                    err_txt = proc.stderr.read() if proc.stderr else ""
                    self.fail(f"Worker bridge failed: {err_txt}")
                boot = json.loads(boot_line)
                base_url = f"http://127.0.0.1:{boot['port']}"
                admin_tok = boot["adminToken"]

                # Enqueue OFFICIAL_SANDBOXED task via Worker admin API with Python-computed neutral hashes
                cid = "GC2-E2E-CAMPAIGN"
                e2e_tasks = [
                    {
                        "task_id": f"{cid}_t1",
                        "stage": "stage_a_screening",
                        "cohort_id": "stage_a_screening:oml_kr_vs_kp:s303",
                        "cohort_position": 1,
                        "entrant_id": "flaml_automl",
                        "dataset_id": "oml_kr_vs_kp",
                        "task_type": "binary",
                        "category": "iid_classification",
                        "primary_metric": "roc_auc",
                        "split_kind": "iid",
                        "tier": "medium",
                        "budget_s": 60,
                        "seed": 303,
                        "shard_id": 0,
                        "order_index": 1,
                        "approved_image_digest": img_digest,
                    }
                ]
                st, enq = _http_json(
                    "POST",
                    f"{base_url}/api/v2/control/campaigns/enqueue",
                    token=admin_tok,
                    body={
                        "campaign_id": cid,
                        "officiality": DataOfficiality.OFFICIAL_SANDBOXED.value,
                        "scheduler_version": SCHEDULER_VERSION,
                        "frozen_config_sha256": "e" * 64,
                        "schedule_sha256": AdaptiveBenchmarkController.compute_schedule_digest(e2e_tasks),
                        "task_manifest_sha256": AdaptiveBenchmarkController.compute_task_manifest_digest(e2e_tasks),
                        "tasks": e2e_tasks,
                    },
                )
                self.assertEqual(st, 201)
                self.assertEqual(enq["enqueued"], 1)

                # Worker OIDC exchange -> register -> lease_next
                worker = FederatedWorkerClient(
                    worker_id="w_e2e_1",
                    provider="github_actions",
                    auth_state=ProviderAuthState.AUTHENTICATED,
                    runtime_qualification=RuntimeQualificationState.QUALIFIED_GVISOR_SANDBOXED,
                    official_auth=OfficialExecutionAuth.OFFICIAL_AUTHORIZED,
                    control_plane_url=base_url,
                    allow_insecure_http=True,
                )
                ex_w = worker.exchange_oidc_token(
                    oidc_token=boot["workerOidc"],
                    campaign_id=cid,
                    officiality=DataOfficiality.OFFICIAL_SANDBOXED.value,
                    approved_image_digest=img_digest,
                )
                self.assertTrue(ex_w.get("worker_token"))
                worker.register()
                leased = worker.lease_next(campaign_id=cid, officiality=DataOfficiality.OFFICIAL_SANDBOXED.value)
                assert leased is not None
                task_id = leased["task_id"]

                # Construct large (>32 KiB) artifact to force two-step R2 PUT upload
                y_test = splits["y_test"]
                probs = [[0.05, 0.95] if int(v) == 1 else [0.95, 0.05] for v in y_test]
                art = {
                    "task_id": task_id,
                    "campaign_id": cid,
                    "officiality": "OFFICIAL_SANDBOXED",
                    "stage": "stage_a_screening",
                    "entrant_id": "flaml_automl",
                    "dataset_id": "oml_kr_vs_kp",
                    "task_type": "binary",
                    "primary_metric": "roc_auc",
                    "seed": 303,
                    "attempt_number": int(leased["attempt_number"]),
                    "worker_id": "w_e2e_1",
                    "lease_id": leased["lease_id"],
                    "execution_kind": "REAL_GVISOR_CONTAINER",
                    "docker_runtime": "runsc",
                    "image_digest": img_digest,
                    "y_test_absent_verified": True,
                    "dataset_content_sha256": splits["content_sha256"],
                    "host_wall_time_s": 1.2,
                    "reported_train_time_s": 1.0,
                    "peak_rss_mb": 64.0,
                    "cpu_pct": 40.0,
                    "status": "ok",
                    "padding_notes": "x" * 34000,
                    "y_test_pred": y_test.tolist(),
                    "y_test_proba": probs,
                }
                art["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(art)
                up = worker.submit_prediction_artifact(task_id=task_id, attempt_number=int(leased["attempt_number"]), artifact=art, transport="r2")
                self.assertEqual(up["state"], "EVALUATING")
                self.assertNotEqual(up["artifact_sha256"], art["prediction_artifact_sha256"])

                # Worker cannot call referee claim or worker /tasks/result for OFFICIAL_SANDBOXED
                with self.assertRaises(WorkerAuthorizationError):
                    RemoteRefereeClient(
                        control_plane_url=base_url,
                        referee_token=worker.control_token or "",
                        repo_root=repo_root,
                        staging_dir=staging_dir,
                        allow_insecure_http=True,
                    ).claim_next_task(campaign_id=cid)

                # Single-use Referee OIDC exchange -> claim -> R2 fetch -> protected Python scoring -> referee-evaluate
                ref_cli = RemoteRefereeClient.from_oidc_token(
                    control_plane_url=base_url,
                    oidc_token=boot["refereeOidc"],
                    repo_root=repo_root,
                    staging_dir=staging_dir,
                    campaign_id=cid,
                    officiality=DataOfficiality.OFFICIAL_SANDBOXED.value,
                    allow_insecure_http=True,
                )
                # OIDC JWT replay is rejected cleanly (401 WorkerAuthorizationError)
                with self.assertRaises(WorkerAuthorizationError):
                    os.environ["GC2_REFEREE_OIDC_TOKEN"] = boot["refereeOidc"]
                    try:
                        resolve_referee_session_token(
                            control_plane_url=base_url,
                            campaign_id=cid,
                            officiality=DataOfficiality.OFFICIAL_SANDBOXED.value,
                            allow_insecure_http=True,
                        )
                    finally:
                        os.environ.pop("GC2_REFEREE_OIDC_TOKEN", None)

                results = ref_cli.run_until_empty(campaign_id=cid, officiality=DataOfficiality.OFFICIAL_SANDBOXED.value, max_tasks=5)
                self.assertEqual(len(results), 1)
                self.assertTrue(results[0]["accepted"])

                # Verify D1 event chain, leaderboard separation, and evidence persistence directly on Worker API
                st_h, health = _http_json("GET", f"{base_url}/api/v2/health")
                self.assertEqual(st_h, 200)
                self.assertTrue(health["event_chain"]["valid"])

                st_ev, ev_doc = _http_json("GET", f"{base_url}/api/v2/evidence?campaign_id={cid}")
                self.assertEqual(st_ev, 200)
                self.assertTrue(ev_doc["event_chain"]["valid"])
                self.assertEqual(len(ev_doc["bundles"]), 1)
                self.assertTrue(ev_doc["bundles"][0]["verified"])
                self.assertEqual(ev_doc["bundles"][0]["verification_status"], "VERIFIED")

                st_r, runs_doc = _http_json("GET", f"{base_url}/api/v2/runs?campaign_id={cid}")
                self.assertEqual(st_r, 200)
                run_row = runs_doc["runs"][0]
                self.assertEqual(run_row["state"], RunLifecycleState.COMPLETED.value)
                self.assertTrue(run_row["referee_evaluated"])
                self.assertGreater(float(run_row["score"]), 0.99)

                # Re-claiming or conflicting replay fails closed with HTTP 409 DuplicateSubmissionError
                self.assertIsNone(ref_cli.claim_next_task(campaign_id=cid))
                tamper_ev = {"tamper": True}
                with self.assertRaises(DuplicateSubmissionError):
                    ref_cli.submit_referee_result(
                        evaluation_result={
                            "task_id": task_id,
                            "worker_id": "w_e2e_1",
                            "lease_id": leased["lease_id"],
                            "attempt_number": 1,
                            "referee_claim_id": "rc_" + "0" * 32,
                            "prediction_artifact_sha256": art["prediction_artifact_sha256"],
                            "artifact_sha256": up["artifact_sha256"],
                            "idempotency_key": f"ref_{task_id}_a1_{art['prediction_artifact_sha256'][:12]}",
                            "state": "COMPLETED",
                            "score": 0.1,
                            "bundle_sha256": canonical_json_sha256(tamper_ev),
                            "evidence_payload": tamper_ev,
                        }
                    )
            finally:
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe is not None:
                        pipe.close()
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    def test_r2_object_substitution_fails_closed_before_scoring(self) -> None:
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("Node.js is required for Worker index.mjs integration bridge")
        sqlite_chk = subprocess.run([node_bin, "-e", "import('node:sqlite')"], capture_output=True, check=False)
        if sqlite_chk.returncode != 0:
            self.skipTest("Node.js >= 22 with node:sqlite is required for Worker integration bridge")

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            repo_root = tp / "repo"
            (repo_root / "docs" / "championship" / "global-v2").mkdir(parents=True)
            (repo_root / "docker" / "gc2").mkdir(parents=True)
            staging_dir = tp / "staged"

            X, y = make_classification(n_samples=120, n_features=6, n_informative=3, random_state=42)
            df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
            df["class"] = [int(v) for v in y]
            info = serialize_dataframe_preserving_dtypes(df, staging_dir / "oml_kr_vs_kp", name="data")
            mpath = repo_root / "docs" / "championship" / "global-v2" / "dataset_staging_manifest.json"
            mpath.write_text(
                json.dumps(
                    {
                        "schema_version": "gc2_dataset_staging_manifest_v1",
                        "protocol_version": "2.0.0",
                        "datasets": [
                            {
                                "dataset_id": "oml_kr_vs_kp",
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
                ),
                encoding="utf-8",
            )
            img_digest = "sha256:" + "d" * 64
            (repo_root / "docker" / "gc2" / "image_manifest.json").write_text(
                json.dumps(
                    {
                        "images": [
                            {
                                "entrant_id": "flaml_automl",
                                "image_tag": "amde/gc2-flaml_automl@sha256:" + "d" * 64,
                                "image_digest": img_digest,
                                "container_smoke_passed": True,
                                "predictive_qualified": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            splits = load_staged_dataset_splits("oml_kr_vs_kp", staging_dir=staging_dir, manifest_path=mpath, seed=303, verify_hash=True)

            bridge_js = tp / "worker_bridge.mjs"
            bridge_js.write_text(_NODE_BRIDGE_JS, encoding="utf-8")
            proc = subprocess.Popen(
                [node_bin, str(bridge_js), str(CF_DIR), img_digest],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                assert proc.stdout is not None and proc.stdin is not None
                boot_line = proc.stdout.readline().strip()
                if not boot_line:
                    err_txt = proc.stderr.read() if proc.stderr else ""
                    self.fail(f"Worker bridge failed: {err_txt}")
                boot = json.loads(boot_line)
                base_url = f"http://127.0.0.1:{boot['port']}"
                cid = "GC2-E2E-TAMPER"
                tamper_tasks = [
                    {
                        "task_id": f"{cid}_t1",
                        "stage": "stage_a_screening",
                        "cohort_id": "stage_a_screening:oml_kr_vs_kp:s303",
                        "cohort_position": 1,
                        "entrant_id": "flaml_automl",
                        "dataset_id": "oml_kr_vs_kp",
                        "task_type": "binary",
                        "category": "iid_classification",
                        "primary_metric": "roc_auc",
                        "split_kind": "iid",
                        "tier": "medium",
                        "budget_s": 60,
                        "seed": 303,
                        "shard_id": 0,
                        "order_index": 1,
                        "approved_image_digest": img_digest,
                    }
                ]
                st, _ = _http_json(
                    "POST",
                    f"{base_url}/api/v2/control/campaigns/enqueue",
                    token=boot["adminToken"],
                    body={
                        "campaign_id": cid,
                        "officiality": DataOfficiality.OFFICIAL_SANDBOXED.value,
                        "scheduler_version": SCHEDULER_VERSION,
                        "frozen_config_sha256": "f" * 64,
                        "schedule_sha256": AdaptiveBenchmarkController.compute_schedule_digest(tamper_tasks),
                        "task_manifest_sha256": AdaptiveBenchmarkController.compute_task_manifest_digest(tamper_tasks),
                        "tasks": tamper_tasks,
                    },
                )
                self.assertEqual(st, 201)
                worker = FederatedWorkerClient(
                    worker_id="w_e2e_tamper",
                    provider="github_actions",
                    auth_state=ProviderAuthState.AUTHENTICATED,
                    runtime_qualification=RuntimeQualificationState.QUALIFIED_GVISOR_SANDBOXED,
                    official_auth=OfficialExecutionAuth.OFFICIAL_AUTHORIZED,
                    control_plane_url=base_url,
                    allow_insecure_http=True,
                )
                worker.exchange_oidc_token(
                    oidc_token=boot["workerOidc"],
                    campaign_id=cid,
                    officiality=DataOfficiality.OFFICIAL_SANDBOXED.value,
                    approved_image_digest=img_digest,
                )
                worker.register()
                leased = worker.lease_next(campaign_id=cid, officiality=DataOfficiality.OFFICIAL_SANDBOXED.value)
                assert leased is not None
                y_test = splits["y_test"]
                art = {
                    "task_id": leased["task_id"],
                    "campaign_id": cid,
                    "officiality": "OFFICIAL_SANDBOXED",
                    "stage": "stage_a_screening",
                    "entrant_id": "flaml_automl",
                    "dataset_id": "oml_kr_vs_kp",
                    "task_type": "binary",
                    "primary_metric": "roc_auc",
                    "seed": 303,
                    "attempt_number": int(leased["attempt_number"]),
                    "worker_id": "w_e2e_tamper",
                    "lease_id": leased["lease_id"],
                    "execution_kind": "REAL_GVISOR_CONTAINER",
                    "docker_runtime": "runsc",
                    "image_digest": img_digest,
                    "y_test_absent_verified": True,
                    "dataset_content_sha256": splits["content_sha256"],
                    "host_wall_time_s": 1.2,
                    "reported_train_time_s": 1.0,
                    "peak_rss_mb": 64.0,
                    "cpu_pct": 40.0,
                    "status": "ok",
                    "padding_notes": "x" * 34000,
                    "y_test_pred": y_test.tolist(),
                    "y_test_proba": [[0.05, 0.95] if int(v) == 1 else [0.95, 0.05] for v in y_test],
                }
                art["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(art)
                up = worker.submit_prediction_artifact(task_id=leased["task_id"], attempt_number=int(leased["attempt_number"]), artifact=art, transport="r2")
                self.assertEqual(up["state"], "EVALUATING")

                proc.stdin.write("CORRUPT_R2\n")
                proc.stdin.flush()
                self.assertEqual(proc.stdout.readline().strip(), "CORRUPTED")

                ref_cli = RemoteRefereeClient.from_oidc_token(
                    control_plane_url=base_url,
                    oidc_token=boot["refereeOidc"],
                    repo_root=repo_root,
                    staging_dir=staging_dir,
                    campaign_id=cid,
                    officiality=DataOfficiality.OFFICIAL_SANDBOXED.value,
                    allow_insecure_http=True,
                )
                with self.assertRaises(RemoteTransportError) as ctx:
                    ref_cli.run_until_empty(campaign_id=cid, officiality=DataOfficiality.OFFICIAL_SANDBOXED.value, max_tasks=5)
                self.assertIn("Stored artifact bytes failed server-side integrity verification", str(ctx.exception))
                _, runs_doc = _http_json("GET", f"{base_url}/api/v2/runs?campaign_id={cid}")
                self.assertEqual(runs_doc["runs"][0]["state"], "EVALUATING")
                self.assertFalse(runs_doc["runs"][0].get("referee_evaluated"))
                self.assertIsNone(runs_doc["runs"][0].get("score"))
            finally:
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe is not None:
                        pipe.close()
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
