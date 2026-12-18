import test from "node:test";
import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import { createHash, generateKeyPairSync, sign } from "node:crypto";
import { readFileSync } from "node:fs";
import worker from "../src/index.mjs";

const root = new URL("..", import.meta.url);
const migrations = ["migrations/0001_init.sql", "migrations/0002_security_reservations.sql", "migrations/0003_private_referee_artifacts.sql", "migrations/0004_self_hosted_local_canary_and_leaderboards.sql"];
const repo = "lntangu/AMDE-Autonomous-ML-Discovery-Engine";
const protectedRef = "refs/heads/remediation/gc2-antigravity";
const workerWorkflow = `${repo}/.github/workflows/gc2-federated-worker.yml@${protectedRef}`;
const refereeWorkflow = `${repo}/.github/workflows/gc2-referee-dispatch.yml@${protectedRef}`;
const refereeReusableSha = "63587293aa80fa6025658677002624d248480cde";
const refereeReusableWorkflow = `lntangu/AMDE-GC2-Assurance/.github/workflows/referee-evaluate.yml@${refereeReusableSha}`;
const qualificationWorkflow = `${repo}/.github/workflows/gc2-container-qualification.yml@${protectedRef}`;
const workflowSha = "6bea36d499c0152325256d545171ac81ccb6ee89";
const { privateKey, publicKey } = generateKeyPairSync("rsa", { modulusLength: 2048 });
const jwk = { ...publicKey.export({ format: "jwk" }), kid: "gc2-test-kid", alg: "RS256", use: "sig" };
const originalFetch = globalThis.fetch;
globalThis.fetch = async (url) => {
  if (String(url) === "https://token.actions.githubusercontent.com/.well-known/jwks") {
    return new Response(JSON.stringify({ keys: [jwk] }), { status: 200, headers: { "content-type": "application/json" } });
  }
  return originalFetch(url);
};

function sha(value) {
  return createHash("sha256").update(value).digest("hex");
}

function canonical(value) {
  if (Array.isArray(value)) return value.map(canonical);
  if (value && typeof value === "object") return Object.fromEntries(Object.keys(value).sort().map((k) => [k, canonical(value[k])]));
  return value;
}

function canonicalJson(value) {
  return JSON.stringify(canonical(value));
}

function jwt({ environment = "gc2-demo", workflowRef = workerWorkflow, jobWorkflowRef = workflowRef, jobWorkflowSha = workflowSha, jti = `jti-${crypto.randomUUID()}`, overrides = {} } = {}) {
  const now = Math.floor(Date.now() / 1000);
  const claims = {
    iss: "https://token.actions.githubusercontent.com",
    aud: "https://amde-gc2-control-plane",
    sub: `repo:${repo}:environment:${environment}`,
    repository: repo,
    workflow_ref: workflowRef,
    job_workflow_ref: jobWorkflowRef,
    job_workflow_sha: jobWorkflowSha,
    workflow_sha: workflowSha,
    sha: workflowSha,
    ref: protectedRef,
    environment,
    exp: now + 300,
    iat: now,
    nbf: now - 1,
    run_id: String(50000 + Math.floor(Math.random() * 100000)),
    run_attempt: "1",
    jti,
    ...overrides,
  };
  const head = Buffer.from(JSON.stringify({ alg: "RS256", typ: "JWT", kid: jwk.kid })).toString("base64url");
  const body = Buffer.from(JSON.stringify(claims)).toString("base64url");
  const input = `${head}.${body}`;
  return `${input}.${sign("RSA-SHA256", Buffer.from(input), privateKey).toString("base64url")}`;
}

class LocalD1 {
  constructor() {
    this.sqlite = new DatabaseSync(":memory:");
    for (const migration of migrations) this.sqlite.exec(readFileSync(new URL(migration, root), "utf8"));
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
      const out = statements.map((statement) => statement.execute());
      this.sqlite.exec("COMMIT");
      return out;
    } catch (error) {
      this.sqlite.exec("ROLLBACK");
      throw error;
    }
  }
  close() { this.sqlite.close(); }
}

function fixture(extra = {}) {
  const db = new LocalD1();
  const objects = new Map();
  const env = {
    GC2_DB: db,
    GC2_ARTIFACTS: {
      async head(key) { const bytes = objects.get(key); return bytes ? { size: bytes.byteLength } : null; },
      async put(key, value) { objects.set(key, new Uint8Array(value)); },
      async get(key) { const bytes = objects.get(key); return bytes ? { size: bytes.byteLength, arrayBuffer: async () => bytes.slice().buffer } : null; },
      async delete(key) { objects.delete(key); },
      objects,
    },
    GC2_ADMIN_TOKEN: "test-admin-only-secret",
    GC2_GITHUB_REPOSITORY: repo,
    GC2_PROTECTED_REF: protectedRef,
    GC2_OIDC_AUDIENCE: "https://amde-gc2-control-plane",
    GC2_APPROVED_WORKFLOW_SHA: workflowSha,
    GC2_WORKER_WORKFLOW_REF: workerWorkflow,
    GC2_REFEREE_WORKFLOW_REF: refereeWorkflow,
    GC2_REFEREE_CALLER_WORKFLOW_REF: refereeWorkflow,
    GC2_REFEREE_REUSABLE_WORKFLOW_REF: refereeReusableWorkflow,
    GC2_REFEREE_REUSABLE_WORKFLOW_SHA: refereeReusableSha,
    GC2_QUALIFICATION_WORKFLOW_REF: qualificationWorkflow,
    GC2_QUALIFICATION_WORKFLOW_SHA: workflowSha,
    GC2_QUALIFICATION_ENVIRONMENT: "gc2-qualification",
    GC2_GITHUB_ENVIRONMENT: "gc2-official",
    GC2_DEMO_ENVIRONMENT: "gc2-demo",
    GC2_REFEREE_ENVIRONMENT: "gc2-referee",
    GC2_IMAGE_REGISTRY_HOSTS: "ghcr.io",
    ...extra,
  };
  return { db, env };
}

function req(path, body, token, method = "POST") {
  return new Request(`https://gc2.test${path}`, {
    method,
    headers: { "content-type": "application/json", "cf-connecting-ip": "192.0.2.10", ...(token ? { authorization: `Bearer ${token}` } : {}) },
    ...(method === "GET" ? {} : { body: JSON.stringify(body ?? {}) }),
  });
}

async function call(env, path, body, token, method = "POST") {
  const response = await worker.fetch(req(path, body, token, method), env);
  return { response, body: await response.json() };
}

async function callRaw(env, path, token, method = "GET", rawBody = undefined, headers = {}) {
  const response = await worker.fetch(new Request(`https://gc2.test${path}`, {
    method, headers: { ...(token ? { authorization: `Bearer ${token}` } : {}), ...headers },
    ...(rawBody === undefined ? {} : { body: rawBody }),
  }), env);
  return { response, bytes: new Uint8Array(await response.arrayBuffer()) };
}

function seedCampaign(db, campaignId, officiality = "DEMO_NON_OFFICIAL") {
  db.prepare("INSERT INTO campaigns (campaign_id,protocol_version,officiality,status,max_budget,scheduled_budget,contingency_reserve,spec_json,created_utc) VALUES (?, '2.0.0', ?, 'OPEN', 1367, 1350, 17, '{}', '2026-12-17T00:00:00Z')")
    .run(campaignId, officiality);
  db.prepare("INSERT INTO cluster_budget_reservations (reservation_id,campaign_id,officiality,scheduled_count,contingency_count,created_utc) VALUES (?, ?, ?, 1, 0, '2026-12-17T00:00:00Z')")
    .run(`schedule_${campaignId}`, campaignId, officiality);
}

function seedTask(db, { taskId, campaignId, officiality = "DEMO_NON_OFFICIAL", entrant = "demo", dataset = "ds1", approvedDigest = null, state = "QUEUED", workerId = null, leaseId = null, expires = null, attempt = 1 }) {
  db.prepare(`INSERT INTO cluster_tasks (task_id,campaign_id,officiality,stage,entrant_id,dataset_id,task_type,category,primary_metric,split_kind,tier,budget_s,seed,shard_id,order_index,state,attempt_number,approved_image_digest,worker_id,lease_id,lease_expires_utc,created_utc,updated_utc)
    VALUES (?, ?, ?, 'StageA', ?, ?, 'classification', 'iid_classification', 'roc_auc', 'iid', 'small', 60, 101, 0, 1, ?, ?, ?, ?, ?, ?, '2026-12-17T00:00:00Z', '2026-12-17T00:00:00Z')`)
    .run(taskId, campaignId, officiality, entrant, dataset, state, attempt, approvedDigest, workerId, leaseId, expires);
}

test("OIDC exchange validates issuer/ref/workflow and rejects replay and worker takeover", async () => {
  const { db, env } = fixture();
  seedCampaign(db, "demo-auth");
  const token = jwt({});
  const payload = { worker_id: "gha-test-s0", campaign_id: "demo-auth", officiality: "DEMO_NON_OFFICIAL", approved_image_digest: null };
  const first = await call(env, "/api/v2/control/worker-token", payload, token);
  assert.equal(first.response.status, 201);
  assert.equal(first.body.worker_id, payload.worker_id);
  assert.ok(first.body.worker_token);
  const replay = await call(env, "/api/v2/control/worker-token", payload, token);
  assert.equal(replay.response.status, 409);
  const forged = token.split(".");
  forged[1] = Buffer.from(JSON.stringify({ repository: "attacker/repo" })).toString("base64url");
  const badSig = await call(env, "/api/v2/control/worker-token", payload, forged.join("."));
  assert.equal(badSig.response.status, 401);
  const wrongWorkflow = await call(env, "/api/v2/control/worker-token", payload, jwt({ workflowRef: "attacker/repo/.github/workflows/x.yml@refs/heads/main" }));
  assert.equal(wrongWorkflow.response.status, 401);
  const wrongRef = await call(env, "/api/v2/control/worker-token", payload, jwt({ overrides: { ref: "refs/heads/untrusted" } }));
  assert.equal(wrongRef.response.status, 401);
  const wrongRepo = await call(env, "/api/v2/control/worker-token", payload, jwt({ overrides: { repository: "attacker/repo" } }));
  assert.equal(wrongRepo.response.status, 401);
  const wrongAudience = await call(env, "/api/v2/control/worker-token", payload, jwt({ overrides: { aud: "https://attacker.invalid" } }));
  assert.equal(wrongAudience.response.status, 401);
  const missingPin = await call({ ...env, GC2_APPROVED_WORKFLOW_SHA: "" }, "/api/v2/control/worker-token", payload, jwt({}));
  assert.equal(missingPin.response.status, 401);
  const expired = await call(env, "/api/v2/control/worker-token", payload, jwt({ overrides: { exp: 1 } }));
  assert.equal(expired.response.status, 401);
  const stolenId = await call(env, "/api/v2/control/worker-token", payload, jwt({}));
  assert.equal(stolenId.response.status, 409);
  db.close();
});

test("Worker canonical JSON bytes match the shared Python/JavaScript vectors", async () => {
  const vectors = JSON.parse(readFileSync(new URL("../../../tests/fixtures/gc2_canonical_vectors.json", import.meta.url), "utf8")).vectors;
  assert.ok(vectors.length >= 8);
  for (const vector of vectors) {
    const value = JSON.parse(vector.json_literal);
    assert.equal(canonicalJson(value), vector.canonical_json, vector.name);
    assert.equal(sha(canonicalJson(value)), vector.sha256, vector.name);
  }
  const integerIndexKeys = { "0": 1, "10": 2, "2": 3, "": 5, a: 4 };
  assert.equal(canonicalJson(integerIndexKeys), '{"0":1,"2":3,"10":2,"":5,"a":4}');
});

test("Python worker contract leases, heartbeats, stages artifact, and cannot use admin or score authority", async () => {
  const { db, env } = fixture();
  seedCampaign(db, "demo-api");
  seedTask(db, { taskId: "demo-result", campaignId: "demo-api", dataset: "ds-result" });
  seedTask(db, { taskId: "demo-artifact", campaignId: "demo-api", dataset: "ds-artifact" });
  const exchange = await call(env, "/api/v2/control/worker-token", {
    worker_id: "gha-python-worker", campaign_id: "demo-api", officiality: "DEMO_NON_OFFICIAL", approved_image_digest: null,
  }, jwt({}));
  assert.equal(exchange.response.status, 201);
  const token = exchange.body.worker_token;
  const registered = await call(env, "/api/v2/control/workers/register", {
    worker_id: "gha-python-worker", auth_state: "OFFICIAL_AUTHORIZED", runtime_qualification: "QUALIFIED_GVISOR_SANDBOXED",
  }, token);
  assert.equal(registered.response.status, 200, JSON.stringify(registered.body));
  assert.equal(registered.body.registered, true);
  const adminDenied = await call(env, "/api/v2/control/campaigns/enqueue", {}, token);
  assert.equal(adminDenied.response.status, 401);

  const lease1 = await call(env, "/api/v2/control/tasks/lease", { worker_id: "gha-python-worker", campaign_id: "demo-api", officiality: "DEMO_NON_OFFICIAL", shard_id: 0, lease_ttl_s: 480 }, token);
  assert.equal(lease1.response.status, 200);
  const task1 = lease1.body.task;
  assert.equal(task1.task_id, "demo-artifact");
  const heartbeat = await call(env, "/api/v2/control/workers/heartbeat", {
    worker_id: "gha-python-worker", campaign_id: "demo-api", active_leases: [{ task_id: task1.task_id, lease_id: task1.lease_id, attempt_number: task1.attempt_number }], lease_extend_s: 180,
  }, token);
  assert.equal(heartbeat.response.status, 200);
  assert.equal(heartbeat.body.extended_leases, 1);
  const artifact = {
    task_id: task1.task_id, worker_id: "gha-python-worker", lease_id: task1.lease_id, attempt_number: task1.attempt_number,
    execution_kind: "REAL_CONTAINER", predictions: [0, 1, 1], train_time_s: 3,
  };
  const artifactHash = sha(canonicalJson(Object.fromEntries(Object.entries(artifact).filter(([k]) => !["prediction_artifact_sha256", "y_test", "y_train"].includes(k)))));
  artifact.prediction_artifact_sha256 = artifactHash;
  const badArtifact = { ...artifact, predictions: [1, 1, 1] };
  const bytes = Buffer.from(canonicalJson(artifact));
  const metadata = { execution_kind: artifact.execution_kind, docker_runtime: "runc", image_digest: null, y_test_absent_verified: false };
  const badHash = await call(env, "/api/v2/control/tasks/artifact", {
    task_id: task1.task_id, worker_id: "gha-python-worker", lease_id: task1.lease_id, attempt_number: task1.attempt_number,
    artifact_format: "application/json", size_bytes: bytes.byteLength, artifact_sha256: sha(bytes), artifact_metadata: metadata,
    prediction_artifact_sha256: artifactHash, artifact: badArtifact,
  }, token);
  assert.equal(badHash.response.status, 400);
  const artifactResult = await call(env, "/api/v2/control/tasks/artifact", {
    task_id: task1.task_id, worker_id: "gha-python-worker", lease_id: task1.lease_id, attempt_number: task1.attempt_number,
    artifact_format: "application/json", size_bytes: bytes.byteLength, artifact_sha256: sha(bytes), artifact_metadata: metadata,
    prediction_artifact_sha256: artifactHash, artifact,
  }, token);
  assert.equal(artifactResult.response.status, 202);
  assert.equal(artifactResult.body.state, "EVALUATING");
  assert.equal(env.GC2_ARTIFACTS.objects.size, 1);
  const rawScore = await call(env, "/api/v2/control/tasks/result", {
    task_id: task1.task_id, worker_id: "gha-python-worker", lease_id: task1.lease_id, attempt_number: task1.attempt_number,
    idempotency_key: "rawscore_0001", state: "COMPLETED", score: 0.99, skill_score: 0.98, bundle_sha256: artifactHash, evidence_payload: artifact,
  }, token);
  assert.equal(rawScore.response.status, 400);

  const lease2 = await call(env, "/api/v2/control/tasks/lease", { worker_id: "gha-python-worker", campaign_id: "demo-api", officiality: "DEMO_NON_OFFICIAL", shard_id: 0 }, token);
  assert.equal(lease2.response.status, 200);
  const task2 = lease2.body.task;
  const evidence = { task_id: task2.task_id, actual: "demo evidence" };
  const evidenceJson = canonicalJson(evidence);
  const resultBody = {
    task_id: task2.task_id, worker_id: "gha-python-worker", lease_id: task2.lease_id, attempt_number: task2.attempt_number,
    idempotency_key: "demo-result-0001", state: "COMPLETED", score: 0.73, skill_score: 0.46,
    bundle_sha256: sha(evidenceJson), evidence_payload: evidence,
  };
  const accepted = await call(env, "/api/v2/control/tasks/result", resultBody, token);
  assert.equal(accepted.response.status, 200);
  const duplicate = await call(env, "/api/v2/control/tasks/result", resultBody, token);
  assert.equal(duplicate.response.status, 200);
  assert.equal(duplicate.body.already_recorded, true);
  const conflicting = await call(env, "/api/v2/control/tasks/result", { ...resultBody, score: 0.99 }, token);
  assert.equal(conflicting.response.status, 409);
  const newKeyReplay = await call(env, "/api/v2/control/tasks/result", { ...resultBody, idempotency_key: "demo-result-0002" }, token);
  assert.equal(newKeyReplay.response.status, 409);
  const evidenceCheck = await call(env, `/api/v2/evidence/${accepted.body.bundle_id}/verify?officiality=demo`, null, null, "GET");
  assert.equal(evidenceCheck.response.status, 200);
  assert.equal(evidenceCheck.body.passed, true);
  db.prepare("UPDATE cluster_evidence_blobs SET payload_json=payload_json || ' ' WHERE bundle_id=?").run(accepted.body.bundle_id);
  const tamperCheck = await call(env, `/api/v2/evidence/${accepted.body.bundle_id}/verify?officiality=demo`, null, null, "GET");
  assert.equal(tamperCheck.body.passed, false);
  db.close();
});

test("only protected referee identity can finalize an official artifact score", async () => {
  const { db, env } = fixture();
  const campaignId = "official-flow";
  const digest = `sha256:${"a".repeat(64)}`;
  seedCampaign(db, campaignId, "OFFICIAL_SANDBOXED");
  db.prepare(`INSERT INTO cluster_qualifications (qualification_id,image_digest,repository,workflow_ref,workflow_sha,commit_sha,run_id,report_sha256,report_json,qualified_utc,expires_epoch)
    VALUES ('q-approved', ?, ?, ?, ?, ?, 'qual-run', ?, '{}', ?, ?)`)
    .run(digest, repo, qualificationWorkflow, workflowSha, workflowSha, sha("report"), "2026-12-17T00:00:00Z", Math.floor(Date.now() / 1000) + 3600);
  seedTask(db, { taskId: "official-task", campaignId, officiality: "OFFICIAL_SANDBOXED", entrant: "entrant-x", dataset: "stageb-01", approvedDigest: digest });
  const exchange = await call(env, "/api/v2/control/worker-token", {
    worker_id: "gha-official-worker", campaign_id: campaignId, officiality: "OFFICIAL_SANDBOXED", approved_image_digest: digest,
  }, jwt({ environment: "gc2-official" }));
  assert.equal(exchange.response.status, 201, JSON.stringify(exchange.body));
  const workerToken = exchange.body.worker_token;
  const lease = await call(env, "/api/v2/control/tasks/lease", {
    worker_id: "gha-official-worker", campaign_id: campaignId, officiality: "OFFICIAL_SANDBOXED", shard_id: 0,
  }, workerToken);
  assert.equal(lease.response.status, 200);
  const task = lease.body.task;
  assert.equal(task.approved_image_digest, digest);
  const artifact = {
    task_id: task.task_id, worker_id: task.worker_id, lease_id: task.lease_id, attempt_number: task.attempt_number,
    execution_kind: "REAL_GVISOR_CONTAINER", docker_runtime: "runsc", image_digest: digest,
    y_test_absent_verified: true, synthetic_demo_only: false, predictions: [0, 1, 0],
  };
  const artifactSha = sha(canonicalJson(artifact));
  artifact.prediction_artifact_sha256 = artifactSha;
  const artifactBytes = Buffer.from(canonicalJson(artifact));
  const artifactRawSha = sha(artifactBytes);
  const artifactMetadata = { entrant_id: "entrant-x", dataset_id: "stageb-01", dataset_content_sha256: sha("dataset"), seed: 101,
    execution_kind: artifact.execution_kind, docker_runtime: artifact.docker_runtime, image_digest: digest, y_test_absent_verified: true };
  const metadataTakeover = await call(env, "/api/v2/control/tasks/artifact", {
    task_id: task.task_id, worker_id: task.worker_id, lease_id: task.lease_id, attempt_number: task.attempt_number,
    artifact_format: "application/json", size_bytes: artifactBytes.byteLength, artifact_sha256: artifactRawSha,
    approved_image_digest: digest, artifact_metadata: { ...artifactMetadata, campaign_id: "attacker-campaign", primary_metric: "accuracy" },
    prediction_artifact_sha256: artifactSha, artifact,
  }, workerToken);
  assert.equal(metadataTakeover.response.status, 400);
  const submitted = await call(env, "/api/v2/control/tasks/artifact", {
    task_id: task.task_id, worker_id: task.worker_id, lease_id: task.lease_id, attempt_number: task.attempt_number,
    artifact_format: "application/json", size_bytes: artifactBytes.byteLength, artifact_sha256: artifactRawSha,
    approved_image_digest: digest, artifact_metadata: artifactMetadata, prediction_artifact_sha256: artifactSha, artifact,
  }, workerToken);
  assert.equal(submitted.response.status, 202, JSON.stringify(submitted.body));
  const evidence = { task_id: task.task_id, artifact_sha256: artifactSha, referee: "option-a-test", labels_source: "protected" };
  const evidenceBytes = canonicalJson(evidence);
  const badSession = await call(env, "/api/v2/control/referee/session", { campaign_id: campaignId, officiality: "OFFICIAL_SANDBOXED" }, jwt({ environment: "gc2-referee", workflowRef: workerWorkflow }));
  assert.equal(badSession.response.status, 401);
  const badReusable = await call(env, "/api/v2/control/referee/session", { campaign_id: campaignId, officiality: "OFFICIAL_SANDBOXED" }, jwt({ environment: "gc2-referee", workflowRef: refereeWorkflow, jobWorkflowRef: refereeReusableWorkflow, jobWorkflowSha: workflowSha }));
  assert.equal(badReusable.response.status, 401);
  const refereeOidc = jwt({ environment: "gc2-referee", workflowRef: refereeWorkflow, jobWorkflowRef: refereeReusableWorkflow, jobWorkflowSha: refereeReusableSha });
  const session = await call(env, "/api/v2/control/referee/session", { campaign_id: campaignId, officiality: "OFFICIAL_SANDBOXED" }, refereeOidc);
  assert.equal(session.response.status, 201, JSON.stringify(session.body));
  const refereeToken = session.body.referee_token;
  const replayedOidc = await call(env, "/api/v2/control/referee/session", { campaign_id: campaignId, officiality: "OFFICIAL_SANDBOXED" }, refereeOidc);
  assert.equal(replayedOidc.response.status, 401);
  const claimResponse = await call(env, "/api/v2/control/referee/claim", { campaign_id: campaignId, task_id: task.task_id, officiality: "OFFICIAL_SANDBOXED" }, refereeToken);
  assert.equal(claimResponse.response.status, 200, JSON.stringify(claimResponse.body));
  const expiredClaim = claimResponse.body.task;
  db.prepare("UPDATE cluster_referee_claims SET expires_epoch=0 WHERE claim_id=?").run(expiredClaim.referee_claim_id);
  const sessionRetry = await call(env, "/api/v2/control/referee/session", { campaign_id: campaignId, officiality: "OFFICIAL_SANDBOXED" }, jwt({ environment: "gc2-referee", workflowRef: refereeWorkflow, jobWorkflowRef: refereeReusableWorkflow, jobWorkflowSha: refereeReusableSha }));
  assert.equal(sessionRetry.response.status, 201);
  const retryClaimResponse = await call(env, "/api/v2/control/referee/claim", { campaign_id: campaignId, task_id: task.task_id, officiality: "OFFICIAL_SANDBOXED" }, sessionRetry.body.referee_token);
  assert.equal(retryClaimResponse.response.status, 200, JSON.stringify(retryClaimResponse.body));
  const claim = retryClaimResponse.body.task;
  assert.notEqual(claim.referee_claim_id, expiredClaim.referee_claim_id);
  assert.equal(claim.artifact_sha256, artifactRawSha);
  const fetched = await callRaw(env, `/api/v2/control/referee/artifacts/${task.task_id}?attempt_number=${task.attempt_number}&lease_id=${task.lease_id}&referee_claim_id=${claim.referee_claim_id}&artifact_id=${claim.artifact_id}`, sessionRetry.body.referee_token);
  assert.equal(fetched.response.status, 200);
  assert.equal(sha(fetched.bytes), artifactRawSha);
  const storedBytes = env.GC2_ARTIFACTS.objects.get(db.prepare("SELECT object_key FROM cluster_prediction_artifacts WHERE task_id=?").get(task.task_id).object_key);
  env.GC2_ARTIFACTS.objects.set(db.prepare("SELECT object_key FROM cluster_prediction_artifacts WHERE task_id=?").get(task.task_id).object_key, Buffer.from(`${Buffer.from(storedBytes).toString("utf8")} `));
  const tamperedFetch = await callRaw(env, `/api/v2/control/referee/artifacts/${task.task_id}?attempt_number=${task.attempt_number}&lease_id=${task.lease_id}&referee_claim_id=${claim.referee_claim_id}&artifact_id=${claim.artifact_id}`, sessionRetry.body.referee_token);
  assert.equal(tamperedFetch.response.status, 502);
  env.GC2_ARTIFACTS.objects.set(db.prepare("SELECT object_key FROM cluster_prediction_artifacts WHERE task_id=?").get(task.task_id).object_key, storedBytes);
  const finalBody = {
    task_id: task.task_id, worker_id: task.worker_id, lease_id: task.lease_id, attempt_number: task.attempt_number,
    referee_claim_id: claim.referee_claim_id, artifact_sha256: artifactRawSha,
    prediction_artifact_sha256: artifactSha, idempotency_key: "referee-result-0001", state: "COMPLETED",
    score: 0.81, skill_score: 0.62, baseline_score: 0.5, bundle_sha256: sha(evidenceBytes), evidence_payload: evidence,
  };
  const workerCannotReferee = await call(env, "/api/v2/control/tasks/referee-evaluate", finalBody, workerToken);
  assert.equal(workerCannotReferee.response.status, 401);
  const rawWorkerScore = await call(env, "/api/v2/control/tasks/result", finalBody, workerToken);
  assert.equal(rawWorkerScore.response.status, 403);
  const wrongAction = await call(env, "/api/v2/control/tasks/referee-evaluate", finalBody, workerToken);
  assert.equal(wrongAction.response.status, 401);
  const accepted = await call(env, "/api/v2/control/tasks/referee-evaluate", finalBody, sessionRetry.body.referee_token);
  assert.equal(accepted.response.status, 200, JSON.stringify(accepted.body));
  assert.equal(db.prepare("SELECT state FROM cluster_tasks WHERE task_id=?").get(task.task_id).state, "COMPLETED");
  const run = db.prepare("SELECT payload_json FROM runs WHERE run_id=?").get(task.run_id || `${campaignId}_StageA_entrant-x_stageb-01_s101_a1`);
  assert.ok(run);
  const payload = JSON.parse(run.payload_json);
  assert.equal(payload.referee_evaluated, true);
  assert.match(payload.referee_subject, /gc2-referee$/);
  const replay = await call(env, "/api/v2/control/tasks/referee-evaluate", finalBody, sessionRetry.body.referee_token);
  assert.equal(replay.response.status, 200);
  assert.equal(replay.body.already_recorded, true);
  db.close();
});

test("large private artifacts use immutable attempt-bound R2 upload and byte hashes", async () => {
  const { db, env } = fixture();
  seedCampaign(db, "demo-r2");
  seedTask(db, { taskId: "large-artifact", campaignId: "demo-r2", dataset: "large-dataset" });
  const exchange = await call(env, "/api/v2/control/worker-token", {
    worker_id: "gha-large-worker", campaign_id: "demo-r2", officiality: "DEMO_NON_OFFICIAL", approved_image_digest: null,
  }, jwt({}));
  const token = exchange.body.worker_token;
  const lease = await call(env, "/api/v2/control/tasks/lease", { campaign_id: "demo-r2", officiality: "DEMO_NON_OFFICIAL", shard_id: 0 }, token);
  const task = lease.body.task;
  const artifact = { task_id: task.task_id, worker_id: "gha-large-worker", lease_id: task.lease_id, attempt_number: task.attempt_number,
    execution_kind: "REAL_CONTAINER", predictions: Array.from({ length: 4000 }, (_, i) => i % 2), padding: "x".repeat(40000) };
  const predictionHash = sha(canonicalJson(artifact));
  artifact.prediction_artifact_sha256 = predictionHash;
  const bytes = Buffer.from(canonicalJson(artifact));
  assert.ok(bytes.byteLength > 32768);
  const metadata = { execution_kind: "REAL_CONTAINER", docker_runtime: "runc", image_digest: null, y_test_absent_verified: false };
  const declaration = await call(env, "/api/v2/control/tasks/artifact", {
    task_id: task.task_id, worker_id: "gha-large-worker", lease_id: task.lease_id, attempt_number: task.attempt_number,
    artifact_format: "application/json", size_bytes: bytes.byteLength, artifact_sha256: sha(bytes),
    prediction_artifact_sha256: predictionHash, artifact_metadata: metadata,
  }, token);
  assert.equal(declaration.response.status, 202, JSON.stringify(declaration.body));
  assert.match(declaration.body.upload_id, /^up_[a-f0-9]{32}$/);
  const repeatedDeclaration = await call(env, "/api/v2/control/tasks/artifact", {
    task_id: task.task_id, worker_id: "gha-large-worker", lease_id: task.lease_id, attempt_number: task.attempt_number,
    artifact_format: "application/json", size_bytes: bytes.byteLength, artifact_sha256: sha(bytes),
    prediction_artifact_sha256: predictionHash, artifact_metadata: metadata,
  }, token);
  assert.equal(repeatedDeclaration.response.status, 202);
  assert.equal(repeatedDeclaration.body.upload_id, declaration.body.upload_id);
  const conflictDeclaration = await call(env, "/api/v2/control/tasks/artifact", {
    task_id: task.task_id, worker_id: "gha-large-worker", lease_id: task.lease_id, attempt_number: task.attempt_number,
    artifact_format: "application/json", size_bytes: bytes.byteLength, artifact_sha256: "f".repeat(64),
    prediction_artifact_sha256: predictionHash, artifact_metadata: metadata,
  }, token);
  assert.equal(conflictDeclaration.response.status, 409);
  const putUrl = declaration.body.upload_url;
  const corrupt = Buffer.from(bytes);
  corrupt[corrupt.length - 2] ^= 1;
  const rejected = await callRaw(env, putUrl, token, "PUT", corrupt, { "Content-Type": "application/json", "X-GC2-Artifact-SHA256": sha(bytes) });
  assert.equal(rejected.response.status, 409);
  assert.equal(db.prepare("SELECT state FROM cluster_tasks WHERE task_id=?").get(task.task_id).state, "LEASED");
  const accepted = await callRaw(env, putUrl, token, "PUT", bytes, { "Content-Type": "application/json", "X-GC2-Artifact-SHA256": sha(bytes) });
  assert.equal(accepted.response.status, 202, Buffer.from(accepted.bytes).toString("utf8"));
  assert.equal(db.prepare("SELECT state FROM cluster_tasks WHERE task_id=?").get(task.task_id).state, "EVALUATING");
  const replay = await callRaw(env, putUrl, token, "PUT", bytes, { "Content-Type": "application/json", "X-GC2-Artifact-SHA256": sha(bytes) });
  assert.equal(replay.response.status, 409);
  assert.equal(env.GC2_ARTIFACTS.objects.size, 1);
  db.close();
});

test("scheduled cleanup expires referee sessions and removes abandoned private uploads", async () => {
  const { db, env } = fixture();
  seedCampaign(db, "demo-upload-expiry");
  seedCampaign(db, "official-referee-expiry", "OFFICIAL_SANDBOXED");
  seedTask(db, { taskId: "abandoned-artifact", campaignId: "demo-upload-expiry", dataset: "abandoned-dataset" });
  const exchange = await call(env, "/api/v2/control/worker-token", {
    worker_id: "gha-expiry-worker", campaign_id: "demo-upload-expiry", officiality: "DEMO_NON_OFFICIAL", approved_image_digest: null,
  }, jwt({}));
  const workerToken = exchange.body.worker_token;
  const lease = await call(env, "/api/v2/control/tasks/lease", { campaign_id: "demo-upload-expiry", officiality: "DEMO_NON_OFFICIAL", shard_id: 0 }, workerToken);
  const task = lease.body.task;
  const art = { task_id: task.task_id, worker_id: workerToken, lease_id: task.lease_id, attempt_number: task.attempt_number, predictions: [1] };
  const predHash = sha(canonicalJson(art));
  art.prediction_artifact_sha256 = predHash;
  const bytes = Buffer.from(canonicalJson(art));
  const declared = await call(env, "/api/v2/control/tasks/artifact", {
    task_id: task.task_id, worker_id: "gha-expiry-worker", lease_id: task.lease_id, attempt_number: task.attempt_number,
    artifact_format: "application/json", size_bytes: bytes.byteLength, artifact_sha256: sha(bytes), prediction_artifact_sha256: predHash,
    artifact_metadata: { execution_kind: "REAL_CONTAINER", docker_runtime: "runc", y_test_absent_verified: false },
  }, workerToken);
  assert.equal(declared.response.status, 202);
  const upload = db.prepare("SELECT * FROM cluster_artifact_uploads WHERE upload_id=?").get(declared.body.upload_id);
  env.GC2_ARTIFACTS.objects.set(upload.object_key, Uint8Array.from([1, 2, 3]));
  db.prepare("UPDATE cluster_artifact_uploads SET expires_epoch=0 WHERE upload_id=?").run(upload.upload_id);
  const referee = await call(env, "/api/v2/control/referee/session", { campaign_id: "official-referee-expiry", officiality: "OFFICIAL_SANDBOXED" }, jwt({ environment: "gc2-referee", workflowRef: refereeWorkflow, jobWorkflowRef: refereeReusableWorkflow, jobWorkflowSha: refereeReusableSha }));
  assert.equal(referee.response.status, 201);
  db.prepare("UPDATE cluster_referee_sessions SET expires_epoch=0 WHERE token_sha256=?").run(sha(referee.body.referee_token));
  await worker.scheduled(null, env);
  assert.equal(env.GC2_ARTIFACTS.objects.has(upload.object_key), false);
  assert.equal(db.prepare("SELECT state FROM cluster_artifact_uploads WHERE upload_id=?").get(upload.upload_id).state, "EXPIRED");
  assert.equal(db.prepare("SELECT state FROM cluster_tasks WHERE task_id=?").get(task.task_id).state, "LEASED");
  assert.equal(db.prepare("SELECT revoked FROM cluster_referee_sessions WHERE token_sha256=?").get(sha(referee.body.referee_token)).revoked, 1);
  db.close();
});

test("D1 schedule reservations remain at or below 1,350 under parallel enqueue", async () => {
  const { db, env } = fixture();
  const admin = "test-admin-only-secret";
  function tasks(prefix, count) {
    return Array.from({ length: count }, (_, i) => ({ task_id: `${prefix}-${i}`, stage: "StageA", entrant_id: "entrant", dataset_id: `${prefix}-ds-${i}` }));
  }
  const initial = await call(env, "/api/v2/control/campaigns/enqueue", { campaign_id: "budget-base", officiality: "DEMO_NON_OFFICIAL", tasks: tasks("base", 1300) }, admin);
  assert.equal(initial.response.status, 201);
  const results = await Promise.all([
    call(env, "/api/v2/control/campaigns/enqueue", { campaign_id: "budget-race-a", officiality: "DEMO_NON_OFFICIAL", tasks: tasks("racea", 30) }, admin),
    call(env, "/api/v2/control/campaigns/enqueue", { campaign_id: "budget-race-b", officiality: "DEMO_NON_OFFICIAL", tasks: tasks("raceb", 30) }, admin),
  ]);
  assert.equal(results.filter((r) => r.response.status === 201).length, 1);
  const reserved = db.prepare("SELECT COALESCE(SUM(scheduled_count),0) AS n FROM cluster_budget_reservations").first();
  assert.ok(Number(reserved.n) <= 1350);
  const beyond = await call(env, "/api/v2/control/campaigns/enqueue", { campaign_id: "budget-over", officiality: "DEMO_NON_OFFICIAL", tasks: tasks("over", 21) }, admin);
  assert.equal(beyond.response.status, 409);
  assert.ok(Number(db.prepare("SELECT COALESCE(SUM(scheduled_count+contingency_count),0) AS n FROM cluster_budget_reservations").first().n) <= 1367);
  db.close();
});

test("concurrent reapers respect the 17 contingency cap and stale attempt-1 results cannot touch attempt 2", async () => {
  const { db, env } = fixture();
  const campaign = "reaper-race";
  seedCampaign(db, campaign);
  db.prepare("UPDATE cluster_budget_reservations SET scheduled_count=19 WHERE reservation_id=?").run(`schedule_${campaign}`);
  function addExpired(taskId, workerId, leaseId, index) {
    const dataset = `reap-ds-${index}`;
    seedTask(db, { taskId, campaignId: campaign, dataset, state: "LEASED", workerId, leaseId, expires: "2000-01-01T00:00:00Z" });
    const runId = `${campaign}_StageA_demo_${dataset}_s101_a1`;
    const payload = { run_id: runId, campaign_id: campaign, officiality: "DEMO_NON_OFFICIAL", stage: "StageA", entrant_id: "demo", dataset_id: dataset, task_type: "classification", split_kind: "iid", seed: 101, attempt_number: 1, state: "RUNNING", execution_stage_label: "RUNNING", worker_id: workerId, budget_s: 60, updated_utc: "2026-12-17T00:00:00Z" };
    db.prepare(`INSERT INTO runs (run_id,campaign_id,officiality,stage,entrant_id,dataset_id,task_type,split_kind,seed,attempt_number,state,execution_stage_label,worker_id,budget_s,updated_utc,payload_json)
      VALUES (?,?,'DEMO_NON_OFFICIAL','StageA','demo',?,'classification','iid',101,1,'RUNNING','RUNNING',?,60,'2026-12-17T00:00:00Z',?)`)
      .run(runId, campaign, dataset, workerId, JSON.stringify(payload));
    db.prepare("INSERT INTO cluster_worker_lease_slots (lease_id,worker_id,task_id,active,created_utc) VALUES (?,?,?,1,'2026-12-17T00:00:00Z')")
      .run(leaseId, workerId, taskId);
  }
  for (let i = 0; i < 18; i++) addExpired(`expired-${String(i).padStart(2, "2")}`, `worker-${i}`, `lease_${String(i).padStart(16, "0")}`, i);

  const admin = "test-admin-only-secret";
  const reaps = await Promise.all([
    call(env, "/api/v2/control/tasks/reap", {}, admin),
    call(env, "/api/v2/control/tasks/reap", {}, admin),
  ]);
  assert.ok(reaps.every((x) => x.response.status === 200));
  const contingency = Number(db.prepare("SELECT COALESCE(SUM(contingency_count),0) AS n FROM cluster_budget_reservations").get().n);
  const total = Number(db.prepare("SELECT COALESCE(SUM(scheduled_count+contingency_count),0) AS n FROM cluster_budget_reservations").get().n);
  assert.equal(contingency, 17);
  assert.ok(total <= 1367);
  assert.equal(Number(db.prepare("SELECT COUNT(*) AS n FROM cluster_tasks WHERE campaign_id=? AND state='QUEUED' AND attempt_number=2").get(campaign).n), 17);
  assert.equal(Number(db.prepare("SELECT COUNT(*) AS n FROM cluster_tasks WHERE campaign_id=? AND state='FAILED' AND attempt_number=1").get(campaign).n), 1);
  assert.equal(Number(db.prepare("SELECT COUNT(*) AS n FROM cluster_worker_lease_slots WHERE active=1").get().n), 0);
  db.close();

  const staleFixture = fixture();
  const db2 = staleFixture.db;
  const env2 = staleFixture.env;
  const staleCampaign = "stale-attempt-race";
  seedCampaign(db2, staleCampaign);
  seedTask(db2, { taskId: "stale-task", campaignId: staleCampaign, dataset: "stale-ds" });
  const a = await call(env2, "/api/v2/control/worker-token", { worker_id: "worker-a", campaign_id: staleCampaign, officiality: "DEMO_NON_OFFICIAL", approved_image_digest: null }, jwt({}));
  const leaseA = await call(env2, "/api/v2/control/tasks/lease", { worker_id: "worker-a", campaign_id: staleCampaign, officiality: "DEMO_NON_OFFICIAL", shard_id: 0 }, a.body.worker_token);
  const old = leaseA.body.task;
  db2.prepare("UPDATE cluster_tasks SET lease_expires_utc='2000-01-01T00:00:00Z' WHERE task_id=?").run("stale-task");
  const staleHeartbeat = await call(env2, "/api/v2/control/workers/heartbeat", {
    worker_id: "worker-a", active_leases: [{ task_id: "stale-task", lease_id: old.lease_id, attempt_number: 1 }], lease_extend_s: 180,
  }, a.body.worker_token);
  assert.equal(staleHeartbeat.response.status, 200);
  assert.equal(staleHeartbeat.body.extended_leases, 0);
  assert.equal(db2.prepare("SELECT state FROM cluster_tasks WHERE task_id='stale-task'").get().state, "LEASED");
  const reaped = await call(env2, "/api/v2/control/tasks/reap", {}, admin);
  assert.equal(reaped.response.status, 200);
  const b = await call(env2, "/api/v2/control/worker-token", { worker_id: "worker-b", campaign_id: staleCampaign, officiality: "DEMO_NON_OFFICIAL", approved_image_digest: null }, jwt({}));
  const leaseB = await call(env2, "/api/v2/control/tasks/lease", { worker_id: "worker-b", campaign_id: staleCampaign, officiality: "DEMO_NON_OFFICIAL", shard_id: 0 }, b.body.worker_token);
  assert.equal(leaseB.body.task.attempt_number, 2);
  const evidence = { task_id: "stale-task", attempt_number: 1, late: true };
  const stale = await call(env2, "/api/v2/control/tasks/result", {
    task_id: "stale-task", worker_id: "worker-a", lease_id: old.lease_id, attempt_number: 1, idempotency_key: "late-worker-a-0001",
    state: "COMPLETED", score: 0.7, bundle_sha256: sha(canonicalJson(evidence)), evidence_payload: evidence,
  }, a.body.worker_token);
  assert.equal(stale.response.status, 409);
  const current = db2.prepare("SELECT state,worker_id,attempt_number,lease_id FROM cluster_tasks WHERE task_id='stale-task'").get();
  assert.equal(current.state, "LEASED");
  assert.equal(current.worker_id, "worker-b");
  assert.equal(Number(current.attempt_number), 2);
  assert.equal(current.lease_id, leaseB.body.task.lease_id);
  db2.close();
});

test("event-chain verification checks the full tail beyond 2,000 events", async () => {
  const { db, env } = fixture();
  let prev = "0".repeat(64);
  for (let seq = 1; seq <= 2005; seq++) {
    const base = { seq, event_id: `event-${seq}`, campaign_id: "long", run_id: `run-${seq}`, officiality: "DEMO_NON_OFFICIAL", timestamp_utc: "2026-12-17T00:00:00Z", entrant_id: "e", dataset_id: "d", state: "RUNNING", prev_event_hash: prev, kind: "TEST" };
    const eventHash = sha(canonicalJson(base));
    const event = { ...base, event_hash: eventHash };
    db.prepare("INSERT INTO events (seq,event_id,campaign_id,run_id,officiality,timestamp_utc,entrant_id,dataset_id,state,prev_event_hash,event_hash,payload_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)")
      .run(seq, event.event_id, event.campaign_id, event.run_id, event.officiality, event.timestamp_utc, event.entrant_id, event.dataset_id, event.state, event.prev_event_hash, event.event_hash, canonicalJson(event));
    prev = eventHash;
  }
  const healthy = await call(env, "/api/v2/health", null, null, "GET");
  assert.equal(healthy.body.event_chain.valid, true);
  assert.equal(healthy.body.event_chain.checked_events, 2005);
  db.prepare("UPDATE events SET payload_json=payload_json || 'x' WHERE seq=2004").run();
  const corrupted = await call(env, "/api/v2/health", null, null, "GET");
  assert.equal(corrupted.body.event_chain.valid, false);
  assert.equal(corrupted.body.event_chain.complete, false);
  assert.equal(corrupted.body.event_chain.checked_events, 2003);
  db.close();
});

test("leaderboards require campaign/mode separation and stay INCOMPLETE without trusted Option-A output", async () => {
  const { db, env } = fixture();
  seedCampaign(db, "official-campaign", "OFFICIAL_SANDBOXED");
  seedCampaign(db, "demo-campaign", "DEMO_NON_OFFICIAL");
  const official = await call(env, "/api/v2/leaderboards", null, null, "GET");
  assert.equal(official.response.status, 200);
  assert.equal(official.body.officiality, "OFFICIAL_SANDBOXED");
  assert.equal(official.body.campaign_id, "official-campaign");
  assert.equal(official.body.verdict, "INCOMPLETE");
  const demo = await call(env, "/api/v2/leaderboards?officiality=demo", null, null, "GET");
  assert.equal(demo.body.officiality, "DEMO_NON_OFFICIAL");
  assert.equal(demo.body.campaign_id, "demo-campaign");
  const crossed = await call(env, "/api/v2/leaderboards?campaign_id=demo-campaign", null, null, "GET");
  assert.equal(crossed.response.status, 404);
  assert.match(crossed.body.error, /officiality lane/i);
  db.close();
});

test("official cluster telemetry is campaign-scoped and excludes nonqualified workers", async () => {
  const { db, env } = fixture();
  seedCampaign(db, "official-status", "OFFICIAL_SANDBOXED");
  seedCampaign(db, "demo-status", "DEMO_NON_OFFICIAL");
  const now = Math.floor(Date.now() / 1000) + 3600;
  const digest = `sha256:${"a".repeat(64)}`;
  db.prepare(`INSERT INTO cluster_qualifications
    (qualification_id,image_digest,repository,workflow_ref,workflow_sha,commit_sha,run_id,report_sha256,report_json,qualified_utc,expires_epoch)
    VALUES ('q-status',?,'${repo}','${qualificationWorkflow}','${workflowSha}','${workflowSha}','9001','${"b".repeat(64)}','{"images":[]}','2026-12-17T00:00:00Z',?)`)
    .run(digest, now);
  const addWorker = (id, campaign, runtime, auth, qualificationId, imageDigest) => {
    db.prepare(`INSERT INTO cluster_workers
      (worker_id,provider,auth_state,runtime_qualification,official_auth,vcpu_count,available_ram_gb,max_concurrency,status,last_heartbeat_utc,metadata_json,identity_subject,qualification_evidence_sha256,image_digest,approved_workflow_ref,identity_run_id,identity_run_attempt)
      VALUES (?, 'github_actions', 'AUTHENTICATED', ?, ?, 4, 8, 1, 'ONLINE', '2026-12-17T00:00:00Z', '{}', 'repo:test', ?, ?, '${workerWorkflow}', '9001', 1)`)
      .run(id, runtime, auth, qualificationId ? "c".repeat(64) : null, imageDigest);
    db.prepare(`INSERT INTO cluster_worker_credentials
      (token_sha256,worker_id,campaign_id,actions_json,identity_subject,run_id,run_attempt,qualification_id,image_digest,expires_epoch,created_utc)
      VALUES (?, ?, ?, '["lease"]', 'repo:test', '9001', 1, ?, ?, ?, '2026-12-17T00:00:00Z')`)
      .run(sha(id), id, campaign, qualificationId, imageDigest, now);
  };
  addWorker("qualified-official", "official-status", "QUALIFIED_GVISOR_SANDBOXED", "OFFICIAL_AUTHORIZED", "q-status", digest);
  addWorker("unqualified-official", "official-status", "RUNC_TIER1_ONLY", "NON_OFFICIAL_ONLY", null, null);
  addWorker("qualified-other-campaign", "demo-status", "QUALIFIED_GVISOR_SANDBOXED", "OFFICIAL_AUTHORIZED", "q-status", digest);

  const official = await call(env, "/api/v2/cluster/status?campaign_id=official-status", null, null, "GET");
  assert.equal(official.response.status, 200);
  assert.equal(official.body.officiality, "OFFICIAL_SANDBOXED");
  assert.equal(official.body.campaign_id, "official-status");
  assert.equal(official.body.worker_scope, "AUTHENTICATED_GVISOR_QUALIFIED_WORKERS_ONLY");
  assert.deepEqual(official.body.workers.map((w) => w.worker_id), ["qualified-official"]);

  const noCampaign = await call(env, "/api/v2/cluster/status?campaign_id=missing", null, null, "GET");
  assert.equal(noCampaign.response.status, 404);
  assert.match(noCampaign.body.error, /requested officiality lane/i);
  db.close();
});

test("GitHub Actions dispatch inputs match the Python adapter and untrusted inputs stay out of shell source", async () => {
  const workflow = readFileSync(new URL("../../../.github/workflows/gc2-federated-worker.yml", import.meta.url), "utf8");
  const qualification = readFileSync(new URL("../../../.github/workflows/gc2-container-qualification.yml", import.meta.url), "utf8");
  const adapter = readFileSync(new URL("../../../src/amde/arena/gc2/providers.py", import.meta.url), "utf8");
  for (const name of ["campaign_id", "control_plane_url", "officiality", "shard_id", "max_tasks"]) {
    assert.match(workflow, new RegExp(`^\\s{6}${name}:\\s*$`, "m"));
    assert.match(adapter, new RegExp(`f[\"']${name}=`));
  }
  assert.match(workflow, /GC2_CONTROL_PLANE_URL: \$\{\{ inputs\.control_plane_url \}\}/);
  assert.match(workflow, /if: github\.event_name == 'workflow_dispatch' && github\.ref == vars\.GC2_PROTECTED_REF/);
  assert.match(qualification, /if: github\.event_name == 'workflow_dispatch' && github\.ref == vars\.GC2_PROTECTED_REF/);
  assert.match(qualification, /environment: gc2-qualification/);
  assert.match(workflow, /os\.environ\['GC2_CONTROL_PLANE_URL'\] != 'https:\/\/amde-gc2-control-plane\.lnta17092012\.workers\.dev'/);
  assert.doesNotMatch(workflow, /qualification_run_id|GC2_QUALIFICATION_RUN_ID/);
  assert.match(workflow, /r\.get\('head_sha'\) == os\.environ\['GITHUB_SHA'\]/);
  assert.match(workflow, /matches\.sort\(key=lambda r: \(int\(r\.get\('run_number'/);
  assert.doesNotMatch(workflow, /run:\s*\|[\s\S]{0,500}\$\{\{\s*inputs\./);
});

test("SELF_HOSTED_LOCAL mode fails closed on remote hostnames and separates local worker/referee secrets", async () => {
  const { db, env } = fixture({
    GC2_EXECUTION_PROFILE: "SELF_HOSTED_LOCAL",
    GC2_ADMIN_TOKEN: "local-admin-secret-at-least-24-chars",
    GC2_SELF_HOSTED_REFEREE_SECRET: "local-referee-secret-diff-24-chars",
  });
  const remoteHealth = await call(env, "/api/v2/health", null, null, "GET");
  assert.equal(remoteHealth.response.status, 200);
  assert.equal(remoteHealth.body.read_only, true);
  assert.equal(remoteHealth.body.deployment_profile, "CLOUDFLARE_READ_ONLY");

  const localHealthReq = new Request("http://127.0.0.1:8787/api/v2/health", { method: "GET" });
  const localHealthRes = await worker.fetch(localHealthReq, env);
  const localHealth = await localHealthRes.json();
  assert.equal(localHealthRes.status, 200);
  assert.equal(localHealth.read_only, false);
  assert.equal(localHealth.deployment_profile, "SELF_HOSTED_LOCAL");
  assert.equal(localHealth.self_hosted_dispatch_enabled, true);
  assert.equal(localHealth.remote_production_dispatch_enabled, false);

  const deniedRemoteRes = await worker.fetch(new Request("https://gc2.test/api/v2/control/local/qualifications/register", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${env.GC2_ADMIN_TOKEN}` },
    body: JSON.stringify({
      report: { qualification_status: "QUALIFIED_GVISOR_SANDBOXED", local_gvisor_verified: true, images: [{ entrant_id: "amde_v7_1_automl", image_digest: `sha256:${"a".repeat(64)}`, runtime_used: "runsc", container_smoke_passed: true }] },
    }),
  }), env);
  assert.equal(deniedRemoteRes.status, 403);

  const digest = `sha256:${"b".repeat(64)}`;
  const localQualRes = await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/control/local/qualifications/register", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${env.GC2_ADMIN_TOKEN}` },
    body: JSON.stringify({
      report: { qualification_status: "QUALIFIED_GVISOR_SANDBOXED", local_gvisor_verified: true, images: [{ entrant_id: "amde_v7_1_automl", image_digest: digest, runtime_used: "runsc", container_smoke_passed: true }] },
    }),
  }), env);
  assert.equal(localQualRes.status, 201);

  const selfHostedTask = {
    task_id: "t1",
    stage: "stage_a_screening",
    cohort_id: "stage_a_screening:oml_kr_vs_kp:s101",
    cohort_position: 1,
    entrant_id: "amde_v7_1_automl",
    dataset_id: "oml_kr_vs_kp",
    task_type: "binary",
    category: "iid_classification",
    primary_metric: "roc_auc",
    split_kind: "iid",
    tier: "small",
    budget_s: 60,
    seed: 101,
    shard_id: 0,
    order_index: 1,
    approved_image_digest: digest,
  };
  const selfHostedSchedSha = sha(canonicalJson([{
    budget_s: 60, cohort_id: selfHostedTask.cohort_id, cohort_position: 1, dataset_id: "oml_kr_vs_kp",
    entrant_id: "amde_v7_1_automl", order_index: 1, seed: 101, stage: "stage_a_screening", tier: "small",
  }]));
  const selfHostedManifestSha = sha(canonicalJson([{
    approved_image_digest: digest, budget_s: 60, category: "iid_classification", cohort_id: selfHostedTask.cohort_id,
    cohort_position: 1, dataset_id: "oml_kr_vs_kp", entrant_id: "amde_v7_1_automl", order_index: 1,
    primary_metric: "roc_auc", seed: 101, shard_id: 0, split_kind: "iid", stage: "stage_a_screening",
    task_id: "t1", task_type: "binary", tier: "small",
  }]));
  const enqRes = await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/control/campaigns/enqueue", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${env.GC2_ADMIN_TOKEN}` },
    body: JSON.stringify({
      campaign_id: "GC2-SELFHOSTED-TEST",
      officiality: "OFFICIAL_SANDBOXED",
      scheduler_version: "2.2.0-neutral-balanced-latin",
      frozen_config_sha256: "a".repeat(64),
      schedule_sha256: selfHostedSchedSha,
      task_manifest_sha256: selfHostedManifestSha,
      tasks: [selfHostedTask],
    }),
  }), env);
  assert.equal(enqRes.status, 201);

  const refDenied = await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/control/local/referee-session", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${env.GC2_ADMIN_TOKEN}`, "X-GC2-Referee-Secret": env.GC2_ADMIN_TOKEN },
    body: JSON.stringify({ campaign_id: "GC2-SELFHOSTED-TEST" }),
  }), env);
  assert.equal(refDenied.status, 401);

  const refOk = await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/control/local/referee-session", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${env.GC2_ADMIN_TOKEN}`, "X-GC2-Referee-Secret": env.GC2_SELF_HOSTED_REFEREE_SECRET },
    body: JSON.stringify({ campaign_id: "GC2-SELFHOSTED-TEST" }),
  }), env);
  assert.equal(refOk.status, 201);
  const refBody = await refOk.json();
  assert.ok(refBody.referee_token);

  // Canary DEMO_NON_OFFICIAL campaign must NOT consume OFFICIAL_SANDBOXED 1,350 budget and its referee session cannot cross lanes
  const canaryEnq = await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/control/campaigns/enqueue", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${env.GC2_ADMIN_TOKEN}` },
    body: JSON.stringify({
      campaign_id: "GC2-CANARY-ISOLATED",
      officiality: "DEMO_NON_OFFICIAL",
      tasks: [{ task_id: "canary-1", stage: "stage_a_screening", entrant_id: "amde_v7_1_automl", dataset_id: "oml_diabetes", task_type: "binary", primary_metric: "roc_auc" }],
    }),
  }), env);
  assert.equal(canaryEnq.response?.status ?? canaryEnq.status, 201);
  const officialResRow = db.prepare("SELECT COALESCE(SUM(scheduled_count),0) AS n FROM cluster_budget_reservations WHERE officiality='OFFICIAL_SANDBOXED'").first();
  assert.equal(Number(officialResRow.n), 1);

  const demoRefOk = await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/control/local/referee-session", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${env.GC2_ADMIN_TOKEN}`, "X-GC2-Referee-Secret": env.GC2_SELF_HOSTED_REFEREE_SECRET },
    body: JSON.stringify({ campaign_id: "GC2-CANARY-ISOLATED" }),
  }), env);
  assert.equal(demoRefOk.status, 201);
  const demoRefBody = await demoRefOk.json();
  assert.equal(demoRefBody.officiality, "DEMO_NON_OFFICIAL");
  // Demo referee session cannot claim official tasks
  const crossClaim = await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/control/referee/claim", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${demoRefBody.referee_token}` },
    body: JSON.stringify({ campaign_id: "GC2-SELFHOSTED-TEST", officiality: "OFFICIAL_SANDBOXED" }),
  }), env);
  assert.equal(crossClaim.status, 401);

  // Trusted Option-A leaderboard publication requires referee secret and remains lane-separated
  const pubRes = await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/control/local/leaderboards/publish", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${env.GC2_ADMIN_TOKEN}`, "X-GC2-Referee-Secret": env.GC2_SELF_HOSTED_REFEREE_SECRET },
    body: JSON.stringify({
      campaign_id: "GC2-CANARY-ISOLATED",
      officiality: "DEMO_NON_OFFICIAL",
      stage: "StageB",
      payload: {
        verdict: "INCOMPLETE",
        exploratory_only: true,
        reason: "Canary Option-A check",
        leaderboards: { overall_complete_automl: [{ rank: 1, entrant_id: "amde_v7_1_automl", composite_score: 0.51, completion_rate: 1.0 }] },
      },
    }),
  }), env);
  assert.equal(pubRes.status, 200);
  const demoLb = await (await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/leaderboards?officiality=demo&campaign_id=GC2-CANARY-ISOLATED&stage=StageB"), env)).json();
  assert.equal(demoLb.analysis_status, "TRUSTED_OPTION_A_VERIFIED");
  assert.equal(demoLb.leaderboards.overall_complete_automl[0].entrant_id, "amde_v7_1_automl");
  const offLb = await (await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/leaderboards?campaign_id=GC2-SELFHOSTED-TEST&stage=StageB"), env)).json();
  assert.equal(offLb.analysis_status, "TRUSTED_STATISTICAL_ANALYSIS_NOT_AVAILABLE");

  // Overview campaign_status reports OFFICIALLY_OPENED before runs start and never REGISTRATION_OPEN
  const ovBefore = await (await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/overview?campaign_id=GC2-SELFHOSTED-TEST"), env)).json();
  assert.equal(ovBefore.campaign_status, "OFFICIALLY_OPENED");

  // Interruption recovery: EVALUATING task can still be claimed by referee even if worker lease_expires_utc passed
  const wtRes = await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/control/local/worker-token", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${env.GC2_ADMIN_TOKEN}` },
    body: JSON.stringify({ worker_id: "w-local-1", campaign_id: "GC2-SELFHOSTED-TEST", officiality: "OFFICIAL_SANDBOXED" }),
  }), env);
  assert.equal(wtRes.status, 201);
  const wtBody = await wtRes.json();
  const leaseRes = await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/control/tasks/lease", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${wtBody.worker_token}` },
    body: JSON.stringify({ worker_id: "w-local-1", campaign_id: "GC2-SELFHOSTED-TEST", officiality: "OFFICIAL_SANDBOXED" }),
  }), env);
  assert.equal(leaseRes.status, 200);
  const leasedTask = (await leaseRes.json()).task;
  assert.ok(leasedTask);
  const artObj = { task_id: leasedTask.task_id, y_test_pred: [0, 1], y_test_absent_verified: true };
  artObj.prediction_artifact_sha256 = sha(canonicalJson(artObj));
  const artSorted = canonicalJson(artObj);
  const artBytes = new TextEncoder().encode(artSorted);
  const artUp = await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/control/tasks/artifact", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${wtBody.worker_token}` },
    body: JSON.stringify({
      task_id: leasedTask.task_id,
      worker_id: "w-local-1",
      lease_id: leasedTask.lease_id,
      attempt_number: 1,
      prediction_artifact_sha256: artObj.prediction_artifact_sha256,
      artifact_sha256: sha(artBytes),
      size_bytes: artBytes.byteLength,
      artifact_format: "application/json",
      approved_image_digest: digest,
      artifact_metadata: {
        entrant_id: "amde_v7_1_automl",
        dataset_id: "oml_kr_vs_kp",
        dataset_content_sha256: "a".repeat(64),
        seed: 101,
        execution_kind: "REAL_GVISOR_CONTAINER",
        docker_runtime: "runsc",
        image_digest: digest,
        y_test_absent_verified: true,
      },
      artifact: artObj,
    }),
  }), env);
  assert.equal(artUp.status, 202);
  // Overview before leasing still reports queued scheduler tasks from cluster_tasks (`ovBefore.queued_jobs === 1`)
  assert.equal(ovBefore.queued_jobs, 1);
  assert.equal(ovBefore.scheduled_tasks_total, 1);

  const ovRunning = await (await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/overview?campaign_id=GC2-SELFHOSTED-TEST"), env)).json();
  assert.equal(ovRunning.campaign_status, "RUNNING");
  assert.equal(ovRunning.queued_jobs, 0);
  assert.equal(ovRunning.running_jobs, 1);
  assert.equal(ovRunning.executing_entrants, 1);

  // Provisional official snapshot keeps verdict=INCOMPLETE and PROVISIONAL_EXPLORATORY_REFEREE_VERIFIED analysis_status
  const provPub = await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/control/local/leaderboards/publish", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${env.GC2_ADMIN_TOKEN}`, "X-GC2-Referee-Secret": env.GC2_SELF_HOSTED_REFEREE_SECRET },
    body: JSON.stringify({
      campaign_id: "GC2-SELFHOSTED-TEST",
      officiality: "OFFICIAL_SANDBOXED",
      stage: "StageB",
      payload: {
        provisional: true,
        verdict: "INCOMPLETE",
        exploratory_only: true,
        reason: "Provisional Stage A screening only",
        leaderboards: { overall_complete_automl: [{ rank: 1, entrant_id: "entrant-x", composite_score: null, composite_status: "INCOMPLETE_COMPONENTS", completion_rate: 1.0 }] },
      },
    }),
  }), env);
  assert.equal(provPub.status, 200);
  const offProv = await (await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/leaderboards?campaign_id=GC2-SELFHOSTED-TEST&stage=StageB"), env)).json();
  assert.equal(offProv.analysis_status, "PROVISIONAL_EXPLORATORY_REFEREE_VERIFIED");
  assert.equal(offProv.provisional, true);
  assert.equal(offProv.verdict, "INCOMPLETE");
  db.prepare("UPDATE cluster_tasks SET lease_expires_utc='2000-01-01T00:00:00Z' WHERE task_id=?").run(leasedTask.task_id);
  const recoveredClaim = await worker.fetch(new Request("http://127.0.0.1:8787/api/v2/control/referee/claim", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${refBody.referee_token}` },
    body: JSON.stringify({ campaign_id: "GC2-SELFHOSTED-TEST", task_id: leasedTask.task_id, officiality: "OFFICIAL_SANDBOXED" }),
  }), env);
  assert.equal(recoveredClaim.status, 200);
  assert.equal((await recoveredClaim.json()).task.task_id, leasedTask.task_id);
  db.close();
});

test("T8 + T9: Control Plane SQL lease order matches frozen schedule and retry recovery preserves order_index", async () => {
  const { db, env } = fixture({
    GC2_EXECUTION_PROFILE: "SELF_HOSTED_LOCAL",
    GC2_ADMIN_TOKEN: "local-admin-secret-at-least-24-chars",
    GC2_SELF_HOSTED_REFEREE_SECRET: "local-referee-secret-diff-24-chars",
  });
  const localFetch = (path, body, token) => worker.fetch(new Request(`http://127.0.0.1:8787${path}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify(body),
  }), env);

  const entrants = ["pycaret_automl", "flaml_automl", "h2o_automl_oss", "amde_v7_1_automl"];
  const digests = Object.fromEntries(entrants.map((eid, idx) => [eid, `sha256:${String(idx + 1).repeat(64)}`]));
  const cid = "CP-CONFORMANCE-T8-T9";
  const qualRes = await localFetch("/api/v2/control/local/qualifications/register", {
    report: {
      qualification_status: "QUALIFIED_GVISOR_SANDBOXED",
      local_gvisor_verified: true,
      images: entrants.map((entrant_id) => ({
        entrant_id,
        image_digest: digests[entrant_id],
        runtime_used: "runsc",
        container_smoke_passed: true,
      })),
    },
  }, env.GC2_ADMIN_TOKEN);
  assert.equal(qualRes.status, 201);

  // Balanced 4-cohort x 4-entrant = 16-task interleaved Latin schedule (alphabetical differs from order_index)
  const cohorts = [
    ["pycaret_automl", "flaml_automl", "h2o_automl_oss", "amde_v7_1_automl"],
    ["amde_v7_1_automl", "pycaret_automl", "flaml_automl", "h2o_automl_oss"],
    ["h2o_automl_oss", "amde_v7_1_automl", "pycaret_automl", "flaml_automl"],
    ["flaml_automl", "h2o_automl_oss", "amde_v7_1_automl", "pycaret_automl"],
  ];
  const scheduled = [];
  let ord = 1;
  cohorts.forEach((orderEntrants, cIdx) => {
    orderEntrants.forEach((eid, posZero) => {
      scheduled.push({
        task_id: `${cid}_sA_${eid}_ds${cIdx}`,
        stage: "stage_a_screening",
        cohort_id: `stage_a_screening:ds${cIdx}:s${101 + cIdx}`,
        cohort_position: posZero + 1,
        entrant_id: eid,
        dataset_id: `ds${cIdx}`,
        task_type: "binary",
        category: "iid_classification",
        primary_metric: "roc_auc",
        split_kind: "iid",
        tier: "small",
        budget_s: 60,
        seed: 101 + cIdx,
        shard_id: 0,
        order_index: ord++,
        approved_image_digest: digests[eid],
      });
    });
  });

  const computeSchedSha = (list) => sha(canonicalJson([...list].sort((a, b) => a.order_index - b.order_index).map((t) => ({
    budget_s: t.budget_s, cohort_id: t.cohort_id, cohort_position: t.cohort_position, dataset_id: t.dataset_id,
    entrant_id: t.entrant_id, order_index: t.order_index, seed: t.seed, stage: t.stage, tier: t.tier,
  }))));
  const computeManifestSha = (list) => sha(canonicalJson([...list].sort((a, b) => a.order_index - b.order_index).map((t) => ({
    approved_image_digest: t.approved_image_digest, budget_s: t.budget_s, category: t.category, cohort_id: t.cohort_id,
    cohort_position: t.cohort_position, dataset_id: t.dataset_id, entrant_id: t.entrant_id, order_index: t.order_index,
    primary_metric: t.primary_metric, seed: t.seed, shard_id: t.shard_id, split_kind: t.split_kind, stage: t.stage,
    task_id: t.task_id, task_type: t.task_type, tier: t.tier,
  }))));

  const validSchedSha = computeSchedSha(scheduled);
  const validManifestSha = computeManifestSha(scheduled);
  const frozenCfgSha = "c".repeat(64);
  const basePayload = {
    campaign_id: cid,
    officiality: "OFFICIAL_SANDBOXED",
    scheduler_version: "2.2.0-neutral-balanced-latin",
    frozen_config_sha256: frozenCfgSha,
    schedule_sha256: validSchedSha,
    task_manifest_sha256: validManifestSha,
    tasks: scheduled,
  };

  // P0 negative enforcement matrix (11 invalid official payloads must return 400)
  const invalidCases = [
    ["missing scheduler_version", (() => { const x = { ...basePayload, campaign_id: `${cid}-NOV` }; delete x.scheduler_version; return x; })()],
    ["unknown scheduler_version", { ...basePayload, campaign_id: `${cid}-UNK`, scheduler_version: "2.0.0-legacy" }],
    ["missing schedule_sha256", (() => { const x = { ...basePayload, campaign_id: `${cid}-NOSHA` }; delete x.schedule_sha256; return x; })()],
    ["incorrect schedule_sha256", { ...basePayload, campaign_id: `${cid}-BADSHA`, schedule_sha256: "0".repeat(64) }],
    ["incorrect task_manifest_sha256", { ...basePayload, campaign_id: `${cid}-BADMAN`, task_manifest_sha256: "1".repeat(64) }],
    ["task_id tampering detected", (() => {
      const mod = scheduled.map((t, idx) => (idx === 0 ? { ...t, task_id: "tampered_task_id" } : t));
      return { ...basePayload, campaign_id: `${cid}-TID`, tasks: mod };
    })()],
    ["image_digest tampering detected", (() => {
      const mod = scheduled.map((t, idx) => (idx === 0 ? { ...t, approved_image_digest: `sha256:${"9".repeat(64)}` } : t));
      return { ...basePayload, campaign_id: `${cid}-IMG`, schedule_sha256: computeSchedSha(mod), tasks: mod };
    })()],
    ["order_index tampering detected", (() => {
      const mod = scheduled.map((t, idx) => (idx === 0 ? { ...t, order_index: 2 } : idx === 1 ? { ...t, order_index: 1 } : t));
      return { ...basePayload, campaign_id: `${cid}-ORD`, tasks: mod };
    })()],
    ["non-contiguous order_index rejected", (() => {
      const mod = scheduled.map((t, idx) => (idx === scheduled.length - 1 ? { ...t, order_index: scheduled.length + 1 } : t));
      return { ...basePayload, campaign_id: `${cid}-GAP`, schedule_sha256: computeSchedSha(mod), task_manifest_sha256: computeManifestSha(mod), tasks: mod };
    })()],
    ["duplicate or missing cohort entrant rejected", (() => {
      const mod = scheduled.map((t, idx) => (idx === 1 ? { ...t, task_id: `${t.task_id}_dup`, entrant_id: scheduled[0].entrant_id, approved_image_digest: scheduled[0].approved_image_digest } : t));
      return { ...basePayload, campaign_id: `${cid}-DUPENT`, schedule_sha256: computeSchedSha(mod), task_manifest_sha256: computeManifestSha(mod), tasks: mod };
    })()],
    ["unbalanced fixed-position schedule rejected", (() => {
      const fixedOrder = ["pycaret_automl", "flaml_automl", "h2o_automl_oss", "amde_v7_1_automl"];
      const unbal = [];
      let o = 1;
      for (let c = 0; c < 4; c++) {
        fixedOrder.forEach((eid, pZero) => {
          unbal.push({
            task_id: `${cid}_UNB_${eid}_${c}`, stage: "stage_a_screening", cohort_id: `stage_a_screening:ds${c}:s${101 + c}`,
            cohort_position: pZero + 1, entrant_id: eid, dataset_id: `ds${c}`, task_type: "binary", category: "iid_classification",
            primary_metric: "roc_auc", split_kind: "iid", tier: "small", budget_s: 60, seed: 101 + c, shard_id: 0, order_index: o++,
            approved_image_digest: digests[eid],
          });
        });
      }
      return { ...basePayload, campaign_id: `${cid}-UNBAL`, schedule_sha256: computeSchedSha(unbal), task_manifest_sha256: computeManifestSha(unbal), tasks: unbal };
    })()],
  ];
  for (const [label, badBody] of invalidCases) {
    const res = await localFetch("/api/v2/control/campaigns/enqueue", badBody, env.GC2_ADMIN_TOKEN);
    assert.equal(res.status, 400, `Expected 400 for ${label}, got ${res.status}`);
  }

  const enqRes = await localFetch("/api/v2/control/campaigns/enqueue", {
    ...basePayload,
    spec: { scheduler_version: "2.2.0-neutral-balanced-latin", frozen_config_sha256: frozenCfgSha },
  }, env.GC2_ADMIN_TOKEN);
  assert.equal(enqRes.status, 201);
  const enqBody = await enqRes.json();
  assert.equal(enqBody.scheduler_version, "2.2.0-neutral-balanced-latin");
  assert.equal(enqBody.schedule_sha256, validSchedSha);
  assert.equal(enqBody.task_manifest_sha256, validManifestSha);
  assert.equal(enqBody.schedule_provenance, "VERIFIED_NEUTRAL_BALANCED_LATIN");

  const storedCampaign = JSON.parse(db.prepare("SELECT spec_json FROM campaigns WHERE campaign_id=?").get(cid).spec_json);
  assert.equal(storedCampaign.scheduler_version, "2.2.0-neutral-balanced-latin");
  assert.equal(storedCampaign.schedule_sha256, validSchedSha);
  assert.equal(storedCampaign.task_manifest_sha256, validManifestSha);
  assert.equal(storedCampaign.frozen_config_sha256, frozenCfgSha);

  // Verify GET /api/v2/campaigns/schedule-provenance recomputes exact hashes from live D1 rows
  const provRes = await worker.fetch(new Request(`http://127.0.0.1:8787/api/v2/campaigns/schedule-provenance?campaign_id=${cid}`, { method: "GET" }), env);
  assert.equal(provRes.status, 200);
  const provBody = await provRes.json();
  assert.equal(provBody.recomputed_schedule_sha256, validSchedSha);
  assert.equal(provBody.recomputed_task_manifest_sha256, validManifestSha);
  assert.equal(provBody.stored_schedule_sha256, validSchedSha);
  assert.equal(provBody.stored_task_manifest_sha256, validManifestSha);

  // Register 4 qualified workers (max_concurrency=1 each) and verify SQL lease order matches scheduled order_index 1..4
  const workers = [];
  for (let i = 0; i < 4; i++) {
    const wid = `w-conform-${i}`;
    const wtRes = await localFetch("/api/v2/control/local/worker-token", {
      worker_id: wid,
      campaign_id: cid,
      officiality: "OFFICIAL_SANDBOXED",
    }, env.GC2_ADMIN_TOKEN);
    assert.equal(wtRes.status, 201);
    const { worker_token: wt } = await wtRes.json();
    workers.push({ wid, wt });
  }

  // Lease first 4 tasks sequentially -> must match cohort 0 order_index 1..4 exactly (NOT alphabetical!)
  const leasedFirstBatch = [];
  for (let i = 0; i < 4; i++) {
    const res = await localFetch("/api/v2/control/tasks/lease", {
      worker_id: workers[i].wid,
      campaign_id: cid,
      officiality: "OFFICIAL_SANDBOXED",
      lease_ttl_s: 300,
    }, workers[i].wt);
    assert.equal(res.status, 200);
    const payload = await res.json();
    assert.ok(payload.task, `Expected task for worker ${workers[i].wid}`);
    assert.equal(Number(payload.task.planned_order_index), i + 1);
    assert.ok(payload.task.lease_acquired_utc);
    assert.equal(Number(payload.task.retry_attempt), 1);
    leasedFirstBatch.push(payload.task);
  }
  assert.deepEqual(leasedFirstBatch.map((t) => t.task_id), scheduled.slice(0, 4).map((t) => t.task_id));

  // T9: Expire task #2 (flaml_automl at order_index=2) and reap -> contingency retry preserves order_index=2 & runs before >=5
  const expiredTask = leasedFirstBatch[1];
  db.prepare("UPDATE cluster_tasks SET lease_expires_utc='2000-01-01T00:00:00Z' WHERE task_id=?").run(expiredTask.task_id);
  const reapRes = await localFetch("/api/v2/control/tasks/reap", {}, env.GC2_ADMIN_TOKEN);
  assert.equal(reapRes.status, 200);
  const reapedRow = db.prepare("SELECT order_index, state, attempt_number FROM cluster_tasks WHERE task_id=?").get(expiredTask.task_id);
  assert.equal(Number(reapedRow.order_index), 2);
  assert.equal(reapedRow.state, "QUEUED");
  assert.equal(Number(reapedRow.attempt_number), 2);

  // Release slots for tasks 1,3,4 and confirm next lease gets order_index=2 (attempt 2), then concurrent Promise.all on 5..8 produces zero duplicates
  db.prepare("UPDATE cluster_tasks SET state='COMPLETED' WHERE task_id IN (?,?,?)").run(
    leasedFirstBatch[0].task_id,
    leasedFirstBatch[2].task_id,
    leasedFirstBatch[3].task_id
  );
  db.prepare("UPDATE cluster_worker_lease_slots SET active=0").run();

  const retryLeaseRes = await localFetch("/api/v2/control/tasks/lease", {
    worker_id: workers[0].wid,
    campaign_id: cid,
    officiality: "OFFICIAL_SANDBOXED",
    lease_ttl_s: 300,
  }, workers[0].wt);
  const retryTask = (await retryLeaseRes.json()).task;
  assert.equal(retryTask.task_id, expiredTask.task_id);
  assert.equal(Number(retryTask.attempt_number), 2);
  assert.equal(Number(retryTask.retry_attempt), 2);
  assert.equal(Number(retryTask.order_index), 2);
  assert.equal(Number(retryTask.planned_order_index), 2);
  db.prepare("UPDATE cluster_tasks SET state='COMPLETED' WHERE task_id=?").run(retryTask.task_id);
  db.prepare("UPDATE cluster_worker_lease_slots SET active=0 WHERE task_id=?").run(retryTask.task_id);

  // Concurrent Promise.all lease race across 4 workers must claim distinct order_index 5..8 without duplicates
  const concurrentRes = await Promise.all(
    workers.map((w) =>
      localFetch("/api/v2/control/tasks/lease", {
        worker_id: w.wid,
        campaign_id: cid,
        officiality: "OFFICIAL_SANDBOXED",
        lease_ttl_s: 300,
      }, w.wt).then((r) => r.json())
    )
  );
  const concTasks = concurrentRes.map((r) => r.task);
  assert.ok(concTasks.every((t) => t && t.task_id), "Concurrent lease race returned null while queued tasks existed");
  assert.equal(new Set(concTasks.map((t) => t.task_id)).size, 4, "Concurrent lease produced duplicate task leases");
  assert.deepEqual(
    concTasks.map((t) => Number(t.planned_order_index)).sort((a, b) => a - b),
    [5, 6, 7, 8]
  );
  db.prepare("UPDATE cluster_tasks SET state='COMPLETED' WHERE order_index BETWEEN 5 AND 8").run();
  db.prepare("UPDATE cluster_worker_lease_slots SET active=0").run();

  // Remaining sequential 9..16 must match scheduled.slice(8)
  const tailOrder = [];
  for (let i = 0; i < 8; i++) {
    const res = await localFetch("/api/v2/control/tasks/lease", {
      worker_id: workers[0].wid,
      campaign_id: cid,
      officiality: "OFFICIAL_SANDBOXED",
      lease_ttl_s: 300,
    }, workers[0].wt);
    assert.equal(res.status, 200);
    const body = await res.json();
    tailOrder.push(body.task);
    db.prepare("UPDATE cluster_tasks SET state='COMPLETED' WHERE task_id=?").run(body.task.task_id);
    db.prepare("UPDATE cluster_worker_lease_slots SET active=0 WHERE task_id=?").run(body.task.task_id);
  }
  assert.deepEqual(tailOrder.map((t) => t.task_id), scheduled.slice(8).map((t) => t.task_id));
  db.close();
});

test.after(() => { globalThis.fetch = originalFetch; });
