/**
 * AMDE Global Championship II (Protocol 2.0.0)
 * Cloudflare Workers + D1 Control Plane & Public Read-Only Observatory API (Free Tier)
 */

const GENESIS_HASH = "0".repeat(64);
const MAX_BUDGET_CAP = 1367;
const MAX_SCHEDULED_BUDGET = 1350;
const MAX_CONTINGENCY_RESERVE = 17;
const MAX_BLOB_BYTES = 32768; // Compact free-tier bound (~32 KB max per evidence blob)
const MAX_REQUEST_BYTES = 262144;
const MAX_REMOTE_ARTIFACT_BYTES = 64 * 1024 * 1024;
const WORKER_TOKEN_TTL_SECONDS = 900;
const OIDC_ISSUER = "https://token.actions.githubusercontent.com";
const DEFAULT_OIDC_AUDIENCE = "https://amde-gc2-control-plane";
const TERMINAL_STATES = new Set(["COMPLETED", "FAILED", "CANCELLED"]);

const SECURITY_HEADERS = {
  "Content-Security-Policy":
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'none'",
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Referrer-Policy": "no-referrer",
  "Permissions-Policy": "geolocation=(), camera=(), microphone=(), payment=(), usb=()",
  "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
};

function utcNow() {
  return new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
}

function addSecondsIso(sec) {
  return new Date(Date.now() + Math.max(30, Number(sec || 180)) * 1000).toISOString().replace(/\.\d{3}Z$/, "Z");
}

function canonicalSort(obj) {
  if (obj === null || typeof obj !== "object") return obj;
  if (Array.isArray(obj)) return obj.map(canonicalSort);
  const out = {};
  for (const k of Object.keys(obj).sort()) {
    out[k] = canonicalSort(obj[k]);
  }
  return out;
}

async function sha256Hex(input) {
  const bytes = typeof input === "string" ? new TextEncoder().encode(input) : input;
  const buf = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(buf))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

const NEUTRAL_SCHEDULER_VERSION = "2.2.0-neutral-balanced-latin";
const VALID_SCHEDULER_TIERS = new Set(["small", "medium", "large"]);

function isHex64(val) {
  return typeof val === "string" && /^[a-f0-9]{64}$/.test(val.toLowerCase());
}

async function computeCanonicalScheduleSha256(tasks) {
  const ordered = [...tasks].sort((a, b) => Number(a.order_index) - Number(b.order_index));
  const rows = ordered.map((t) =>
    canonicalSort({
      order_index: Number(t.order_index),
      stage: String(t.stage),
      cohort_id: String(t.cohort_id || ""),
      cohort_position: Number(t.cohort_position || 0),
      dataset_id: String(t.dataset_id),
      seed: Number(t.seed),
      entrant_id: String(t.entrant_id),
      tier: String(t.tier || "small"),
      budget_s: Number(t.budget_s),
    })
  );
  return sha256Hex(JSON.stringify(rows));
}

async function computeCanonicalTaskManifestSha256(tasks) {
  const ordered = [...tasks].sort((a, b) => Number(a.order_index) - Number(b.order_index));
  const rows = ordered.map((t) =>
    canonicalSort({
      approved_image_digest: t.approved_image_digest == null ? "" : String(t.approved_image_digest).toLowerCase(),
      budget_s: Number(t.budget_s),
      category: String(t.category || "iid_classification"),
      cohort_id: String(t.cohort_id || ""),
      cohort_position: Number(t.cohort_position || 0),
      dataset_id: String(t.dataset_id),
      entrant_id: String(t.entrant_id),
      order_index: Number(t.order_index),
      primary_metric: String(t.primary_metric || "roc_auc"),
      seed: Number(t.seed),
      shard_id: Number(t.shard_id ?? 0),
      split_kind: String(t.split_kind || "iid"),
      stage: String(t.stage),
      task_id: String(t.task_id),
      task_type: String(t.task_type || ""),
      tier: String(t.tier || "small"),
    })
  );
  return sha256Hex(JSON.stringify(rows));
}

function validateOfficialNeutralSchedule(sortedTasks) {
  for (let i = 0; i < sortedTasks.length; i++) {
    if (Number(sortedTasks[i].order_index) !== i + 1) {
      return `order_index sequence must be contiguous 1..${sortedTasks.length}; found ${sortedTasks[i].order_index} at position ${i + 1}.`;
    }
  }
  const entrantSet = new Set(sortedTasks.map((t) => t.entrant_id));
  const kEntrants = entrantSet.size;
  if (kEntrants < 1) return "Official schedule must contain at least 1 entrant.";

  const cohorts = new Map();
  for (const t of sortedTasks) {
    if (!/^[A-Za-z0-9_.:-]{1,128}$/.test(String(t.cohort_id || ""))) {
      return `Task ${t.task_id} missing valid cohort_id.`;
    }
    if (!Number.isSafeInteger(Number(t.cohort_position)) || Number(t.cohort_position) < 1 || Number(t.cohort_position) > kEntrants) {
      return `Task ${t.task_id} has invalid cohort_position=${t.cohort_position} for K=${kEntrants}.`;
    }
    if (!VALID_SCHEDULER_TIERS.has(String(t.tier || ""))) {
      return `Task ${t.task_id} has unsupported tier=${t.tier}.`;
    }
    if (!t.task_type || !t.category || !t.primary_metric || !t.split_kind) {
      return `Task ${t.task_id} is missing immutable definition metadata (task_type/category/primary_metric/split_kind).`;
    }
    if (!cohorts.has(t.cohort_id)) cohorts.set(t.cohort_id, []);
    cohorts.get(t.cohort_id).push(t);
  }

  const globalPos = new Map();
  const stagePos = new Map();
  for (const eid of entrantSet) {
    globalPos.set(eid, Array(kEntrants).fill(0));
  }

  for (const [cohortId, members] of cohorts.entries()) {
    if (members.length !== kEntrants) {
      return `Cohort ${cohortId} has ${members.length} tasks; expected complete coverage of ${kEntrants} entrants.`;
    }
    const orderedMembers = [...members].sort((a, b) => a.order_index - b.order_index);
    const ref = orderedMembers[0];
    const seenEntrants = new Set();
    for (let p = 0; p < orderedMembers.length; p++) {
      const m = orderedMembers[p];
      if (seenEntrants.has(m.entrant_id)) {
        return `Cohort ${cohortId} contains duplicate entrant ${m.entrant_id}.`;
      }
      seenEntrants.add(m.entrant_id);
      if (Number(m.cohort_position) !== p + 1) {
        return `Cohort ${cohortId} member ${m.task_id} has cohort_position=${m.cohort_position}; expected ${p + 1}.`;
      }
      if (
        m.stage !== ref.stage ||
        m.dataset_id !== ref.dataset_id ||
        Number(m.seed) !== Number(ref.seed) ||
        m.tier !== ref.tier ||
        Number(m.budget_s) !== Number(ref.budget_s)
      ) {
        return `Cohort ${cohortId} has mismatched task parameters across entrants.`;
      }
      globalPos.get(m.entrant_id)[p] += 1;
      if (!stagePos.has(m.stage)) {
        const sMap = new Map();
        for (const eid of entrantSet) sMap.set(eid, Array(kEntrants).fill(0));
        stagePos.set(m.stage, sMap);
      }
      stagePos.get(m.stage).get(m.entrant_id)[p] += 1;
    }
    if (seenEntrants.size !== kEntrants) {
      return `Cohort ${cohortId} has incomplete entrant coverage.`;
    }
  }

  for (const [eid, counts] of globalPos.entries()) {
    const diff = Math.max(...counts) - Math.min(...counts);
    if (diff > 1) {
      return `Position-balance invariant violated for entrant ${eid}: max-min diff=${diff} > 1.`;
    }
  }
  for (const [st, sMap] of stagePos.entries()) {
    for (const [eid, counts] of sMap.entries()) {
      const diff = Math.max(...counts) - Math.min(...counts);
      if (diff > 1) {
        return `Stage ${st} position-balance invariant violated for entrant ${eid}: max-min diff=${diff} > 1.`;
      }
    }
  }
  return null;
}

function buildCompactCohortManifest(sortedTasks) {
  const cohorts = [];
  const cohortIdx = new Map();
  const entries = [];
  for (const t of sortedTasks) {
    const cid = String(t.cohort_id || `${t.stage}:${t.dataset_id}:s${t.seed}`);
    if (!cohortIdx.has(cid)) {
      cohortIdx.set(cid, cohorts.length);
      cohorts.push(cid);
    }
    entries.push([cohortIdx.get(cid), Number(t.cohort_position || 0)]);
  }
  return { cohorts, entries };
}

function scrubSecrets(val) {
  if (typeof val === "string") {
    return val
      .replace(/(gh[pousr]_[A-Za-z0-9_]{10,}|sk-[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{16})/g, "[REDACTED_TOKEN]")
      .replace(/[A-Za-z]:[/\\](?:Users|Windows|ProgramData|Temp|AppData)[^\s"']*/gi, "[REDACTED_HOST_PATH]")
      .replace(/(?:\/home\/|\/mnt\/|\/Users\/|\/var\/|\/tmp\/|\/opt\/|\/srv\/)[^\s"']+/g, "[REDACTED_HOST_PATH]");
  }
  if (Array.isArray(val)) return val.map(scrubSecrets);
  if (val && typeof val === "object") {
    const out = {};
    for (const [k, v] of Object.entries(val)) {
      if (/(TOKEN|SECRET|PASSWORD|CREDENTIAL|API_KEY|PRIVATE_KEY)/i.test(k)) out[k] = "[REDACTED]";
      else out[k] = scrubSecrets(v);
    }
    return out;
  }
  return val;
}

function corsHeadersFor(request, env) {
  const origin = (request.headers.get("Origin") || "").replace(/\/+$/, "");
  const allowed = String(env.ALLOWED_ORIGINS || "")
    .split(",")
    .map((s) => s.trim().replace(/\/+$/, ""))
    .filter(Boolean);
  if (origin && (allowed.includes(origin) || /^https:\/\/[a-z0-9-]+\.(?:amde-(?:gc2-observatory|autonomous-ml-discovery-engine)\.pages\.dev|lnta17092012\.workers\.dev)$/.test(origin))) {
    return {
      "Access-Control-Allow-Origin": origin,
      "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
      "Access-Control-Allow-Headers": "Accept, Last-Event-ID",
      Vary: "Origin",
    };
  }
  return {};
}

function jsonResponse(payload, status = 200, request = null, env = null, cacheSeconds = 0, allowCredentialResponse = false) {
  const headers = {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": cacheSeconds > 0 ? `public, max-age=${cacheSeconds}` : "no-store",
    ...SECURITY_HEADERS,
    ...(request && env ? corsHeadersFor(request, env) : {}),
  };
  return new Response(JSON.stringify(allowCredentialResponse ? payload : scrubSecrets(payload)), { status, headers });
}

function sanitizeCsvCell(v) {
  if (v === null || v === undefined) return "";
  const s = String(v);
  if (/^[=+\-@\t\r]/.test(s)) return `'${s}`;
  return s;
}

function constantTimeEqual(a, b) {
  const enc = new TextEncoder();
  const ab = enc.encode(String(a || ""));
  const bb = enc.encode(String(b || ""));
  if (ab.length !== bb.length || ab.length === 0) return false;
  let diff = 0;
  for (let i = 0; i < ab.length; i++) diff |= ab[i] ^ bb[i];
  return diff === 0;
}

function bearerToken(request) {
  const auth = request.headers.get("Authorization") || "";
  if (!auth.startsWith("Bearer ")) return "";
  return auth.slice(7).trim();
}

function checkAdminAuth(request, env) {
  const secret = env.GC2_ADMIN_TOKEN || "";
  if (!secret) return false;
  return constantTimeEqual(bearerToken(request), secret);
}

function isSelfHostedLocal(env, request) {
  if (String(env.GC2_EXECUTION_PROFILE || "") !== "SELF_HOSTED_LOCAL") return false;
  if (String(env.GC2_ALLOW_PRODUCTION_OPENING || "") === "1") return false;
  const adminSecret = String(env.GC2_ADMIN_TOKEN || "");
  const refSecret = String(env.GC2_SELF_HOSTED_REFEREE_SECRET || "");
  if (adminSecret.length < 24 || refSecret.length < 24 || constantTimeEqual(adminSecret, refSecret)) return false;
  try {
    const u = new URL(request.url);
    return u.hostname === "127.0.0.1" || u.hostname === "localhost";
  } catch {
    return false;
  }
}

function base64UrlBytes(input) {
  const normalized = String(input).replace(/-/g, "+").replace(/_/g, "/");
  const padded = normalized + "=".repeat((4 - (normalized.length % 4)) % 4);
  const binary = atob(padded);
  return Uint8Array.from(binary, (ch) => ch.charCodeAt(0));
}

function validSha256(value) {
  return typeof value === "string" && /^(?:[a-f0-9]{64}|sha256:[a-f0-9]{64})$/i.test(value);
}

async function verifyGitHubOidc(token, env, workflowRef, requiredEnvironment, reusableWorkflow = null) {
  if (typeof token !== "string" || token.length > 16384) throw new Error("Invalid OIDC token.");
  const parts = token.split(".");
  if (parts.length !== 3) throw new Error("Malformed OIDC token.");
  let header;
  let claims;
  try {
    header = JSON.parse(new TextDecoder().decode(base64UrlBytes(parts[0])));
    claims = JSON.parse(new TextDecoder().decode(base64UrlBytes(parts[1])));
  } catch {
    throw new Error("Malformed OIDC token JSON.");
  }
  if (header.alg !== "RS256" || typeof header.kid !== "string") throw new Error("Unsupported OIDC signature algorithm.");
  const jwksResponse = await fetch("https://token.actions.githubusercontent.com/.well-known/jwks", {
    headers: { Accept: "application/json" },
    cf: { cacheTtl: 300, cacheEverything: true },
  });
  if (!jwksResponse.ok) throw new Error("GitHub OIDC key service unavailable.");
  const jwks = await jwksResponse.json();
  const jwk = Array.isArray(jwks.keys) ? jwks.keys.find((key) => key.kid === header.kid && key.kty === "RSA") : null;
  if (!jwk) throw new Error("Unknown GitHub OIDC signing key.");
  const verifyKey = await crypto.subtle.importKey("jwk", jwk, { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" }, false, ["verify"]);
  const signatureOk = await crypto.subtle.verify(
    "RSASSA-PKCS1-v1_5",
    verifyKey,
    base64UrlBytes(parts[2]),
    new TextEncoder().encode(`${parts[0]}.${parts[1]}`)
  );
  if (!signatureOk) throw new Error("Invalid GitHub OIDC signature.");

  const now = Math.floor(Date.now() / 1000);
  const audience = env.GC2_OIDC_AUDIENCE || DEFAULT_OIDC_AUDIENCE;
  const audiences = Array.isArray(claims.aud) ? claims.aud : [claims.aud];
  const repository = env.GC2_GITHUB_REPOSITORY || "lntangu/AMDE-Autonomous-ML-Discovery-Engine";
  const protectedRef = env.GC2_PROTECTED_REF || "";
  const approvedWorkflowSha = env.GC2_APPROVED_WORKFLOW_SHA || "";
  const configuredEnvironments = new Set([
    env.GC2_QUALIFICATION_ENVIRONMENT || "gc2-qualification",
    env.GC2_GITHUB_ENVIRONMENT || "gc2-official",
    env.GC2_DEMO_ENVIRONMENT || "gc2-demo",
    env.GC2_REFEREE_ENVIRONMENT || "gc2-referee",
  ]);
  if (claims.iss !== OIDC_ISSUER || !audiences.includes(audience)) throw new Error("Wrong GitHub OIDC issuer or audience.");
  if (!Number.isFinite(Number(claims.exp)) || Number(claims.exp) <= now || Number(claims.exp) > now + 600) throw new Error("Expired or overlong GitHub OIDC token.");
  if (claims.nbf !== undefined && (!Number.isFinite(Number(claims.nbf)) || Number(claims.nbf) > now + 30)) throw new Error("GitHub OIDC token is not yet valid.");
  if (claims.iat !== undefined && (!Number.isFinite(Number(claims.iat)) || Number(claims.iat) > now + 30 || now - Number(claims.iat) > 600)) throw new Error("Invalid GitHub OIDC issue time.");
  if (claims.repository !== repository || claims.workflow_ref !== workflowRef || claims.ref !== protectedRef) throw new Error("GitHub OIDC repository, workflow, or protected ref mismatch.");
  if (reusableWorkflow) {
    if (claims.job_workflow_ref !== reusableWorkflow.ref || String(claims.job_workflow_sha || "").toLowerCase() !== reusableWorkflow.sha.toLowerCase()) {
      throw new Error("GitHub OIDC protected reusable workflow ref or immutable SHA mismatch.");
    }
  } else if (claims.job_workflow_ref && claims.job_workflow_ref !== workflowRef) {
    throw new Error("GitHub OIDC reusable workflow identity mismatch.");
  }
  if (!/^[a-f0-9]{40}$/i.test(approvedWorkflowSha) || String(claims.workflow_sha || "").toLowerCase() !== approvedWorkflowSha.toLowerCase()) throw new Error("GitHub OIDC caller workflow SHA is not configured or is not approved.");
  if (claims.environment !== requiredEnvironment || !configuredEnvironments.has(requiredEnvironment)) throw new Error("GitHub OIDC protected environment mismatch.");
  if (!/^[a-f0-9]{40}$/i.test(String(claims.sha || "")) || !/^[a-f0-9]{40}$/i.test(String(claims.workflow_sha || "")) ||
      !/^\d+$/.test(String(claims.run_id || "")) || !/^\d+$/.test(String(claims.run_attempt || ""))) throw new Error("Missing GitHub OIDC commit/run/workflow claims.");
  const expectedSubject = `repo:${repository}:environment:${requiredEnvironment}`;
  if (typeof claims.sub !== "string" || claims.sub !== expectedSubject) throw new Error("GitHub OIDC subject is not bound to the protected repository environment.");
  if (claims.jti !== undefined && (typeof claims.jti !== "string" || claims.jti.length < 8 || claims.jti.length > 256)) throw new Error("Invalid GitHub OIDC replay identifier.");
  if (!claims.jti) claims.jti = await sha256Hex(token);
  return claims;
}

async function authenticateWorker(request, env, action, body = {}) {
  const token = bearerToken(request);
  if (!token || token.length > 512) return null;
  const tokenHash = await sha256Hex(token);
  const credential = await env.GC2_DB.prepare(
    `SELECT c.worker_id, c.campaign_id, c.actions_json, c.identity_subject, c.run_id, c.run_attempt, c.qualification_id, c.image_digest, c.expires_epoch, c.revoked,
            q.revoked AS qualification_revoked, q.expires_epoch AS qualification_expires_epoch, q.report_json AS qualification_report_json
     FROM cluster_worker_credentials c LEFT JOIN cluster_qualifications q ON q.qualification_id=c.qualification_id
     WHERE c.token_sha256 = ?`
  ).bind(tokenHash).first();
  if (!credential || Number(credential.revoked) !== 0 || Number(credential.expires_epoch) <= Math.floor(Date.now() / 1000)) return null;
  if (credential.qualification_id && (credential.qualification_revoked !== 0 || Number(credential.qualification_expires_epoch || 0) <= Math.floor(Date.now() / 1000))) return null;
  let actions;
  try { actions = JSON.parse(credential.actions_json); } catch { return null; }
  if (!Array.isArray(actions) || !actions.includes(action)) return null;
  if (body.worker_id !== undefined && String(body.worker_id) !== credential.worker_id) return null;
  if (body.campaign_id !== undefined && String(body.campaign_id) !== credential.campaign_id) return null;
  return credential;
}

function credentialAllowsImage(credential, imageDigest) {
  if (!credential || typeof imageDigest !== "string" || !/^sha256:[a-f0-9]{64}$/.test(imageDigest)) return false;
  if (credential.image_digest && credential.image_digest === imageDigest) return true;
  if (!credential.qualification_report_json) return false;
  try {
    const report = JSON.parse(credential.qualification_report_json);
    return Array.isArray(report.images) && report.images.some((image) => image.image_digest === imageDigest && image.runtime_used === "runsc" && image.container_smoke_passed === true);
  } catch {
    return false;
  }
}

async function authenticateReferee(request, env) {
  try {
    const reusableRef = String(env.GC2_REFEREE_REUSABLE_WORKFLOW_REF || "");
    const reusableSha = String(env.GC2_REFEREE_REUSABLE_WORKFLOW_SHA || "");
    const callerRef = String(env.GC2_REFEREE_CALLER_WORKFLOW_REF || env.GC2_WORKER_WORKFLOW_REF || "");
    if (!/^lntangu\/AMDE-GC2-Assurance\/.github\/workflows\/referee-evaluate\.yml@[^\s]+$/.test(reusableRef) || !/^[a-f0-9]{40}$/i.test(reusableSha)) return null;
    const claims = await verifyGitHubOidc(
      bearerToken(request),
      env,
      callerRef,
      env.GC2_REFEREE_ENVIRONMENT || "gc2-referee",
      { ref: reusableRef, sha: reusableSha }
    );
    const replayKey = `referee:${claims.jti}`;
    const inserted = await env.GC2_DB.prepare(
      "INSERT INTO cluster_oidc_replays (jti, identity_subject, expires_epoch, consumed_utc) VALUES (?, ?, ?, ?)"
    ).bind(replayKey, claims.sub, Number(claims.exp), utcNow()).run();
    if (Number(inserted?.meta?.changes || 0) !== 1) return null;
    return claims;
  } catch {
    return null;
  }
}

async function authenticateRefereeSession(request, env, action, campaignId = undefined) {
  const token = bearerToken(request);
  if (!token || token.length > 512) return null;
  const tokenHash = await sha256Hex(token);
  let session = await env.GC2_DB.prepare(
    `SELECT token_sha256, identity_subject, repository, workflow_ref, workflow_sha, commit_sha, run_id, run_attempt,
            campaign_id, officiality, actions_json, expires_epoch, revoked
     FROM cluster_referee_sessions WHERE token_sha256=?`
  ).bind(tokenHash).first();
  if (!session && isSelfHostedLocal(env, request)) {
    session = await env.GC2_DB.prepare(
      `SELECT token_sha256, identity_subject, repository, workflow_ref, workflow_sha, commit_sha, run_id, run_attempt,
              campaign_id, officiality, actions_json, expires_epoch, revoked
       FROM cluster_demo_referee_sessions WHERE token_sha256=?`
    ).bind(tokenHash).first();
  }
  if (!session || Number(session.revoked) !== 0 || Number(session.expires_epoch) <= Math.floor(Date.now() / 1000) ||
      (session.campaign_id && campaignId !== undefined && String(campaignId) !== session.campaign_id)) return null;
  let actions;
  try { actions = JSON.parse(session.actions_json); } catch { return null; }
  if (!Array.isArray(actions) || !actions.includes(action)) return null;
  return { ...session, token_sha256: tokenHash };
}

function includeDemoRequested(url) {
  return url.searchParams.get("officiality") === "demo";
}

async function readJsonBody(request, maxBytes = MAX_REQUEST_BYTES) {
  const declared = Number(request.headers.get("Content-Length") || 0);
  if (Number.isFinite(declared) && declared > maxBytes) {
    const error = new Error("Request body exceeds size limit.");
    error.status = 413;
    throw error;
  }
  if (!request.body) return {};
  const reader = request.body.getReader();
  const chunks = [];
  let total = 0;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > maxBytes) {
      await reader.cancel();
      const error = new Error("Request body exceeds size limit.");
      error.status = 413;
      throw error;
    }
    chunks.push(value);
  }
  try {
    const bytes = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength; }
    const parsed = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("JSON object required.");
    return parsed;
  } catch {
    const error = new Error("Malformed JSON request body.");
    error.status = 400;
    throw error;
  }
}

async function readBoundedRawBody(request, maxBytes = MAX_REMOTE_ARTIFACT_BYTES) {
  const declared = Number(request.headers.get("Content-Length") || 0);
  if (!Number.isSafeInteger(declared) || declared < 0 || declared > maxBytes) {
    const error = new Error("Artifact body exceeds size limit.");
    error.status = 413;
    throw error;
  }
  if (!request.body) return new Uint8Array();
  const reader = request.body.getReader();
  const chunks = [];
  let total = 0;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > maxBytes) {
      await reader.cancel();
      const error = new Error("Artifact body exceeds size limit.");
      error.status = 413;
      throw error;
    }
    chunks.push(value);
  }
  const bytes = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength; }
  return bytes;
}

async function allowControlRequest(request, env, now = Date.now()) {
  const token = bearerToken(request);
  const clientIp = request.headers.get("CF-Connecting-IP") || "unknown";
  const scopeKey = `${token ? "token" : "ip"}:${await sha256Hex(token || clientIp)}`;
  const windowStart = Math.floor(now / 60000) * 60;
  const limit = token ? 90 : 20;
  try {
    const row = await env.GC2_DB.prepare(
      `INSERT INTO cluster_rate_limits (scope_key, window_start_epoch, request_count) VALUES (?, ?, 1)
       ON CONFLICT(scope_key, window_start_epoch) DO UPDATE SET request_count=request_count+1
       RETURNING request_count`
    ).bind(scopeKey, windowStart).first();
    return Number(row?.request_count || 0) <= limit;
  } catch {
    return false;
  }
}

function computeAdaptiveConcurrency(vcpu, ramGb) {
  const byCpu = Math.max(1, Math.floor(Number(vcpu || 4) / 4));
  const byRam = Math.max(1, Math.floor(Number(ramGb || 8) / 8));
  return Math.max(1, Math.min(byCpu, byRam));
}

async function finalizeRemoteArtifact(db, env, upload, artifact, metadata, now) {
  const task = await db.prepare("SELECT * FROM cluster_tasks WHERE task_id=?").bind(upload.task_id).first();
  if (!task || task.campaign_id !== upload.campaign_id || task.worker_id !== upload.worker_id || task.lease_id !== upload.lease_id ||
      Number(task.attempt_number) !== Number(upload.attempt_number) || !["LEASED", "RUNNING"].includes(task.state) || Date.parse(task.lease_expires_utc || "") < Date.parse(now)) {
    return { accepted: false, status: 409, error: "Artifact task changed before the atomic finalize step." };
  }
  const attempt = Number(upload.attempt_number);
  const runId = `${task.campaign_id}_${task.stage}_${task.entrant_id}_${task.dataset_id}_s${task.seed}_a${attempt}`;
  const eventInput = {
    event_id: `${runId}_ARTIFACT_${upload.prediction_artifact_sha256.slice(0, 16)}`,
    timestamp_utc: now, campaign_id: task.campaign_id, run_id: runId, attempt_number: attempt,
    officiality: task.officiality, stage: task.stage, entrant_id: task.entrant_id, dataset_id: task.dataset_id,
    task_type: task.task_type, seed: task.seed, worker_id: task.worker_id, event_type: "EVALUATION_STARTED",
    state: "EVALUATING", execution_stage_label: "Prediction artifact stored privately; awaiting trusted referee.",
    progress_measurable: false,
    telemetry: { cpu_pct: Number(artifact.cpu_pct || 0), ram_mb: Number(artifact.peak_rss_mb || 0), elapsed_s: Number(artifact.train_time_s || 0), budget_s: task.budget_s },
    prediction_artifact_sha256: upload.prediction_artifact_sha256, artifact_sha256: upload.artifact_sha256,
  };
  const chain = await prepareChainEvent(db, eventInput, { sql: "task_id=? AND state='EVALUATING' AND prediction_artifact_sha256=?", params: [task.task_id, upload.prediction_artifact_sha256] });
  if (!chain.statement) return { accepted: false, status: 409, error: "Artifact event already exists without its immutable D1 record." };
  const transition = db.prepare(
    `UPDATE cluster_tasks SET state='EVALUATING', prediction_artifact_sha256=?, updated_utc=?
     WHERE task_id=? AND campaign_id=? AND worker_id=? AND lease_id=? AND attempt_number=?
       AND state IN ('LEASED','RUNNING') AND lease_expires_utc>=?
       AND EXISTS (SELECT 1 FROM cluster_artifact_uploads u WHERE u.upload_id=? AND u.state='PENDING')`
  ).bind(upload.prediction_artifact_sha256, now, task.task_id, task.campaign_id, task.worker_id, task.lease_id, attempt, now, upload.upload_id);
  const artifactInsert = db.prepare(
    `INSERT INTO cluster_prediction_artifacts
      (task_id,attempt_number,worker_id,lease_id,image_digest,prediction_artifact_sha256,artifact_json,size_bytes,created_utc,
       artifact_sha256,artifact_id,object_key,artifact_format,artifact_metadata_json)
     SELECT ?,?,?,?,?,?,'{}',?,?,?,?,?,?,? WHERE EXISTS
       (SELECT 1 FROM cluster_tasks WHERE task_id=? AND state='EVALUATING' AND prediction_artifact_sha256=?)`
  ).bind(task.task_id, attempt, task.worker_id, task.lease_id, metadata.image_digest || null, upload.prediction_artifact_sha256,
    Number(upload.size_bytes), now, upload.artifact_sha256, upload.artifact_id, upload.object_key, upload.artifact_format,
    JSON.stringify(canonicalSort(metadata)), task.task_id, upload.prediction_artifact_sha256);
  const runUpdate = db.prepare(
    `UPDATE runs SET state='EVALUATING',execution_stage_label='EVALUATING',updated_utc=?,payload_json=json_set(payload_json,'$.state','EVALUATING','$.execution_stage_label','EVALUATING','$.prediction_artifact_sha256',?,'$.artifact_sha256',?,'$.updated_utc',?)
     WHERE run_id=? AND attempt_number=? AND state IN ('QUEUED','INITIALIZING','RUNNING','EVALUATING')
       AND EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND state='EVALUATING' AND prediction_artifact_sha256=?)`
  ).bind(now, upload.prediction_artifact_sha256, upload.artifact_sha256, now, runId, attempt, task.task_id, upload.prediction_artifact_sha256);
  const releaseSlot = db.prepare(
    `UPDATE cluster_worker_lease_slots SET active=0,released_utc=? WHERE lease_id=? AND worker_id=? AND task_id=? AND active=1
     AND EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND state='EVALUATING' AND prediction_artifact_sha256=?)`
  ).bind(now, task.lease_id, task.worker_id, task.task_id, task.task_id, upload.prediction_artifact_sha256);
  const markStored = db.prepare(
    `UPDATE cluster_artifact_uploads SET state='STORED' WHERE upload_id=? AND state='PENDING'
     AND EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND state='EVALUATING' AND prediction_artifact_sha256=?)`
  ).bind(upload.upload_id, task.task_id, upload.prediction_artifact_sha256);
  const assertion = transactionAssertion(db, `artifact_${crypto.randomUUID()}`,
    `NOT EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND state='EVALUATING' AND prediction_artifact_sha256=?) OR (
      EXISTS (SELECT 1 FROM cluster_prediction_artifacts WHERE task_id=? AND attempt_number=? AND artifact_sha256=? AND object_key=?) AND
      EXISTS (SELECT 1 FROM runs WHERE run_id=? AND attempt_number=? AND state='EVALUATING') AND
      EXISTS (SELECT 1 FROM events WHERE event_id=?) AND
      EXISTS (SELECT 1 FROM cluster_artifact_uploads WHERE upload_id=? AND state='STORED') AND
      EXISTS (SELECT 1 FROM cluster_worker_lease_slots WHERE lease_id=? AND task_id=? AND active=0))`,
    [task.task_id, upload.prediction_artifact_sha256, task.task_id, attempt, upload.artifact_sha256, upload.object_key,
      runId, attempt, eventInput.event_id, upload.upload_id, task.lease_id, task.task_id]);
  try {
    const result = await db.batch([transition, artifactInsert, runUpdate, chain.statement, releaseSlot, markStored, ...assertion]);
    if (Number(result?.[0]?.meta?.changes || 0) !== 1) return { accepted: false, status: 409, error: "Stale artifact upload lost the task compare-and-swap." };
    if ([1, 2, 3, 4, 5].some((i) => Number(result?.[i]?.meta?.changes || 0) !== 1)) return { accepted: false, status: 500, error: "Artifact D1 finalize invariant failed; reconciliation is required." };
    return { accepted: true };
  } catch (err) {
    return { accepted: false, status: /UNIQUE constraint|SQLITE_CONSTRAINT/i.test(String(err?.message || err)) ? 409 : 500,
      error: "Artifact finalize transaction failed; private object is orphaned for later reconciliation." };
  }
}

async function prepareChainEvent(db, ev, commitGuard = null) {
  const cleanBase = scrubSecrets({ ...ev });
  if (!cleanBase.progress_measurable) cleanBase.progress_pct = null;
  const existing = await db.prepare("SELECT payload_json FROM events WHERE event_id = ?").bind(cleanBase.event_id).first();
  if (existing) return { event: JSON.parse(existing.payload_json), statement: null };
  const last = await db.prepare("SELECT seq, event_hash FROM events ORDER BY seq DESC LIMIT 1").first();
  const nextSeq = last ? Number(last.seq) + 1 : 1;
  const prevHash = last ? String(last.event_hash) : GENESIS_HASH;
  const clean = { ...cleanBase, seq: nextSeq, prev_event_hash: prevHash };
  const { event_hash: _ignored, ...withoutHash } = clean;
  clean.event_hash = await sha256Hex(JSON.stringify(canonicalSort(withoutHash)));
  const values = [nextSeq, clean.event_id, clean.campaign_id, clean.run_id, clean.officiality, clean.timestamp_utc, clean.entrant_id, clean.dataset_id, clean.state, prevHash, clean.event_hash, JSON.stringify(clean)];
  const sql = commitGuard
    ? `INSERT INTO events (seq, event_id, campaign_id, run_id, officiality, timestamp_utc, entrant_id, dataset_id, state, prev_event_hash, event_hash, payload_json)
       SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
       WHERE EXISTS (SELECT 1 FROM cluster_tasks WHERE ${commitGuard.sql})`
    : `INSERT INTO events (seq, event_id, campaign_id, run_id, officiality, timestamp_utc, entrant_id, dataset_id, state, prev_event_hash, event_hash, payload_json)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`;
  return { event: clean, statement: db.prepare(sql).bind(...values, ...(commitGuard?.params || [])) };
}

function transactionAssertion(db, assertionId, conditionSql, params = []) {
  return [
    db.prepare(
      `INSERT INTO cluster_tx_assertions (assertion_id, ok)
       SELECT ?, CASE WHEN (${conditionSql}) THEN 1 ELSE 0 END`
    ).bind(assertionId, ...params),
    db.prepare("DELETE FROM cluster_tx_assertions WHERE assertion_id = ?").bind(assertionId),
  ];
}

async function appendChainEvent(db, ev) {
  for (let attempt = 0; attempt < 6; attempt++) {
    const prepared = await prepareChainEvent(db, ev);
    if (!prepared.statement) return prepared.event;
    try {
      await prepared.statement.run();
      return prepared.event;
    } catch (err) {
      const msg = String(err && err.message ? err.message : err);
      if (/UNIQUE constraint|SQLITE_CONSTRAINT/i.test(msg) && attempt < 5) {
        await new Promise((res) => setTimeout(res, 15 + Math.floor(Math.random() * 35) * (attempt + 1)));
        continue;
      }
      throw err;
    }
  }
  throw new Error("Failed to append chain event after retry budget.");
}

async function reapExpiredTasks(db, now = utcNow()) {
  const expired = await db.prepare(
    "SELECT * FROM cluster_tasks WHERE state IN ('LEASED','RUNNING') AND lease_expires_utc IS NOT NULL AND lease_expires_utc < ? ORDER BY lease_expires_utc, task_id LIMIT 100"
  ).bind(now).all();
  const reaped = [];
  for (const row of expired.results || []) {
    const attempt = Number(row.attempt_number);
    const retryId = `retry_${row.task_id}_a${attempt + 1}`;
    const runId = `${row.campaign_id}_${row.stage}_${row.entrant_id}_${row.dataset_id}_s${row.seed}_a${attempt}`;
    const errorSummary = `Lease expired at ${row.lease_expires_utc}`;
    const eventInput = {
      event_id: `${runId}_LEASE_EXPIRED_${attempt}`,
      timestamp_utc: now,
      campaign_id: row.campaign_id,
      run_id: runId,
      attempt_number: attempt,
      officiality: row.officiality,
      stage: row.stage,
      entrant_id: row.entrant_id,
      dataset_id: row.dataset_id,
      task_type: row.task_type,
      seed: row.seed,
      worker_id: row.worker_id || "lease-reaper",
      event_type: "RUN_FAILED",
      state: "FAILED",
      execution_stage_label: "FAILED (LEASE_EXPIRED)",
      progress_measurable: false,
      error_class: "HARDWARE_INTERRUPT",
      error_summary: errorSummary,
      telemetry: { cpu_pct: 0, ram_mb: 0, elapsed_s: 0, budget_s: row.budget_s },
    };
    let committed = false;
    for (let retry = 0; retry < 5 && !committed; retry++) {
      const chain = await prepareChainEvent(db, eventInput, {
        sql: "task_id=? AND updated_utc=? AND state IN ('QUEUED','FAILED')",
        params: [row.task_id, now],
      });
      const statements = [
        db.prepare(
          `INSERT INTO cluster_budget_reservations (reservation_id, campaign_id, officiality, scheduled_count, contingency_count, created_utc)
           SELECT ?, ?, ?, 0, 1, ?
           WHERE ? = 1 AND EXISTS (
             SELECT 1 FROM cluster_tasks t WHERE t.task_id=? AND t.state IN ('LEASED','RUNNING') AND t.worker_id=? AND t.lease_id=? AND t.attempt_number=? AND t.lease_expires_utc < ?
           ) AND
           (SELECT COUNT(*) FROM cluster_budget_reservations WHERE reservation_id=?) = 0 AND
             COALESCE((SELECT SUM(contingency_count) FROM cluster_budget_reservations WHERE officiality=?), 0) < 17 AND
             COALESCE((SELECT SUM(scheduled_count + contingency_count) FROM cluster_budget_reservations WHERE officiality=?), 0) < COALESCE((SELECT max_budget FROM campaigns WHERE campaign_id=?), 1367) AND
             COALESCE((SELECT SUM(scheduled_count + contingency_count) FROM cluster_budget_reservations WHERE officiality=?), 0) < 1367`
        ).bind(retryId, row.campaign_id, row.officiality, now, attempt === 1 ? 1 : 0, row.task_id, row.worker_id, row.lease_id, attempt, now, retryId, row.officiality, row.officiality, row.campaign_id, row.officiality),
        db.prepare(
          `UPDATE cluster_tasks SET
             state=CASE WHEN EXISTS (SELECT 1 FROM cluster_budget_reservations WHERE reservation_id=?) THEN 'QUEUED' ELSE 'FAILED' END,
             attempt_number=CASE WHEN EXISTS (SELECT 1 FROM cluster_budget_reservations WHERE reservation_id=?) THEN attempt_number+1 ELSE attempt_number END,
             is_contingency_retry=CASE WHEN EXISTS (SELECT 1 FROM cluster_budget_reservations WHERE reservation_id=?) THEN 1 ELSE is_contingency_retry END,
             retry_reason=CASE WHEN EXISTS (SELECT 1 FROM cluster_budget_reservations WHERE reservation_id=?) THEN 'HARDWARE_INTERRUPT' ELSE retry_reason END,
             worker_id=NULL, lease_id=NULL, lease_expires_utc=NULL, result_commit_id=NULL, updated_utc=?
           WHERE task_id=? AND state IN ('LEASED','RUNNING') AND worker_id=? AND lease_id=? AND attempt_number=? AND lease_expires_utc < ?`
        ).bind(retryId, retryId, retryId, retryId, now, row.task_id, row.worker_id, row.lease_id, attempt, now),
        db.prepare("UPDATE cluster_worker_lease_slots SET active=0, released_utc=? WHERE lease_id=? AND worker_id=? AND active=1")
          .bind(now, row.lease_id, row.worker_id),
        db.prepare(
          `UPDATE runs SET state='FAILED', execution_stage_label='FAILED (LEASE_EXPIRED)', error_class='HARDWARE_INTERRUPT', error_summary=?, updated_utc=?,
             payload_json=json_set(payload_json, '$.state', 'FAILED', '$.execution_stage_label', 'FAILED (LEASE_EXPIRED)', '$.error_class', 'HARDWARE_INTERRUPT', '$.error_summary', ?, '$.updated_utc', ?)
           WHERE run_id=? AND attempt_number=? AND state NOT IN ('COMPLETED','FAILED','CANCELLED') AND
             EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND updated_utc=? AND state IN ('QUEUED','FAILED'))`
        ).bind(errorSummary, now, errorSummary, now, runId, attempt, row.task_id, now),
      ];
      if (chain.statement) statements.push(chain.statement);
      const assertionId = `reaper_${crypto.randomUUID()}`;
      statements.push(...transactionAssertion(db, assertionId,
        `NOT EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND updated_utc=? AND state IN ('QUEUED','FAILED')) OR (
           EXISTS (SELECT 1 FROM runs WHERE run_id=? AND attempt_number=? AND state='FAILED') AND
           EXISTS (SELECT 1 FROM events WHERE event_id=?) AND
           EXISTS (SELECT 1 FROM cluster_worker_lease_slots WHERE lease_id=? AND worker_id=? AND active=0) AND
           ( ?=0 OR EXISTS (SELECT 1 FROM cluster_budget_reservations WHERE reservation_id=?) OR EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND updated_utc=? AND state='FAILED'))
         )`,
        [row.task_id, now, runId, attempt, eventInput.event_id, row.lease_id, row.worker_id, attempt === 1 ? 1 : 0, retryId, row.task_id, now]));
      try {
        const result = await db.batch(statements);
        committed = Number(result?.[1]?.meta?.changes || 0) === 1;
        if (committed) reaped.push({ task_id: row.task_id, action: Number(result?.[0]?.meta?.changes || 0) === 1 ? "REQUEUED_CONTINGENCY" : "TERMINAL_FAILED" });
      } catch (err) {
        if (!/UNIQUE constraint|SQLITE_CONSTRAINT/i.test(String(err?.message || err)) || retry === 4) throw err;
      }
    }
  }
  return { reaped_count: reaped.length, reaped };
}

async function verifyEventChain(db) {
  let expectedPrev = GENESIS_HASH;
  let expectedSeq = 1;
  let cursor = 0;
  let checked = 0;
  try {
    const count = await db.prepare("SELECT COUNT(*) AS c, COALESCE(MAX(seq), 0) AS head_seq FROM events").first();
    const expectedCount = Number(count?.c || 0);
    const expectedHeadSeq = Number(count?.head_seq || 0);
    while (true) {
      const res = await db.prepare(
        "SELECT seq, event_id, campaign_id, run_id, officiality, timestamp_utc, entrant_id, dataset_id, state, prev_event_hash, event_hash, payload_json FROM events WHERE seq > ? ORDER BY seq ASC LIMIT 500"
      ).bind(cursor).all();
      const rows = res.results || [];
      if (rows.length === 0) break;
      for (const row of rows) {
        if (Number(row.seq) !== expectedSeq) return { valid: false, complete: false, checked_events: checked, error: `Seq mismatch expected ${expectedSeq}, found ${row.seq}` };
        if (row.prev_event_hash !== expectedPrev) return { valid: false, complete: false, checked_events: checked, error: `Chain break at seq ${expectedSeq}` };
        let payload;
        try { payload = JSON.parse(row.payload_json); }
        catch { return { valid: false, complete: false, checked_events: checked, error: `Malformed payload at seq ${expectedSeq}` }; }
        const columnFields = ["seq", "event_id", "campaign_id", "run_id", "officiality", "timestamp_utc", "entrant_id", "dataset_id", "state", "prev_event_hash", "event_hash"];
        for (const key of columnFields) {
          if (String(payload?.[key] ?? "") !== String(row[key] ?? "")) {
            return { valid: false, complete: false, checked_events: checked, error: `Payload/column mismatch for ${key} at seq ${expectedSeq}` };
          }
        }
        const { event_hash: _eh, ...clean } = payload;
        const recomputed = await sha256Hex(JSON.stringify(canonicalSort(clean)));
        if (recomputed !== row.event_hash) return { valid: false, complete: false, checked_events: checked, error: `Hash mismatch at seq ${expectedSeq}` };
        expectedPrev = row.event_hash;
        expectedSeq += 1;
        checked += 1;
        cursor = Number(row.seq);
      }
    }
    const head = await db.prepare("SELECT seq FROM events ORDER BY seq DESC LIMIT 1").first();
    const actualHeadSeq = Number(head?.seq || 0);
    if (checked !== expectedCount || actualHeadSeq !== expectedHeadSeq || actualHeadSeq !== checked) {
      return { valid: false, complete: false, checked_events: checked, expected_events: expectedCount, error: "Event chain is truncated or incomplete." };
    }
    return { valid: true, complete: true, checked_events: checked, head_seq: actualHeadSeq, head_hash: expectedPrev };
  } catch (err) {
    return { valid: false, complete: false, checked_events: checked, error: `Verification incomplete: ${String(err?.message || err)}` };
  }
}

function buildLeaderboards(runs, competitors) {
  const eligible = competitors.filter((c) => c.eligibility_status === "ELIGIBLE").map((c) => c.entrant_id);
  const byEnt = new Map();
  for (const eid of eligible) {
    byEnt.set(eid, { entrant_id: eid, valid: [], failures: 0, times: [], rss: [] });
  }
  for (const r of runs) {
    if (!byEnt.has(r.entrant_id)) byEnt.set(r.entrant_id, { entrant_id: r.entrant_id, valid: [], failures: 0, times: [], rss: [] });
    const bucket = byEnt.get(r.entrant_id);
    if (r.state === "COMPLETED" && typeof r.skill_score === "number") {
      bucket.valid.push(r.skill_score);
      bucket.times.push(Number(r.train_time_s || 0));
      bucket.rss.push(Number(r.peak_rss_mb || 0));
    } else if (r.state === "FAILED" || r.state === "CANCELLED") {
      bucket.failures += 1;
    }
  }
  const pq = Array.from(byEnt.values()).map((b) => {
    const nValid = b.valid.length;
    const denom = Math.max(1, nValid + b.failures);
    const meanScore = nValid > 0 ? Number((b.valid.reduce((a, c) => a + c, 0) / nValid).toFixed(6)) : null;
    const meanTime = b.times.length > 0 ? Number((b.times.reduce((a, c) => a + c, 0) / b.times.length).toFixed(3)) : 0;
    return {
      entrant_id: b.entrant_id,
      status: nValid > 0 ? "OK" : b.failures > 0 ? "NO_VALID_RUNS" : "NO_RECORDS",
      mean_score: meanScore,
      ci_low: null,
      ci_high: null,
      bradley_terry_rating: 1500.0,
      completion_rate: nValid + b.failures > 0 ? Number((nValid / denom).toFixed(4)) : 0.0,
      valid_runs: nValid,
      failures: b.failures,
      mean_train_time_s: meanTime,
      mean_rank: 1.0,
    };
  });
  pq.sort((a, b) => (b.mean_score ?? -999) - (a.mean_score ?? -999) || a.entrant_id.localeCompare(b.entrant_id));
  pq.forEach((row, idx) => {
    row.rank = idx + 1;
    row.mean_rank = idx + 1;
  });
  const overall = pq.map((row) => ({
    ...row,
    composite_complete: false,
    composite_status: "INCOMPLETE_COMPONENTS",
    composite_score: null,
    components: {
      predictive_quality: row.mean_score,
      generalization: null,
      reliability: row.valid_runs + row.failures > 0 ? row.completion_rate : null,
      robustness: null,
      compute_efficiency: null,
    },
  }));
  return {
    verdict: "INCOMPLETE",
    exploratory_only: true,
    reason:
      runs.length === 0
        ? "No completed, failed, or cancelled terminal runs recorded yet."
        : "Provisional telemetry only; Stage B confirmatory 30-dataset inference required for final verdict.",
    leaderboards: {
      predictive_quality: pq,
      classification: pq,
      regression: [],
      generalization: [],
      compute_efficiency: [],
      reliability: pq,
      robustness: [],
      overall_complete_automl: overall,
    },
    pairwise_vs_leader: {},
  };
}

function incompleteStatistics({ officiality, campaignId, stage, runCount }) {
  const empty = [];
  return {
    officiality,
    campaign_id: campaignId,
    stage,
    verdict: "INCOMPLETE",
    exploratory_only: true,
    analysis_status: "TRUSTED_STATISTICAL_ANALYSIS_NOT_AVAILABLE",
    operational_run_count: runCount,
    reason: "Worker telemetry is operational progress only. No trusted Stage B statistical analysis has been attached.",
    leaderboards: {
      predictive_quality: empty,
      classification: empty,
      regression: empty,
      generalization: empty,
      compute_efficiency: empty,
      reliability: empty,
      robustness: empty,
      overall_complete_automl: empty,
    },
    pairwise_vs_leader: {},
  };
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const path = url.pathname;
    const db = env.GC2_DB;

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: { ...SECURITY_HEADERS, ...corsHeadersFor(request, env) } });
    }

    // Authenticated Control Plane routes (/api/v2/control/*)
    if (path.startsWith("/api/v2/control/")) {
      const uploadPath = path.match(/^\/api\/v2\/control\/tasks\/artifact\/(up_[a-f0-9]{32})$/);
      const refereeArtifactPath = path.match(/^\/api\/v2\/control\/referee\/artifacts\/([A-Za-z0-9_.-]{1,160})$/);
      const supportedMethod = request.method === "POST" || (request.method === "PUT" && uploadPath) || (request.method === "GET" && refereeArtifactPath);
      if (!supportedMethod) {
        return jsonResponse({ error: "Method not allowed." }, 405, request, env);
      }
      if (!(await allowControlRequest(request, env))) return jsonResponse({ error: "Control API rate limit exceeded or limiter unavailable." }, 429, request, env);
      let body;
      let rawArtifact = null;
      try {
        const jsonLimit = path === "/api/v2/control/campaigns/enqueue" && checkAdminAuth(request, env)
          ? 1048576
          : MAX_REQUEST_BYTES;
        if (request.method === "POST") body = await readJsonBody(request, jsonLimit);
        else {
          body = {};
          if (request.method === "PUT") rawArtifact = await readBoundedRawBody(request);
        }
      } catch (err) {
        return jsonResponse({ error: String(err?.message || "Malformed request.") }, Number(err?.status || 400), request, env);
      }
      const now = utcNow();

      if (path === "/api/v2/control/qualifications/register") {
        let claims;
        try {
          claims = await verifyGitHubOidc(
            bearerToken(request),
            env,
            env.GC2_QUALIFICATION_WORKFLOW_REF || "",
            env.GC2_QUALIFICATION_ENVIRONMENT || "gc2-qualification"
          );
        } catch (err) {
          return jsonResponse({ error: "Qualification workload identity rejected.", detail: scrubSecrets(String(err?.message || err)) }, 401, request, env);
        }
        const report = body.report;
        if (!report || typeof report !== "object" || !Array.isArray(report.images) || report.images.length === 0 ||
            report.github_actions_gvisor_verified !== true || report.qualification_status !== "QUALIFIED_GVISOR_SANDBOXED") {
          return jsonResponse({ error: "Qualification report is incomplete or not gVisor-qualified." }, 422, request, env);
        }
        const safeReport = scrubSecrets(report);
        const reportHash = await sha256Hex(JSON.stringify(canonicalSort(safeReport)));
        const replay = db.prepare("INSERT INTO cluster_oidc_replays (jti, identity_subject, expires_epoch, consumed_utc) VALUES (?, ?, ?, ?)")
          .bind(claims.jti, claims.sub, Number(claims.exp), now);
        const qualifications = [];
        for (const image of safeReport.images) {
          const digest = String(image.image_digest || "").toLowerCase();
          const imageRef = String(image.image_ref || "");
          const registryHosts = String(env.GC2_IMAGE_REGISTRY_HOSTS || "").split(",").map((host) => host.trim().toLowerCase()).filter(Boolean);
          let imageHost = "";
          try { imageHost = new URL(`https://${imageRef.split("/")[0]}`).hostname.toLowerCase(); } catch {}
          if (!/^sha256:[a-f0-9]{64}$/.test(digest) || !imageRef.endsWith(`@${digest}`) || !registryHosts.includes(imageHost) ||
              image.container_smoke_passed !== true || image.runtime_used !== "runsc") {
            return jsonResponse({ error: "Every qualified image requires an allowlisted immutable OCI digest, successful smoke, and actual runsc selection." }, 422, request, env);
          }
          const entrant = String(image.entrant_id || "");
          if (!/^[A-Za-z0-9_.-]{1,128}$/.test(entrant)) return jsonResponse({ error: "Invalid qualified entrant identifier." }, 422, request, env);
          const qid = `q_${claims.run_id}_${entrant}_${digest.replace(/^sha256:/, "").slice(0, 16)}`;
          qualifications.push(db.prepare(
            `INSERT INTO cluster_qualifications (qualification_id, image_digest, repository, workflow_ref, workflow_sha, commit_sha, run_id, report_sha256, report_json, qualified_utc, expires_epoch)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(qualification_id) DO NOTHING`
            ).bind(qid, digest, claims.repository, claims.workflow_ref, String(claims.workflow_sha || claims.sha), claims.sha, claims.run_id, reportHash, JSON.stringify(canonicalSort(safeReport)), now, Math.min(Number(claims.exp), Math.floor(Date.now() / 1000) + 30 * 24 * 3600)));
        }
        try { await db.batch([replay, ...qualifications]); }
        catch { return jsonResponse({ error: "Qualification identity replayed or qualification record conflicts." }, 409, request, env); }
        return jsonResponse({ accepted: true, report_sha256: reportHash, qualified_images: qualifications.length, qualification_ids: safeReport.images.map((image) => `q_${claims.run_id}_${image.entrant_id}_${String(image.image_digest).replace(/^sha256:/, "").slice(0, 16)}`) }, 201, request, env);
      }

      if (path === "/api/v2/control/referee/session") {
        let claims;
        try {
          claims = await authenticateReferee(request, env);
        } catch {
          return jsonResponse({ error: "Protected referee workload identity rejected or replayed." }, 401, request, env);
        }
        if (!claims) return jsonResponse({ error: "Protected referee workload identity rejected or replayed." }, 401, request, env);
        const campaignId = String(body.campaign_id || "");
        const campaign = campaignId ? await db.prepare("SELECT campaign_id, officiality FROM campaigns WHERE campaign_id=?").bind(campaignId).first() : null;
        if (!campaign || campaign.officiality !== "OFFICIAL_SANDBOXED" || (body.officiality && body.officiality !== "OFFICIAL_SANDBOXED")) {
          return jsonResponse({ error: "Referee sessions require an existing official campaign scope." }, 403, request, env);
        }
        const rawToken = `rfs_${crypto.randomUUID().replace(/-/g, "")}${crypto.randomUUID().replace(/-/g, "")}`;
        const tokenHash = await sha256Hex(rawToken);
        const expiresEpoch = Math.min(Number(claims.exp), Math.floor(Date.now() / 1000) + 900);
        if (expiresEpoch <= Math.floor(Date.now() / 1000)) return jsonResponse({ error: "Referee identity token expired before session issuance." }, 401, request, env);
        try {
          await db.prepare(
            `INSERT INTO cluster_referee_sessions
              (token_sha256,identity_subject,repository,workflow_ref,workflow_sha,commit_sha,run_id,run_attempt,campaign_id,officiality,actions_json,expires_epoch,created_utc)
             VALUES (?,?,?,?,?,?,?,?,?,'OFFICIAL_SANDBOXED',?,?,?)`
          ).bind(tokenHash, claims.sub, claims.repository, claims.workflow_ref, claims.workflow_sha, claims.sha, claims.run_id,
            Number(claims.run_attempt), campaignId, JSON.stringify(["claim", "artifact_read", "result"]), expiresEpoch, now).run();
        } catch {
          return jsonResponse({ error: "Referee session could not be recorded." }, 409, request, env);
        }
        return jsonResponse({ referee_token: rawToken, token_type: "Bearer", expires_epoch: expiresEpoch,
          actions: ["claim", "artifact_read", "result"], campaign_id: campaignId, officiality: "OFFICIAL_SANDBOXED" }, 201, request, env, 0, true);
      }

      if (path === "/api/v2/control/worker-token") {
        let claims;
        try {
          const workerEnvironment = body.officiality === "DEMO_NON_OFFICIAL"
            ? (env.GC2_DEMO_ENVIRONMENT || "gc2-demo")
            : (env.GC2_GITHUB_ENVIRONMENT || "gc2-official");
          claims = await verifyGitHubOidc(bearerToken(request), env, env.GC2_WORKER_WORKFLOW_REF || "", workerEnvironment);
        } catch (err) {
          return jsonResponse({ error: "Worker workload identity rejected.", detail: scrubSecrets(String(err?.message || err)) }, 401, request, env);
        }
        const campaignId = String(body.campaign_id || "");
        const workerId = String(body.worker_id || "");
        const officiality = String(body.officiality || "");
        const requestedDigest = body.approved_image_digest == null ? null : String(body.approved_image_digest).toLowerCase();
        if (!/^[A-Za-z0-9_.-]{1,128}$/.test(campaignId) || !/^[A-Za-z0-9_.-]{1,128}$/.test(workerId) ||
            !["OFFICIAL_SANDBOXED", "DEMO_NON_OFFICIAL"].includes(officiality) ||
            (requestedDigest !== null && !/^sha256:[a-f0-9]{64}$/.test(requestedDigest))) {
          return jsonResponse({ error: "Invalid campaign_id, worker_id, officiality, or approved_image_digest." }, 400, request, env);
        }
        const campaign = await db.prepare("SELECT officiality, status FROM campaigns WHERE campaign_id = ?").bind(campaignId).first();
        if (!campaign || campaign.status !== "OPEN") return jsonResponse({ error: "Campaign is unavailable." }, 404, request, env);
        if (campaign.officiality !== officiality) return jsonResponse({ error: "Worker officiality must match the server-owned campaign." }, 403, request, env);
        let qualification = null;
        if (campaign.officiality === "OFFICIAL_SANDBOXED") {
          qualification = await db.prepare(
            `SELECT qualification_id, image_digest, report_sha256 FROM cluster_qualifications
             WHERE (? IS NULL OR image_digest = ?) AND repository = ? AND workflow_ref = ? AND expires_epoch > ? AND revoked = 0
               AND (? = '' OR workflow_sha = ?) ORDER BY qualified_utc DESC LIMIT 1`
          ).bind(requestedDigest, requestedDigest, claims.repository, env.GC2_QUALIFICATION_WORKFLOW_REF || "", Math.floor(Date.now() / 1000), env.GC2_QUALIFICATION_WORKFLOW_SHA || "", env.GC2_QUALIFICATION_WORKFLOW_SHA || "").first();
          if (!qualification) return jsonResponse({ error: "No current protected-workflow qualification for this worker." }, 403, request, env);
        } else if (requestedDigest !== null) {
          return jsonResponse({ error: "Demo workers cannot assert an approved official image capability." }, 400, request, env);
        } else if (campaign.officiality !== "DEMO_NON_OFFICIAL") {
          return jsonResponse({ error: "Invalid campaign officiality." }, 409, request, env);
        }
        const vcpu = 1;
        const ram = 1;
        const authState = "AUTHENTICATED";
        const runtimeQualification = qualification ? "QUALIFIED_GVISOR_SANDBOXED" : "UNQUALIFIED";
        const officialAuth = qualification ? "OFFICIAL_AUTHORIZED" : "NON_OFFICIAL_ONLY";
        const concurrency = computeAdaptiveConcurrency(vcpu, ram);
        const expiresEpoch = Math.min(Number(claims.exp), Math.floor(Date.now() / 1000) + WORKER_TOKEN_TTL_SECONDS);
        const rawWorkerToken = Array.from(crypto.getRandomValues(new Uint8Array(32)), (byte) => byte.toString(16).padStart(2, "0")).join("");
        const tokenHash = await sha256Hex(rawWorkerToken);
        const actions = ["register", "lease", "heartbeat", "artifact", "result"];
        const statements = [
          db.prepare("INSERT INTO cluster_oidc_replays (jti, identity_subject, expires_epoch, consumed_utc) VALUES (?, ?, ?, ?)")
            .bind(`worker:${claims.jti}`, claims.sub, Number(claims.exp), now),
          db.prepare(
            `INSERT INTO cluster_workers (worker_id, provider, auth_state, runtime_qualification, official_auth, vcpu_count, available_ram_gb, max_concurrency, status, last_heartbeat_utc, metadata_json, identity_subject, qualification_evidence_sha256, image_digest, approved_workflow_ref, identity_run_id, identity_run_attempt)
             VALUES (?, 'github_actions', ?, ?, ?, ?, ?, ?, 'ONLINE', ?, ?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(worker_id) DO NOTHING`
          ).bind(workerId, authState, runtimeQualification, officialAuth, vcpu, ram, concurrency, now, JSON.stringify({ repository: claims.repository, run_id: claims.run_id, run_attempt: claims.run_attempt }), claims.sub, qualification?.report_sha256 || null, requestedDigest, claims.workflow_ref, claims.run_id, Number(claims.run_attempt)),
          db.prepare(
            `INSERT INTO cluster_worker_credentials (token_sha256, worker_id, campaign_id, actions_json, identity_subject, run_id, run_attempt, qualification_id, image_digest, expires_epoch, created_utc)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
          ).bind(tokenHash, workerId, campaignId, JSON.stringify(actions), claims.sub, claims.run_id, Number(claims.run_attempt), qualification?.qualification_id || null, requestedDigest, expiresEpoch, now),
        ];
        try { await db.batch(statements); }
        catch { return jsonResponse({ error: "Worker identity replayed or worker credential conflicts." }, 409, request, env); }
        const storedWorker = await db.prepare("SELECT identity_subject, identity_run_id, identity_run_attempt, qualification_evidence_sha256, image_digest, approved_workflow_ref FROM cluster_workers WHERE worker_id = ?").bind(workerId).first();
        if (!storedWorker || storedWorker.identity_subject !== claims.sub || String(storedWorker.identity_run_id) !== String(claims.run_id) || Number(storedWorker.identity_run_attempt) !== Number(claims.run_attempt) || storedWorker.qualification_evidence_sha256 !== (qualification?.report_sha256 || null) || storedWorker.image_digest !== requestedDigest || storedWorker.approved_workflow_ref !== claims.workflow_ref) {
          await db.prepare("UPDATE cluster_worker_credentials SET revoked=1 WHERE token_sha256=?").bind(tokenHash).run();
          return jsonResponse({ error: "Worker identity collision or takeover attempt." }, 409, request, env);
        }
        return jsonResponse({ worker_id: workerId, worker_token: rawWorkerToken, token_type: "Bearer", expires_epoch: expiresEpoch, campaign_id: campaignId, actions, qualification_id: qualification?.qualification_id || null, image_digest: requestedDigest, approved_image_digest: requestedDigest, max_concurrency: concurrency }, 201, request, env, 0, true);
      }

      const workerActions = {
        "/api/v2/control/workers/register": "register",
        "/api/v2/control/tasks/lease": "lease",
        "/api/v2/control/workers/heartbeat": "heartbeat",
        "/api/v2/control/tasks/artifact": "artifact",
        "/api/v2/control/tasks/result": "result",
        "/api/v2/control/evidence": "evidence",
      };
      const workerAction = workerActions[path];
      let workerCredential = null;
      let refereeClaims = null;
      const refereeAction = path === "/api/v2/control/referee/claim" ? "claim"
        : (path === "/api/v2/control/tasks/referee-evaluate" ? "result"
          : (request.method === "GET" && refereeArtifactPath ? "artifact_read" : null));
      if (refereeAction) {
        refereeClaims = await authenticateRefereeSession(request, env, refereeAction, body.campaign_id);
        if (!refereeClaims) return jsonResponse({ error: "Referee session is invalid, expired, revoked, or out of scope." }, 401, request, env);
      } else if (workerAction) {
        workerCredential = await authenticateWorker(request, env, workerAction, body);
        if (!workerCredential) return jsonResponse({ error: "Worker credential is invalid, expired, replayed, or out of scope." }, 401, request, env);
        body.worker_id = workerCredential.worker_id;
        body.campaign_id = workerCredential.campaign_id;
      } else if (request.method === "PUT" && uploadPath) {
        workerCredential = await authenticateWorker(request, env, "artifact", body);
        if (!workerCredential) return jsonResponse({ error: "Worker credential is invalid, expired, replayed, or out of scope." }, 401, request, env);
      } else if (!checkAdminAuth(request, env)) {
        return jsonResponse({ error: "Administrator authorization required." }, 401, request, env);
      }

      if (request.method === "GET" && refereeArtifactPath) {
        const taskId = decodeURIComponent(refereeArtifactPath[1]);
        const attempt = Number(url.searchParams.get("attempt_number"));
        const leaseId = String(url.searchParams.get("lease_id") || "");
        const claimId = String(url.searchParams.get("referee_claim_id") || "");
        const artifactId = String(url.searchParams.get("artifact_id") || "");
        const nowEpoch = Math.floor(Date.now() / 1000);
        const claim = await db.prepare(
          `SELECT cl.*, a.object_key, a.size_bytes, a.artifact_format, t.officiality
           FROM cluster_referee_claims cl JOIN cluster_prediction_artifacts a
             ON a.task_id=cl.task_id AND a.attempt_number=cl.attempt_number
           JOIN cluster_tasks t ON t.task_id=cl.task_id
           WHERE cl.claim_id=? AND cl.task_id=? AND cl.attempt_number=? AND cl.lease_id=?
             AND cl.artifact_id=? AND cl.token_sha256=? AND cl.state='CLAIMED' AND cl.expires_epoch>=?
             AND a.artifact_id=? AND t.state='EVALUATING'`
        ).bind(claimId, taskId, attempt, leaseId, artifactId, refereeClaims.token_sha256, nowEpoch, artifactId).first();
        if (!claim || !claim.object_key || !env.GC2_ARTIFACTS) return jsonResponse({ error: "Artifact read is not bound to an active referee claim." }, 404, request, env);
        const object = await env.GC2_ARTIFACTS.get(claim.object_key);
        if (!object) return jsonResponse({ error: "Private artifact object is unavailable." }, 503, request, env);
        if (!Number.isSafeInteger(Number(claim.size_bytes)) || Number(claim.size_bytes) < 1 || Number(claim.size_bytes) > MAX_REMOTE_ARTIFACT_BYTES) {
          return jsonResponse({ error: "Stored artifact size metadata is invalid." }, 500, request, env);
        }
        if (Number(object.size) !== Number(claim.size_bytes)) return jsonResponse({ error: "Stored artifact object size differs from its immutable D1 metadata." }, 502, request, env);
        const bytes = new Uint8Array(await object.arrayBuffer());
        if (bytes.byteLength !== Number(claim.size_bytes) || await sha256Hex(bytes) !== claim.artifact_sha256) {
          return jsonResponse({ error: "Stored artifact bytes failed server-side integrity verification." }, 502, request, env);
        }
        const headers = { ...SECURITY_HEADERS, "Content-Type": claim.artifact_format, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff" };
        return new Response(bytes, { status: 200, headers });
      }

      if (path === "/api/v2/control/referee/claim") {
        const wantedTask = String(body.task_id || "");
        const campaignId = String(body.campaign_id || refereeClaims.campaign_id || "");
        const expectedOfficiality = refereeClaims.officiality || "OFFICIAL_SANDBOXED";
        if (body.officiality && body.officiality !== expectedOfficiality) {
          return jsonResponse({ error: expectedOfficiality === "OFFICIAL_SANDBOXED" ? "Referee claims are official-only." : "Referee session officiality mismatch." }, 400, request, env);
        }
        if (refereeClaims.campaign_id && campaignId !== refereeClaims.campaign_id) return jsonResponse({ error: "Campaign is outside referee session scope." }, 403, request, env);
        await db.prepare("UPDATE cluster_referee_claims SET state='EXPIRED' WHERE state='CLAIMED' AND expires_epoch<?").bind(Math.floor(Date.now() / 1000)).run();
        const target = await db.prepare(
          `SELECT t.*, a.artifact_id, a.artifact_sha256, a.prediction_artifact_sha256, a.size_bytes,
                  a.image_digest, a.artifact_metadata_json
           FROM cluster_tasks t JOIN cluster_prediction_artifacts a
             ON a.task_id=t.task_id AND a.attempt_number=t.attempt_number AND a.lease_id=t.lease_id
           WHERE t.officiality=? AND t.state='EVALUATING'
             AND t.campaign_id=?
             AND (?='' OR t.task_id=?)
             AND NOT EXISTS (SELECT 1 FROM cluster_referee_claims cl
               WHERE cl.task_id=t.task_id AND cl.attempt_number=t.attempt_number AND cl.state='CLAIMED' AND cl.expires_epoch>=?)
           ORDER BY t.created_utc,t.task_id LIMIT 1`
        ).bind(expectedOfficiality, campaignId, wantedTask, wantedTask, Math.floor(Date.now() / 1000)).first();
        if (!target) return jsonResponse({ task: null }, 200, request, env);
        const claimId = `rc_${crypto.randomUUID().replace(/-/g, "")}`;
        const claimTtl = Math.min(refereeClaims.expires_epoch, Math.floor(Date.now() / 1000) + 600);
        try {
          const insert = await db.prepare(
            `INSERT INTO cluster_referee_claims
              (claim_id,token_sha256,task_id,campaign_id,worker_id,lease_id,attempt_number,artifact_id,artifact_sha256,prediction_artifact_sha256,expires_epoch,state,created_utc)
             SELECT ?,?,?,?,?,?,?,?,?,?,?,'CLAIMED',? WHERE EXISTS
               (SELECT 1 FROM cluster_tasks t WHERE t.task_id=? AND t.attempt_number=? AND t.lease_id=? AND t.state='EVALUATING')`
          ).bind(claimId, refereeClaims.token_sha256, target.task_id, target.campaign_id, target.worker_id, target.lease_id,
            target.attempt_number, target.artifact_id, target.artifact_sha256, target.prediction_artifact_sha256,
            claimTtl, now, target.task_id, target.attempt_number, target.lease_id).run();
          if (Number(insert?.meta?.changes || 0) !== 1) return jsonResponse({ error: "Task claim lost to concurrent referee." }, 409, request, env);
        } catch {
          return jsonResponse({ error: "Task attempt was already claimed by a referee." }, 409, request, env);
        }
        let metadata = {};
        try { metadata = JSON.parse(target.artifact_metadata_json || "{}"); } catch { return jsonResponse({ error: "Stored artifact metadata is malformed." }, 500, request, env); }
        return jsonResponse({ task: {
          ...metadata,
          task_id: target.task_id, campaign_id: target.campaign_id, officiality: target.officiality, stage: target.stage,
          entrant_id: target.entrant_id, dataset_id: target.dataset_id, task_type: target.task_type,
          primary_metric: target.primary_metric, split_kind: target.split_kind, tier: target.tier, seed: target.seed,
          worker_id: target.worker_id, lease_id: target.lease_id, attempt_number: target.attempt_number,
          approved_image_digest: target.approved_image_digest, artifact_id: target.artifact_id,
          artifact_sha256: target.artifact_sha256, prediction_artifact_sha256: target.prediction_artifact_sha256,
          size_bytes: target.size_bytes, referee_claim_id: claimId,
        } }, 200, request, env);
      }

      if (request.method === "PUT" && uploadPath) {
        const uploadId = uploadPath[1];
        const upload = await db.prepare("SELECT * FROM cluster_artifact_uploads WHERE upload_id=? AND state='PENDING'").bind(uploadId).first();
        if (!upload || upload.worker_id !== workerCredential.worker_id || upload.campaign_id !== workerCredential.campaign_id ||
            Number(upload.expires_epoch) <= Math.floor(Date.now() / 1000) || rawArtifact.byteLength !== Number(upload.size_bytes) ||
            (request.headers.get("X-GC2-Artifact-SHA256") || "").toLowerCase() !== upload.artifact_sha256 ||
            await sha256Hex(rawArtifact) !== upload.artifact_sha256 || !env.GC2_ARTIFACTS) {
          return jsonResponse({ error: "Artifact upload is expired, unbound, oversized, or has mismatched bytes." }, 409, request, env);
        }
        const decoder = new TextDecoder("utf-8", { fatal: true });
        let artifact;
        try { artifact = JSON.parse(decoder.decode(rawArtifact)); } catch { return jsonResponse({ error: "Prediction artifact bytes are not strict UTF-8 JSON." }, 400, request, env); }
        if (!artifact || typeof artifact !== "object" || Array.isArray(artifact) ||
            await sha256Hex(JSON.stringify(canonicalSort(Object.fromEntries(Object.entries(artifact).filter(([k]) => !["prediction_artifact_sha256", "y_test", "y_train"].includes(k)))))) !== upload.prediction_artifact_sha256) {
          return jsonResponse({ error: "Prediction artifact canonical digest mismatch." }, 400, request, env);
        }
        const task = await db.prepare("SELECT * FROM cluster_tasks WHERE task_id=?").bind(upload.task_id).first();
        if (!task || task.campaign_id !== upload.campaign_id || task.worker_id !== upload.worker_id || task.lease_id !== upload.lease_id ||
            Number(task.attempt_number) !== Number(upload.attempt_number) || !["LEASED", "RUNNING"].includes(task.state) || Date.parse(task.lease_expires_utc || "") < Date.parse(now)) {
          return jsonResponse({ error: "Artifact upload task lease expired or changed." }, 409, request, env);
        }
        const metadata = JSON.parse(upload.artifact_metadata_json);
        if (task.officiality === "OFFICIAL_SANDBOXED" && (metadata.execution_kind !== "REAL_GVISOR_CONTAINER" || metadata.docker_runtime !== "runsc" ||
            metadata.y_test_absent_verified !== true || metadata.image_digest !== task.approved_image_digest || !credentialAllowsImage(workerCredential, metadata.image_digest))) {
          return jsonResponse({ error: "Official artifact metadata is not qualified for this task image." }, 403, request, env);
        }
        const existingObject = await env.GC2_ARTIFACTS.head(upload.object_key);
        if (existingObject) return jsonResponse({ error: "Artifact object key already exists and is immutable." }, 409, request, env);
        await env.GC2_ARTIFACTS.put(upload.object_key, rawArtifact, { httpMetadata: { contentType: "application/json" }, customMetadata: { artifact_id: upload.artifact_id, task_id: upload.task_id, lease_id: upload.lease_id, attempt_number: String(upload.attempt_number), artifact_sha256: upload.artifact_sha256 } });
        const finalized = await finalizeRemoteArtifact(db, env, upload, artifact, metadata, now);
        if (!finalized.accepted) return jsonResponse({ error: finalized.error }, finalized.status || 409, request, env);
        return jsonResponse({ accepted: true, task_id: upload.task_id, attempt_number: Number(upload.attempt_number), state: "EVALUATING", artifact_id: upload.artifact_id, artifact_sha256: upload.artifact_sha256, size_bytes: rawArtifact.byteLength }, 202, request, env);
      }

      if (path === "/api/v2/control/workers/register") {
        const worker = await db.prepare("SELECT worker_id, identity_subject, image_digest, approved_workflow_ref FROM cluster_workers WHERE worker_id=?").bind(workerCredential.worker_id).first();
        if (!worker || worker.identity_subject !== workerCredential.identity_subject) return jsonResponse({ error: "Worker registration identity mismatch." }, 409, request, env);
        await db.prepare("UPDATE cluster_workers SET last_heartbeat_utc=?, status='ONLINE' WHERE worker_id=? AND identity_subject=?").bind(now, worker.worker_id, worker.identity_subject).run();
        return jsonResponse({ registered: true, worker_id: worker.worker_id, campaign_id: workerCredential.campaign_id, image_digest: worker.image_digest }, 200, request, env);
      }

      if (path === "/api/v2/control/seed-metadata") {
        const comps = Array.isArray(body.competitors) ? body.competitors : [];
        const dss = Array.isArray(body.datasets) ? body.datasets : [];
        const stmts = [];
        for (const c of comps) {
          stmts.push(
            db
              .prepare(
                `INSERT INTO competitors (entrant_id, track, eligibility_status, display_name, payload_json)
                 VALUES (?, ?, ?, ?, ?) ON CONFLICT(entrant_id) DO UPDATE SET track=excluded.track, eligibility_status=excluded.eligibility_status, display_name=excluded.display_name, payload_json=excluded.payload_json`
              )
              .bind(c.entrant_id, c.track, c.eligibility_status, c.display_name, JSON.stringify(scrubSecrets(c)))
          );
        }
        for (const d of dss) {
          stmts.push(
            db
              .prepare(
                `INSERT INTO datasets (dataset_id, stage, category, task_type, primary_metric, tier, payload_json)
                 VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(dataset_id) DO UPDATE SET stage=excluded.stage, category=excluded.category, task_type=excluded.task_type, primary_metric=excluded.primary_metric, tier=excluded.tier, payload_json=excluded.payload_json`
              )
              .bind(d.dataset_id, d.stage, d.category, d.task_type, d.primary_metric, d.tier || d.budget_tier || "medium", JSON.stringify(scrubSecrets(d)))
          );
        }
        for (let i = 0; i < stmts.length; i += 25) {
          await db.batch(stmts.slice(i, i + 25));
        }
        return jsonResponse({ competitors_seeded: comps.length, datasets_seeded: dss.length }, 200, request, env);
      }

      if (path === "/api/v2/control/local/qualifications/register") {
        if (!isSelfHostedLocal(env, request)) {
          return jsonResponse({ error: "Self-hosted local profile is disabled outside verified localhost execution." }, 403, request, env);
        }
        const report = body.report;
        if (!report || typeof report !== "object" || !Array.isArray(report.images) || report.images.length === 0 ||
            report.local_gvisor_verified !== true || report.qualification_status !== "QUALIFIED_GVISOR_SANDBOXED") {
          return jsonResponse({ error: "Local qualification report is incomplete or not gVisor-qualified." }, 422, request, env);
        }
        const safeReport = scrubSecrets(report);
        const reportHash = await sha256Hex(JSON.stringify(canonicalSort(safeReport)));
        const runId = String(body.run_id || `local_qual_${Date.now()}`);
        if (!/^[A-Za-z0-9_.-]{1,64}$/.test(runId)) return jsonResponse({ error: "Invalid run_id." }, 422, request, env);
        const stmts = [];
        const qids = [];
        for (const image of safeReport.images) {
          const digest = String(image.image_digest || "").toLowerCase();
          const entrant = String(image.entrant_id || "");
          if (!/^sha256:[a-f0-9]{64}$/.test(digest) || image.container_smoke_passed !== true || image.runtime_used !== "runsc" ||
              !/^[A-Za-z0-9_.-]{1,128}$/.test(entrant)) {
            return jsonResponse({ error: "Every locally qualified image requires a sha256 digest, successful smoke, and verified runsc runtime." }, 422, request, env);
          }
          const qid = `qloc_${runId}_${entrant}_${digest.replace(/^sha256:/, "").slice(0, 16)}`;
          qids.push(qid);
          stmts.push(db.prepare(
            `INSERT INTO cluster_qualifications (qualification_id, image_digest, repository, workflow_ref, workflow_sha, commit_sha, run_id, report_sha256, report_json, qualified_utc, expires_epoch)
             VALUES (?, ?, 'self_hosted_local', 'SELF_HOSTED_LOCAL/gvisor_runsc', ?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(qualification_id) DO NOTHING`
          ).bind(qid, digest, String(report.candidate_sha || "0".repeat(40)), String(report.candidate_sha || "0".repeat(40)), runId, reportHash, JSON.stringify(canonicalSort(safeReport)), now, Math.floor(Date.now() / 1000) + 30 * 24 * 3600));
        }
        await db.batch(stmts);
        return jsonResponse({ accepted: true, deployment_profile: "SELF_HOSTED_LOCAL", report_sha256: reportHash, qualified_images: stmts.length, qualification_ids: qids }, 201, request, env);
      }

      if (path === "/api/v2/control/local/worker-token") {
        if (!isSelfHostedLocal(env, request)) {
          return jsonResponse({ error: "Self-hosted local worker issuance is disabled outside verified localhost execution." }, 403, request, env);
        }
        const campaignId = String(body.campaign_id || "");
        const workerId = String(body.worker_id || "");
        const officiality = String(body.officiality || "");
        const requestedDigest = body.approved_image_digest == null ? null : String(body.approved_image_digest).toLowerCase();
        if (!/^[A-Za-z0-9_.-]{1,128}$/.test(campaignId) || !/^[A-Za-z0-9_.-]{1,128}$/.test(workerId) ||
            !["OFFICIAL_SANDBOXED", "DEMO_NON_OFFICIAL"].includes(officiality) ||
            (requestedDigest !== null && !/^sha256:[a-f0-9]{64}$/.test(requestedDigest))) {
          return jsonResponse({ error: "Invalid local worker parameters." }, 400, request, env);
        }
        const campaign = await db.prepare("SELECT officiality, status FROM campaigns WHERE campaign_id=?").bind(campaignId).first();
        if (!campaign || campaign.status !== "OPEN") return jsonResponse({ error: "Campaign is unavailable." }, 404, request, env);
        if (campaign.officiality !== officiality) return jsonResponse({ error: "Worker officiality must match campaign." }, 403, request, env);
        let qualification = null;
        if (campaign.officiality === "OFFICIAL_SANDBOXED") {
          qualification = await db.prepare(
            `SELECT qualification_id, image_digest, report_sha256 FROM cluster_qualifications
             WHERE (? IS NULL OR image_digest=?) AND repository='self_hosted_local' AND workflow_ref='SELF_HOSTED_LOCAL/gvisor_runsc'
               AND expires_epoch>? AND revoked=0 ORDER BY qualified_utc DESC LIMIT 1`
          ).bind(requestedDigest, requestedDigest, Math.floor(Date.now() / 1000)).first();
          if (!qualification) return jsonResponse({ error: "No active local gVisor runsc qualification for requested image digest." }, 403, request, env);
        }
        const expiresEpoch = Math.floor(Date.now() / 1000) + WORKER_TOKEN_TTL_SECONDS;
        const rawWorkerToken = Array.from(crypto.getRandomValues(new Uint8Array(32)), (byte) => byte.toString(16).padStart(2, "0")).join("");
        const tokenHash = await sha256Hex(rawWorkerToken);
        const actions = ["register", "lease", "heartbeat", "artifact", "result"];
        const subj = `self_hosted_local:worker:${workerId}`;
        const runId = String(body.run_id || `loc_${Date.now()}`);
        const runtimeQualification = qualification ? "QUALIFIED_GVISOR_SANDBOXED" : "UNQUALIFIED";
        const officialAuth = qualification ? "OFFICIAL_AUTHORIZED" : "NON_OFFICIAL_ONLY";
        const concurrency = computeAdaptiveConcurrency(1, 8);
        await db.batch([
          db.prepare(
            `INSERT INTO cluster_workers (worker_id, provider, auth_state, runtime_qualification, official_auth, vcpu_count, available_ram_gb, max_concurrency, status, last_heartbeat_utc, metadata_json, identity_subject, qualification_evidence_sha256, image_digest, approved_workflow_ref, identity_run_id, identity_run_attempt)
             VALUES (?, 'self_hosted_wsl2_gvisor', 'AUTHENTICATED', ?, ?, 1, 8, ?, 'ONLINE', ?, ?, ?, ?, ?, 'SELF_HOSTED_LOCAL/worker', ?, 1)
             ON CONFLICT(worker_id) DO UPDATE SET last_heartbeat_utc=excluded.last_heartbeat_utc, status='ONLINE',
               runtime_qualification=excluded.runtime_qualification, official_auth=excluded.official_auth,
               qualification_evidence_sha256=excluded.qualification_evidence_sha256, image_digest=excluded.image_digest`
          ).bind(workerId, runtimeQualification, officialAuth, concurrency, now, JSON.stringify({ deployment_profile: "SELF_HOSTED_LOCAL", run_id: runId }), subj, qualification?.report_sha256 || null, requestedDigest, runId),
          db.prepare(
            `INSERT INTO cluster_worker_credentials (token_sha256, worker_id, campaign_id, actions_json, identity_subject, run_id, run_attempt, qualification_id, image_digest, expires_epoch, created_utc)
             VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)`
          ).bind(tokenHash, workerId, campaignId, JSON.stringify(actions), subj, runId, qualification?.qualification_id || null, requestedDigest, expiresEpoch, now),
        ]);
        return jsonResponse({ worker_id: workerId, worker_token: rawWorkerToken, token_type: "Bearer", expires_epoch: expiresEpoch, campaign_id: campaignId, qualification_id: qualification?.qualification_id || null, approved_image_digest: requestedDigest, deployment_profile: "SELF_HOSTED_LOCAL" }, 201, request, env, 0, true);
      }

      if (path === "/api/v2/control/local/referee-session") {
        if (!isSelfHostedLocal(env, request)) {
          return jsonResponse({ error: "Self-hosted local referee session is disabled outside verified localhost execution." }, 403, request, env);
        }
        const providedRefSecret = String(request.headers.get("X-GC2-Referee-Secret") || "");
        if (!constantTimeEqual(providedRefSecret, String(env.GC2_SELF_HOSTED_REFEREE_SECRET || ""))) {
          return jsonResponse({ error: "Separate self-hosted referee secret required." }, 401, request, env);
        }
        const refereeId = String(body.referee_id || "gc2_local_trusted_referee");
        const campaignId = String(body.campaign_id || "");
        if (!/^[A-Za-z0-9_.-]{1,128}$/.test(refereeId) || !/^[A-Za-z0-9_.-]{1,128}$/.test(campaignId)) {
          return jsonResponse({ error: "Invalid referee_id or campaign_id." }, 400, request, env);
        }
        const campaign = await db.prepare("SELECT officiality, status FROM campaigns WHERE campaign_id=?").bind(campaignId).first();
        if (!campaign || campaign.status !== "OPEN" || !["OFFICIAL_SANDBOXED", "DEMO_NON_OFFICIAL"].includes(campaign.officiality)) {
          return jsonResponse({ error: "Referee sessions require an OPEN OFFICIAL_SANDBOXED or DEMO_NON_OFFICIAL campaign." }, 403, request, env);
        }
        const expiresEpoch = Math.floor(Date.now() / 1000) + 900;
        const rawRefereeToken = `rfs_${crypto.randomUUID().replace(/-/g, "")}${crypto.randomUUID().replace(/-/g, "")}`;
        const tokenHash = await sha256Hex(rawRefereeToken);
        const runId = String(body.run_id || `ref_${Date.now()}`);
        const candidateSha = String(body.candidate_sha || "0".repeat(40));
        if (!/^[a-f0-9]{40}$/i.test(candidateSha)) {
          return jsonResponse({ error: "Invalid candidate_sha." }, 400, request, env);
        }
        const actions = ["claim", "artifact_read", "result"];
        const targetTable = campaign.officiality === "OFFICIAL_SANDBOXED" ? "cluster_referee_sessions" : "cluster_demo_referee_sessions";
        await db.prepare(
          `INSERT INTO ${targetTable}
            (token_sha256, identity_subject, repository, workflow_ref, workflow_sha, commit_sha, run_id, run_attempt, campaign_id, officiality, actions_json, expires_epoch, revoked, created_utc)
           VALUES (?, ?, 'self_hosted_local', 'SELF_HOSTED_LOCAL/referee', ?, ?, ?, 1, ?, ?, ?, ?, 0, ?)`
        ).bind(tokenHash, `self_hosted_local:referee:${refereeId}`, candidateSha, candidateSha, runId, campaignId, campaign.officiality, JSON.stringify(actions), expiresEpoch, now).run();
        return jsonResponse({ referee_id: refereeId, campaign_id: campaignId, officiality: campaign.officiality, referee_token: rawRefereeToken, token_type: "Bearer", expires_epoch: expiresEpoch, actions, deployment_profile: "SELF_HOSTED_LOCAL" }, 201, request, env, 0, true);
      }

      if (path === "/api/v2/control/local/leaderboards/publish") {
        if (!isSelfHostedLocal(env, request)) {
          return jsonResponse({ error: "Self-hosted local leaderboard publication is disabled outside verified localhost execution." }, 403, request, env);
        }
        const providedRefSecret = String(request.headers.get("X-GC2-Referee-Secret") || "");
        if (!constantTimeEqual(providedRefSecret, String(env.GC2_SELF_HOSTED_REFEREE_SECRET || ""))) {
          return jsonResponse({ error: "Separate self-hosted referee secret required." }, 401, request, env);
        }
        const campaignId = String(body.campaign_id || "");
        const officiality = String(body.officiality || "");
        const stage = String(body.stage || "StageB");
        const payload = body.payload;
        if (!/^[A-Za-z0-9_.-]{1,128}$/.test(campaignId) || !["OFFICIAL_SANDBOXED", "DEMO_NON_OFFICIAL"].includes(officiality) ||
            !/^[A-Za-z0-9_.-]{1,64}$/.test(stage) || !payload || typeof payload !== "object" || Array.isArray(payload) ||
            !payload.leaderboards || typeof payload.leaderboards !== "object") {
          return jsonResponse({ error: "Invalid Option-A leaderboard publication payload." }, 400, request, env);
        }
        const camp = await db.prepare("SELECT officiality FROM campaigns WHERE campaign_id=?").bind(campaignId).first();
        if (!camp || camp.officiality !== officiality) {
          return jsonResponse({ error: "Campaign officiality mismatch for leaderboard publication." }, 409, request, env);
        }
        const isProvisionalOfficial =
          officiality === "OFFICIAL_SANDBOXED" &&
          (Boolean(payload.provisional) || String(payload.verdict || "") === "INCOMPLETE");
        const analysisStatus = isProvisionalOfficial
          ? "PROVISIONAL_EXPLORATORY_REFEREE_VERIFIED"
          : "TRUSTED_OPTION_A_VERIFIED";
        const stored = scrubSecrets({
          ...payload,
          campaign_id: campaignId,
          officiality,
          stage,
          provisional: isProvisionalOfficial ? true : Boolean(payload.provisional),
          analysis_status: analysisStatus,
          published_utc: now,
        });
        await db.prepare(
          `INSERT INTO cluster_leaderboards (campaign_id, officiality, stage, payload_json, published_by, updated_utc)
           VALUES (?, ?, ?, ?, 'self_hosted_local:referee', ?)
           ON CONFLICT(campaign_id, officiality, stage) DO UPDATE SET
             payload_json=excluded.payload_json, published_by=excluded.published_by, updated_utc=excluded.updated_utc`
        ).bind(campaignId, officiality, stage, JSON.stringify(canonicalSort(stored)), now).run();
        return jsonResponse({ published: true, campaign_id: campaignId, officiality, stage }, 200, request, env);
      }

      if (path === "/api/v2/control/campaigns/enqueue") {
        const cid = String(body.campaign_id || "");
        if (!/^[A-Za-z0-9_.-]{1,128}$/.test(cid)) return jsonResponse({ error: "Invalid campaign_id." }, 400, request, env);
        const off = String(body.officiality || "");
        if (!(["OFFICIAL_SANDBOXED", "DEMO_NON_OFFICIAL"].includes(off))) return jsonResponse({ error: "Invalid officiality." }, 400, request, env);
        const tasks = Array.isArray(body.tasks) ? body.tasks : [];
        if (tasks.length < 1 || tasks.length > MAX_SCHEDULED_BUDGET) return jsonResponse({ error: "tasks must contain 1 to 1,350 entries." }, 400, request, env);
        const normalized = [];
        const ids = new Set();
        const orders = new Set();
        for (let idx = 0; idx < tasks.length; idx++) {
          const t = tasks[idx] || {};
          const taskId = String(t.task_id || "");
          const stage = String(t.stage || "");
          const entrant = String(t.entrant_id || "");
          const dataset = String(t.dataset_id || "");
          const digest = t.approved_image_digest == null ? null : String(t.approved_image_digest).toLowerCase();
          const budget = Number(t.budget_s ?? 60);
          const seed = Number(t.seed ?? 101);
          const shard = Number(t.shard_id ?? 0);
          const defaultOrder = off === "DEMO_NON_OFFICIAL" ? idx + 1 : NaN;
          const order = t.order_index === undefined || t.order_index === null ? defaultOrder : Number(t.order_index);
          const cohortId = String(t.cohort_id ?? "");
          const cohortPos = t.cohort_position === undefined || t.cohort_position === null ? null : Number(t.cohort_position);
          if (!/^[A-Za-z0-9_.-]{1,128}$/.test(taskId) || ids.has(taskId) ||
              !/^[A-Za-z0-9_.-]{1,128}$/.test(stage) || !/^[A-Za-z0-9_.-]{1,128}$/.test(entrant) || !/^[A-Za-z0-9_.-]{1,128}$/.test(dataset) ||
              !Number.isFinite(budget) || budget <= 0 || budget > 86400 || !Number.isSafeInteger(seed) || !Number.isInteger(shard) || shard < 0 || shard > 3 || !Number.isSafeInteger(order) || order < 1 || orders.has(order) ||
              (off === "OFFICIAL_SANDBOXED" && !/^sha256:[a-f0-9]{64}$/.test(digest || ""))) {
            return jsonResponse({ error: `Invalid or duplicate task/order_index definition at index ${idx}; official tasks require explicit unique order_index and a sha256 image digest.` }, 400, request, env);
          }
          ids.add(taskId);
          orders.add(order);
          normalized.push({
            ...t,
            task_id: taskId,
            stage,
            entrant_id: entrant,
            dataset_id: dataset,
            task_type: String(t.task_type || ""),
            category: String(t.category || "iid_classification"),
            primary_metric: String(t.primary_metric || "roc_auc"),
            split_kind: String(t.split_kind || "iid"),
            tier: String(t.tier || "small"),
            approved_image_digest: digest,
            budget_s: budget,
            seed,
            shard_id: shard,
            order_index: order,
            cohort_id: cohortId,
            cohort_position: cohortPos,
          });
        }
        const sortedNormalized = [...normalized].sort((a, b) => a.order_index - b.order_index);
        const specObj = body.spec && typeof body.spec === "object" && !Array.isArray(body.spec) ? body.spec : {};
        const pickMeta = (key) => {
          const topVal = Object.hasOwn(body, key) && body[key] != null ? String(body[key]) : null;
          const specVal = Object.hasOwn(specObj, key) && specObj[key] != null ? String(specObj[key]) : null;
          if (topVal !== null && specVal !== null && topVal !== specVal) return { conflict: true, value: null };
          return { conflict: false, value: topVal ?? specVal };
        };
        const schedVerPick = pickMeta("scheduler_version");
        const schedShaPick = pickMeta("schedule_sha256");
        const manifestShaPick = pickMeta("task_manifest_sha256");
        const cfgShaPick = pickMeta("frozen_config_sha256");
        if (schedVerPick.conflict || schedShaPick.conflict || manifestShaPick.conflict || cfgShaPick.conflict) {
          return jsonResponse({ error: "Conflicting scheduling metadata between top-level body and spec." }, 400, request, env);
        }

        const recomputedScheduleSha = await computeCanonicalScheduleSha256(sortedNormalized);
        const recomputedTaskManifestSha = await computeCanonicalTaskManifestSha256(sortedNormalized);
        let schedulerVersion = schedVerPick.value;
        let suppliedScheduleSha = schedShaPick.value ? schedShaPick.value.toLowerCase() : null;
        let suppliedTaskManifestSha = manifestShaPick.value ? manifestShaPick.value.toLowerCase() : null;
        let suppliedFrozenCfgSha = cfgShaPick.value ? cfgShaPick.value.toLowerCase() : null;
        let scheduleProvenance = "DEMO_UNVERIFIED";

        if (off === "OFFICIAL_SANDBOXED") {
          if (!schedulerVersion || schedulerVersion !== NEUTRAL_SCHEDULER_VERSION) {
            return jsonResponse({ error: `OFFICIAL_SANDBOXED requires explicit scheduler_version='${NEUTRAL_SCHEDULER_VERSION}'.` }, 400, request, env);
          }
          if (!isHex64(suppliedScheduleSha) || !isHex64(suppliedTaskManifestSha) || !isHex64(suppliedFrozenCfgSha)) {
            return jsonResponse({ error: "OFFICIAL_SANDBOXED requires valid 64-char hex schedule_sha256, task_manifest_sha256, and frozen_config_sha256." }, 400, request, env);
          }
          const validationErr = validateOfficialNeutralSchedule(sortedNormalized);
          if (validationErr) {
            return jsonResponse({ error: `Official neutral schedule validation failed: ${validationErr}` }, 400, request, env);
          }
          if (recomputedScheduleSha !== suppliedScheduleSha) {
            return jsonResponse({ error: "schedule_sha256 mismatch: supplied schedule digest does not match recomputed canonical schedule." }, 400, request, env);
          }
          if (recomputedTaskManifestSha !== suppliedTaskManifestSha) {
            return jsonResponse({ error: "task_manifest_sha256 mismatch: supplied task manifest digest does not match recomputed canonical task manifest." }, 400, request, env);
          }
          scheduleProvenance = "VERIFIED_NEUTRAL_BALANCED_LATIN";
        } else {
          if (schedulerVersion === NEUTRAL_SCHEDULER_VERSION) {
            if (!isHex64(suppliedScheduleSha) || !isHex64(suppliedTaskManifestSha) ||
                recomputedScheduleSha !== suppliedScheduleSha || recomputedTaskManifestSha !== suppliedTaskManifestSha) {
              return jsonResponse({ error: "Supplied neutral schedule/task manifest SHA-256 mismatch." }, 400, request, env);
            }
            scheduleProvenance = "DEMO_NEUTRAL_VERIFIED";
          } else {
            schedulerVersion = schedulerVersion || "DEMO_UNVERIFIED";
            if (suppliedScheduleSha !== null && (!isHex64(suppliedScheduleSha) || recomputedScheduleSha !== suppliedScheduleSha)) {
              return jsonResponse({ error: "Invalid or mismatched schedule_sha256." }, 400, request, env);
            }
            if (suppliedTaskManifestSha !== null && (!isHex64(suppliedTaskManifestSha) || recomputedTaskManifestSha !== suppliedTaskManifestSha)) {
              return jsonResponse({ error: "Invalid or mismatched task_manifest_sha256." }, 400, request, env);
            }
          }
        }

        const cohortManifest = off === "OFFICIAL_SANDBOXED" ? buildCompactCohortManifest(sortedNormalized) : null;
        const persistedSpec = {
          ...specObj,
          officiality: off,
          scheduler_version: schedulerVersion,
          schedule_provenance: scheduleProvenance,
          schedule_sha256: recomputedScheduleSha,
          task_manifest_sha256: recomputedTaskManifestSha,
          ...(suppliedFrozenCfgSha ? { frozen_config_sha256: suppliedFrozenCfgSha } : {}),
          ...(cohortManifest ? { cohort_manifest: cohortManifest } : {}),
        };
        const reservationId = `schedule_${crypto.randomUUID().replace(/-/g, "")}`;
        const reserve = db.prepare(
          `INSERT INTO cluster_budget_reservations (reservation_id, campaign_id, officiality, scheduled_count, contingency_count, created_utc)
           SELECT ?, ?, ?, ?, 0, ?
           WHERE ? <= 1350 AND ? <= 1367 AND
             COALESCE((SELECT SUM(scheduled_count) FROM cluster_budget_reservations WHERE officiality=?), 0) + ? <= 1350 AND
             COALESCE((SELECT SUM(scheduled_count + contingency_count) FROM cluster_budget_reservations WHERE officiality=?), 0) + ? <= 1367 AND
             COALESCE((SELECT SUM(contingency_count) FROM cluster_budget_reservations WHERE officiality=?), 0) <= 17`
        ).bind(reservationId, cid, off, sortedNormalized.length, now, sortedNormalized.length, sortedNormalized.length, off, sortedNormalized.length, off, sortedNormalized.length, off);
        const campaignStmt = db.prepare(
          `INSERT INTO campaigns (campaign_id, protocol_version, officiality, status, max_budget, scheduled_budget, contingency_reserve, spec_json, created_utc)
           SELECT ?, '2.0.0', ?, 'OPEN', 1367, 1350, 17, ?, ?
           WHERE EXISTS (SELECT 1 FROM cluster_budget_reservations WHERE reservation_id = ?)`
        ).bind(cid, off, JSON.stringify(scrubSecrets(persistedSpec)), now, reservationId);
        const taskStmts = sortedNormalized.map((t) => db.prepare(
          `INSERT INTO cluster_tasks (task_id, campaign_id, officiality, stage, entrant_id, dataset_id, task_type, category, primary_metric, split_kind, tier, budget_s, seed, shard_id, order_index, state, attempt_number, approved_image_digest, created_utc, updated_utc)
           SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'QUEUED', 1, ?, ?, ?
           WHERE EXISTS (SELECT 1 FROM cluster_budget_reservations WHERE reservation_id = ?)`
        ).bind(t.task_id, cid, off, t.stage, t.entrant_id, t.dataset_id, t.task_type, t.category, t.primary_metric, t.split_kind, t.tier, t.budget_s, t.seed, t.shard_id, t.order_index, t.approved_image_digest, now, now, reservationId));
        try { await db.batch([reserve, campaignStmt, ...taskStmts]); }
        catch { return jsonResponse({ error: "Campaign already exists or task reservation conflicts; no tasks were enqueued." }, 409, request, env); }
        const reserved = await db.prepare("SELECT scheduled_count FROM cluster_budget_reservations WHERE reservation_id=?").bind(reservationId).first();
        if (!reserved) return jsonResponse({ error: "Budget reservation unavailable; no tasks were enqueued." }, 409, request, env);
        const actual = await db.prepare("SELECT COUNT(*) AS c FROM cluster_tasks WHERE campaign_id=?").bind(cid).first();
        if (Number(actual?.c || 0) !== sortedNormalized.length) return jsonResponse({ error: "Reservation/task count mismatch; campaign is not eligible for execution." }, 409, request, env);
        return jsonResponse({
          campaign_id: cid,
          enqueued: sortedNormalized.length,
          scheduled_reserved: sortedNormalized.length,
          scheduler_version: schedulerVersion,
          schedule_provenance: scheduleProvenance,
          schedule_sha256: recomputedScheduleSha,
          task_manifest_sha256: recomputedTaskManifestSha,
          ...(suppliedFrozenCfgSha ? { frozen_config_sha256: suppliedFrozenCfgSha } : {}),
        }, 201, request, env);
      }

      if (path === "/api/v2/control/workers/register") {
        return jsonResponse({ error: "Caller-supplied worker registration is disabled; exchange a protected GitHub OIDC identity." }, 410, request, env);
      }

      if (path === "/api/v2/control/tasks/lease") {
        const wid = String(body.worker_id || "");
        const worker = await db.prepare("SELECT * FROM cluster_workers WHERE worker_id = ?").bind(wid).first();
        if (!worker || worker.auth_state !== "AUTHENTICATED") {
          return jsonResponse({ error: "Worker not registered or not authenticated." }, 403, request, env);
        }
        const campaign = await db.prepare("SELECT officiality, status FROM campaigns WHERE campaign_id = ?").bind(workerCredential.campaign_id).first();
        if (!campaign || campaign.status !== "OPEN") return jsonResponse({ error: "Campaign is unavailable." }, 404, request, env);
        if (body.officiality && body.officiality !== campaign.officiality) {
          return jsonResponse({ error: "Worker campaign scope or officiality mismatch." }, 403, request, env);
        }
        if (campaign.officiality === "OFFICIAL_SANDBOXED" &&
            (worker.runtime_qualification !== "QUALIFIED_GVISOR_SANDBOXED" || worker.official_auth !== "OFFICIAL_AUTHORIZED" ||
             !workerCredential.qualification_id)) {
          return jsonResponse({ error: "Official worker has no current protected qualification." }, 403, request, env);
        }

        const clauses = ["state = 'QUEUED'", "campaign_id = ?", "officiality = ?"];
        const params = [workerCredential.campaign_id, campaign.officiality];
        if (body.shard_id !== undefined && body.shard_id !== null) {
          if (!Number.isInteger(Number(body.shard_id)) || Number(body.shard_id) < 0 || Number(body.shard_id) > 3) return jsonResponse({ error: "Invalid shard_id." }, 400, request, env);
          clauses.push("shard_id = ?");
          params.push(Number(body.shard_id));
        }
        const ttl = Number(body.lease_ttl_s ?? 480);
        if (!Number.isFinite(ttl) || ttl < 30 || ttl > 1800) return jsonResponse({ error: "lease_ttl_s must be between 30 and 1,800 seconds." }, 400, request, env);
        const expires = new Date(Date.now() + ttl * 1000).toISOString().replace(/\.\d{3}Z$/, "Z");
        let leasedCand = null;
        let leaseId = null;
        let runId = null;
        let leaseCommitted = false;
        for (let candAttempt = 0; candAttempt < 4 && !leaseCommitted; candAttempt++) {
          const cand = await db
            .prepare(`SELECT * FROM cluster_tasks WHERE ${clauses.join(" AND ")} ORDER BY order_index ASC, task_id ASC LIMIT 1`)
            .bind(...params)
            .first();
          if (!cand) return jsonResponse({ task: null }, 200, request, env);
          if (campaign.officiality === "OFFICIAL_SANDBOXED" && !credentialAllowsImage(workerCredential, cand.approved_image_digest)) {
            return jsonResponse({ error: "Task image digest is not bound to this worker's approved qualification." }, 403, request, env);
          }
          const reservation = await db.prepare("SELECT reservation_id FROM cluster_budget_reservations WHERE campaign_id=? AND scheduled_count>0 LIMIT 1").bind(cand.campaign_id).first();
          if (!reservation) return jsonResponse({ error: "No scheduled budget reservation exists for campaign." }, 409, request, env);
          leaseId = `lease_${crypto.randomUUID().replace(/-/g, "").slice(0, 16)}`;
          runId = `${cand.campaign_id}_${cand.stage}_${cand.entrant_id}_${cand.dataset_id}_s${cand.seed}_a${cand.attempt_number}`;
          const runPayload = {
            run_id: runId,
            campaign_id: cand.campaign_id,
            officiality: cand.officiality,
            stage: cand.stage,
            entrant_id: cand.entrant_id,
            dataset_id: cand.dataset_id,
            task_type: cand.task_type,
            split_kind: cand.split_kind,
            seed: cand.seed,
            attempt_number: cand.attempt_number,
            planned_order_index: Number(cand.order_index),
            lease_acquired_utc: now,
            retry_attempt: Number(cand.attempt_number),
            state: "QUEUED",
            execution_stage_label: `LEASED (${wid})`,
            worker_id: wid,
            budget_s: cand.budget_s,
            updated_utc: now,
          };
          const eventInput = {
            event_id: `${runId}_LEASE_${leaseId.slice(-8)}`,
            timestamp_utc: now,
            campaign_id: cand.campaign_id,
            run_id: runId,
            attempt_number: cand.attempt_number,
            officiality: cand.officiality,
            stage: cand.stage,
            entrant_id: cand.entrant_id,
            dataset_id: cand.dataset_id,
            task_type: cand.task_type,
            seed: cand.seed,
            worker_id: wid,
            event_type: "RUN_QUEUED",
            state: "QUEUED",
            execution_stage_label: `Leased by ${worker.provider} (${wid})`,
            progress_measurable: false,
            telemetry: { cpu_pct: 0, ram_mb: 0, elapsed_s: 0, budget_s: cand.budget_s, planned_order_index: Number(cand.order_index) },
          };
          for (let retry = 0; retry < 5 && !leaseCommitted; retry++) {
            const chain = await prepareChainEvent(db, eventInput, { sql: "task_id=? AND lease_id=? AND state='LEASED'", params: [cand.task_id, leaseId] });
            const statements = [
              db.prepare(
                `INSERT INTO cluster_worker_lease_slots (lease_id, worker_id, task_id, active, created_utc)
                 SELECT ?, ?, ?, 1, ? WHERE
                   (SELECT COUNT(*) FROM cluster_worker_lease_slots WHERE worker_id=? AND active=1) < ? AND
                   EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND state='QUEUED')`
              ).bind(leaseId, wid, cand.task_id, now, wid, Number(worker.max_concurrency), cand.task_id),
              db.prepare(
                `UPDATE cluster_tasks SET state='LEASED', worker_id=?, lease_id=?, lease_expires_utc=?, lease_generation=lease_generation+1, updated_utc=?
                 WHERE task_id=? AND state='QUEUED' AND campaign_id=? AND officiality=? AND
                   EXISTS (SELECT 1 FROM cluster_worker_lease_slots WHERE lease_id=? AND active=1)`
              ).bind(wid, leaseId, expires, now, cand.task_id, cand.campaign_id, cand.officiality, leaseId),
              db.prepare(
                `INSERT INTO runs (run_id, campaign_id, officiality, stage, entrant_id, dataset_id, task_type, split_kind, seed, attempt_number, state, execution_stage_label, worker_id, budget_s, updated_utc, payload_json)
                 SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'QUEUED', ?, ?, ?, ?, ?
                 WHERE EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND state='LEASED' AND lease_id=?)`
              ).bind(runId, cand.campaign_id, cand.officiality, cand.stage, cand.entrant_id, cand.dataset_id, cand.task_type, cand.split_kind, cand.seed, cand.attempt_number, runPayload.execution_stage_label, wid, cand.budget_s, now, JSON.stringify(runPayload), cand.task_id, leaseId),
            ];
            if (chain.statement) statements.push(chain.statement);
            const assertionId = `lease_${crypto.randomUUID()}`;
            statements.push(...transactionAssertion(db, assertionId,
              `NOT EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND state='LEASED' AND lease_id=?) OR (
                 EXISTS (SELECT 1 FROM cluster_worker_lease_slots WHERE lease_id=? AND worker_id=? AND task_id=? AND active=1) AND
                 EXISTS (SELECT 1 FROM runs WHERE run_id=? AND attempt_number=? AND state='QUEUED') AND
                 EXISTS (SELECT 1 FROM events WHERE event_id=?)
               )`,
              [cand.task_id, leaseId, leaseId, wid, cand.task_id, runId, cand.attempt_number, eventInput.event_id]));
            try {
              const result = await db.batch(statements);
              leaseCommitted = Number(result?.[1]?.meta?.changes || 0) === 1;
              if (leaseCommitted && (!result?.[2]?.meta?.changes || (chain.statement && !result?.[3]?.meta?.changes))) {
                throw new Error("Lease side effects did not commit consistently.");
              }
            } catch (err) {
              if (!/UNIQUE constraint|SQLITE_CONSTRAINT/i.test(String(err?.message || err)) || retry === 4) throw err;
            }
          }
          if (leaseCommitted) leasedCand = cand;
          else {
            const slotCheck = await db.prepare("SELECT COUNT(*) AS c FROM cluster_worker_lease_slots WHERE worker_id=? AND active=1").bind(wid).first();
            if (Number(slotCheck?.c || 0) >= Number(worker.max_concurrency)) break;
          }
        }
        if (!leaseCommitted || !leasedCand) return jsonResponse({ task: null, reason: "CONCURRENCY_CAP_OR_LEASE_RACE" }, 200, request, env);
        return jsonResponse({
          task: {
            ...leasedCand,
            worker_id: wid,
            lease_id: leaseId,
            lease_expires_utc: expires,
            run_id: runId,
            planned_order_index: Number(leasedCand.order_index),
            lease_acquired_utc: now,
            retry_attempt: Number(leasedCand.attempt_number),
          },
        }, 200, request, env);
      }

      if (path === "/api/v2/control/workers/heartbeat") {
        const wid = String(body.worker_id || "");
        const worker = await db.prepare("SELECT * FROM cluster_workers WHERE worker_id = ?").bind(wid).first();
        if (!worker) return jsonResponse({ error: "Unknown worker." }, 404, request, env);
        if (Object.prototype.hasOwnProperty.call(body, "active_task_ids") || !Array.isArray(body.active_leases) || body.active_leases.length > 100) {
          return jsonResponse({ error: "Heartbeat requires a bounded active_leases list containing task_id, lease_id, and attempt_number." }, 400, request, env);
        }
        const extend = Number(body.lease_extend_s ?? 180);
        if (!Number.isFinite(extend) || extend < 30 || extend > 900) return jsonResponse({ error: "lease_extend_s must be between 30 and 900 seconds." }, 400, request, env);
        const expires = new Date(Date.now() + extend * 1000).toISOString().replace(/\.\d{3}Z$/, "Z");
        await db.prepare("UPDATE cluster_workers SET last_heartbeat_utc=?, status='ONLINE' WHERE worker_id=? AND identity_subject=?").bind(now, wid, workerCredential.identity_subject).run();
        let extended = 0;
        for (const lease of body.active_leases) {
          const tid = String(lease?.task_id || "");
          const lid = String(lease?.lease_id || "");
          const attempt = Number(lease?.attempt_number);
          if (!/^[A-Za-z0-9_.-]{1,160}$/.test(tid) || !/^lease_[a-f0-9]{16}$/.test(lid) || !Number.isSafeInteger(attempt) || attempt < 1) continue;
          const update = await db.batch([
            db.prepare(
              `UPDATE cluster_tasks SET state='RUNNING', lease_expires_utc=?, updated_utc=?
               WHERE task_id=? AND worker_id=? AND lease_id=? AND attempt_number=? AND state IN ('LEASED','RUNNING') AND lease_expires_utc >= ?
                 AND EXISTS (SELECT 1 FROM runs WHERE run_id=(SELECT campaign_id || '_' || stage || '_' || entrant_id || '_' || dataset_id || '_s' || seed || '_a' || attempt_number FROM cluster_tasks WHERE task_id=?) AND attempt_number=? AND state IN ('QUEUED','INITIALIZING','RUNNING'))`
            ).bind(expires, now, tid, wid, lid, attempt, now, tid, attempt),
            db.prepare(
              `UPDATE runs SET state='RUNNING', execution_stage_label='RUNNING', updated_utc=?,
                 payload_json=json_set(payload_json, '$.state', 'RUNNING', '$.execution_stage_label', 'RUNNING', '$.updated_utc', ?)
               WHERE run_id=(SELECT campaign_id || '_' || stage || '_' || entrant_id || '_' || dataset_id || '_s' || seed || '_a' || attempt_number FROM cluster_tasks WHERE task_id=? AND worker_id=? AND lease_id=? AND attempt_number=?)
                 AND attempt_number=? AND state IN ('QUEUED','INITIALIZING','RUNNING')
                 AND EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND worker_id=? AND lease_id=? AND attempt_number=? AND state='RUNNING' AND lease_expires_utc>=?)`
            ).bind(now, now, tid, wid, lid, attempt, attempt, tid, wid, lid, attempt, now),
            ...transactionAssertion(db, `heartbeat_${crypto.randomUUID()}`,
              `NOT EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND worker_id=? AND lease_id=? AND attempt_number=? AND state='RUNNING' AND updated_utc=? AND lease_expires_utc=?) OR
               EXISTS (SELECT 1 FROM runs r JOIN cluster_tasks t ON r.run_id=(t.campaign_id || '_' || t.stage || '_' || t.entrant_id || '_' || t.dataset_id || '_s' || t.seed || '_a' || t.attempt_number)
                 WHERE t.task_id=? AND t.worker_id=? AND t.lease_id=? AND t.attempt_number=? AND t.state='RUNNING' AND t.lease_expires_utc=? AND r.attempt_number=? AND r.state='RUNNING' AND r.updated_utc=?)`,
              [tid, wid, lid, attempt, now, expires, tid, wid, lid, attempt, expires, attempt, now]),
          ]);
          extended += Number(update?.[0]?.meta?.changes || 0);
        }
        return jsonResponse({ worker_id: wid, last_heartbeat_utc: now, extended_leases: extended }, 200, request, env);
      }

      if (path === "/api/v2/control/tasks/reap") {
        return jsonResponse(await reapExpiredTasks(db, now), 200, request, env);
      }

      if (path === "/api/v2/control/tasks/artifact") {
        const tid = String(body.task_id || "");
        const wid = String(body.worker_id || "");
        const lid = String(body.lease_id || "");
        const attempt = Number(body.attempt_number);
        const suppliedPredictionHash = String(body.prediction_artifact_sha256 || "").toLowerCase();
        const suppliedArtifactHash = String(body.artifact_sha256 || "").toLowerCase();
        const size = Number(body.size_bytes);
        const metadata = body.artifact_metadata;
        const metadataKeys = new Set(["entrant_id", "dataset_id", "dataset_content_sha256", "seed", "execution_kind", "docker_runtime", "image_digest", "y_test_absent_verified"]);
        if (!/^[A-Za-z0-9_.-]{1,160}$/.test(tid) || !/^lease_[a-f0-9]{16}$/.test(lid) || !Number.isSafeInteger(attempt) || attempt < 1 ||
            !/^[a-f0-9]{64}$/.test(suppliedPredictionHash) || !/^[a-f0-9]{64}$/.test(suppliedArtifactHash) ||
            !Number.isSafeInteger(size) || size < 1 || size > MAX_REMOTE_ARTIFACT_BYTES || body.artifact_format !== "application/json" ||
            !metadata || typeof metadata !== "object" || Array.isArray(metadata) || Object.keys(metadata).some((key) => !metadataKeys.has(key))) {
          return jsonResponse({ error: "Malformed prediction artifact request." }, 400, request, env);
        }
        const art = body.artifact;
        if (["score", "skill_score", "baseline_score", "referee_evaluated", "y_test", "y_train"].some((key) => Object.hasOwn(body, key)) ||
            (art && ["score", "skill_score", "baseline_score", "referee_evaluated", "y_test", "y_train"].some((key) => Object.hasOwn(art, key)))) {
          return jsonResponse({ error: "Worker artifact submission cannot contain scores or referee assertions." }, 400, request, env);
        }
        const task = await db.prepare("SELECT * FROM cluster_tasks WHERE task_id=?").bind(tid).first();
        if (!task) return jsonResponse({ error: "Unknown task_id." }, 404, request, env);
        if (task.campaign_id !== workerCredential.campaign_id || task.worker_id !== wid || task.lease_id !== lid || Number(task.attempt_number) !== attempt ||
            !["LEASED", "RUNNING"].includes(task.state) || Date.parse(task.lease_expires_utc || "") < Date.parse(now)) {
          return jsonResponse({ error: "Expired, stale, or mismatched task lease." }, 409, request, env);
        }
        if (!env.GC2_ARTIFACTS) return jsonResponse({ error: "Private artifact storage is unavailable." }, 503, request, env);
        if (task.officiality === "OFFICIAL_SANDBOXED" && (metadata.execution_kind !== "REAL_GVISOR_CONTAINER" || metadata.docker_runtime !== "runsc" ||
            metadata.y_test_absent_verified !== true || metadata.image_digest !== task.approved_image_digest || !credentialAllowsImage(workerCredential, metadata.image_digest) ||
            body.approved_image_digest !== task.approved_image_digest || metadata.entrant_id !== task.entrant_id || metadata.dataset_id !== task.dataset_id ||
            Number(metadata.seed) !== Number(task.seed) || !/^[a-f0-9]{64}$/.test(String(metadata.dataset_content_sha256 || "")))) {
          return jsonResponse({ error: "Official artifacts require the qualified task image and verified runtime metadata." }, 403, request, env);
        }
        const existing = await db.prepare("SELECT prediction_artifact_sha256, artifact_sha256, artifact_id, size_bytes FROM cluster_prediction_artifacts WHERE task_id=? AND attempt_number=?").bind(tid, attempt).first();
        if (existing) {
          const sameArtifact = existing.prediction_artifact_sha256 === suppliedPredictionHash && existing.artifact_sha256 === suppliedArtifactHash && Number(existing.size_bytes) === size;
          return jsonResponse(sameArtifact ? { accepted: true, already_recorded: true, state: "EVALUATING", task_id: tid,
            attempt_number: attempt, artifact_id: existing.artifact_id, artifact_sha256: existing.artifact_sha256, size_bytes: Number(existing.size_bytes) }
            : { error: "Conflicting artifact already exists for this attempt." }, sameArtifact ? 200 : 409, request, env);
        }
        const pending = await db.prepare("SELECT upload_id,artifact_id,object_key,artifact_sha256,prediction_artifact_sha256,size_bytes,artifact_metadata_json,expires_epoch FROM cluster_artifact_uploads WHERE task_id=? AND attempt_number=? AND state='PENDING'").bind(tid, attempt).first();
        if (pending) {
          const samePending = pending.artifact_sha256 === suppliedArtifactHash && pending.prediction_artifact_sha256 === suppliedPredictionHash &&
            Number(pending.size_bytes) === size && pending.artifact_metadata_json === JSON.stringify(canonicalSort(metadata)) && Number(pending.expires_epoch) > Math.floor(Date.now() / 1000);
          if (!samePending) return jsonResponse({ error: "Conflicting pending artifact declaration exists for this attempt." }, 409, request, env);
          if (!art) return jsonResponse({ upload_id: pending.upload_id, upload_url: `/api/v2/control/tasks/artifact/${pending.upload_id}`,
            artifact_id: pending.artifact_id, task_id: tid, attempt_number: attempt, expires_epoch: Number(pending.expires_epoch) }, 202, request, env);
        }
        const artifactId = pending?.artifact_id || `art_${crypto.randomUUID().replace(/-/g, "")}`;
        const uploadId = pending?.upload_id || `up_${crypto.randomUUID().replace(/-/g, "")}`;
        const objectKey = pending?.object_key || `artifacts/${task.campaign_id}/${task.task_id}/a${attempt}/${artifactId}.json`;
        const expiresEpoch = Math.min(Number(workerCredential.expires_epoch), Math.floor(Date.now() / 1000) + 600);
        if (!pending) {
          try {
            await db.prepare(
              `INSERT INTO cluster_artifact_uploads
                (upload_id,artifact_id,object_key,task_id,campaign_id,worker_id,lease_id,attempt_number,artifact_format,size_bytes,artifact_sha256,prediction_artifact_sha256,artifact_metadata_json,expires_epoch,state,created_utc)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,'PENDING',?)`
            ).bind(uploadId, artifactId, objectKey, tid, task.campaign_id, wid, lid, attempt, "application/json", size, suppliedArtifactHash,
              suppliedPredictionHash, JSON.stringify(canonicalSort(metadata)), expiresEpoch, now).run();
          } catch {
            return jsonResponse({ error: "An artifact upload already exists for this task attempt." }, 409, request, env);
          }
        }
        if (!art) {
          return jsonResponse({ upload_id: uploadId, upload_url: `/api/v2/control/tasks/artifact/${uploadId}`, artifact_id: artifactId,
            task_id: tid, attempt_number: attempt, expires_epoch: expiresEpoch }, 202, request, env);
        }
        if (typeof art !== "object" || Array.isArray(art)) return jsonResponse({ error: "Inline artifact must be an object." }, 400, request, env);
        const artifactBytes = new TextEncoder().encode(JSON.stringify(canonicalSort(art)));
        if (artifactBytes.byteLength !== size || artifactBytes.byteLength > 32768 || await sha256Hex(artifactBytes) !== suppliedArtifactHash) {
          await db.prepare("DELETE FROM cluster_artifact_uploads WHERE upload_id=? AND state='PENDING'").bind(uploadId).run();
          return jsonResponse({ error: "Inline artifact bytes do not match the declared hash, size or inline limit." }, 400, request, env);
        }
        const internalDigest = await sha256Hex(JSON.stringify(canonicalSort(Object.fromEntries(Object.entries(art).filter(([k]) => !["prediction_artifact_sha256", "y_test", "y_train"].includes(k))))));
        if (internalDigest !== suppliedPredictionHash) {
          await db.prepare("DELETE FROM cluster_artifact_uploads WHERE upload_id=? AND state='PENDING'").bind(uploadId).run();
          return jsonResponse({ error: "Prediction artifact canonical digest mismatch." }, 400, request, env);
        }
        if (await env.GC2_ARTIFACTS.head(objectKey)) return jsonResponse({ error: "Immutable artifact object key already exists." }, 409, request, env);
        await env.GC2_ARTIFACTS.put(objectKey, artifactBytes, { httpMetadata: { contentType: "application/json" }, customMetadata: { artifact_id: artifactId, task_id: tid, lease_id: lid, attempt_number: String(attempt), artifact_sha256: suppliedArtifactHash } });
        const result = await finalizeRemoteArtifact(db, env, { upload_id: uploadId, artifact_id: artifactId, object_key: objectKey,
          task_id: tid, campaign_id: task.campaign_id, worker_id: wid, lease_id: lid, attempt_number: attempt,
          size_bytes: size, artifact_sha256: suppliedArtifactHash, prediction_artifact_sha256: suppliedPredictionHash, artifact_format: "application/json" }, art, metadata, now);
        if (!result.accepted) return jsonResponse({ error: result.error }, result.status || 409, request, env);
        return jsonResponse({ accepted: true, task_id: tid, attempt_number: attempt, state: "EVALUATING", artifact_id: artifactId,
          artifact_sha256: suppliedArtifactHash, prediction_artifact_sha256: suppliedPredictionHash, size_bytes: size }, 202, request, env);
      }

      if (path === "/api/v2/control/tasks/result" || path === "/api/v2/control/tasks/referee-evaluate") {
        const tid = String(body.task_id || "");
        const isReferee = path === "/api/v2/control/tasks/referee-evaluate";
        const task = await db.prepare("SELECT * FROM cluster_tasks WHERE task_id = ?").bind(tid).first();
        if (!task) return jsonResponse({ error: "Unknown task_id." }, 404, request, env);
        if (isReferee) {
          if (refereeClaims.campaign_id && refereeClaims.campaign_id !== task.campaign_id) return jsonResponse({ error: "Referee task is outside session campaign scope." }, 403, request, env);
          if (body.worker_id !== undefined && String(body.worker_id) !== String(task.worker_id || "")) return jsonResponse({ error: "Referee task worker binding mismatch." }, 409, request, env);
          workerCredential = { worker_id: task.worker_id, campaign_id: task.campaign_id, image_digest: null };
          body.worker_id = task.worker_id;
        } else if (Object.hasOwn(body, "referee_evaluated")) {
          return jsonResponse({ error: "Workers cannot assert referee evaluation." }, 403, request, env);
        }
        const wid = String(body.worker_id || "");
        const lid = String(body.lease_id || "");
        const attempt = Number(body.attempt_number);
        const idemKey = String(body.idempotency_key || "");
        const st = String(body.state || "");
        if (!/^[A-Za-z0-9_.-]{1,160}$/.test(tid) || !/^lease_[a-f0-9]{16}$/.test(lid) || !Number.isSafeInteger(attempt) || attempt < 1 ||
            !/^[A-Za-z0-9_.:-]{8,128}$/.test(idemKey) || !TERMINAL_STATES.has(st) ||
            (isReferee && !/^rc_[a-f0-9]{32}$/.test(String(body.referee_claim_id || "")))) {
          return jsonResponse({ error: "Invalid task/lease/attempt/idempotency key or non-terminal state." }, 400, request, env);
        }
        if (body.officiality !== undefined) return jsonResponse({ error: "officiality is derived from the leased task." }, 400, request, env);
        const rawPayload = body.evidence_payload;
        if (!rawPayload || typeof rawPayload !== "object" || Array.isArray(rawPayload)) return jsonResponse({ error: "evidence_payload must be an object." }, 400, request, env);
        const safePayload = scrubSecrets(rawPayload);
        const canonicalPayload = JSON.stringify(canonicalSort(safePayload));
        const payloadBytes = new TextEncoder().encode(canonicalPayload);
        if (payloadBytes.byteLength > MAX_BLOB_BYTES) return jsonResponse({ error: `Compact evidence payload exceeds ${MAX_BLOB_BYTES} bytes.` }, 413, request, env);
        const bsha = await sha256Hex(payloadBytes);
        if (body.bundle_sha256 !== bsha) return jsonResponse({ error: "bundle_sha256 does not match canonical evidence_payload bytes." }, 400, request, env);
        const numberFields = ["score", "skill_score", "baseline_score", "train_time_s", "peak_rss_mb", "cpu_pct"];
        for (const key of numberFields) {
          if (body[key] !== undefined && body[key] !== null && (typeof body[key] !== "number" || !Number.isFinite(body[key]))) return jsonResponse({ error: `${key} must be a finite JSON number.` }, 400, request, env);
        }
        if (body.skill_score != null && (Number(body.skill_score) < -1 || Number(body.skill_score) > 1)) return jsonResponse({ error: "skill_score must be within [-1, 1]." }, 400, request, env);
        if (body.score != null && Math.abs(Number(body.score)) > 1e9) return jsonResponse({ error: "score is outside the permitted numeric range." }, 400, request, env);
        for (const key of ["train_time_s", "peak_rss_mb", "cpu_pct"]) {
          if (body[key] != null && Number(body[key]) < 0) return jsonResponse({ error: `${key} cannot be negative.` }, 400, request, env);
        }
        if (body.cpu_pct != null && Number(body.cpu_pct) > 25600) return jsonResponse({ error: "cpu_pct exceeds the maximum supported vCPU percentage." }, 400, request, env);
        const canonicalResult = canonicalSort({
          task_id: tid, worker_id: wid, campaign_id: workerCredential.campaign_id, lease_id: lid,
          attempt_number: attempt, idempotency_key: idemKey, state: st, score: body.score ?? null,
          skill_score: body.skill_score ?? null, baseline_score: body.baseline_score ?? null,
          train_time_s: body.train_time_s ?? 0, peak_rss_mb: body.peak_rss_mb ?? 0,
          cpu_pct: body.cpu_pct ?? 0, error_class: body.error_class ?? null,
          error_summary: body.error_summary ?? null, bundle_sha256: bsha,
          prediction_artifact_sha256: isReferee ? body.prediction_artifact_sha256 : null,
          referee_identity: isReferee ? refereeClaims.identity_subject : null,
          referee_claim_id: isReferee ? body.referee_claim_id : null,
          artifact_sha256: isReferee ? body.artifact_sha256 : null,
          evidence_payload: safePayload,
        });
        const payloadHash = await sha256Hex(JSON.stringify(canonicalResult));
        const idem = await db.prepare("SELECT payload_sha256, response_json FROM cluster_idempotency WHERE idempotency_key = ?").bind(idemKey).first();
        if (idem) {
          if (idem.payload_sha256 !== payloadHash) {
            return jsonResponse({ error: "Conflicting duplicate submission for idempotency_key." }, 409, request, env);
          }
          const parsed = JSON.parse(idem.response_json);
          parsed.already_recorded = true;
          return jsonResponse(parsed, 200, request, env);
        }

        if (!isReferee && task.officiality === "OFFICIAL_SANDBOXED") {
          return jsonResponse({ error: "Worker-submitted official results are disabled; trusted referee identity is required." }, 403, request, env);
        }
        if (isReferee && task.officiality !== (refereeClaims.officiality || "OFFICIAL_SANDBOXED")) {
          return jsonResponse({ error: "Referee completion officiality does not match task." }, 403, request, env);
        }
        if (isReferee) {
          const artifact = await db.prepare("SELECT prediction_artifact_sha256, artifact_sha256, artifact_id, attempt_number, lease_id FROM cluster_prediction_artifacts WHERE task_id=? AND attempt_number=?").bind(tid, attempt).first();
          const claim = await db.prepare("SELECT * FROM cluster_referee_claims WHERE claim_id=? AND task_id=? AND attempt_number=? AND lease_id=? AND token_sha256=? AND state='CLAIMED' AND expires_epoch>=?")
            .bind(String(body.referee_claim_id || ""), tid, attempt, lid, refereeClaims.token_sha256, Math.floor(Date.now() / 1000)).first();
          if (task.state !== "EVALUATING" || !artifact || artifact.prediction_artifact_sha256 !== body.prediction_artifact_sha256 ||
              artifact.artifact_sha256 !== body.artifact_sha256 || artifact.lease_id !== lid || Number(artifact.attempt_number) !== attempt ||
              !claim || claim.artifact_id !== artifact.artifact_id || claim.artifact_sha256 !== artifact.artifact_sha256) {
            return jsonResponse({ error: "Referee result is not bound to the staged artifact and active attempt." }, 409, request, env);
          }
        } else if (task.officiality === "OFFICIAL_SANDBOXED") {
          return jsonResponse({ error: "Official scores may only be submitted by the trusted referee workflow." }, 403, request, env);
        }
        if (TERMINAL_STATES.has(task.state)) {
          return jsonResponse({ error: `Duplicate submission: task already ${task.state}.` }, 409, request, env);
        }
        const expectedStates = isReferee ? ["EVALUATING"] : ["LEASED", "RUNNING"];
        if (task.campaign_id !== workerCredential.campaign_id || task.worker_id !== wid || task.lease_id !== lid || Number(task.attempt_number) !== attempt ||
            !expectedStates.includes(task.state) || (!isReferee && Date.parse(task.lease_expires_utc || "") < Date.parse(now))) {
          return jsonResponse({ error: "Stale or mismatched worker lease." }, 409, request, env);
        }

        const blobJson = canonicalPayload;
        if (new TextEncoder().encode(blobJson).byteLength > MAX_BLOB_BYTES) {
          return jsonResponse({ error: `Compact evidence blob exceeds ${MAX_BLOB_BYTES} bytes.` }, 413, request, env);
        }

        const runId = `${task.campaign_id}_${task.stage}_${task.entrant_id}_${task.dataset_id}_s${task.seed}_a${attempt}`;
        const bundleId = `evb_${runId}`;
        const runPayload = {
          run_id: runId,
          campaign_id: task.campaign_id,
          officiality: task.officiality,
          stage: task.stage,
          entrant_id: task.entrant_id,
          dataset_id: task.dataset_id,
          task_type: task.task_type,
          primary_metric_name: task.primary_metric,
          split_kind: task.split_kind,
          seed: task.seed,
          attempt_number: attempt,
          state: st,
          execution_stage_label: st,
          worker_id: wid,
          score: body.score == null ? null : Number(body.score),
          skill_score: body.skill_score == null ? null : Number(body.skill_score),
          baseline_score: body.baseline_score == null ? null : Number(body.baseline_score),
          train_time_s: Number(body.train_time_s ?? 0),
          budget_s: task.budget_s,
          peak_rss_mb: Number(body.peak_rss_mb ?? 0),
          cpu_pct: Number(body.cpu_pct ?? 0),
          error_class: body.error_class || null,
          error_summary: body.error_summary ? scrubSecrets(String(body.error_summary)) : null,
          leakage_audit_passed: typeof safePayload?.leakage_audit_passed === "boolean" ? safePayload.leakage_audit_passed : null,
          referee_evaluated: isReferee,
          referee_subject: isReferee ? refereeClaims.identity_subject : null,
          referee_run_id: isReferee ? refereeClaims.run_id : null,
          referee_workflow_ref: isReferee ? refereeClaims.workflow_ref : null,
          prediction_artifact_sha256: isReferee ? body.prediction_artifact_sha256 : null,
          updated_utc: now,
        };
        const evType = st === "COMPLETED" ? "RUN_COMPLETED" : st === "CANCELLED" ? "RUN_CANCELLED" : "RUN_FAILED";
        const eventInput = {
          event_id: `${runId}_${evType}_${attempt}`,
          timestamp_utc: now,
          campaign_id: task.campaign_id,
          run_id: runId,
          attempt_number: attempt,
          officiality: task.officiality,
          stage: task.stage,
          entrant_id: task.entrant_id,
          dataset_id: task.dataset_id,
          task_type: task.task_type,
          seed: task.seed,
          worker_id: wid,
          event_type: evType,
          state: st,
          execution_stage_label: st,
          progress_measurable: false,
          error_class: runPayload.error_class,
          error_summary: runPayload.error_summary,
          telemetry: { cpu_pct: runPayload.cpu_pct, ram_mb: runPayload.peak_rss_mb, elapsed_s: runPayload.train_time_s, budget_s: task.budget_s },
          referee_evaluated: isReferee,
          referee_subject: isReferee ? refereeClaims.identity_subject : null,
          referee_run_id: isReferee ? refereeClaims.run_id : null,
          referee_workflow_ref: isReferee ? refereeClaims.workflow_ref : null,
          prediction_artifact_sha256: isReferee ? body.prediction_artifact_sha256 : null,
        };
        for (let retry = 0; retry < 5; retry++) {
          const chain = await prepareChainEvent(db, eventInput, {
            sql: "task_id=? AND result_commit_id=? AND state=?",
            params: [tid, idemKey, st],
          });
          if (!chain.statement) return jsonResponse({ error: "Terminal result event already exists without matching idempotency record." }, 409, request, env);
          const transition = db.prepare(
          `UPDATE cluster_tasks SET state=?, bundle_sha256=?, result_commit_id=?, updated_utc=?
             WHERE task_id=? AND campaign_id=? AND officiality=? AND state IN (${isReferee ? "'EVALUATING'" : "'LEASED','RUNNING'"}) AND
               worker_id=? AND lease_id=? AND attempt_number=? AND (${isReferee ? "1=1" : "lease_expires_utc >= ?"}) AND
               EXISTS (SELECT 1 FROM runs WHERE run_id=? AND attempt_number=? AND state IN ('QUEUED','INITIALIZING','RUNNING','EVALUATING'))
               AND (?=0 OR EXISTS (SELECT 1 FROM cluster_prediction_artifacts a WHERE a.task_id=? AND a.attempt_number=? AND a.lease_id=? AND a.prediction_artifact_sha256=?))
               AND (?=0 OR EXISTS (SELECT 1 FROM cluster_referee_claims c WHERE c.claim_id=? AND c.task_id=? AND c.attempt_number=? AND c.lease_id=? AND c.token_sha256=? AND c.state='CLAIMED' AND c.expires_epoch>=?))`
          ).bind(st, bsha, idemKey, now, tid, workerCredential.campaign_id, task.officiality, wid, lid, attempt,
            ...(!isReferee ? [now] : []), runId, attempt, isReferee ? 1 : 0, tid, attempt, lid, String(body.prediction_artifact_sha256 || ""),
            isReferee ? 1 : 0, String(body.referee_claim_id || ""), tid, attempt, lid, refereeClaims?.token_sha256 || "", Math.floor(Date.now() / 1000));
          const updateRun = db.prepare(
            `UPDATE runs SET state=?, execution_stage_label=?, score=?, skill_score=?, train_time_s=?, peak_rss_mb=?, cpu_pct=?, error_class=?, error_summary=?, updated_utc=?, payload_json=?
             WHERE run_id=? AND attempt_number=? AND state IN ('QUEUED','INITIALIZING','RUNNING','EVALUATING') AND
               EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND result_commit_id=? AND state=?)`
          ).bind(st, st, runPayload.score, runPayload.skill_score, runPayload.train_time_s, runPayload.peak_rss_mb, runPayload.cpu_pct, runPayload.error_class, runPayload.error_summary, now, JSON.stringify(runPayload), runId, attempt, tid, idemKey, st);
          const storeEvidence = db.prepare(
            `INSERT INTO cluster_evidence_blobs (bundle_id, campaign_id, task_id, officiality, bundle_sha256, size_bytes, payload_json, created_utc)
             SELECT ?, ?, ?, ?, ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND result_commit_id=? AND state=?)`
          ).bind(bundleId, task.campaign_id, tid, task.officiality, bsha, payloadBytes.byteLength, blobJson, now, tid, idemKey, st);
          const releaseSlot = db.prepare(
            `UPDATE cluster_worker_lease_slots SET active=0, released_utc=? WHERE lease_id=? AND worker_id=? AND task_id=? AND active=1
             AND EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND result_commit_id=? AND state=?)`
          ).bind(now, lid, wid, tid, tid, idemKey, st);
          const eventStore = chain.statement;
          const response = { accepted: true, already_recorded: false, state: st, task_id: tid, run_id: runId, bundle_id: bundleId, bundle_sha256: bsha, event_seq: chain.event.seq, event_hash: chain.event.event_hash };
          const storeIdempotency = db.prepare(
            `INSERT INTO cluster_idempotency (idempotency_key, task_id, attempt_number, payload_sha256, response_json, created_utc)
             SELECT ?, ?, ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND result_commit_id=? AND state=?)`
          ).bind(idemKey, tid, attempt, payloadHash, JSON.stringify(response), now, tid, idemKey, st);
          const consumeRefereeClaim = db.prepare(
            `UPDATE cluster_referee_claims SET state='COMPLETED' WHERE claim_id=? AND task_id=? AND attempt_number=? AND token_sha256=? AND state='CLAIMED'
             AND EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND result_commit_id=? AND state=?)`
          ).bind(String(body.referee_claim_id || ""), tid, attempt, refereeClaims?.token_sha256 || "", tid, idemKey, st);
          const assertionId = `result_${crypto.randomUUID()}`;
          const assertion = transactionAssertion(db, assertionId,
            `NOT EXISTS (SELECT 1 FROM cluster_tasks WHERE task_id=? AND result_commit_id=? AND state=?) OR (
               EXISTS (SELECT 1 FROM runs WHERE run_id=? AND attempt_number=? AND state=?) AND
               EXISTS (SELECT 1 FROM events WHERE event_id=?) AND
               EXISTS (SELECT 1 FROM cluster_evidence_blobs WHERE bundle_id=? AND bundle_sha256=?) AND
               EXISTS (SELECT 1 FROM cluster_idempotency WHERE idempotency_key=? AND payload_sha256=?) AND
               EXISTS (SELECT 1 FROM cluster_worker_lease_slots WHERE lease_id=? AND worker_id=? AND task_id=? AND active=0) AND
               (?=0 OR EXISTS (SELECT 1 FROM cluster_referee_claims WHERE claim_id=? AND state='COMPLETED'))
             )`,
            [tid, idemKey, st, runId, attempt, st, eventInput.event_id, bundleId, bsha, idemKey, payloadHash, lid, wid, tid,
              isReferee ? 1 : 0, String(body.referee_claim_id || "")]);
          try {
            const result = await db.batch([transition, updateRun, eventStore, storeEvidence, releaseSlot, storeIdempotency, consumeRefereeClaim, ...assertion]);
            if (Number(result?.[0]?.meta?.changes || 0) !== 1) return jsonResponse({ error: "Stale or already committed lease." }, 409, request, env);
            if (Number(result?.[1]?.meta?.changes || 0) !== 1 || Number(result?.[2]?.meta?.changes || 0) !== 1 || Number(result?.[3]?.meta?.changes || 0) !== 1 || Number(result?.[5]?.meta?.changes || 0) !== 1 || (isReferee && Number(result?.[6]?.meta?.changes || 0) !== 1)) {
              return jsonResponse({ error: "D1 result commit is incomplete; campaign requires reconciliation." }, 500, request, env);
            }
            return jsonResponse(response, 200, request, env);
          } catch (err) {
            const message = String(err?.message || err);
            if (/CHECK constraint failed: ok = 1/i.test(message)) return jsonResponse({ error: "Result transaction invariant failed; no result effects were committed." }, 500, request, env);
            if (/UNIQUE constraint|SQLITE_CONSTRAINT/i.test(message) && retry < 4) continue;
            throw err;
          }
        }
        return jsonResponse({ error: "Event-chain contention exceeded retry budget." }, 503, request, env);
      }

      return jsonResponse({ error: "Unknown control route." }, 404, request, env);
    }

    // Strict read-only enforcement for all public routes
    if (request.method !== "GET" && request.method !== "HEAD") {
      return jsonResponse({ error: "Observatory API is strictly read-only." }, 405, request, env);
    }

    const demo = includeDemoRequested(url);
    const offFilter = demo ? "officiality = 'DEMO_NON_OFFICIAL'" : "officiality = 'OFFICIAL_SANDBOXED'";
    const requestedCampaign = url.searchParams.get("campaign_id");
    if (requestedCampaign && !/^[A-Za-z0-9_.-]{1,128}$/.test(requestedCampaign)) return jsonResponse({ error: "Invalid campaign_id." }, 400, request, env);

    if (path === "/api/v2/health") {
      const chain = await verifyEventChain(db);
      const selfHosted = isSelfHostedLocal(env, request);
      return jsonResponse({
        status: chain.valid ? "ok" : "degraded",
        protocol_version: env.GC2_PROTOCOL_VERSION || "2.0.0",
        read_only: !selfHosted,
        deployment_profile: selfHosted ? "SELF_HOSTED_LOCAL" : "CLOUDFLARE_READ_ONLY",
        self_hosted_dispatch_enabled: selfHosted,
        remote_production_dispatch_enabled: false,
        local_d1: selfHosted ? Boolean(env.GC2_DB) : false,
        local_r2: selfHosted ? Boolean(env.GC2_ARTIFACTS) : false,
        backend: selfHosted ? "wrangler_local_d1_r2" : "cloudflare_d1_free_tier",
        event_chain: chain,
      }, 200, request, env);
    }

    if (path === "/api/v2/overview") {
      const campSql = `SELECT * FROM campaigns WHERE ${offFilter}${requestedCampaign ? " AND campaign_id=?" : ""} ORDER BY created_utc DESC LIMIT 100`;
      const runSql = `SELECT state, COUNT(*) AS c, MAX(updated_utc) AS latest FROM runs WHERE ${offFilter}${requestedCampaign ? " AND campaign_id=?" : ""} GROUP BY state`;
      const camps = (await db.prepare(campSql).bind(...(requestedCampaign ? [requestedCampaign] : [])).all()).results || [];
      const runs = (await db.prepare(runSql).bind(...(requestedCampaign ? [requestedCampaign] : [])).all()).results || [];
      const comps = (await db.prepare("SELECT eligibility_status FROM competitors").all()).results || [];
      const counts = { QUEUED: 0, INITIALIZING: 0, RUNNING: 0, EVALUATING: 0, COMPLETED: 0, FAILED: 0, CANCELLED: 0 };
      let latest = "";
      let totalRuns = 0;
      for (const r of runs) {
        const count = Number(r.c || 0);
        counts[r.state] = (counts[r.state] || 0) + count;
        totalRuns += count;
        if (String(r.latest || "") > latest) latest = String(r.latest || "");
      }
      const targetCampaign = requestedCampaign || camps[0]?.campaign_id || null;
      const taskSql = targetCampaign
        ? `SELECT state, COUNT(*) AS c FROM cluster_tasks WHERE ${offFilter} AND campaign_id=? GROUP BY state`
        : null;
      const taskRows = taskSql ? ((await db.prepare(taskSql).bind(targetCampaign).all()).results || []) : [];
      const taskCounts = { QUEUED: 0, LEASED: 0, RUNNING: 0, COMPLETED: 0, FAILED: 0, CANCELLED: 0 };
      let scheduledTaskTotal = 0;
      for (const tr of taskRows) {
        const cnt = Number(tr.c || 0);
        taskCounts[tr.state] = (taskCounts[tr.state] || 0) + cnt;
        scheduledTaskTotal += cnt;
      }
      const entrantStatSql = `SELECT
        COUNT(DISTINCT CASE WHEN state IN ('INITIALIZING','RUNNING','EVALUATING','QUEUED') THEN entrant_id END) AS executing_entrants,
        COUNT(DISTINCT CASE WHEN state='COMPLETED' AND json_extract(payload_json, '$.referee_evaluated')=1 THEN entrant_id END) AS scored_entrants
        FROM runs WHERE ${offFilter}${targetCampaign ? " AND campaign_id=?" : ""}`;
      const entrantStats = await db.prepare(entrantStatSql).bind(...(targetCampaign ? [targetCampaign] : [])).first();
      const effectiveQueued = scheduledTaskTotal > 0 ? taskCounts.QUEUED : counts.QUEUED;
      const effectiveRunning =
        scheduledTaskTotal > 0
          ? counts.RUNNING + counts.INITIALIZING + counts.EVALUATING + counts.QUEUED
          : counts.RUNNING + counts.INITIALIZING + counts.EVALUATING;
      counts.QUEUED = effectiveQueued;
      const officiality = demo ? "DEMO_NON_OFFICIAL" : camps.length > 0 ? "OFFICIAL_SANDBOXED" : "NO_OFFICIAL_RUNS_RECORDED";
      const label =
        officiality === "DEMO_NON_OFFICIAL"
          ? "DEMO — NON-OFFICIAL (Distributed Qualification Pilot)"
          : officiality === "OFFICIAL_SANDBOXED"
            ? "OFFICIAL_SANDBOXED"
            : "OFFICIAL MODE — No Official Runs Recorded Yet";
      const eligibleCount = comps.filter((c) => c.eligibility_status === "ELIGIBLE").length;
      const defaultStatus = demo ? "NO_CAMPAIGN" : "AWAITING_OFFICIAL_OPENING";
      const rawCampStatus = camps[0]?.status || "";
      const hasStartedRuns = totalRuns > 0 || counts.RUNNING > 0 || counts.INITIALIZING > 0 || counts.EVALUATING > 0;
      const allScheduledTerminal = scheduledTaskTotal > 0
        && effectiveQueued === 0
        && effectiveRunning === 0
        && (counts.COMPLETED + counts.FAILED + counts.CANCELLED) >= scheduledTaskTotal;
      const effectiveStatus = rawCampStatus === "OPEN"
        ? (allScheduledTerminal ? "COMPLETED_PENDING_FINALIZATION" : (hasStartedRuns ? "RUNNING" : "OFFICIALLY_OPENED"))
        : (rawCampStatus || defaultStatus);
      let parsedCampSpec = {};
      try {
        if (camps[0]?.spec_json) parsedCampSpec = JSON.parse(camps[0].spec_json);
      } catch {
        parsedCampSpec = {};
      }
      const inferredProvenance = camps.length > 0
        ? (parsedCampSpec.schedule_provenance || (officiality === "OFFICIAL_SANDBOXED" ? "LEGACY_FIXED_ORDER" : "DEMO_UNVERIFIED"))
        : null;
      return jsonResponse(
        {
          protocol_version: env.GC2_PROTOCOL_VERSION || "2.0.0",
          campaign_id: requestedCampaign || camps[0]?.campaign_id || "none",
          campaign_status: effectiveStatus,
          officiality,
          officiality_label: label,
          scheduler_version: parsedCampSpec.scheduler_version || (camps.length > 0 ? "LEGACY_FIXED_ORDER" : null),
          schedule_provenance: inferredProvenance,
          schedule_sha256: parsedCampSpec.schedule_sha256 || null,
          task_manifest_sha256: parsedCampSpec.task_manifest_sha256 || null,
          frozen_config_sha256: parsedCampSpec.frozen_config_sha256 || null,
          eligible_systems: eligibleCount,
          total_registered_systems: comps.length,
          executing_entrants: Number(entrantStats?.executing_entrants || 0),
          scored_entrants: Number(entrantStats?.scored_entrants || 0),
          running_jobs: effectiveRunning,
          queued_jobs: effectiveQueued,
          scheduled_tasks_total: scheduledTaskTotal,
          completed_jobs: counts.COMPLETED,
          failed_jobs: counts.FAILED + counts.CANCELLED,
          total_recorded_runs: totalRuns,
          max_budget: camps[0]?.max_budget || MAX_BUDGET_CAP,
          state_counts: counts,
          last_update_utc: latest,
        },
        200,
        request,
        env,
        5
      );
    }

    if (path === "/api/v2/campaigns/schedule-provenance") {
      if (!requestedCampaign) {
        return jsonResponse({ error: "campaign_id query parameter is required." }, 400, request, env);
      }
      const camp = await db
        .prepare(`SELECT campaign_id, officiality, status, spec_json, created_utc FROM campaigns WHERE ${offFilter} AND campaign_id=? LIMIT 1`)
        .bind(requestedCampaign)
        .first();
      if (!camp) {
        return jsonResponse({ error: "Campaign not found in requested officiality lane." }, 404, request, env);
      }
      let specObj = {};
      try {
        specObj = camp.spec_json ? JSON.parse(camp.spec_json) : {};
      } catch {
        return jsonResponse({ error: "Malformed campaign spec_json." }, 500, request, env);
      }
      const rows = (
        await db
          .prepare(
            `SELECT task_id, order_index, stage, entrant_id, dataset_id, seed, tier, budget_s, task_type, category, primary_metric, split_kind, shard_id, approved_image_digest
             FROM cluster_tasks
             WHERE ${offFilter} AND campaign_id=?
             ORDER BY order_index ASC, task_id ASC`
          )
          .bind(requestedCampaign)
          .all()
      ).results || [];
      const cohortManifest = specObj.cohort_manifest;
      const cohortsList = Array.isArray(cohortManifest?.cohorts) ? cohortManifest.cohorts : null;
      const entriesList = Array.isArray(cohortManifest?.entries) ? cohortManifest.entries : null;
      const hasExactCohortManifest = Boolean(cohortsList && entriesList && entriesList.length === rows.length);
      const hydrated = rows.map((r, idx) => {
        let cohId = `${r.stage}:${r.dataset_id}:s${r.seed}`;
        let cohPos = 0;
        if (hasExactCohortManifest) {
          const [cIdx, cPos] = entriesList[idx];
          cohId = String(cohortsList[cIdx] ?? cohId);
          cohPos = Number(cPos || 0);
        }
        return { ...r, cohort_id: cohId, cohort_position: cohPos };
      });
      const orderIndicesContiguous = hydrated.every((r, idx) => Number(r.order_index) === idx + 1);
      const recomputedScheduleSha = hydrated.length > 0 ? await computeCanonicalScheduleSha256(hydrated) : null;
      const recomputedTaskManifestSha = hydrated.length > 0 ? await computeCanonicalTaskManifestSha256(hydrated) : null;
      const hasNeutralMeta = Boolean(
        specObj.scheduler_version || specObj.schedule_sha256 || specObj.task_manifest_sha256 || specObj.schedule_provenance === "VERIFIED_NEUTRAL_BALANCED_LATIN"
      );
      return jsonResponse(
        {
          campaign_id: camp.campaign_id,
          officiality: camp.officiality,
          status: camp.status,
          created_utc: camp.created_utc,
          task_count: hydrated.length,
          order_indices_contiguous: orderIndicesContiguous,
          has_cohort_manifest: hasExactCohortManifest,
          scheduler_version: specObj.scheduler_version || (hasNeutralMeta ? null : "LEGACY_FIXED_ORDER"),
          schedule_provenance: specObj.schedule_provenance || (hasNeutralMeta ? "INCOMPLETE_PROVENANCE" : "LEGACY_FIXED_ORDER"),
          stored_schedule_sha256: specObj.schedule_sha256 || null,
          stored_task_manifest_sha256: specObj.task_manifest_sha256 || null,
          stored_frozen_config_sha256: specObj.frozen_config_sha256 || null,
          recomputed_schedule_sha256: recomputedScheduleSha,
          recomputed_task_manifest_sha256: recomputedTaskManifestSha,
        },
        200,
        request,
        env
      );
    }

    if (path === "/api/v2/competitors") {
      const track = url.searchParams.get("track");
      const rows = (await db.prepare(track ? "SELECT payload_json FROM competitors WHERE track=? ORDER BY entrant_id" : "SELECT payload_json FROM competitors ORDER BY entrant_id").bind(...(track ? [track] : [])).all()).results || [];
      const entrants = rows.map((r) => JSON.parse(r.payload_json));
      return jsonResponse({ count: entrants.length, entrants }, 200, request, env, 15);
    }

    if (path === "/api/v2/datasets") {
      const stage = url.searchParams.get("stage");
      const rows = (await db.prepare(stage ? "SELECT payload_json FROM datasets WHERE stage=? ORDER BY stage, dataset_id" : "SELECT payload_json FROM datasets ORDER BY stage, dataset_id").bind(...(stage ? [stage] : [])).all()).results || [];
      const datasets = rows.map((r) => JSON.parse(r.payload_json));
      return jsonResponse({ count: datasets.length, datasets }, 200, request, env, 15);
    }

    if (path === "/api/v2/runs") {
      const rawLimit = Number(url.searchParams.get("limit") || 100);
      const rawOffset = Number(url.searchParams.get("offset") || 0);
      if (!Number.isSafeInteger(rawLimit) || !Number.isSafeInteger(rawOffset) || rawLimit < 1 || rawOffset < 0) return jsonResponse({ error: "Invalid runs pagination." }, 400, request, env);
      const limit = Math.min(200, rawLimit);
      const offset = Math.min(1000000, rawOffset);
      const campaignClause = requestedCampaign ? " AND campaign_id=?" : "";
      const sql = `SELECT payload_json FROM runs WHERE ${offFilter}${campaignClause} ORDER BY updated_utc DESC, run_id ASC LIMIT ? OFFSET ?`;
      const params = [...(requestedCampaign ? [requestedCampaign] : []), limit, offset];
      const rows = (await db.prepare(sql).bind(...params).all()).results || [];
      const totalRow = await db.prepare(`SELECT COUNT(*) AS c FROM runs WHERE ${offFilter}${campaignClause}`).bind(...(requestedCampaign ? [requestedCampaign] : [])).first();
      const runs = rows.map((r) => JSON.parse(r.payload_json));
      return jsonResponse({ total: Number(totalRow?.c || 0), returned: runs.length, limit, offset, campaign_id: requestedCampaign || null, officiality: demo ? "DEMO_NON_OFFICIAL" : "OFFICIAL_SANDBOXED", runs }, 200, request, env, 5);
    }

    if (path === "/api/v2/leaderboards" || path === "/api/v2/statistics") {
      const stage = String(url.searchParams.get("stage") || "StageB");
      if (!/^[A-Za-z0-9_.-]{1,64}$/.test(stage)) return jsonResponse({ error: "Invalid stage." }, 400, request, env);
      const officiality = demo ? "DEMO_NON_OFFICIAL" : "OFFICIAL_SANDBOXED";
      const campaign = requestedCampaign
        ? await db.prepare(`SELECT campaign_id FROM campaigns WHERE campaign_id=? AND officiality=?`).bind(requestedCampaign, officiality).first()
        : await db.prepare(`SELECT campaign_id FROM campaigns WHERE officiality=? ORDER BY created_utc DESC, campaign_id ASC LIMIT 1`).bind(officiality).first();
      if (requestedCampaign && !campaign) return jsonResponse({ error: "Campaign not found in the requested officiality lane." }, 404, request, env);
      if (!campaign) return jsonResponse(incompleteStatistics({ officiality, campaignId: requestedCampaign || null, stage, runCount: 0 }), 200, request, env, 5);
      const published = await db.prepare("SELECT payload_json FROM cluster_leaderboards WHERE campaign_id=? AND officiality=? AND stage=?").bind(campaign.campaign_id, officiality, stage).first();
      if (published?.payload_json) {
        return jsonResponse(JSON.parse(published.payload_json), 200, request, env, 5);
      }
      const rows = await db.prepare(`SELECT COUNT(*) AS c FROM runs WHERE ${offFilter} AND campaign_id=? AND state IN ('COMPLETED','FAILED','CANCELLED')`).bind(campaign.campaign_id).first();
      return jsonResponse(incompleteStatistics({ officiality, campaignId: campaign.campaign_id, stage, runCount: Number(rows?.c || 0) }), 200, request, env, 5);
    }

    if (path.startsWith("/api/v2/export/") && path.endsWith(".csv")) {
      const board = path.slice("/api/v2/export/".length, -4);
      const boards = new Set(["predictive_quality", "classification", "regression", "generalization", "compute_efficiency", "reliability", "robustness", "overall_complete_automl"]);
      if (!boards.has(board)) return jsonResponse({ error: "Unknown leaderboard export." }, 404, request, env);
      const stage = String(url.searchParams.get("stage") || "");
      if (!requestedCampaign || !/^[A-Za-z0-9_.-]{1,64}$/.test(stage)) return jsonResponse({ error: "campaign_id and stage are required for campaign-scoped exports." }, 400, request, env);
      const officiality = demo ? "DEMO_NON_OFFICIAL" : "OFFICIAL_SANDBOXED";
      const published = await db.prepare("SELECT payload_json FROM cluster_leaderboards WHERE campaign_id=? AND officiality=? AND stage=?").bind(requestedCampaign, officiality, stage).first();
      let res;
      if (published?.payload_json) {
        res = JSON.parse(published.payload_json);
      } else {
        const countRow = await db.prepare(`SELECT COUNT(*) AS c FROM runs WHERE ${offFilter} AND campaign_id=? AND state IN ('COMPLETED','FAILED','CANCELLED')`).bind(requestedCampaign).first();
        res = incompleteStatistics({ officiality, campaignId: requestedCampaign, stage, runCount: Number(countRow?.c || 0) });
      }
      const rows = (res.leaderboards && res.leaderboards[board]) || [];
      const lines = ["rank,entrant_id,mean_score,ci_low,ci_high,completion_rate,mean_train_time_s,composite_status,verdict,officiality"];
      for (const r of rows) {
        lines.push(
            [r.rank, r.entrant_id, r.mean_score ?? "", r.ci_low ?? "", r.ci_high ?? "", r.completion_rate, r.mean_train_time_s, r.composite_status || "", res.verdict, demo ? "DEMO_NON_OFFICIAL" : "OFFICIAL_SANDBOXED"]
            .map(sanitizeCsvCell)
            .join(",")
        );
      }
      return new Response(lines.join("\n") + "\n", {
        status: 200,
        headers: { "Content-Type": "text/csv; charset=utf-8", "Content-Disposition": `attachment; filename="gc2_${board}.csv"`, ...SECURITY_HEADERS, ...corsHeadersFor(request, env) },
      });
    }

    if (path === "/api/v2/events") {
      const since = Number(url.searchParams.get("since_seq") || 0);
      const rawLimit = Number(url.searchParams.get("limit") || 100);
      if (!Number.isSafeInteger(since) || since < 0 || !Number.isSafeInteger(rawLimit) || rawLimit < 1) return jsonResponse({ error: "Invalid event pagination." }, 400, request, env);
      const limit = Math.min(200, rawLimit);
      const campaignClause = requestedCampaign ? " AND campaign_id=?" : "";
      const rows = (await db.prepare(`SELECT payload_json FROM events WHERE ${offFilter} AND seq > ?${campaignClause} ORDER BY seq ASC LIMIT ?`).bind(...(requestedCampaign ? [since, requestedCampaign, limit] : [since, limit])).all()).results || [];
      const events = rows.map((r) => JSON.parse(r.payload_json));
      return jsonResponse({ count: events.length, events, next_since_seq: events.length ? events.at(-1).seq : since, campaign_id: requestedCampaign || null, officiality: demo ? "DEMO_NON_OFFICIAL" : "OFFICIAL_SANDBOXED" }, 200, request, env);
    }

    if (path === "/api/v2/events/stream") {
      const lastHdr = request.headers.get("Last-Event-ID");
      const onceMode = url.searchParams.get("once") === "1";
      let cursor = lastHdr && /^\d+$/.test(lastHdr) ? Number(lastHdr) : Number(url.searchParams.get("since_seq") || 0);
      if (!Number.isSafeInteger(cursor) || cursor < 0) return jsonResponse({ error: "Invalid event stream cursor." }, 400, request, env);
      const campaignClause = requestedCampaign ? " AND campaign_id=?" : "";
      const rows = (await db.prepare(`SELECT seq, payload_json FROM events WHERE ${offFilter} AND seq > ?${campaignClause} ORDER BY seq ASC LIMIT 50`).bind(...(requestedCampaign ? [cursor, requestedCampaign] : [cursor])).all()).results || [];
      const encoder = new TextEncoder();
      const bodyStream = new ReadableStream({
        async start(controller) {
          controller.enqueue(encoder.encode("retry: 2500\n\n"));
          for (const r of rows) {
            const ev = JSON.parse(r.payload_json);
            cursor = Number(r.seq);
            controller.enqueue(encoder.encode(`id: ${cursor}\nevent: ${ev.event_type}\ndata: ${JSON.stringify(ev)}\n\n`));
          }
          controller.enqueue(encoder.encode(`: heartbeat ${utcNow()}\n\n`));
          if (!onceMode) {
            for (let k = 0; k < 2; k++) {
              await new Promise((res) => setTimeout(res, 1500));
              try {
                controller.enqueue(encoder.encode(`: keepalive ${utcNow()}\n\n`));
              } catch (_) {
                break;
              }
            }
          }
          controller.close();
        },
      });
      return new Response(bodyStream, {
        status: 200,
        headers: {
          "Content-Type": "text/event-stream",
          "Cache-Control": "no-cache",
          ...SECURITY_HEADERS,
          ...corsHeadersFor(request, env),
        },
      });
    }

    if (path === "/api/v2/evidence") {
      const limit = Math.max(1, Math.min(100, Number(url.searchParams.get("limit") || 50)));
      const rawCursor = url.searchParams.get("cursor") || "";
      let cursor = null;
      if (rawCursor) {
        try {
          const padded = rawCursor.replace(/-/g, "+").replace(/_/g, "/") + "=".repeat((4 - rawCursor.length % 4) % 4);
          const parts = atob(padded).split("\n", 2);
          if (parts.length !== 2 || !/^\d{4}-\d\d-\d\dT/.test(parts[0]) || !/^[A-Za-z0-9_.-]{1,160}$/.test(parts[1])) throw new Error("bad cursor");
          cursor = { created: parts[0], bundle: parts[1] };
        } catch { return jsonResponse({ error: "Invalid evidence cursor." }, 400, request, env); }
      }
      const campaignClause = requestedCampaign ? " AND campaign_id=?" : "";
      const cursorClause = cursor ? " AND (created_utc < ? OR (created_utc = ? AND bundle_id < ?))" : "";
      const params = [...(requestedCampaign ? [requestedCampaign] : []), ...(cursor ? [cursor.created, cursor.created, cursor.bundle] : []), limit + 1];
      const rows = (await db.prepare(`SELECT bundle_id, campaign_id, task_id, officiality, bundle_sha256, size_bytes, payload_json, created_utc FROM cluster_evidence_blobs WHERE ${offFilter}${campaignClause}${cursorClause} ORDER BY created_utc DESC, bundle_id DESC LIMIT ?`).bind(...params).all()).results || [];
      const hasMore = rows.length > limit;
      const blobs = rows.slice(0, limit);
      const chain = await verifyEventChain(db);
      const evidence = await Promise.all(blobs.map(async (b) => {
        const bytes = new TextEncoder().encode(String(b.payload_json || ""));
        let canonical = false;
        try { canonical = JSON.stringify(canonicalSort(JSON.parse(b.payload_json))) === b.payload_json; } catch {}
        const verified = canonical && bytes.byteLength === Number(b.size_bytes) && await sha256Hex(bytes) === b.bundle_sha256;
        return { bundle_id: b.bundle_id, campaign_id: b.campaign_id, task_id: b.task_id, officiality: b.officiality, result_hash: b.bundle_sha256, verified, verification_status: verified ? "VERIFIED" : "FAILED", size_bytes: b.size_bytes, created_utc: b.created_utc };
      }));
      return jsonResponse(
        {
          bundles: evidence,
          event_chain: chain,
          campaign_id: requestedCampaign || null,
          next_cursor: hasMore && blobs.length ? btoa(`${blobs.at(-1).created_utc}\n${blobs.at(-1).bundle_id}`).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "") : null,
        },
        200,
        request,
        env
      );
    }

    if (path.startsWith("/api/v2/evidence/") && path.endsWith("/verify")) {
      let bid;
      try { bid = decodeURIComponent(path.slice("/api/v2/evidence/".length, -"/verify".length)); }
      catch { return jsonResponse({ error: "Invalid bundle_id encoding." }, 400, request, env); }
      if (!/^[A-Za-z0-9_.-]{1,128}$/.test(bid) || bid.includes("..")) return jsonResponse({ error: "Invalid bundle_id." }, 400, request, env);
      const row = await db.prepare(`SELECT * FROM cluster_evidence_blobs WHERE bundle_id = ? AND ${offFilter}`).bind(bid).first();
      if (!row) return jsonResponse({ error: "Evidence bundle not found." }, 404, request, env);
      const storedBytes = new TextEncoder().encode(String(row.payload_json || ""));
      let canonical = false;
      try { canonical = JSON.stringify(canonicalSort(JSON.parse(row.payload_json))) === row.payload_json; } catch {}
      const actualHash = await sha256Hex(storedBytes);
      const passed = canonical && storedBytes.byteLength === Number(row.size_bytes) && actualHash === row.bundle_sha256;
      return jsonResponse({ passed, verification_status: passed ? "VERIFIED" : "FAILED", bundle_id: bid, expected_sha256: row.bundle_sha256, actual_sha256: actualHash, officiality: row.officiality, size_bytes: storedBytes.byteLength }, 200, request, env);
    }

    if (path === "/api/v2/cluster/status") {
      let statusCampaign = requestedCampaign;
      if (statusCampaign) {
        const scopedCampaign = await db.prepare("SELECT campaign_id FROM campaigns WHERE campaign_id=? AND officiality=?")
          .bind(statusCampaign, demo ? "DEMO_NON_OFFICIAL" : "OFFICIAL_SANDBOXED").first();
        if (!scopedCampaign) return jsonResponse({ error: "Campaign not found in the requested officiality lane." }, 404, request, env);
      }
      if (!statusCampaign) {
        const latestCampaign = await db.prepare(
          "SELECT campaign_id FROM campaigns WHERE officiality=? ORDER BY created_utc DESC, campaign_id ASC LIMIT 1"
        ).bind(demo ? "DEMO_NON_OFFICIAL" : "OFFICIAL_SANDBOXED").first();
        statusCampaign = latestCampaign?.campaign_id || null;
      }
      const campaignClause = statusCampaign ? " AND t.campaign_id=?" : " AND 1=0";
      const workerSql = `SELECT DISTINCT w.worker_id, w.provider, w.auth_state, w.runtime_qualification, w.official_auth, w.vcpu_count, w.available_ram_gb, w.max_concurrency, w.status, w.last_heartbeat_utc
        FROM cluster_workers w
        JOIN cluster_worker_credentials c ON c.worker_id=w.worker_id
        JOIN campaigns cp ON cp.campaign_id=c.campaign_id
        LEFT JOIN cluster_qualifications q ON q.qualification_id=c.qualification_id
        WHERE cp.officiality=? AND cp.campaign_id=? AND c.revoked=0 AND c.expires_epoch>?
        ${demo ? "" : "AND w.auth_state='AUTHENTICATED' AND w.official_auth='OFFICIAL_AUTHORIZED' AND w.runtime_qualification='QUALIFIED_GVISOR_SANDBOXED' AND c.qualification_id IS NOT NULL AND q.revoked=0 AND q.expires_epoch>? AND (c.image_digest=q.image_digest OR (c.image_digest IS NULL AND q.repository='self_hosted_local'))"}
        ORDER BY w.last_heartbeat_utc DESC LIMIT 200`;
      const workerParams = [demo ? "DEMO_NON_OFFICIAL" : "OFFICIAL_SANDBOXED", statusCampaign || "", Math.floor(Date.now() / 1000)];
      if (!demo) workerParams.push(Math.floor(Date.now() / 1000));
      const workers = statusCampaign ? ((await db.prepare(workerSql).bind(...workerParams).all()).results || []) : [];
      const tasks = (await db.prepare(`SELECT state, shard_id, updated_utc FROM cluster_tasks t WHERE ${offFilter}${campaignClause}`).bind(...(statusCampaign ? [statusCampaign] : [])).all()).results || [];
      const blobs = statusCampaign
        ? await db.prepare(`SELECT COUNT(*) AS c, COALESCE(SUM(size_bytes),0) AS bytes FROM cluster_evidence_blobs WHERE ${offFilter} AND campaign_id=?`).bind(statusCampaign).first()
        : { c: 0, bytes: 0 };
      const counts = { QUEUED: 0, LEASED: 0, RUNNING: 0, COMPLETED: 0, FAILED: 0, CANCELLED: 0 };
      const doneTimes = [];
      for (const t of tasks) {
        counts[t.state] = (counts[t.state] || 0) + 1;
        if (["COMPLETED", "FAILED", "CANCELLED"].includes(t.state)) doneTimes.push(Date.parse(t.updated_utc));
      }
      let tph = 0;
      if (doneTimes.length >= 2) {
        const spanH = Math.max(1 / 3600, (Math.max(...doneTimes) - Math.min(...doneTimes)) / 3600000);
        tph = Number((doneTimes.length / spanH).toFixed(2));
      }
      return jsonResponse(
        {
          officiality: demo ? "DEMO_NON_OFFICIAL" : "OFFICIAL_SANDBOXED",
          campaign_id: statusCampaign,
          worker_scope: demo ? "ACTIVE_CAMPAIGN_WORKERS" : "AUTHENTICATED_GVISOR_QUALIFIED_WORKERS_ONLY",
          workers,
          task_counts: counts,
          total_tasks: tasks.length,
          measured_tasks_per_hour: tph,
          evidence_blobs_count: Number(blobs?.c || 0),
          evidence_blobs_bytes: Number(blobs?.bytes || 0),
          d1_free_tier_limit_bytes: 500 * 1024 * 1024,
        },
        200,
        request,
        env,
        5
      );
    }

    if (path === "/api/v2/historical") {
      return jsonResponse({ immutable_baseline_tag: "v7.1.1", immutable_baseline_commit: "7b033ec7e48f44dcb48f5de8e227ae3a91621c46", official_archives: [] }, 200, request, env, 30);
    }

    if (path === "/api/v2/releases") {
      return jsonResponse({ protocol_version: env.GC2_PROTOCOL_VERSION || "2.0.0", baseline_release: { tag: "v7.1.1", branch: "release-amde-automl", commit: "7b033ec7e48f44dcb48f5de8e227ae3a91621c46" }, open_governance: true }, 200, request, env, 30);
    }

    if (path === "/api/v2/governance") {
      return jsonResponse({ protocol_version: "2.0.0", budget_cap: 1367, demo_isolation_rule: "Official-only default; DEMO_NON_OFFICIAL strictly separated." }, 200, request, env, 30);
    }

    return jsonResponse({ error: "Not found." }, 404, request, env);
  },
  async scheduled(_event, env) {
    await reapExpiredTasks(env.GC2_DB, utcNow());
    const epoch = Math.floor(Date.now() / 1000);
    const expiredUploads = await env.GC2_DB.prepare(
      "SELECT upload_id, object_key FROM cluster_artifact_uploads WHERE state='PENDING' AND expires_epoch<? ORDER BY expires_epoch LIMIT 100"
    ).bind(epoch).all();
    for (const upload of expiredUploads.results || []) {
      if (env.GC2_ARTIFACTS && upload.object_key) await env.GC2_ARTIFACTS.delete(upload.object_key);
    }
    await env.GC2_DB.batch([
      env.GC2_DB.prepare("DELETE FROM cluster_oidc_replays WHERE expires_epoch < ?").bind(epoch),
      env.GC2_DB.prepare("DELETE FROM cluster_rate_limits WHERE window_start_epoch < ?").bind(epoch - 3600),
      env.GC2_DB.prepare("UPDATE cluster_worker_credentials SET revoked=1 WHERE expires_epoch < ? AND revoked=0").bind(epoch),
      env.GC2_DB.prepare("UPDATE cluster_referee_sessions SET revoked=1 WHERE expires_epoch<? AND revoked=0").bind(epoch),
      env.GC2_DB.prepare("UPDATE cluster_demo_referee_sessions SET revoked=1 WHERE expires_epoch<? AND revoked=0").bind(epoch),
      env.GC2_DB.prepare("UPDATE cluster_referee_claims SET state='EXPIRED' WHERE expires_epoch<? AND state='CLAIMED'").bind(epoch),
      env.GC2_DB.prepare("UPDATE cluster_artifact_uploads SET state='EXPIRED' WHERE expires_epoch<? AND state='PENDING'").bind(epoch),
    ]);
  },
};
