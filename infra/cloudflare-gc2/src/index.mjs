/**
 * AMDE Global Championship II (Protocol 2.0.0)
 * Cloudflare Workers + D1 Control Plane & Public Read-Only Observatory API (Free Tier)
 */

const GENESIS_HASH = "0".repeat(64);
const MAX_BUDGET_CAP = 1367;
const MAX_BLOB_BYTES = 32768; // Compact free-tier bound (~32 KB max per evidence blob)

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

function jsonResponse(payload, status = 200, request = null, env = null, cacheSeconds = 0) {
  const headers = {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": cacheSeconds > 0 ? `public, max-age=${cacheSeconds}` : "no-store",
    ...SECURITY_HEADERS,
    ...(request && env ? corsHeadersFor(request, env) : {}),
  };
  return new Response(JSON.stringify(scrubSecrets(payload)), { status, headers });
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

function checkControlAuth(request, env) {
  const secret = env.GC2_CONTROL_TOKEN || "";
  if (!secret) return false;
  const auth = request.headers.get("Authorization") || "";
  if (!auth.startsWith("Bearer ")) return false;
  return constantTimeEqual(auth.slice(7).trim(), secret);
}

function includeDemoRequested(url) {
  return url.searchParams.get("officiality") === "demo";
}

function computeAdaptiveConcurrency(vcpu, ramGb) {
  const byCpu = Math.max(1, Math.floor(Number(vcpu || 4) / 4));
  const byRam = Math.max(1, Math.floor(Number(ramGb || 8) / 8));
  return Math.max(1, Math.min(byCpu, byRam));
}

async function appendChainEvent(db, ev) {
  const cleanBase = scrubSecrets({ ...ev });
  if (!cleanBase.progress_measurable) cleanBase.progress_pct = null;
  const existing = await db.prepare("SELECT payload_json FROM events WHERE event_id = ?").bind(cleanBase.event_id).first();
  if (existing) return JSON.parse(existing.payload_json);

  for (let attempt = 0; attempt < 6; attempt++) {
    const again = await db.prepare("SELECT payload_json FROM events WHERE event_id = ?").bind(cleanBase.event_id).first();
    if (again) return JSON.parse(again.payload_json);

    const last = await db.prepare("SELECT seq, event_hash FROM events ORDER BY seq DESC LIMIT 1").first();
    const nextSeq = last ? Number(last.seq) + 1 : 1;
    const prevHash = last ? String(last.event_hash) : GENESIS_HASH;
    const clean = { ...cleanBase, seq: nextSeq, prev_event_hash: prevHash };
    const { event_hash: _ignored, ...withoutHash } = clean;
    clean.event_hash = await sha256Hex(JSON.stringify(canonicalSort(withoutHash)));

    try {
      await db
        .prepare(
          `INSERT INTO events (seq, event_id, campaign_id, run_id, officiality, timestamp_utc, entrant_id, dataset_id, state, prev_event_hash, event_hash, payload_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
        .bind(
          nextSeq,
          clean.event_id,
          clean.campaign_id,
          clean.run_id,
          clean.officiality,
          clean.timestamp_utc,
          clean.entrant_id,
          clean.dataset_id,
          clean.state,
          prevHash,
          clean.event_hash,
          JSON.stringify(clean)
        )
        .run();
      return clean;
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

async function verifyEventChain(db) {
  const res = await db
    .prepare("SELECT seq, prev_event_hash, event_hash, payload_json FROM events ORDER BY seq ASC LIMIT 2000")
    .all();
  const rows = res.results || [];
  let expectedPrev = GENESIS_HASH;
  let expectedSeq = 1;
  for (const row of rows) {
    if (Number(row.seq) !== expectedSeq) {
      return { valid: false, checked_events: Number(row.seq), error: `Seq mismatch expected ${expectedSeq}` };
    }
    if (row.prev_event_hash !== expectedPrev) {
      return { valid: false, checked_events: expectedSeq, error: `Chain break at seq ${expectedSeq}` };
    }
    const payload = JSON.parse(row.payload_json);
    const { event_hash: _eh, ...clean } = payload;
    const recomputed = await sha256Hex(JSON.stringify(canonicalSort(clean)));
    if (recomputed !== row.event_hash) {
      return { valid: false, checked_events: expectedSeq, error: `Hash mismatch at seq ${expectedSeq}` };
    }
    expectedPrev = row.event_hash;
    expectedSeq += 1;
  }
  return { valid: true, checked_events: rows.length, head_hash: expectedPrev };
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
      if (!checkControlAuth(request, env)) {
        return jsonResponse({ error: "Unauthorized control-plane access." }, 401, request, env);
      }
      if (request.method !== "POST") {
        return jsonResponse({ error: "Method not allowed." }, 405, request, env);
      }
      const body = await request.json();
      const now = utcNow();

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

      if (path === "/api/v2/control/campaigns/enqueue") {
        const cid = String(body.campaign_id || "");
        const off = body.officiality === "OFFICIAL_SANDBOXED" ? "OFFICIAL_SANDBOXED" : "DEMO_NON_OFFICIAL";
        const tasks = Array.isArray(body.tasks) ? body.tasks : [];
        const existingCamp = await db.prepare("SELECT officiality, max_budget FROM campaigns WHERE campaign_id = ?").bind(cid).first();
        if (existingCamp && existingCamp.officiality === "OFFICIAL_SANDBOXED") {
          return jsonResponse({ error: "Cannot overwrite existing OFFICIAL_SANDBOXED campaign." }, 409, request, env);
        }
        const curCntRow = await db.prepare("SELECT COUNT(*) AS c FROM cluster_tasks WHERE campaign_id = ?").bind(cid).first();
        const curCnt = Number(curCntRow?.c || 0);
        if (curCnt + tasks.length > 1350) {
          return jsonResponse({ error: "Scheduled cap 1350 exceeded." }, 409, request, env);
        }
        await db
          .prepare(
            `INSERT INTO campaigns (campaign_id, protocol_version, officiality, status, max_budget, scheduled_budget, contingency_reserve, spec_json, created_utc)
             VALUES (?, '2.0.0', ?, 'OPEN', 1367, 1350, 17, ?, ?)
             ON CONFLICT(campaign_id) DO UPDATE SET status=excluded.status`
          )
          .bind(cid, off, JSON.stringify(scrubSecrets(body.spec || { officiality: off })), now)
          .run();

        const stmts = tasks.map((t, idx) =>
          db
            .prepare(
              `INSERT INTO cluster_tasks (task_id, campaign_id, officiality, stage, entrant_id, dataset_id, task_type, category, primary_metric, split_kind, tier, budget_s, seed, shard_id, order_index, state, attempt_number, created_utc, updated_utc)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'QUEUED', 1, ?, ?)
               ON CONFLICT(task_id) DO NOTHING`
            )
            .bind(
              t.task_id,
              cid,
              off,
              t.stage,
              t.entrant_id,
              t.dataset_id,
              t.task_type,
              t.category || "iid_classification",
              t.primary_metric || "roc_auc",
              t.split_kind || "iid",
              t.tier || "small",
              Number(t.budget_s || 60),
              Number(t.seed || 101),
              Number(t.shard_id || 0),
              Number(t.order_index || idx + 1),
              now,
              now
            )
        );
        for (let i = 0; i < stmts.length; i += 25) {
          await db.batch(stmts.slice(i, i + 25));
        }
        return jsonResponse({ campaign_id: cid, enqueued: tasks.length }, 200, request, env);
      }

      if (path === "/api/v2/control/workers/register") {
        const wid = String(body.worker_id || "");
        const auth = String(body.auth_state || "NOT_CONNECTED");
        const qual = String(body.runtime_qualification || "UNQUALIFIED");
        const offAuth = String(body.official_auth || "DENIED");
        if (offAuth === "OFFICIAL_AUTHORIZED" && (auth !== "AUTHENTICATED" || qual !== "QUALIFIED_GVISOR_SANDBOXED")) {
          return jsonResponse({ error: "OFFICIAL_AUTHORIZED requires AUTHENTICATED + QUALIFIED_GVISOR_SANDBOXED." }, 403, request, env);
        }
        const conc = computeAdaptiveConcurrency(body.vcpu_count, body.available_ram_gb);
        await db
          .prepare(
            `INSERT INTO cluster_workers (worker_id, provider, auth_state, runtime_qualification, official_auth, vcpu_count, available_ram_gb, max_concurrency, status, last_heartbeat_utc, metadata_json)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ONLINE', ?, ?)
             ON CONFLICT(worker_id) DO UPDATE SET provider=excluded.provider, auth_state=excluded.auth_state, runtime_qualification=excluded.runtime_qualification, official_auth=excluded.official_auth, vcpu_count=excluded.vcpu_count, available_ram_gb=excluded.available_ram_gb, max_concurrency=excluded.max_concurrency, status='ONLINE', last_heartbeat_utc=excluded.last_heartbeat_utc, metadata_json=excluded.metadata_json`
          )
          .bind(wid, String(body.provider || "unknown"), auth, qual, offAuth, Number(body.vcpu_count || 4), Number(body.available_ram_gb || 8), conc, now, JSON.stringify(scrubSecrets(body.metadata || {})))
          .run();
        return jsonResponse({ worker_id: wid, max_concurrency: conc, last_heartbeat_utc: now }, 200, request, env);
      }

      if (path === "/api/v2/control/tasks/lease") {
        const wid = String(body.worker_id || "");
        const worker = await db.prepare("SELECT * FROM cluster_workers WHERE worker_id = ?").bind(wid).first();
        if (!worker || worker.auth_state !== "AUTHENTICATED") {
          return jsonResponse({ error: "Worker not registered or not authenticated." }, 403, request, env);
        }
        const canOfficial = worker.runtime_qualification === "QUALIFIED_GVISOR_SANDBOXED" && worker.official_auth === "OFFICIAL_AUTHORIZED";
        if (body.officiality === "OFFICIAL_SANDBOXED" && !canOfficial) {
          return jsonResponse({ error: "Worker not authorized for OFFICIAL_SANDBOXED." }, 403, request, env);
        }
        const active = await db.prepare("SELECT COUNT(*) AS c FROM cluster_tasks WHERE worker_id = ? AND state IN ('LEASED','RUNNING')").bind(wid).first();
        if (Number(active?.c || 0) >= Number(worker.max_concurrency)) {
          return jsonResponse({ task: null, reason: "CONCURRENCY_CAP" }, 200, request, env);
        }

        const clauses = ["state = 'QUEUED'"];
        const params = [];
        if (body.campaign_id) {
          clauses.push("campaign_id = ?");
          params.push(String(body.campaign_id));
        }
        if (body.officiality) {
          clauses.push("officiality = ?");
          params.push(String(body.officiality));
        } else if (!canOfficial) {
          clauses.push("officiality = 'DEMO_NON_OFFICIAL'");
        }
        if (body.shard_id !== undefined && body.shard_id !== null) {
          clauses.push("shard_id = ?");
          params.push(Number(body.shard_id));
        }
        const cand = await db
          .prepare(`SELECT * FROM cluster_tasks WHERE ${clauses.join(" AND ")} ORDER BY order_index ASC, task_id ASC LIMIT 1`)
          .bind(...params)
          .first();
        if (!cand) return jsonResponse({ task: null }, 200, request, env);

        const runCntRow = await db.prepare("SELECT COUNT(*) AS c FROM runs WHERE campaign_id = ?").bind(cand.campaign_id).first();
        if (Number(runCntRow?.c || 0) + 1 > MAX_BUDGET_CAP) {
          return jsonResponse({ error: "Global 1,367 budget cap exhausted." }, 409, request, env);
        }

        const leaseId = `lease_${crypto.randomUUID().replace(/-/g, "").slice(0, 16)}`;
        const expires = addSecondsIso(body.lease_ttl_s || 480);
        const upd = await db
          .prepare("UPDATE cluster_tasks SET state='LEASED', worker_id=?, lease_id=?, lease_expires_utc=?, updated_utc=? WHERE task_id=? AND state='QUEUED'")
          .bind(wid, leaseId, expires, now, cand.task_id)
          .run();
        if (!upd.meta || Number(upd.meta.changes || 0) !== 1) {
          return jsonResponse({ task: null, retry_lease: true }, 200, request, env);
        }
        const runId = `${cand.campaign_id}_${cand.stage}_${cand.entrant_id}_${cand.dataset_id}_s${cand.seed}_a${cand.attempt_number}`;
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
          state: "QUEUED",
          execution_stage_label: `LEASED (${wid})`,
          worker_id: wid,
          budget_s: cand.budget_s,
          updated_utc: now,
        };
        await db
          .prepare(
            `INSERT INTO runs (run_id, campaign_id, officiality, stage, entrant_id, dataset_id, task_type, split_kind, seed, attempt_number, state, execution_stage_label, worker_id, budget_s, updated_utc, payload_json)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'QUEUED', ?, ?, ?, ?, ?)
             ON CONFLICT(run_id) DO UPDATE SET state='QUEUED', execution_stage_label=excluded.execution_stage_label, worker_id=excluded.worker_id, updated_utc=excluded.updated_utc, payload_json=excluded.payload_json`
          )
          .bind(runId, cand.campaign_id, cand.officiality, cand.stage, cand.entrant_id, cand.dataset_id, cand.task_type, cand.split_kind, cand.seed, cand.attempt_number, runPayload.execution_stage_label, wid, cand.budget_s, now, JSON.stringify(runPayload))
          .run();
        await appendChainEvent(db, {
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
          telemetry: { cpu_pct: 0, ram_mb: 0, elapsed_s: 0, budget_s: cand.budget_s },
        });
        return jsonResponse({ task: { ...cand, lease_id: leaseId, lease_expires_utc: expires, run_id: runId } }, 200, request, env);
      }

      if (path === "/api/v2/control/workers/heartbeat") {
        const wid = String(body.worker_id || "");
        const worker = await db.prepare("SELECT * FROM cluster_workers WHERE worker_id = ?").bind(wid).first();
        if (!worker) return jsonResponse({ error: "Unknown worker." }, 404, request, env);
        const expires = addSecondsIso(body.lease_extend_s || 180);
        await db.prepare("UPDATE cluster_workers SET last_heartbeat_utc=?, status='ONLINE' WHERE worker_id=?").bind(now, wid).run();
        let extended = 0;
        for (const tid of body.active_task_ids || []) {
          const r = await db
            .prepare("UPDATE cluster_tasks SET state='RUNNING', lease_expires_utc=?, updated_utc=? WHERE task_id=? AND worker_id=? AND state IN ('LEASED','RUNNING')")
            .bind(expires, now, String(tid), wid)
            .run();
          extended += Number(r.meta?.changes || 0);
        }
        return jsonResponse({ worker_id: wid, last_heartbeat_utc: now, extended_leases: extended }, 200, request, env);
      }

      if (path === "/api/v2/control/tasks/reap") {
        const expired = await db
          .prepare("SELECT * FROM cluster_tasks WHERE state IN ('LEASED','RUNNING') AND lease_expires_utc IS NOT NULL AND lease_expires_utc < ?")
          .bind(now)
          .all();
        const reaped = [];
        for (const row of expired.results || []) {
          const runId = `${row.campaign_id}_${row.stage}_${row.entrant_id}_${row.dataset_id}_s${row.seed}_a${row.attempt_number}`;
          await db
            .prepare("UPDATE runs SET state='FAILED', execution_stage_label='FAILED (LEASE_EXPIRED)', error_class='HARDWARE_INTERRUPT', error_summary=?, updated_utc=? WHERE run_id=? AND state NOT IN ('COMPLETED','FAILED','CANCELLED')")
            .bind(`Lease expired at ${row.lease_expires_utc}`, now, runId)
            .run();
          await appendChainEvent(db, {
            event_id: `${runId}_LEASE_EXPIRED_${row.attempt_number}`,
            timestamp_utc: now,
            campaign_id: row.campaign_id,
            run_id: runId,
            attempt_number: row.attempt_number,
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
            error_summary: `Lease expired at ${row.lease_expires_utc}`,
            telemetry: { cpu_pct: 0, ram_mb: 0, elapsed_s: 0, budget_s: row.budget_s },
          });
          const contRow = await db.prepare("SELECT COUNT(*) AS c FROM runs WHERE campaign_id = ? AND attempt_number > 1").bind(row.campaign_id).first();
          const canRetry = Number(row.attempt_number) === 1 && Number(contRow?.c || 0) < 17;
          if (canRetry) {
            await db
              .prepare("UPDATE cluster_tasks SET state='QUEUED', attempt_number=?, is_contingency_retry=1, retry_reason='HARDWARE_INTERRUPT', worker_id=NULL, lease_id=NULL, lease_expires_utc=NULL, updated_utc=? WHERE task_id=?")
              .bind(Number(row.attempt_number) + 1, now, row.task_id)
              .run();
            reaped.push({ task_id: row.task_id, action: "REQUEUED_CONTINGENCY" });
          } else {
            await db
              .prepare("UPDATE cluster_tasks SET state='FAILED', worker_id=NULL, lease_id=NULL, lease_expires_utc=NULL, updated_utc=? WHERE task_id=?")
              .bind(now, row.task_id)
              .run();
            reaped.push({ task_id: row.task_id, action: "TERMINAL_FAILED" });
          }
        }
        return jsonResponse({ reaped_count: reaped.length, reaped }, 200, request, env);
      }

      if (path === "/api/v2/control/tasks/result") {
        const tid = String(body.task_id || "");
        const wid = String(body.worker_id || "");
        const lid = String(body.lease_id || "");
        const attempt = Number(body.attempt_number || 1);
        const idemKey = String(body.idempotency_key || "");
        const bsha = String(body.bundle_sha256 || "");
        const st = String(body.state || "COMPLETED");
        if (!/^[a-f0-9]{64}$/.test(bsha)) {
          return jsonResponse({ error: "bundle_sha256 must be 64-hex SHA-256." }, 400, request, env);
        }
        const payloadHash = await sha256Hex(
          JSON.stringify(canonicalSort({ task_id: tid, attempt_number: attempt, state: st, score: body.score ?? null, skill_score: body.skill_score ?? null, bundle_sha256: bsha }))
        );
        const idem = await db.prepare("SELECT payload_sha256, response_json FROM cluster_idempotency WHERE idempotency_key = ?").bind(idemKey).first();
        if (idem) {
          if (idem.payload_sha256 !== payloadHash) {
            return jsonResponse({ error: "Conflicting duplicate submission for idempotency_key." }, 409, request, env);
          }
          const parsed = JSON.parse(idem.response_json);
          parsed.already_recorded = true;
          return jsonResponse(parsed, 200, request, env);
        }

        const task = await db.prepare("SELECT * FROM cluster_tasks WHERE task_id = ?").bind(tid).first();
        if (!task) return jsonResponse({ error: "Unknown task_id." }, 404, request, env);
        if (["COMPLETED", "FAILED", "CANCELLED"].includes(task.state)) {
          return jsonResponse({ error: `Duplicate submission: task already ${task.state}.` }, 409, request, env);
        }
        if (task.worker_id !== wid || task.lease_id !== lid || Number(task.attempt_number) !== attempt) {
          return jsonResponse({ error: "Stale or mismatched worker lease." }, 409, request, env);
        }

        const blobObj = scrubSecrets({ task_id: tid, bundle_sha256: bsha, payload: body.evidence_payload || {} });
        const blobJson = JSON.stringify(blobObj);
        if (blobJson.length > MAX_BLOB_BYTES) {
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
          score: body.score ?? null,
          skill_score: body.skill_score ?? null,
          baseline_score: body.baseline_score ?? null,
          train_time_s: Number(body.train_time_s || 0),
          budget_s: task.budget_s,
          peak_rss_mb: Number(body.peak_rss_mb || 0),
          cpu_pct: Number(body.cpu_pct || 0),
          error_class: body.error_class || null,
          error_summary: body.error_summary ? scrubSecrets(String(body.error_summary)) : null,
          updated_utc: now,
        };
        await db
          .prepare("UPDATE cluster_tasks SET state=?, bundle_sha256=?, updated_utc=? WHERE task_id=?")
          .bind(st, bsha, now, tid)
          .run();
        await db
          .prepare(
            `INSERT INTO runs (run_id, campaign_id, officiality, stage, entrant_id, dataset_id, task_type, split_kind, seed, attempt_number, state, execution_stage_label, worker_id, score, skill_score, train_time_s, budget_s, peak_rss_mb, cpu_pct, error_class, error_summary, updated_utc, payload_json)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(run_id) DO UPDATE SET state=excluded.state, execution_stage_label=excluded.execution_stage_label, score=excluded.score, skill_score=excluded.skill_score, train_time_s=excluded.train_time_s, peak_rss_mb=excluded.peak_rss_mb, cpu_pct=excluded.cpu_pct, error_class=excluded.error_class, error_summary=excluded.error_summary, updated_utc=excluded.updated_utc, payload_json=excluded.payload_json`
          )
          .bind(runId, task.campaign_id, task.officiality, task.stage, task.entrant_id, task.dataset_id, task.task_type, task.split_kind, task.seed, attempt, st, st, wid, runPayload.score, runPayload.skill_score, runPayload.train_time_s, task.budget_s, runPayload.peak_rss_mb, runPayload.cpu_pct, runPayload.error_class, runPayload.error_summary, now, JSON.stringify(runPayload))
          .run();
        const evType = st === "COMPLETED" ? "RUN_COMPLETED" : st === "CANCELLED" ? "RUN_CANCELLED" : "RUN_FAILED";
        const ev = await appendChainEvent(db, {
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
        });
        await db
          .prepare(
            `INSERT INTO cluster_evidence_blobs (bundle_id, campaign_id, task_id, officiality, bundle_sha256, size_bytes, payload_json, created_utc)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(bundle_id) DO NOTHING`
          )
          .bind(bundleId, task.campaign_id, tid, task.officiality, bsha, blobJson.length, blobJson, now)
          .run();
        const respObj = { accepted: true, already_recorded: false, task_id: tid, run_id: runId, bundle_id: bundleId, bundle_sha256: bsha, event_seq: ev.seq, event_hash: ev.event_hash };
        await db
          .prepare("INSERT INTO cluster_idempotency (idempotency_key, task_id, attempt_number, payload_sha256, response_json, created_utc) VALUES (?, ?, ?, ?, ?, ?)")
          .bind(idemKey, tid, attempt, payloadHash, JSON.stringify(respObj), now)
          .run();
        return jsonResponse(respObj, 200, request, env);
      }

      return jsonResponse({ error: "Unknown control route." }, 404, request, env);
    }

    // Strict read-only enforcement for all public routes
    if (request.method !== "GET" && request.method !== "HEAD") {
      return jsonResponse({ error: "Observatory API is strictly read-only." }, 405, request, env);
    }

    const demo = includeDemoRequested(url);
    const offFilter = demo ? "officiality IN ('OFFICIAL_SANDBOXED','DEMO_NON_OFFICIAL')" : "officiality = 'OFFICIAL_SANDBOXED'";

    if (path === "/api/v2/health") {
      const chain = await verifyEventChain(db);
      return jsonResponse({ status: chain.valid ? "ok" : "degraded", protocol_version: env.GC2_PROTOCOL_VERSION || "2.0.0", read_only: true, backend: "cloudflare_d1_free_tier", event_chain: chain }, 200, request, env);
    }

    if (path === "/api/v2/overview") {
      const camps = (await db.prepare(`SELECT * FROM campaigns WHERE ${offFilter} ORDER BY created_utc DESC`).all()).results || [];
      const runs = (await db.prepare(`SELECT state, officiality, updated_utc FROM runs WHERE ${offFilter}`).all()).results || [];
      const comps = (await db.prepare("SELECT eligibility_status FROM competitors").all()).results || [];
      const counts = { QUEUED: 0, INITIALIZING: 0, RUNNING: 0, EVALUATING: 0, COMPLETED: 0, FAILED: 0, CANCELLED: 0 };
      let latest = "";
      for (const r of runs) {
        counts[r.state] = (counts[r.state] || 0) + 1;
        if (String(r.updated_utc) > latest) latest = String(r.updated_utc);
      }
      const hasDemo = camps.some((c) => c.officiality === "DEMO_NON_OFFICIAL") || runs.some((r) => r.officiality === "DEMO_NON_OFFICIAL");
      const officiality = hasDemo ? "DEMO_NON_OFFICIAL" : camps.length > 0 ? "OFFICIAL_SANDBOXED" : "NO_OFFICIAL_RUNS_RECORDED";
      const label =
        officiality === "DEMO_NON_OFFICIAL"
          ? "DEMO — NON-OFFICIAL (Distributed Qualification Pilot)"
          : officiality === "OFFICIAL_SANDBOXED"
            ? "OFFICIAL_SANDBOXED"
            : "OFFICIAL MODE — No Official Runs Recorded Yet";
      return jsonResponse(
        {
          protocol_version: env.GC2_PROTOCOL_VERSION || "2.0.0",
          campaign_id: camps[0]?.campaign_id || "none",
          campaign_status: camps[0]?.status || (demo ? "NO_CAMPAIGN" : "AWAITING_OFFICIAL_OPENING"),
          officiality,
          officiality_label: label,
          eligible_systems: comps.filter((c) => c.eligibility_status === "ELIGIBLE").length,
          total_registered_systems: comps.length,
          running_jobs: counts.RUNNING + counts.INITIALIZING + counts.EVALUATING,
          queued_jobs: counts.QUEUED,
          completed_jobs: counts.COMPLETED,
          failed_jobs: counts.FAILED + counts.CANCELLED,
          total_recorded_runs: runs.length,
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
      const limit = Math.max(1, Math.min(200, Number(url.searchParams.get("limit") || 100)));
      const rows = (await db.prepare(`SELECT payload_json FROM runs WHERE ${offFilter} ORDER BY updated_utc DESC LIMIT ?`).bind(limit).all()).results || [];
      const runs = rows.map((r) => JSON.parse(r.payload_json));
      return jsonResponse({ total: runs.length, limit, offset: 0, runs }, 200, request, env, 5);
    }

    if (path === "/api/v2/leaderboards" || path === "/api/v2/statistics") {
      const runs = (await db.prepare(`SELECT entrant_id, state, skill_score, train_time_s, peak_rss_mb, officiality FROM runs WHERE ${offFilter} AND state IN ('COMPLETED','FAILED','CANCELLED')`).all()).results || [];
      const comps = (await db.prepare("SELECT entrant_id, eligibility_status FROM competitors").all()).results || [];
      const res = buildLeaderboards(runs, comps);
      const hasDemo = runs.some((r) => r.officiality === "DEMO_NON_OFFICIAL");
      res.officiality = hasDemo ? "DEMO_NON_OFFICIAL" : "OFFICIAL_SANDBOXED";
      return jsonResponse(res, 200, request, env, 5);
    }

    if (path.startsWith("/api/v2/export/") && path.endsWith(".csv")) {
      const board = path.slice("/api/v2/export/".length, -4);
      const runs = (await db.prepare(`SELECT entrant_id, state, skill_score, train_time_s, peak_rss_mb, officiality FROM runs WHERE ${offFilter} AND state IN ('COMPLETED','FAILED','CANCELLED')`).all()).results || [];
      const comps = (await db.prepare("SELECT entrant_id, eligibility_status FROM competitors").all()).results || [];
      const res = buildLeaderboards(runs, comps);
      const rows = res.leaderboards[board] || [];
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
      const since = Math.max(0, Number(url.searchParams.get("since_seq") || 0));
      const limit = Math.max(1, Math.min(200, Number(url.searchParams.get("limit") || 100)));
      const rows = (await db.prepare(`SELECT payload_json FROM events WHERE ${offFilter} AND seq > ? ORDER BY seq ASC LIMIT ?`).bind(since, limit).all()).results || [];
      const events = rows.map((r) => JSON.parse(r.payload_json));
      return jsonResponse({ count: events.length, events }, 200, request, env);
    }

    if (path === "/api/v2/events/stream") {
      const lastHdr = request.headers.get("Last-Event-ID");
      const onceMode = url.searchParams.get("once") === "1";
      let cursor = lastHdr && /^\d+$/.test(lastHdr) ? Number(lastHdr) : Math.max(0, Number(url.searchParams.get("since_seq") || 0));
      const rows = (await db.prepare(`SELECT seq, payload_json FROM events WHERE ${offFilter} AND seq > ? ORDER BY seq ASC LIMIT 50`).bind(cursor).all()).results || [];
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
      const blobs = (await db.prepare(`SELECT bundle_id, campaign_id, task_id, officiality, bundle_sha256, size_bytes, created_utc FROM cluster_evidence_blobs WHERE ${offFilter} ORDER BY created_utc DESC LIMIT 100`).all()).results || [];
      const chain = await verifyEventChain(db);
      return jsonResponse(
        {
          bundles: blobs.map((b) => ({ bundle_id: b.bundle_id, campaign_id: b.campaign_id, officiality: b.officiality, result_hash: b.bundle_sha256, verified: true, size_bytes: b.size_bytes, created_utc: b.created_utc })),
          event_chain: chain,
        },
        200,
        request,
        env
      );
    }

    if (path.startsWith("/api/v2/evidence/") && path.endsWith("/verify")) {
      const bid = decodeURIComponent(path.slice("/api/v2/evidence/".length, -"/verify".length));
      if (!/^[A-Za-z0-9_.-]{1,128}$/.test(bid) || bid.includes("..")) return jsonResponse({ error: "Invalid bundle_id." }, 400, request, env);
      const row = await db.prepare(`SELECT * FROM cluster_evidence_blobs WHERE bundle_id = ? AND ${offFilter}`).bind(bid).first();
      if (!row) return jsonResponse({ error: "Evidence bundle not found." }, 404, request, env);
      const parsed = JSON.parse(row.payload_json);
      return jsonResponse({ passed: parsed.bundle_sha256 === row.bundle_sha256, bundle_id: bid, result_hash: row.bundle_sha256, officiality: row.officiality, size_bytes: row.size_bytes }, 200, request, env);
    }

    if (path === "/api/v2/cluster/status") {
      const workers = (await db.prepare("SELECT worker_id, provider, auth_state, runtime_qualification, official_auth, vcpu_count, available_ram_gb, max_concurrency, status, last_heartbeat_utc FROM cluster_workers ORDER BY last_heartbeat_utc DESC").all()).results || [];
      const tasks = (await db.prepare(`SELECT state, shard_id, updated_utc FROM cluster_tasks WHERE ${offFilter}`).all()).results || [];
      const blobs = await db.prepare("SELECT COUNT(*) AS c, COALESCE(SUM(size_bytes),0) AS bytes FROM cluster_evidence_blobs").first();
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
};
