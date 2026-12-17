-- AMDE GC2 Protocol 2.0.0 — Cloudflare D1 Free-Tier Schema (<= 500MB cap)

CREATE TABLE IF NOT EXISTS campaigns (
    campaign_id TEXT PRIMARY KEY,
    protocol_version TEXT NOT NULL,
    officiality TEXT NOT NULL CHECK (officiality IN ('OFFICIAL_SANDBOXED', 'DEMO_NON_OFFICIAL')),
    status TEXT NOT NULL,
    max_budget INTEGER NOT NULL DEFAULT 1367,
    scheduled_budget INTEGER NOT NULL DEFAULT 1350,
    contingency_reserve INTEGER NOT NULL DEFAULT 17,
    spec_json TEXT NOT NULL,
    created_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS competitors (
    entrant_id TEXT PRIMARY KEY,
    track TEXT NOT NULL,
    eligibility_status TEXT NOT NULL,
    display_name TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    category TEXT NOT NULL,
    task_type TEXT NOT NULL,
    primary_metric TEXT NOT NULL,
    tier TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL,
    officiality TEXT NOT NULL CHECK (officiality IN ('OFFICIAL_SANDBOXED', 'DEMO_NON_OFFICIAL')),
    stage TEXT NOT NULL,
    entrant_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    task_type TEXT NOT NULL,
    split_kind TEXT NOT NULL,
    seed INTEGER NOT NULL,
    attempt_number INTEGER NOT NULL,
    state TEXT NOT NULL,
    execution_stage_label TEXT NOT NULL,
    worker_id TEXT NOT NULL,
    score REAL,
    skill_score REAL,
    train_time_s REAL NOT NULL DEFAULT 0.0,
    budget_s REAL NOT NULL DEFAULT 60.0,
    peak_rss_mb REAL NOT NULL DEFAULT 0.0,
    cpu_pct REAL NOT NULL DEFAULT 0.0,
    error_class TEXT,
    error_summary TEXT,
    updated_utc TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_off_state ON runs (officiality, state, updated_utc);

CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT UNIQUE NOT NULL,
    campaign_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    officiality TEXT NOT NULL,
    timestamp_utc TEXT NOT NULL,
    entrant_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    state TEXT NOT NULL,
    prev_event_hash TEXT NOT NULL,
    event_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_off_seq ON events (officiality, seq);

CREATE TABLE IF NOT EXISTS cluster_workers (
    worker_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    auth_state TEXT NOT NULL,
    runtime_qualification TEXT NOT NULL,
    official_auth TEXT NOT NULL,
    vcpu_count INTEGER NOT NULL,
    available_ram_gb REAL NOT NULL,
    max_concurrency INTEGER NOT NULL,
    status TEXT NOT NULL,
    last_heartbeat_utc TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cluster_tasks (
    task_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL,
    officiality TEXT NOT NULL,
    stage TEXT NOT NULL,
    entrant_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    task_type TEXT NOT NULL,
    category TEXT NOT NULL,
    primary_metric TEXT NOT NULL,
    split_kind TEXT NOT NULL,
    tier TEXT NOT NULL,
    budget_s REAL NOT NULL,
    seed INTEGER NOT NULL,
    shard_id INTEGER NOT NULL,
    order_index INTEGER NOT NULL,
    state TEXT NOT NULL,
    attempt_number INTEGER NOT NULL DEFAULT 1,
    is_contingency_retry INTEGER NOT NULL DEFAULT 0,
    retry_reason TEXT,
    worker_id TEXT,
    lease_id TEXT,
    lease_expires_utc TEXT,
    bundle_sha256 TEXT,
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL,
    UNIQUE(campaign_id, stage, entrant_id, dataset_id, seed)
);

CREATE INDEX IF NOT EXISTS idx_cluster_tasks_lease ON cluster_tasks (campaign_id, state, shard_id, order_index);

CREATE TABLE IF NOT EXISTS cluster_idempotency (
    idempotency_key TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    attempt_number INTEGER NOT NULL,
    payload_sha256 TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cluster_evidence_blobs (
    bundle_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    officiality TEXT NOT NULL,
    bundle_sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    created_utc TEXT NOT NULL
);
