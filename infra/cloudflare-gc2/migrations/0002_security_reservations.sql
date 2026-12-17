-- GC2 security, lease-fencing, evidence and budget state.
-- This migration is additive so existing D1 data remains inspectable.

ALTER TABLE cluster_tasks ADD COLUMN result_commit_id TEXT;
ALTER TABLE cluster_tasks ADD COLUMN lease_generation INTEGER NOT NULL DEFAULT 0;
ALTER TABLE cluster_tasks ADD COLUMN approved_image_digest TEXT;
ALTER TABLE cluster_tasks ADD COLUMN prediction_artifact_sha256 TEXT;

ALTER TABLE cluster_workers ADD COLUMN identity_subject TEXT;
ALTER TABLE cluster_workers ADD COLUMN qualification_evidence_sha256 TEXT;
ALTER TABLE cluster_workers ADD COLUMN image_digest TEXT;
ALTER TABLE cluster_workers ADD COLUMN approved_workflow_ref TEXT;
ALTER TABLE cluster_workers ADD COLUMN identity_run_id TEXT;
ALTER TABLE cluster_workers ADD COLUMN identity_run_attempt INTEGER;

CREATE TABLE IF NOT EXISTS cluster_budget_reservations (
    reservation_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL,
    officiality TEXT NOT NULL CHECK (officiality IN ('OFFICIAL_SANDBOXED', 'DEMO_NON_OFFICIAL')),
    scheduled_count INTEGER NOT NULL DEFAULT 0 CHECK (scheduled_count >= 0),
    contingency_count INTEGER NOT NULL DEFAULT 0 CHECK (contingency_count >= 0),
    created_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_budget_reservations_campaign
    ON cluster_budget_reservations (campaign_id, officiality);

-- Preserve accounting for already-enqueued campaigns that remain within the
-- scheduled cap. Oversized legacy campaigns intentionally receive no leaseable
-- reservation and must be reconciled by an administrator.
WITH campaign_totals AS (
    SELECT t.campaign_id, t.officiality, COUNT(*) AS task_count, MIN(t.created_utc) AS created_utc
    FROM cluster_tasks t
    JOIN campaigns c ON c.campaign_id = t.campaign_id AND c.officiality = t.officiality
    GROUP BY t.campaign_id, t.officiality
), bounded AS (
    SELECT *, SUM(task_count) OVER (ORDER BY campaign_id ROWS UNBOUNDED PRECEDING) AS cumulative_tasks
    FROM campaign_totals
)
INSERT INTO cluster_budget_reservations (reservation_id, campaign_id, officiality, scheduled_count, contingency_count, created_utc)
SELECT 'legacy_schedule_' || campaign_id, campaign_id, officiality, task_count, 0, created_utc
FROM bounded
WHERE task_count <= 1350 AND cumulative_tasks <= 1350 AND cumulative_tasks <= 1367;

CREATE TABLE IF NOT EXISTS cluster_worker_credentials (
    token_sha256 TEXT PRIMARY KEY,
    worker_id TEXT NOT NULL,
    campaign_id TEXT NOT NULL,
    actions_json TEXT NOT NULL,
    identity_subject TEXT NOT NULL,
    run_id TEXT NOT NULL,
    run_attempt INTEGER NOT NULL,
    qualification_id TEXT,
    image_digest TEXT,
    expires_epoch INTEGER NOT NULL,
    created_utc TEXT NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0 CHECK (revoked IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_worker_credentials_expiry
    ON cluster_worker_credentials (expires_epoch, revoked);

CREATE TABLE IF NOT EXISTS cluster_worker_lease_slots (
    lease_id TEXT PRIMARY KEY,
    worker_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    active INTEGER NOT NULL CHECK (active IN (0, 1)),
    created_utc TEXT NOT NULL,
    released_utc TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_worker_active_task_slot
    ON cluster_worker_lease_slots (task_id) WHERE active = 1;

CREATE INDEX IF NOT EXISTS idx_worker_active_slots
    ON cluster_worker_lease_slots (worker_id, active);

CREATE TABLE IF NOT EXISTS cluster_oidc_replays (
    jti TEXT PRIMARY KEY,
    identity_subject TEXT NOT NULL,
    expires_epoch INTEGER NOT NULL,
    consumed_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cluster_qualifications (
    qualification_id TEXT PRIMARY KEY,
    image_digest TEXT NOT NULL,
    repository TEXT NOT NULL,
    workflow_ref TEXT NOT NULL,
    workflow_sha TEXT NOT NULL,
    commit_sha TEXT NOT NULL,
    run_id TEXT NOT NULL,
    report_sha256 TEXT NOT NULL,
    report_json TEXT NOT NULL,
    qualified_utc TEXT NOT NULL,
    expires_epoch INTEGER NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0 CHECK (revoked IN (0, 1)),
    UNIQUE (image_digest, workflow_sha, run_id)
);

CREATE INDEX IF NOT EXISTS idx_qualifications_digest
    ON cluster_qualifications (image_digest, expires_epoch, revoked);

CREATE TABLE IF NOT EXISTS cluster_prediction_artifacts (
    task_id TEXT NOT NULL,
    attempt_number INTEGER NOT NULL CHECK (attempt_number >= 1),
    worker_id TEXT NOT NULL,
    lease_id TEXT NOT NULL,
    image_digest TEXT,
    prediction_artifact_sha256 TEXT NOT NULL CHECK (length(prediction_artifact_sha256) = 64),
    artifact_json TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    created_utc TEXT NOT NULL,
    PRIMARY KEY (task_id, attempt_number)
);

CREATE TABLE IF NOT EXISTS cluster_tx_assertions (
    assertion_id TEXT PRIMARY KEY,
    ok INTEGER NOT NULL CHECK (ok = 1)
);

CREATE TABLE IF NOT EXISTS cluster_rate_limits (
    scope_key TEXT NOT NULL,
    window_start_epoch INTEGER NOT NULL,
    request_count INTEGER NOT NULL CHECK (request_count >= 0),
    PRIMARY KEY (scope_key, window_start_epoch)
);

CREATE INDEX IF NOT EXISTS idx_rate_limit_window
    ON cluster_rate_limits (window_start_epoch);
