-- Private immutable prediction artifact storage and bounded referee claims.
-- R2 writes are private. D1 stores only immutable identity, digest and metadata.

ALTER TABLE cluster_prediction_artifacts ADD COLUMN artifact_sha256 TEXT;
ALTER TABLE cluster_prediction_artifacts ADD COLUMN artifact_id TEXT;
ALTER TABLE cluster_prediction_artifacts ADD COLUMN object_key TEXT;
ALTER TABLE cluster_prediction_artifacts ADD COLUMN artifact_format TEXT NOT NULL DEFAULT 'application/json';
ALTER TABLE cluster_prediction_artifacts ADD COLUMN artifact_metadata_json TEXT NOT NULL DEFAULT '{}';

CREATE UNIQUE INDEX IF NOT EXISTS idx_prediction_artifact_id
    ON cluster_prediction_artifacts (artifact_id) WHERE artifact_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS cluster_artifact_uploads (
    upload_id TEXT PRIMARY KEY,
    artifact_id TEXT NOT NULL UNIQUE,
    object_key TEXT NOT NULL UNIQUE,
    task_id TEXT NOT NULL,
    campaign_id TEXT NOT NULL,
    worker_id TEXT NOT NULL,
    lease_id TEXT NOT NULL,
    attempt_number INTEGER NOT NULL CHECK (attempt_number >= 1),
    artifact_format TEXT NOT NULL CHECK (artifact_format = 'application/json'),
    size_bytes INTEGER NOT NULL CHECK (size_bytes BETWEEN 1 AND 67108864),
    artifact_sha256 TEXT NOT NULL CHECK (length(artifact_sha256) = 64),
    prediction_artifact_sha256 TEXT NOT NULL CHECK (length(prediction_artifact_sha256) = 64),
    artifact_metadata_json TEXT NOT NULL,
    expires_epoch INTEGER NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('PENDING', 'STORED', 'EXPIRED')),
    created_utc TEXT NOT NULL,
    UNIQUE (task_id, attempt_number)
);

CREATE INDEX IF NOT EXISTS idx_artifact_uploads_expiry
    ON cluster_artifact_uploads (state, expires_epoch);

CREATE TABLE IF NOT EXISTS cluster_referee_sessions (
    token_sha256 TEXT PRIMARY KEY,
    identity_subject TEXT NOT NULL,
    repository TEXT NOT NULL,
    workflow_ref TEXT NOT NULL,
    workflow_sha TEXT NOT NULL,
    commit_sha TEXT NOT NULL,
    run_id TEXT NOT NULL,
    run_attempt INTEGER NOT NULL,
    campaign_id TEXT,
    officiality TEXT NOT NULL CHECK (officiality = 'OFFICIAL_SANDBOXED'),
    actions_json TEXT NOT NULL,
    expires_epoch INTEGER NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0 CHECK (revoked IN (0, 1)),
    created_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cluster_referee_claims (
    claim_id TEXT PRIMARY KEY,
    token_sha256 TEXT NOT NULL,
    task_id TEXT NOT NULL,
    campaign_id TEXT NOT NULL,
    worker_id TEXT NOT NULL,
    lease_id TEXT NOT NULL,
    attempt_number INTEGER NOT NULL CHECK (attempt_number >= 1),
    artifact_id TEXT NOT NULL,
    artifact_sha256 TEXT NOT NULL CHECK (length(artifact_sha256) = 64),
    prediction_artifact_sha256 TEXT NOT NULL CHECK (length(prediction_artifact_sha256) = 64),
    expires_epoch INTEGER NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('CLAIMED', 'COMPLETED', 'EXPIRED')),
    created_utc TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_referee_active_claim
    ON cluster_referee_claims (task_id, attempt_number) WHERE state = 'CLAIMED';

CREATE INDEX IF NOT EXISTS idx_referee_claims_expiry
    ON cluster_referee_claims (state, expires_epoch);
