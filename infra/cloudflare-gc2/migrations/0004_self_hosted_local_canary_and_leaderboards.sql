-- Self-hosted local canary referee isolation and trusted Option-A leaderboard publication.
-- Keeps cluster_referee_sessions strictly OFFICIAL_SANDBOXED while isolating DEMO_NON_OFFICIAL
-- canary referee sessions in a separate table and storing Python-verified Option-A snapshots.

CREATE TABLE IF NOT EXISTS cluster_demo_referee_sessions (
    token_sha256 TEXT PRIMARY KEY,
    identity_subject TEXT NOT NULL,
    repository TEXT NOT NULL,
    workflow_ref TEXT NOT NULL,
    workflow_sha TEXT NOT NULL,
    commit_sha TEXT NOT NULL,
    run_id TEXT NOT NULL,
    run_attempt INTEGER NOT NULL,
    campaign_id TEXT,
    officiality TEXT NOT NULL CHECK (officiality = 'DEMO_NON_OFFICIAL'),
    actions_json TEXT NOT NULL,
    expires_epoch INTEGER NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0 CHECK (revoked IN (0, 1)),
    created_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_demo_referee_sessions_expiry
    ON cluster_demo_referee_sessions (expires_epoch, revoked);

CREATE TABLE IF NOT EXISTS cluster_leaderboards (
    campaign_id TEXT NOT NULL,
    officiality TEXT NOT NULL CHECK (officiality IN ('OFFICIAL_SANDBOXED', 'DEMO_NON_OFFICIAL')),
    stage TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    published_by TEXT NOT NULL,
    updated_utc TEXT NOT NULL,
    PRIMARY KEY (campaign_id, officiality, stage)
);
