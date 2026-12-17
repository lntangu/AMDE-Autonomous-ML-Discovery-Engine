"""SQLite WAL Observatory store, secret/path scrubber, SHA-256 event chain, and demo seeder."""

from __future__ import annotations

import contextlib
import json
import math
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..artifacts.hashing import canonical_json_sha256, safe_json_dumps, safe_json_loads
from ..artifacts.manifest import write_immutable_run_bundle
from ..artifacts.verifier import verify_run_bundle
from ..protocol import RunOfficiality
from .protocol import (
    CampaignStage,
    DataOfficiality,
    FailureClass,
    GC2_PROTOCOL_VERSION,
    RunLifecycleState,
    validate_state_transition,
)
from .statistics import compute_fixed_skill_score, compute_gc2_leaderboards_and_verdict


GENESIS_HASH = "0" * 64

_SECRET_TOKEN_RE = re.compile(
    r"(gh[pousr]_[A-Za-z0-9_]{10,}|sk-[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{16})"
)
_ABS_WIN_PATH_RE = re.compile(r"[A-Za-z]:[/\\](?:Users|Windows|ProgramData|Program Files|Temp|AppData|[^\s\"'\\/]+[/\\])[^\s\"']*", re.IGNORECASE)
_ABS_POSIX_PATH_RE = re.compile(r"(?:/home/|/mnt/|/Users/|/var/|/tmp/|/opt/|/srv/)[^\s\"']+")
_SENSITIVE_KEY_TOKENS = ("TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "API_KEY", "PRIVATE_KEY")

ALLOWED_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "RUN_QUEUED",
        "CONTAINER_INIT",
        "FIT_STARTED",
        "EVALUATION_STARTED",
        "RUN_COMPLETED",
        "RUN_FAILED",
        "RUN_CANCELLED",
        "HEARTBEAT",
    }
)


def scrub_secrets(obj: Any) -> Any:
    """Recursively redact credential tokens, secret keys, and local host paths."""
    if isinstance(obj, str):
        s = _SECRET_TOKEN_RE.sub("[REDACTED_TOKEN]", obj)
        s = _ABS_WIN_PATH_RE.sub("[REDACTED_HOST_PATH]", s)
        s = _ABS_POSIX_PATH_RE.sub("[REDACTED_HOST_PATH]", s)
        return s
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if any(tok in ks.upper() for tok in _SENSITIVE_KEY_TOKENS):
                out[ks] = "[REDACTED]"
            else:
                out[ks] = scrub_secrets(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [scrub_secrets(v) for v in obj]
    return obj


def compute_event_hash(event_payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 digest over an event record excluding `event_hash`."""
    clean = {k: v for k, v in event_payload.items() if k != "event_hash"}
    return canonical_json_sha256(clean)


class ObservatoryStore:
    """Append-only SQLite WAL telemetry & run registry store for AMDE Global Championship II."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _open_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @contextlib.contextmanager
    def _connect(self, *, immediate: bool = False):
        conn = self._open_conn()
        try:
            conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            yield conn
            if conn.in_transaction:
                conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS campaigns (
                    campaign_id TEXT PRIMARY KEY,
                    protocol_version TEXT NOT NULL,
                    officiality TEXT NOT NULL,
                    status TEXT NOT NULL,
                    max_budget INTEGER NOT NULL,
                    scheduled_budget INTEGER NOT NULL,
                    contingency_reserve INTEGER NOT NULL,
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
                    officiality TEXT NOT NULL,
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
                    train_time_s REAL NOT NULL DEFAULT 0.0,
                    budget_s REAL NOT NULL DEFAULT 60.0,
                    peak_rss_mb REAL NOT NULL DEFAULT 0.0,
                    cpu_pct REAL NOT NULL DEFAULT 0.0,
                    gpu_pct REAL NOT NULL DEFAULT 0.0,
                    vram_mb REAL NOT NULL DEFAULT 0.0,
                    error_class TEXT,
                    error_summary TEXT,
                    updated_utc TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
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
                CREATE TABLE IF NOT EXISTS evidence_bundles (
                    bundle_id TEXT PRIMARY KEY,
                    campaign_id TEXT NOT NULL,
                    officiality TEXT NOT NULL,
                    bundle_dir TEXT NOT NULL,
                    result_hash TEXT NOT NULL,
                    verified INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )

    def upsert_campaign(
        self,
        *,
        campaign_id: str,
        protocol_version: str,
        officiality: DataOfficiality | str,
        status: str,
        max_budget: int,
        scheduled_budget: int,
        contingency_reserve: int,
        spec: Mapping[str, Any],
        created_utc: str,
    ) -> None:
        clean_spec = scrub_secrets(dict(spec))
        off = DataOfficiality(officiality).value
        spec_dump = safe_json_dumps(clean_spec, indent=None)
        with self._connect(immediate=True) as conn:
            existing = conn.execute(
                "SELECT protocol_version, officiality, max_budget, scheduled_budget, contingency_reserve, spec_json FROM campaigns WHERE campaign_id = ?",
                (campaign_id,),
            ).fetchone()
            if existing is not None and (
                existing["officiality"] == DataOfficiality.OFFICIAL_SANDBOXED.value
                or off == DataOfficiality.OFFICIAL_SANDBOXED.value
            ):
                if (
                    existing["officiality"] != off
                    or existing["protocol_version"] != protocol_version
                    or int(existing["max_budget"]) != int(max_budget)
                    or int(existing["scheduled_budget"]) != int(scheduled_budget)
                    or int(existing["contingency_reserve"]) != int(contingency_reserve)
                    or existing["spec_json"] != spec_dump
                ):
                    raise ValueError(
                        f"Cannot mutate frozen specification of OFFICIAL_SANDBOXED campaign {campaign_id!r}."
                    )
            conn.execute(
                """
                INSERT INTO campaigns (
                    campaign_id, protocol_version, officiality, status,
                    max_budget, scheduled_budget, contingency_reserve, spec_json, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(campaign_id) DO UPDATE SET
                    status=excluded.status,
                    spec_json=excluded.spec_json
                """,
                (
                    campaign_id,
                    protocol_version,
                    off,
                    status,
                    int(max_budget),
                    int(scheduled_budget),
                    int(contingency_reserve),
                    spec_dump,
                    created_utc,
                ),
            )

    def upsert_competitors(self, entrants: Sequence[Mapping[str, Any]]) -> None:
        with self._connect() as conn:
            for ent in entrants:
                clean = scrub_secrets(dict(ent))
                conn.execute(
                    """
                    INSERT INTO competitors (entrant_id, track, eligibility_status, display_name, payload_json)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(entrant_id) DO UPDATE SET
                        track=excluded.track,
                        eligibility_status=excluded.eligibility_status,
                        display_name=excluded.display_name,
                        payload_json=excluded.payload_json
                    """,
                    (
                        str(clean["entrant_id"]),
                        str(clean["track"]),
                        str(clean["eligibility_status"]),
                        str(clean["display_name"]),
                        safe_json_dumps(clean, indent=None),
                    ),
                )

    def upsert_datasets(self, datasets: Sequence[Mapping[str, Any]]) -> None:
        with self._connect() as conn:
            for ds in datasets:
                clean = scrub_secrets(dict(ds))
                conn.execute(
                    """
                    INSERT INTO datasets (dataset_id, stage, category, task_type, primary_metric, tier, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(dataset_id) DO UPDATE SET
                        stage=excluded.stage,
                        category=excluded.category,
                        task_type=excluded.task_type,
                        primary_metric=excluded.primary_metric,
                        tier=excluded.tier,
                        payload_json=excluded.payload_json
                    """,
                    (
                        str(clean["dataset_id"]),
                        str(clean["stage"]),
                        str(clean["category"]),
                        str(clean["task_type"]),
                        str(clean["primary_metric"]),
                        str(clean.get("tier", "medium")),
                        safe_json_dumps(clean, indent=None),
                    ),
                )

    def _upsert_run_with_conn(self, conn: sqlite3.Connection, run_record: Mapping[str, Any]) -> None:
        clean = scrub_secrets(dict(run_record))
        run_id = str(clean["run_id"])
        target_state = RunLifecycleState(str(clean["state"]))
        officiality = DataOfficiality(str(clean["officiality"])).value
        stage_val = CampaignStage(str(clean.get("stage"))).value
        clean["stage"] = stage_val

        row = conn.execute("SELECT state FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is not None and row["state"] != target_state.value:
            validate_state_transition(row["state"], target_state)

        raw_score = clean.get("score")
        score_val = float(raw_score) if isinstance(raw_score, (int, float)) and math.isfinite(float(raw_score)) else None
        conn.execute(
            """
            INSERT INTO runs (
                run_id, campaign_id, officiality, stage, entrant_id, dataset_id,
                task_type, split_kind, seed, attempt_number, state, execution_stage_label,
                worker_id, score, train_time_s, budget_s, peak_rss_mb, cpu_pct, gpu_pct,
                vram_mb, error_class, error_summary, updated_utc, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                attempt_number=excluded.attempt_number,
                state=excluded.state,
                execution_stage_label=excluded.execution_stage_label,
                worker_id=excluded.worker_id,
                score=excluded.score,
                train_time_s=excluded.train_time_s,
                peak_rss_mb=excluded.peak_rss_mb,
                cpu_pct=excluded.cpu_pct,
                gpu_pct=excluded.gpu_pct,
                vram_mb=excluded.vram_mb,
                error_class=excluded.error_class,
                error_summary=excluded.error_summary,
                updated_utc=excluded.updated_utc,
                payload_json=excluded.payload_json
            """,
            (
                run_id,
                str(clean["campaign_id"]),
                officiality,
                str(clean["stage"]),
                str(clean["entrant_id"]),
                str(clean["dataset_id"]),
                str(clean["task_type"]),
                str(clean.get("split_kind", "iid")),
                int(clean["seed"]),
                int(clean.get("attempt_number", 1)),
                target_state.value,
                str(clean.get("execution_stage_label", target_state.value)),
                str(clean.get("worker_id", "worker-01")),
                score_val,
                float(clean.get("train_time_s", 0.0)),
                float(clean.get("budget_s", 60.0)),
                float(clean.get("peak_rss_mb", 0.0)),
                float(clean.get("cpu_pct", 0.0)),
                float(clean.get("gpu_pct", 0.0)),
                float(clean.get("vram_mb", 0.0)),
                clean.get("error_class"),
                clean.get("error_summary"),
                str(clean["updated_utc"]),
                safe_json_dumps(clean, indent=None),
            ),
        )

    def upsert_run(self, run_record: Mapping[str, Any]) -> None:
        with self._connect() as conn:
            self._upsert_run_with_conn(conn, run_record)

    def _append_event_with_conn(self, conn: sqlite3.Connection, event_data: Mapping[str, Any]) -> dict[str, Any]:
        clean = scrub_secrets(dict(event_data))
        event_id = str(clean["event_id"])
        event_type = str(clean.get("event_type", ""))
        if event_type not in ALLOWED_EVENT_TYPES:
            raise ValueError(f"Unsupported event_type {event_type!r}; allowed={sorted(ALLOWED_EVENT_TYPES)}")
        # Honest progress rule: never fabricate progress_pct when progress_measurable is false
        if not bool(clean.get("progress_measurable", False)):
            clean["progress_pct"] = None
        officiality = DataOfficiality(str(clean["officiality"])).value
        RunLifecycleState(str(clean["state"]))

        existing = conn.execute("SELECT payload_json FROM events WHERE event_id = ?", (event_id,)).fetchone()
        if existing is not None:
            return safe_json_loads(existing["payload_json"])

        last = conn.execute("SELECT seq, event_hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        next_seq = (int(last["seq"]) + 1) if last is not None else 1
        prev_hash = str(last["event_hash"]) if last is not None else GENESIS_HASH

        clean["seq"] = next_seq
        clean["prev_event_hash"] = prev_hash
        clean["event_hash"] = compute_event_hash(clean)

        conn.execute(
            """
            INSERT INTO events (
                seq, event_id, campaign_id, run_id, officiality, timestamp_utc,
                entrant_id, dataset_id, state, prev_event_hash, event_hash, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                next_seq,
                event_id,
                str(clean["campaign_id"]),
                str(clean["run_id"]),
                officiality,
                str(clean["timestamp_utc"]),
                str(clean["entrant_id"]),
                str(clean["dataset_id"]),
                str(clean["state"]),
                prev_hash,
                clean["event_hash"],
                safe_json_dumps(clean, indent=None),
            ),
        )
        return clean

    def append_event(self, event_data: Mapping[str, Any]) -> dict[str, Any]:
        """Idempotently append a scrubbed, SHA-256 hash-chained Observatory event."""
        with self._connect(immediate=True) as conn:
            return self._append_event_with_conn(conn, event_data)

    def verify_event_chain(self) -> dict[str, Any]:
        """Verify every stored event links cleanly via prev_event_hash -> event_hash and SQL columns match payload."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT seq, event_id, campaign_id, run_id, officiality, timestamp_utc,
                       entrant_id, dataset_id, state, prev_event_hash, event_hash, payload_json
                FROM events ORDER BY seq ASC
                """
            ).fetchall()

        expected_prev = GENESIS_HASH
        expected_seq = 1
        for row in rows:
            seq_val = int(row["seq"])
            if seq_val != expected_seq:
                return {
                    "valid": False,
                    "checked_events": seq_val,
                    "error": f"Sequence gap or tampering: expected seq={expected_seq}, got {seq_val}",
                }
            payload = safe_json_loads(row["payload_json"])
            for col in ("seq", "event_id", "campaign_id", "run_id", "officiality", "timestamp_utc", "entrant_id", "dataset_id", "state", "prev_event_hash", "event_hash"):
                if payload.get(col) != row[col]:
                    return {
                        "valid": False,
                        "checked_events": seq_val,
                        "error": f"SQL column tampering at seq={seq_val} column={col}: sql={row[col]!r} payload={payload.get(col)!r}",
                    }
            if row["prev_event_hash"] != expected_prev:
                return {
                    "valid": False,
                    "checked_events": seq_val,
                    "error": f"Chain break at seq={seq_val}: expected prev={expected_prev}, got {row['prev_event_hash']}",
                }
            recomputed = compute_event_hash(payload)
            if recomputed != row["event_hash"]:
                return {
                    "valid": False,
                    "checked_events": seq_val,
                    "error": f"Hash mismatch at seq={seq_val}: stored={row['event_hash']} computed={recomputed}",
                }
            expected_prev = str(row["event_hash"])
            expected_seq += 1

        return {"valid": True, "checked_events": len(rows), "head_hash": expected_prev}

    def register_evidence_bundle(
        self,
        *,
        bundle_id: str,
        campaign_id: str,
        officiality: DataOfficiality | str,
        bundle_dir: Path,
        result_hash: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        ver = verify_run_bundle(bundle_dir)
        ver_dict = ver.to_dict()
        ver_dict["run_dir"] = bundle_dir.name
        safe_dir = bundle_dir.name
        clean = scrub_secrets({**dict(payload), "verification": ver_dict})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evidence_bundles (bundle_id, campaign_id, officiality, bundle_dir, result_hash, verified, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(bundle_id) DO UPDATE SET
                    verified=excluded.verified,
                    payload_json=excluded.payload_json
                """,
                (
                    bundle_id,
                    campaign_id,
                    DataOfficiality(officiality).value,
                    str(bundle_dir),
                    result_hash,
                    1 if ver.passed else 0,
                    safe_json_dumps({"bundle_id": bundle_id, "bundle_name": safe_dir, **clean}, indent=None),
                ),
            )
        return ver_dict

    def get_overview(self, *, include_demo: bool = True) -> dict[str, Any]:
        where_off = "" if include_demo else "WHERE officiality = 'OFFICIAL_SANDBOXED'"
        with self._connect() as conn:
            camp_rows = conn.execute(f"SELECT * FROM campaigns {where_off} ORDER BY created_utc DESC").fetchall()
            run_rows = conn.execute(f"SELECT state, officiality, updated_utc FROM runs {where_off}").fetchall()
            comp_rows = conn.execute("SELECT eligibility_status, track FROM competitors").fetchall()

        state_counts: dict[str, int] = {s.value: 0 for s in RunLifecycleState}
        latest_update = ""
        for r in run_rows:
            st = str(r["state"])
            state_counts[st] = state_counts.get(st, 0) + 1
            if str(r["updated_utc"]) > latest_update:
                latest_update = str(r["updated_utc"])

        eligible_count = sum(1 for c in comp_rows if c["eligibility_status"] == "ELIGIBLE")
        campaign = safe_json_loads(camp_rows[0]["spec_json"]) if camp_rows else {}
        if camp_rows or run_rows:
            has_demo = any(
                str(r["officiality"]) == DataOfficiality.DEMO_NON_OFFICIAL.value
                for r in camp_rows
            ) or any(
                str(r["officiality"]) == DataOfficiality.DEMO_NON_OFFICIAL.value
                for r in run_rows
            )
            officiality_banner = (
                DataOfficiality.DEMO_NON_OFFICIAL.value
                if has_demo
                else DataOfficiality.OFFICIAL_SANDBOXED.value
            )
            officiality_label = (
                "DEMO — NON-OFFICIAL (Development Qualification Slice)"
                if officiality_banner == DataOfficiality.DEMO_NON_OFFICIAL.value
                else DataOfficiality.OFFICIAL_SANDBOXED.value
            )
        elif not include_demo:
            officiality_banner = "NO_OFFICIAL_RUNS_RECORDED"
            officiality_label = "OFFICIAL MODE — No Official Runs Recorded Yet"
        else:
            officiality_banner = DataOfficiality.DEMO_NON_OFFICIAL.value
            officiality_label = "DEMO — NON-OFFICIAL (Development Qualification Slice)"
        return {
            "protocol_version": GC2_PROTOCOL_VERSION,
            "campaign_id": camp_rows[0]["campaign_id"] if camp_rows else "none",
            "campaign_status": camp_rows[0]["status"] if camp_rows else "NO_CAMPAIGN",
            "officiality": officiality_banner,
            "officiality_label": officiality_label,
            "eligible_systems": eligible_count,
            "total_registered_systems": len(comp_rows),
            "running_jobs": state_counts["RUNNING"] + state_counts["INITIALIZING"] + state_counts["EVALUATING"],
            "queued_jobs": state_counts["QUEUED"],
            "completed_jobs": state_counts["COMPLETED"],
            "failed_jobs": state_counts["FAILED"] + state_counts["CANCELLED"],
            "total_recorded_runs": len(run_rows),
            "max_budget": camp_rows[0]["max_budget"] if camp_rows else 1367,
            "state_counts": state_counts,
            "last_update_utc": latest_update,
            "campaign_meta": campaign,
        }

    def reconcile_interrupted_runs(
        self,
        campaign_id: str,
        *,
        failure_class: FailureClass | str = FailureClass.HARDWARE_INTERRUPT,
        summary: str = "Reconciled stranded non-terminal run after orchestrator/worker interruption.",
    ) -> list[dict[str, Any]]:
        """Transition stranded non-terminal runs for a campaign cleanly to FAILED and log hash-chained events."""
        fc = FailureClass(failure_class).value
        clean_summary = scrub_secrets(summary)
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        reconciled: list[dict[str, Any]] = []
        with self._connect(immediate=True) as conn:
            rows = conn.execute(
                "SELECT payload_json FROM runs WHERE campaign_id = ? AND state IN ('QUEUED', 'INITIALIZING', 'RUNNING', 'EVALUATING') ORDER BY updated_utc ASC, run_id ASC",
                (campaign_id,),
            ).fetchall()
            for row in rows:
                rec = safe_json_loads(row["payload_json"])
                prior_state = str(rec.get("state"))
                rec.update(
                    {
                        "state": RunLifecycleState.FAILED.value,
                        "execution_stage_label": f"FAILED ({fc} from {prior_state})",
                        "error_class": fc,
                        "error_summary": clean_summary,
                        "updated_utc": now_utc,
                    }
                )
                self._upsert_run_with_conn(conn, rec)
                ev = self._append_event_with_conn(
                    conn,
                    {
                        "event_id": f"{rec['run_id']}_RECONCILED_FAIL",
                        "timestamp_utc": now_utc,
                        "campaign_id": campaign_id,
                        "run_id": rec["run_id"],
                        "attempt_number": int(rec.get("attempt_number", 1)),
                        "officiality": rec["officiality"],
                        "stage": rec["stage"],
                        "entrant_id": rec["entrant_id"],
                        "dataset_id": rec["dataset_id"],
                        "task_type": rec["task_type"],
                        "seed": int(rec["seed"]),
                        "worker_id": rec.get("worker_id", "recovery-reconciler"),
                        "event_type": "RUN_FAILED",
                        "state": RunLifecycleState.FAILED.value,
                        "execution_stage_label": rec["execution_stage_label"],
                        "progress_measurable": False,
                        "progress_pct": None,
                        "telemetry": {
                            "cpu_pct": 0.0,
                            "ram_mb": float(rec.get("peak_rss_mb", 0.0)),
                            "gpu_pct": 0.0,
                            "vram_mb": 0.0,
                            "elapsed_s": float(rec.get("train_time_s", 0.0)),
                            "budget_s": float(rec.get("budget_s", 60.0)),
                        },
                        "error_class": fc,
                        "error_summary": clean_summary,
                    },
                )
                reconciled.append({"run_id": rec["run_id"], "prior_state": prior_state, "event_seq": ev["seq"]})
        return reconciled

    def get_campaign_recovery_snapshot(self, campaign_id: str) -> dict[str, Any]:
        """Return durable run counts, completed keys, and stranded run IDs for crash recovery."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT state, payload_json FROM runs WHERE campaign_id = ? ORDER BY attempt_number ASC, run_id ASC",
                (campaign_id,),
            ).fetchall()
        records = [safe_json_loads(r["payload_json"]) for r in rows]
        completed_keys: set[tuple[str, str, str, int]] = set()
        stranded_runs: list[str] = []
        for rec in records:
            st = str(rec.get("state"))
            if st == RunLifecycleState.COMPLETED.value:
                completed_keys.add((str(rec["stage"]), str(rec["entrant_id"]), str(rec["dataset_id"]), int(rec["seed"])))
            elif st in ("QUEUED", "INITIALIZING", "RUNNING", "EVALUATING"):
                stranded_runs.append(str(rec["run_id"]))
        return {
            "campaign_id": campaign_id,
            "total_records": len(records),
            "records": records,
            "completed_keys": sorted(completed_keys),
            "stranded_runs": stranded_runs,
        }

    def list_competitors(self, *, track: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT payload_json FROM competitors"
        params: list[Any] = []
        if track:
            sql += " WHERE track = ?"
            params.append(track)
        sql += " ORDER BY entrant_id ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [safe_json_loads(r["payload_json"]) for r in rows]

    def get_competitor(self, entrant_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM competitors WHERE entrant_id = ?", (entrant_id,)).fetchone()
        return safe_json_loads(row["payload_json"]) if row else None

    def list_datasets(self, *, stage: str | None = None, category: str | None = None) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if stage:
            clauses.append("stage = ?")
            params.append(stage)
        if category:
            clauses.append("category = ?")
            params.append(category)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(f"SELECT payload_json FROM datasets {where} ORDER BY stage, category, dataset_id", params).fetchall()
        return [safe_json_loads(r["payload_json"]) for r in rows]

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM datasets WHERE dataset_id = ?", (dataset_id,)).fetchone()
        return safe_json_loads(row["payload_json"]) if row else None

    def list_campaigns(self, *, include_demo: bool = True) -> list[dict[str, Any]]:
        clause = "" if include_demo else "WHERE officiality != ?"
        params: list[Any] = [] if include_demo else [DataOfficiality.DEMO_NON_OFFICIAL.value]
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT campaign_id, protocol_version, officiality, status, max_budget, scheduled_budget, contingency_reserve, spec_json, created_utc FROM campaigns {clause} ORDER BY created_utc DESC",
                params,
            ).fetchall()
        return [
            {
                "campaign_id": r["campaign_id"],
                "protocol_version": r["protocol_version"],
                "officiality": r["officiality"],
                "status": r["status"],
                "max_budget": int(r["max_budget"]),
                "scheduled_budget": int(r["scheduled_budget"]),
                "contingency_reserve": int(r["contingency_reserve"]),
                "spec": safe_json_loads(r["spec_json"]),
                "created_utc": r["created_utc"],
            }
            for r in rows
        ]

    def get_campaign(self, campaign_id: str, *, include_demo: bool = True) -> dict[str, Any] | None:
        clause = "WHERE campaign_id = ?" if include_demo else "WHERE campaign_id = ? AND officiality != ?"
        params: list[Any] = [campaign_id] if include_demo else [campaign_id, DataOfficiality.DEMO_NON_OFFICIAL.value]
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT campaign_id, protocol_version, officiality, status, max_budget, scheduled_budget, contingency_reserve, spec_json, created_utc FROM campaigns {clause}",
                params,
            ).fetchone()
        if row is None:
            return None
        return {
            "campaign_id": row["campaign_id"],
            "protocol_version": row["protocol_version"],
            "officiality": row["officiality"],
            "status": row["status"],
            "max_budget": int(row["max_budget"]),
            "scheduled_budget": int(row["scheduled_budget"]),
            "contingency_reserve": int(row["contingency_reserve"]),
            "spec": safe_json_loads(row["spec_json"]),
            "created_utc": row["created_utc"],
        }

    def list_runs(
        self,
        *,
        include_demo: bool = True,
        stage: str | None = None,
        state: str | None = None,
        entrant_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []
        if not include_demo:
            clauses.append("officiality = 'OFFICIAL_SANDBOXED'")
        if stage:
            clauses.append("stage = ?")
            params.append(stage)
        if state:
            clauses.append("state = ?")
            params.append(state)
        if entrant_id:
            clauses.append("entrant_id = ?")
            params.append(entrant_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = max(1, min(500, int(limit)))
        off = max(0, int(offset))
        with self._connect() as conn:
            tot = conn.execute(f"SELECT COUNT(*) AS c FROM runs {where}", params).fetchone()["c"]
            rows = conn.execute(
                f"SELECT payload_json FROM runs {where} ORDER BY updated_utc DESC, run_id ASC LIMIT ? OFFSET ?",
                (*params, lim, off),
            ).fetchall()
        return {"total": int(tot), "limit": lim, "offset": off, "runs": [safe_json_loads(r["payload_json"]) for r in rows]}

    def get_run(self, run_id: str, *, include_demo: bool = True) -> dict[str, Any] | None:
        sql = "SELECT payload_json FROM runs WHERE run_id = ?"
        params: list[Any] = [run_id]
        if not include_demo:
            sql += " AND officiality = 'OFFICIAL_SANDBOXED'"
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
        return safe_json_loads(row["payload_json"]) if row else None

    def list_events(
        self,
        *,
        include_demo: bool = True,
        since_seq: int = 0,
        limit: int = 200,
        entrant_id: str | None = None,
        state: str | None = None,
        query: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["seq > ?"]
        params: list[Any] = [int(since_seq)]
        if not include_demo:
            clauses.append("officiality = 'OFFICIAL_SANDBOXED'")
        if entrant_id:
            clauses.append("entrant_id = ?")
            params.append(entrant_id)
        if state:
            clauses.append("state = ?")
            params.append(state)
        if query:
            clauses.append("(run_id LIKE ? OR entrant_id LIKE ? OR dataset_id LIKE ? OR payload_json LIKE ?)")
            pat = f"%{query}%"
            params.extend([pat, pat, pat, pat])
        lim = max(1, min(1000, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT payload_json FROM events WHERE {' AND '.join(clauses)} ORDER BY seq ASC LIMIT ?",
                (*params, lim),
            ).fetchall()
        return [safe_json_loads(r["payload_json"]) for r in rows]

    def list_evidence_bundles(self, *, include_demo: bool = True) -> list[dict[str, Any]]:
        where = "" if include_demo else "WHERE officiality = 'OFFICIAL_SANDBOXED'"
        with self._connect() as conn:
            rows = conn.execute(f"SELECT bundle_id, campaign_id, officiality, result_hash, verified, payload_json FROM evidence_bundles {where}").fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            p = safe_json_loads(r["payload_json"])
            p["verified"] = bool(r["verified"])
            p["result_hash"] = r["result_hash"]
            p["officiality"] = r["officiality"]
            out.append(p)
        return out

    def verify_evidence_bundle(self, bundle_id: str, *, include_demo: bool = True) -> dict[str, Any] | None:
        sql = "SELECT bundle_dir, officiality, result_hash, payload_json FROM evidence_bundles WHERE bundle_id = ?"
        params: list[Any] = [bundle_id]
        if not include_demo:
            sql += " AND officiality = 'OFFICIAL_SANDBOXED'"
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
            blob_row = (
                conn.execute(
                    "SELECT bundle_sha256, officiality, payload_json FROM cluster_evidence_blobs WHERE bundle_id = ?",
                    (bundle_id,),
                ).fetchone()
                if row is not None and str(row["bundle_dir"]).startswith("remote://")
                else None
            )
        if row is None:
            return None
        bdir_str = str(row["bundle_dir"])
        if bdir_str.startswith("remote://"):
            errors: list[str] = []
            warnings: list[str] = []
            raw_json = blob_row["payload_json"] if blob_row is not None else row["payload_json"]
            if blob_row is not None and row["payload_json"] != blob_row["payload_json"]:
                errors.append("Remote evidence payload mismatch between evidence_bundles and cluster_evidence_blobs.")
            try:
                stored_doc = safe_json_loads(raw_json)
            except Exception as exc:
                return {
                    "run_id": bundle_id,
                    "run_dir": bdir_str,
                    "passed": False,
                    "checked_files": 0,
                    "errors": [f"Corrupt remote evidence payload JSON: {exc}"],
                    "warnings": [],
                    "officiality": row["officiality"],
                    "gc2_officiality": row["officiality"],
                    "championship": "automl",
                }
            inner_payload = stored_doc.get("payload")
            if not isinstance(inner_payload, Mapping):
                errors.append("Remote evidence blob missing inner payload mapping.")
            else:
                hashable = {k: v for k, v in inner_payload.items() if k != "expected_sha256"}
                recomputed = canonical_json_sha256(hashable)
                if recomputed != row["result_hash"]:
                    errors.append(
                        f"Remote evidence content SHA-256 mismatch: stored={row['result_hash']} computed={recomputed}"
                    )
                if stored_doc.get("bundle_sha256") != row["result_hash"]:
                    errors.append("Remote evidence header bundle_sha256 mismatch.")
                if blob_row is not None and blob_row["bundle_sha256"] != row["result_hash"]:
                    errors.append("Cluster evidence blob digest mismatch against evidence_bundles.")
                if row["officiality"] == "OFFICIAL_SANDBOXED":
                    if stored_doc.get("officiality") != "OFFICIAL_SANDBOXED":
                        errors.append("Officiality mismatch in remote evidence blob.")
                    if inner_payload.get("execution_kind") != "REAL_GVISOR_CONTAINER" or inner_payload.get("referee_evaluated") is not True:
                        errors.append("Official remote evidence missing REAL_GVISOR_CONTAINER or referee_evaluated=true provenance.")
            if row["officiality"] != "OFFICIAL_SANDBOXED":
                warnings.append(f"Run is marked {row['officiality']}; cannot be promoted to official leaderboard.")
            return {
                "run_id": bundle_id,
                "run_dir": bdir_str,
                "passed": len(errors) == 0,
                "checked_files": 1,
                "errors": errors,
                "warnings": warnings,
                "officiality": row["officiality"],
                "gc2_officiality": row["officiality"],
                "championship": "automl",
            }
        bdir = Path(bdir_str)
        ver = verify_run_bundle(bdir)
        rep = ver.to_dict()
        manifest_path = bdir / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest_data = safe_json_loads(manifest_path.read_text(encoding="utf-8"))
                if manifest_data.get("result_hash") != row["result_hash"]:
                    rep["passed"] = False
                    rep["errors"].append(
                        f"Registered result_hash mismatch: db={row['result_hash']} disk={manifest_data.get('result_hash')}"
                    )
                if row["officiality"] == "OFFICIAL_SANDBOXED" and manifest_data.get("officiality") != "OFFICIAL_SANDBOXED":
                    rep["passed"] = False
                    rep["errors"].append(
                        f"Officiality mismatch: db={row['officiality']} disk={manifest_data.get('officiality')}"
                    )
            except Exception as exc:
                rep["passed"] = False
                rep["errors"].append(f"Failed manifest check: {exc}")
        rep["run_dir"] = bdir.name
        rep["gc2_officiality"] = row["officiality"]
        return rep

    def compute_leaderboards_and_statistics(
        self,
        *,
        include_demo: bool = True,
        campaign_id: str | None = None,
        bootstrap_reps: int = 2000,
    ) -> dict[str, Any]:
        """Compute all 8 GC2 leaderboards and Holm-Bonferroni statistics from stored terminal runs."""
        clauses = ["state IN ('COMPLETED', 'FAILED', 'CANCELLED')"]
        params: list[Any] = []
        if not include_demo:
            clauses.append("officiality = 'OFFICIAL_SANDBOXED'")
        if campaign_id:
            clauses.append("campaign_id = ?")
            params.append(campaign_id)
        else:
            camp_sql = (
                "SELECT campaign_id FROM campaigns"
                if include_demo
                else "SELECT campaign_id FROM campaigns WHERE officiality = 'OFFICIAL_SANDBOXED'"
            )
            with self._connect() as conn:
                camp_ids = [r["campaign_id"] for r in conn.execute(f"{camp_sql} ORDER BY created_utc DESC").fetchall()]
            if len(camp_ids) > 1:
                # Avoid silently mixing multiple campaigns in one DB; scope to latest campaign
                clauses.append("campaign_id = ?")
                params.append(camp_ids[0])
        where = f"WHERE {' AND '.join(clauses)}"
        with self._connect() as conn:
            rows = conn.execute(f"SELECT payload_json FROM runs {where}", params).fetchall()
            comp_rows = conn.execute("SELECT eligibility_status, entrant_id FROM competitors").fetchall()
            ds_stage_b = [
                r["dataset_id"]
                for r in conn.execute("SELECT dataset_id FROM datasets WHERE stage = 'stage_b_confirmatory' ORDER BY dataset_id").fetchall()
            ]
        eligible = [r["entrant_id"] for r in comp_rows if r["eligibility_status"] == "ELIGIBLE"]
        eff_eligible = eligible if len(comp_rows) > 0 else None
        if not rows:
            return {
                "officiality": DataOfficiality.OFFICIAL_SANDBOXED.value if not include_demo else DataOfficiality.DEMO_NON_OFFICIAL.value,
                "verdict": "INCOMPLETE",
                "reason": "No completed, failed, or cancelled terminal runs recorded yet.",
                "leaderboards": {},
                "pairwise_vs_leader": {},
            }

        stat_records: list[dict[str, Any]] = []
        officialities: set[str] = set()
        for r in rows:
            rec = safe_json_loads(r["payload_json"])
            officialities.add(str(rec.get("officiality", DataOfficiality.DEMO_NON_OFFICIAL.value)))
            st = str(rec["state"])
            stat_records.append(
                {
                    "entrant_id": rec["entrant_id"],
                    "dataset_id": rec["dataset_id"],
                    "stage": rec["stage"],
                    "task_type": rec["task_type"],
                    "primary_metric_name": rec.get("primary_metric_name"),
                    "split_kind": rec.get("split_kind", "iid"),
                    "seed": rec["seed"],
                    "status": "ok" if st == "COMPLETED" else ("cancelled" if st == "CANCELLED" else "failed"),
                    "failure_class": rec.get("error_class") or rec.get("failure_class"),
                    "score": rec.get("score"),
                    "skill_score": rec.get("skill_score"),
                    "baseline_score": rec.get("baseline_score"),
                    "n_classes": rec.get("n_classes"),
                    "train_time_s": rec.get("train_time_s", 0.0),
                    "budget_s": rec.get("budget_s", 60.0),
                    "peak_rss_mb": rec.get("peak_rss_mb", 0.0),
                    "leakage_audit_passed": rec.get("leakage_audit_passed", True),
                    "execution_kind": rec.get("execution_kind"),
                    "synthetic_demo_only": rec.get("synthetic_demo_only", False),
                }
            )
        expected_sb = ds_stage_b if len(ds_stage_b) >= 30 else None
        res = compute_gc2_leaderboards_and_verdict(
            stat_records,
            eligible_entrants=eff_eligible,
            expected_stage_b_datasets=expected_sb,
            bootstrap_reps=bootstrap_reps,
            seed=42,
        )
        res["officiality"] = (
            DataOfficiality.DEMO_NON_OFFICIAL.value
            if DataOfficiality.DEMO_NON_OFFICIAL.value in officialities
            else DataOfficiality.OFFICIAL_SANDBOXED.value
        )
        return res


def seed_demo_vertical_slice(
    *,
    db_path: Path,
    evidence_root: Path,
    registry_path: Path,
    campaign_yaml_path: Path,
    event_schema_path: Path | None = None,
    snapshot_output_path: Path | None = None,
) -> dict[str, Any]:
    """Populate a deterministic, clearly labeled DEMO — NON-OFFICIAL end-to-end slice."""
    import yaml

    if db_path.exists():
        db_path.unlink()
    store = ObservatoryStore(db_path)

    reg_data = json.loads(registry_path.read_text(encoding="utf-8"))
    camp_data = yaml.safe_load(campaign_yaml_path.read_text(encoding="utf-8"))
    ev_schema = json.loads(event_schema_path.read_text(encoding="utf-8")) if event_schema_path else None
    if ev_schema is not None:
        import jsonschema

        ev_validator = jsonschema.Draft202012Validator(ev_schema)
    else:
        ev_validator = None

    campaign_id = "demo_gc2_vertical_slice_001"
    t0 = datetime(2026, 12, 14, 10, 0, 0, tzinfo=timezone.utc)

    store.upsert_campaign(
        campaign_id=campaign_id,
        protocol_version=GC2_PROTOCOL_VERSION,
        officiality=DataOfficiality.DEMO_NON_OFFICIAL,
        status="DEMO_ACTIVE_OBSERVATION",
        max_budget=int(camp_data["budget_cap"]["max_total_executions"]),
        scheduled_budget=int(camp_data["budget_cap"]["scheduled_executions"]),
        contingency_reserve=int(camp_data["budget_cap"]["contingency_reserve"]),
        spec={
            "disclosure": "DEMO — NON-OFFICIAL synthetic development qualification slice",
            "budget_cap": camp_data["budget_cap"],
            "note": "Never enters official Global Championship II standings.",
        },
        created_utc=t0.isoformat(),
    )
    qual_map: dict[str, Any] = {}
    qual_path = registry_path.parent / "adapter_qualification_report.json"
    if qual_path.exists():
        qual_doc = safe_json_loads(qual_path.read_text(encoding="utf-8"))
        qual_map = {str(q["entrant_id"]): q for q in qual_doc.get("entrants", []) if q.get("entrant_id")}
    enriched_entrants = []
    for ent in reg_data["entrants"]:
        ecopy = dict(ent)
        q = qual_map.get(str(ecopy["entrant_id"]))
        if q:
            ecopy["qualification_checks"] = q.get("checks")
            ecopy["qualified"] = q.get("qualified")
        enriched_entrants.append(ecopy)
    store.upsert_competitors(enriched_entrants)

    staging_map: dict[str, Any] = {}
    ds_manifest_path = campaign_yaml_path.parent / "dataset_staging_manifest.json"
    if ds_manifest_path.exists():
        ds_manifest = safe_json_loads(ds_manifest_path.read_text(encoding="utf-8"))
        staging_map = {str(d["dataset_id"]): d for d in ds_manifest.get("datasets", []) if d.get("dataset_id")}

    all_datasets: list[dict[str, Any]] = []
    for stage_key in ("stage_a_screening", "stage_b_confirmatory"):
        for ds in camp_data["stages"][stage_key]["datasets"]:
            row = dict(ds)
            staged = staging_map.get(str(row["dataset_id"]))
            if staged:
                for k in ("content_sha256", "holdout_status", "split_meta", "split_sizes", "leakage_audit", "target_column", "version", "openml_data_id"):
                    if k in staged:
                        row[k] = staged[k]
            row["stage"] = stage_key
            cat = str(ds["category"])
            row["split_kind"] = (
                "temporal" if "temporal" in cat else ("grouped" if "grouped" in cat else ("shift" if "shift" in cat else "iid"))
            )
            all_datasets.append(row)
    store.upsert_datasets(all_datasets)

    # Use first 6 diverse Stage A datasets x 2 seeds across all 10 eligible entrants (120 runs)
    # + 8 Stage C robustness runs on 1 condition (80 runs total -> keeps demo lightweight & crisp)
    eligible_ids = [e["entrant_id"] for e in reg_data["entrants"] if e["eligibility_status"] == "ELIGIBLE"]
    demo_datasets = [
        all_datasets[0],   # binary roc_auc
        all_datasets[2],   # binary pr_auc
        all_datasets[5],   # multiclass neg_log_loss
        all_datasets[10],  # regression norm_rmse_skill
        all_datasets[20],  # temporal
        all_datasets[24],  # grouped
    ]
    base_skill = {
        "autogluon_tabular": 0.91,
        "flaml_automl": 0.87,
        "lightautoml": 0.88,
        "amde_v7_1_automl": 0.86,
        "mljar_supervised": 0.85,
        "h2o_automl_oss": 0.84,
        "bluecast_automl": 0.82,
        "fedot_automl": 0.80,
        "tpot2_automl": 0.78,
        "pycaret_core": 0.77,
    }
    base_time = {
        "autogluon_tabular": 42.0,
        "flaml_automl": 18.0,
        "lightautoml": 31.0,
        "amde_v7_1_automl": 24.0,
        "mljar_supervised": 35.0,
        "h2o_automl_oss": 48.0,
        "bluecast_automl": 27.0,
        "fedot_automl": 51.0,
        "tpot2_automl": 55.0,
        "pycaret_core": 29.0,
    }

    run_counter = 0
    tab_rows: list[dict[str, Any]] = []
    log_lines: list[str] = [f"[{t0.isoformat()}] DEMO — NON-OFFICIAL vertical slice execution log"]

    for ds_idx, ds in enumerate(demo_datasets):
        for seed in (101, 202):
            for ent_idx, eid in enumerate(eligible_ids):
                run_counter += 1
                run_id = f"demo_{ds['dataset_id']}_s{seed}_{eid}"
                ts = t0 + timedelta(seconds=run_counter * 7)

                # Leave 2 active RUNNING, 1 EVALUATING, 2 QUEUED, and 3 deterministic FAILED runs for UI realism
                if run_counter in (116, 117):
                    target_state = RunLifecycleState.RUNNING
                    stage_lbl = "RUNNING — internal progress not exposed by framework"
                    score = None
                    err_cls = None
                    err_sum = None
                elif run_counter == 118:
                    target_state = RunLifecycleState.EVALUATING
                    stage_lbl = "EVALUATING holdout predictions"
                    score = None
                    err_cls = None
                    err_sum = None
                elif run_counter in (119, 120):
                    target_state = RunLifecycleState.QUEUED
                    stage_lbl = "QUEUED awaiting container slot"
                    score = None
                    err_cls = None
                    err_sum = None
                elif (eid == "tpot2_automl" and ds_idx == 4 and seed == 202) or (eid == "pycaret_core" and ds_idx == 5 and seed == 101):
                    target_state = RunLifecycleState.FAILED
                    stage_lbl = "FAILED (TIMEOUT)"
                    score = None
                    err_cls = FailureClass.TIMEOUT.value
                    err_sum = "Simulated demo timeout at 60s tier ceiling."
                else:
                    target_state = RunLifecycleState.COMPLETED
                    stage_lbl = "COMPLETED"
                    jitter = ((ds_idx * 17 + ent_idx * 13 + seed) % 19 - 9) * 0.004
                    raw_s = min(0.99, max(0.35, base_skill[eid] + jitter - (0.04 if ds["split_kind"] != "iid" else 0.0)))
                    score = round(-0.45 * (1.0 - raw_s) if ds["primary_metric"] == "neg_log_loss" else raw_s, 6)
                    b_demo = 0.25 if ds["primary_metric"] == "pr_auc" else (1.1 if ds["primary_metric"] == "neg_log_loss" else None)
                    sk_info = compute_fixed_skill_score(
                        metric_name=ds["primary_metric"],
                        raw_value=score,
                        baseline_value=b_demo,
                        n_classes=3 if ds["task_type"] == "multiclass" else 2,
                        baseline_source="demo_fixed_reference",
                    )
                    err_cls = None
                    err_sum = None

                train_s = round(base_time[eid] + ((run_counter % 7) * 1.3), 2)
                worker_id = f"demo-worker-0{(run_counter % 4) + 1}"
                run_rec = {
                    "run_id": run_id,
                    "campaign_id": campaign_id,
                    "officiality": DataOfficiality.DEMO_NON_OFFICIAL.value,
                    "stage": "stage_a_screening",
                    "entrant_id": eid,
                    "dataset_id": ds["dataset_id"],
                    "task_type": ds["task_type"],
                    "primary_metric_name": ds["primary_metric"],
                    "split_kind": ds["split_kind"],
                    "seed": seed,
                    "attempt_number": 1,
                    "state": target_state.value,
                    "execution_stage_label": stage_lbl,
                    "worker_id": worker_id,
                    "score": score,
                    "skill_score": sk_info["skill_score"] if target_state == RunLifecycleState.COMPLETED else None,
                    "baseline_score": sk_info["baseline_score"] if target_state == RunLifecycleState.COMPLETED else None,
                    "train_time_s": train_s if target_state != RunLifecycleState.QUEUED else 0.0,
                    "budget_s": 60.0,
                    "peak_rss_mb": round(420.0 + (ent_idx * 45.0), 1),
                    "cpu_pct": 94.0 if target_state == RunLifecycleState.RUNNING else 0.0,
                    "gpu_pct": 0.0,
                    "vram_mb": 0.0,
                    "error_class": err_cls,
                    "error_summary": err_sum,
                    "leakage_audit_passed": True,
                    "updated_utc": ts.isoformat(),
                }
                store.upsert_run(run_rec)
                if target_state in (RunLifecycleState.COMPLETED, RunLifecycleState.FAILED):
                    tab_rows.append(
                        {
                            "run_id": run_id,
                            "entrant_id": eid,
                            "dataset_id": ds["dataset_id"],
                            "seed": seed,
                            "state": target_state.value,
                            "score": score if score is not None else "",
                            "train_time_s": train_s,
                        }
                    )
                    log_lines.append(f"[{ts.isoformat()}] {run_id} state={target_state.value} score={score}")

                # Emit lifecycle event conforming to observatory_event_schema.json
                ev_type_map = {
                    RunLifecycleState.QUEUED: "RUN_QUEUED",
                    RunLifecycleState.RUNNING: "FIT_STARTED",
                    RunLifecycleState.EVALUATING: "EVALUATION_STARTED",
                    RunLifecycleState.COMPLETED: "RUN_COMPLETED",
                    RunLifecycleState.FAILED: "RUN_FAILED",
                }
                ev = store.append_event(
                    {
                        "event_id": f"evt_{run_id}_{target_state.value}",
                        "timestamp_utc": ts.isoformat(),
                        "campaign_id": campaign_id,
                        "run_id": run_id,
                        "attempt_number": 1,
                        "officiality": DataOfficiality.DEMO_NON_OFFICIAL.value,
                        "stage": "stage_a_screening",
                        "entrant_id": eid,
                        "dataset_id": ds["dataset_id"],
                        "task_type": ds["task_type"],
                        "seed": seed,
                        "worker_id": worker_id,
                        "event_type": ev_type_map[target_state],
                        "state": target_state.value,
                        "execution_stage_label": stage_lbl,
                        "progress_measurable": False,
                        "progress_pct": None,
                        "telemetry": {
                            "cpu_pct": run_rec["cpu_pct"],
                            "ram_mb": run_rec["peak_rss_mb"],
                            "gpu_pct": 0.0,
                            "vram_mb": 0.0,
                            "elapsed_s": run_rec["train_time_s"],
                            "budget_s": 60.0,
                        },
                        "error_class": err_cls,
                        "error_summary": err_sum,
                    }
                )
                if ev_validator is not None:
                    ev_validator.validate(ev)

    # Also add 10 Stage C robustness demo runs (1 condition x 10 entrants) so Robustness board is populated
    rob_cond = camp_data["stages"]["stage_c_robustness"]["conditions"][0]["condition_id"]
    for ent_idx, eid in enumerate(eligible_ids):
        run_id = f"demo_stage_c_{rob_cond}_{eid}"
        ts = t0 + timedelta(seconds=900 + ent_idx * 5)
        score = round(max(0.4, base_skill[eid] - 0.08 - (ent_idx % 3) * 0.01), 6)
        store.upsert_run(
            {
                "run_id": run_id,
                "campaign_id": campaign_id,
                "officiality": DataOfficiality.DEMO_NON_OFFICIAL.value,
                "stage": "stage_c_robustness",
                "entrant_id": eid,
                "dataset_id": rob_cond,
                "task_type": "binary",
                "primary_metric_name": "roc_auc",
                "split_kind": "shift",
                "seed": 101,
                "attempt_number": 1,
                "state": RunLifecycleState.COMPLETED.value,
                "execution_stage_label": "COMPLETED",
                "worker_id": "demo-worker-01",
                "score": score,
                "skill_score": compute_fixed_skill_score(metric_name="roc_auc", raw_value=score)["skill_score"],
                "baseline_score": 0.5,
                "train_time_s": round(base_time[eid] * 0.9, 2),
                "budget_s": 60.0,
                "peak_rss_mb": 460.0,
                "cpu_pct": 0.0,
                "gpu_pct": 0.0,
                "vram_mb": 0.0,
                "error_class": None,
                "error_summary": None,
                "leakage_audit_passed": True,
                "updated_utc": ts.isoformat(),
            }
        )

    # Write a real immutable V2.1 evidence bundle (labeled SMOKE_NON_OFFICIAL) and register it
    bundle_id = "demo_gc2_vertical_slice_bundle"
    bundle_dir = evidence_root / bundle_id
    if bundle_dir.exists():
        import shutil

        shutil.rmtree(bundle_dir)
    stats_summary = store.compute_leaderboards_and_statistics(include_demo=True)
    bundle = write_immutable_run_bundle(
        output_root=evidence_root,
        run_id=bundle_id,
        manifest_payload={
            "protocol_version": GC2_PROTOCOL_VERSION,
            "championship": "automl",
            "campaign_id": campaign_id,
            "officiality_disclosure": "DEMO — NON-OFFICIAL",
            "seeds": [101, 202],
            "entrants": eligible_ids,
        },
        results_payload={
            "campaign_id": campaign_id,
            "officiality": DataOfficiality.DEMO_NON_OFFICIAL.value,
            "verdict": stats_summary["verdict"],
            "leaderboards": stats_summary["leaderboards"],
            "pairwise_vs_leader": stats_summary["pairwise_vs_leader"],
        },
        tabular_rows=tab_rows,
        hardware_payload={"mode": "DEMO_NON_OFFICIAL_DEVELOPMENT_SLICE", "cuda_used": False},
        log_lines=log_lines,
        officiality=RunOfficiality.SMOKE_NON_OFFICIAL,
    )
    manifest_loaded = safe_json_loads(bundle.manifest_json.read_text(encoding="utf-8"))
    ver_rep = store.register_evidence_bundle(
        bundle_id=bundle_id,
        campaign_id=campaign_id,
        officiality=DataOfficiality.DEMO_NON_OFFICIAL,
        bundle_dir=bundle.run_dir,
        result_hash=manifest_loaded["result_hash"],
        payload={
            "artifact_checksums": manifest_loaded["artifact_checksums"],
            "note": "DEMO — NON-OFFICIAL write-once SHA-256 bundle for vertical slice qualification.",
        },
    )
    chain = store.verify_event_chain()

    if snapshot_output_path is not None:
        snapshot_output_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot = scrub_secrets(
            {
                "officiality": DataOfficiality.DEMO_NON_OFFICIAL.value,
                "officiality_label": "DEMO — NON-OFFICIAL (Static Snapshot Fallback)",
                "overview": store.get_overview(include_demo=True),
                "leaderboards": stats_summary,
                "competitors": store.list_competitors(),
                "datasets": store.list_datasets(),
                "runs": store.list_runs(include_demo=True, limit=200, offset=0),
                "events": store.list_events(include_demo=True, since_seq=0, limit=200),
                "evidence": store.list_evidence_bundles(include_demo=True),
                "chain": chain,
            }
        )
        snapshot_output_path.write_text(safe_json_dumps(snapshot, indent=2) + "\n", encoding="utf-8")

    return scrub_secrets(
        {
            "campaign_id": campaign_id,
            "officiality": DataOfficiality.DEMO_NON_OFFICIAL.value,
            "runs_seeded": run_counter + len(eligible_ids),
            "events_verified": chain,
            "bundle_verification": ver_rep,
        }
    )
