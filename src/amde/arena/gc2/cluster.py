"""Federated compute cluster control plane, lease scheduler, and worker client for GC2."""

from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from ..artifacts.hashing import canonical_json_sha256, safe_json_dumps, safe_json_loads
from .adaptive import AdaptiveBenchmarkController
from .protocol import (
    MAX_CAMPAIGN_EXECUTIONS,
    CampaignStage,
    DataOfficiality,
    FailureClass,
    RunLifecycleState,
    get_tier_resource_policy,
)
from .store import ObservatoryStore, scrub_secrets


class ProviderAuthState(str, Enum):
    NOT_CONNECTED = "NOT_CONNECTED"
    AUTHENTICATED = "AUTHENTICATED"
    AUTH_EXPIRED = "AUTH_EXPIRED"


class RuntimeQualificationState(str, Enum):
    UNQUALIFIED = "UNQUALIFIED"
    RUNC_TIER1_ONLY = "RUNC_TIER1_ONLY"
    NON_DOCKER_BATCH = "NON_DOCKER_BATCH"
    QUALIFIED_GVISOR_SANDBOXED = "QUALIFIED_GVISOR_SANDBOXED"


class OfficialExecutionAuth(str, Enum):
    DENIED = "DENIED"
    NON_OFFICIAL_ONLY = "NON_OFFICIAL_ONLY"
    OFFICIAL_AUTHORIZED = "OFFICIAL_AUTHORIZED"


class ClusterTaskState(str, Enum):
    QUEUED = "QUEUED"
    LEASED = "LEASED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class DuplicateSubmissionError(RuntimeError):
    """Raised when a conflicting or duplicate task submission violates idempotency."""


class BudgetExhaustedError(RuntimeError):
    """Raised when the global 1,367-execution campaign cap is reached."""


class WorkerAuthorizationError(PermissionError):
    """Raised when an unqualified or unauthorized worker attempts to lease official tasks."""


def _utc_now_dt() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(dt: datetime | None = None) -> str:
    return (dt or _utc_now_dt()).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(ts: str) -> datetime:
    s = str(ts).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return datetime.fromisoformat(s).astimezone(timezone.utc)


def compute_adaptive_concurrency(
    *,
    vcpu_count: int,
    available_ram_gb: float,
    tier: str = "medium",
    recent_oom_rate: float = 0.0,
) -> int:
    """Compute safe concurrent worker slot count respecting frozen 4-vCPU / 4-8GiB parity."""
    pol = get_tier_resource_policy(tier)
    slot_cpus = max(1, int(pol["cpus"]))
    mem_str = str(pol["memory"]).lower().strip()
    slot_ram_gb = float(mem_str[:-1]) if mem_str.endswith("g") else 8.0

    by_cpu = max(1, int(vcpu_count) // slot_cpus)
    by_ram = max(1, int(float(available_ram_gb) // slot_ram_gb))
    slots = max(1, min(by_cpu, by_ram))
    if recent_oom_rate >= 0.15 and slots > 1:
        slots = max(1, slots // 2)
    return slots


def compute_deterministic_shard(campaign_id: str, stage: str, dataset_id: str, seed: int, num_shards: int) -> int:
    """Assign deterministic fairness-invariant shard index for a task."""
    n = max(1, int(num_shards))
    digest = hashlib.sha256(f"{campaign_id}:{stage}:{dataset_id}:{int(seed)}".encode()).hexdigest()
    return int(digest[:8], 16) % n


def build_task_id(campaign_id: str, stage: str, entrant_id: str, dataset_id: str, seed: int) -> str:
    return f"tsk_{campaign_id}_{stage}_{entrant_id}_{dataset_id}_s{int(seed)}"


@dataclass(frozen=True)
class WorkerCapabilities:
    worker_id: str
    provider: str
    auth_state: ProviderAuthState
    runtime_qualification: RuntimeQualificationState
    official_auth: OfficialExecutionAuth
    vcpu_count: int
    available_ram_gb: float


class ClusterTaskRegistry:
    """Central SQLite WAL task registry, lease engine, budget enforcer, and event coordinator."""

    def __init__(self, store_or_db: ObservatoryStore | Path | str) -> None:
        self.store = store_or_db if isinstance(store_or_db, ObservatoryStore) else ObservatoryStore(store_or_db)
        self._init_cluster_schema()

    def _init_cluster_schema(self) -> None:
        with self.store._connect() as conn:
            conn.executescript(
                """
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
                    approved_image_digest TEXT,
                    worker_id TEXT,
                    lease_id TEXT,
                    lease_expires_utc TEXT,
                    bundle_sha256 TEXT,
                    created_utc TEXT NOT NULL,
                    updated_utc TEXT NOT NULL,
                    UNIQUE(campaign_id, stage, entrant_id, dataset_id, seed)
                );
                CREATE INDEX IF NOT EXISTS idx_cluster_tasks_lease
                    ON cluster_tasks (campaign_id, state, shard_id, order_index);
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
                CREATE TABLE IF NOT EXISTS cluster_prediction_artifacts (
                    task_id TEXT PRIMARY KEY,
                    campaign_id TEXT NOT NULL,
                    officiality TEXT NOT NULL,
                    attempt_number INTEGER NOT NULL,
                    worker_id TEXT NOT NULL,
                    lease_id TEXT NOT NULL,
                    prediction_artifact_sha256 TEXT NOT NULL,
                    artifact_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                );
                """
            )
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(cluster_tasks)").fetchall()}
            if "approved_image_digest" not in cols:
                conn.execute("ALTER TABLE cluster_tasks ADD COLUMN approved_image_digest TEXT")

    def register_worker(
        self,
        *,
        worker_id: str,
        provider: str,
        auth_state: ProviderAuthState | str,
        runtime_qualification: RuntimeQualificationState | str,
        official_auth: OfficialExecutionAuth | str,
        vcpu_count: int = 4,
        available_ram_gb: float = 8.0,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        auth_val = ProviderAuthState(auth_state).value
        qual_val = RuntimeQualificationState(runtime_qualification).value
        off_val = OfficialExecutionAuth(official_auth).value
        if off_val == OfficialExecutionAuth.OFFICIAL_AUTHORIZED.value and (
            auth_val != ProviderAuthState.AUTHENTICATED.value
            or qual_val != RuntimeQualificationState.QUALIFIED_GVISOR_SANDBOXED.value
        ):
            raise WorkerAuthorizationError(
                "OFFICIAL_AUTHORIZED requires AUTHENTICATED provider and QUALIFIED_GVISOR_SANDBOXED runtime."
            )
        max_conc = compute_adaptive_concurrency(vcpu_count=vcpu_count, available_ram_gb=available_ram_gb)
        now = _utc_iso()
        clean_meta = scrub_secrets(dict(metadata or {}))
        with self.store._connect(immediate=True) as conn:
            existing_w = conn.execute(
                "SELECT provider, auth_state, runtime_qualification, official_auth FROM cluster_workers WHERE worker_id = ?",
                (worker_id,),
            ).fetchone()
            if existing_w is not None and (
                str(existing_w["provider"]) != provider
                or str(existing_w["auth_state"]) != auth_val
                or str(existing_w["runtime_qualification"]) != qual_val
                or str(existing_w["official_auth"]) != off_val
            ):
                raise WorkerAuthorizationError(
                    f"Cannot overwrite existing worker {worker_id!r} with conflicting identity/qualification "
                    f"(stored={existing_w['provider']}/{existing_w['runtime_qualification']}/{existing_w['official_auth']})."
                )
            conn.execute(
                """
                INSERT INTO cluster_workers (
                    worker_id, provider, auth_state, runtime_qualification, official_auth,
                    vcpu_count, available_ram_gb, max_concurrency, status, last_heartbeat_utc, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ONLINE', ?, ?)
                ON CONFLICT(worker_id) DO UPDATE SET
                    provider=excluded.provider,
                    auth_state=excluded.auth_state,
                    runtime_qualification=excluded.runtime_qualification,
                    official_auth=excluded.official_auth,
                    vcpu_count=excluded.vcpu_count,
                    available_ram_gb=excluded.available_ram_gb,
                    max_concurrency=excluded.max_concurrency,
                    status='ONLINE',
                    last_heartbeat_utc=excluded.last_heartbeat_utc,
                    metadata_json=excluded.metadata_json
                """,
                (
                    worker_id,
                    provider,
                    auth_val,
                    qual_val,
                    off_val,
                    int(vcpu_count),
                    float(available_ram_gb),
                    int(max_conc),
                    now,
                    safe_json_dumps(clean_meta, indent=None),
                ),
            )
        return {
            "worker_id": worker_id,
            "provider": provider,
            "auth_state": auth_val,
            "runtime_qualification": qual_val,
            "official_auth": off_val,
            "max_concurrency": max_conc,
            "last_heartbeat_utc": now,
        }

    def enqueue_stage_tasks(
        self,
        *,
        campaign_id: str,
        officiality: DataOfficiality | str,
        stage: CampaignStage | str,
        datasets: Sequence[Mapping[str, Any]],
        seeds: Sequence[int],
        entrants: Sequence[Mapping[str, Any]],
        num_shards: int = 4,
        max_total_executions: int = MAX_CAMPAIGN_EXECUTIONS,
        scheduled_cap: int = 1350,
        contingency_reserve: int = 17,
        spec: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        off_val = DataOfficiality(officiality).value
        st = CampaignStage(stage)
        digest_re = re.compile(r"^sha256:[0-9a-f]{64}$")
        entrant_digests: dict[str, str | None] = {}
        for ent in entrants:
            eid = str(ent["entrant_id"])
            raw_digest = ent.get("approved_image_digest") or ent.get("image_digest")
            if raw_digest is None and str(ent.get("container_image_spec") or "").startswith("sha256:"):
                raw_digest = ent.get("container_image_spec")
            norm_digest = str(raw_digest).strip().lower() if raw_digest is not None else None
            if off_val == DataOfficiality.OFFICIAL_SANDBOXED.value:
                if not norm_digest or not digest_re.match(norm_digest):
                    raise ValueError(
                        f"OFFICIAL_SANDBOXED enqueue requires canonical sha256:<64 hex> approved_image_digest for entrant {eid!r}."
                    )
            elif norm_digest is not None and not digest_re.match(norm_digest):
                raise ValueError(f"Invalid approved_image_digest format for entrant {eid!r}: {norm_digest!r}")
            entrant_digests[eid] = norm_digest

        with self.store._connect(immediate=True) as conn:
            existing_camp = conn.execute(
                "SELECT officiality FROM campaigns WHERE campaign_id = ?",
                (campaign_id,),
            ).fetchone()
            if existing_camp is not None and str(existing_camp["officiality"]) != off_val:
                raise ValueError(
                    f"Campaign {campaign_id!r} already registered as {existing_camp['officiality']}; cannot enqueue {off_val}."
                )

        ctrl = AdaptiveBenchmarkController(campaign_id=campaign_id)
        schedule = ctrl.plan_stage_schedule(stage=st, datasets=datasets, seeds=seeds, entrants=entrants)
        AdaptiveBenchmarkController.verify_fairness_invariants(schedule)

        ds_map = {str(d["dataset_id"]): d for d in datasets}
        now = _utc_iso()
        self.store.upsert_campaign(
            campaign_id=campaign_id,
            protocol_version="2.0.0",
            officiality=off_val,
            status="OPEN",
            max_budget=max_total_executions,
            scheduled_budget=scheduled_cap,
            contingency_reserve=contingency_reserve,
            spec=dict(spec or {"officiality": off_val, "num_shards": num_shards}),
            created_utc=now,
        )

        inserted = 0
        with self.store._connect(immediate=True) as conn:
            cur_total = int(
                conn.execute("SELECT COUNT(*) AS c FROM cluster_tasks WHERE campaign_id = ?", (campaign_id,)).fetchone()["c"]
            )
            if cur_total + len(schedule) > scheduled_cap:
                raise BudgetExhaustedError(
                    f"Enqueueing {len(schedule)} tasks would exceed scheduled_cap={scheduled_cap} (existing={cur_total})."
                )
            for job in schedule:
                ds_meta = ds_map.get(job.dataset_id, {})
                task_id = build_task_id(campaign_id, job.stage, job.entrant_id, job.dataset_id, job.seed)
                shard_id = compute_deterministic_shard(campaign_id, job.stage, job.dataset_id, job.seed, num_shards)
                cat = str(ds_meta.get("category", job.category))
                split_kind = str(
                    ds_meta.get(
                        "split_kind",
                        "temporal" if "temporal" in cat else ("grouped" if "grouped" in cat else ("shift" if "shift" in cat else "iid")),
                    )
                )
                cur = conn.execute(
                    """
                    INSERT INTO cluster_tasks (
                        task_id, campaign_id, officiality, stage, entrant_id, dataset_id,
                        task_type, category, primary_metric, split_kind, tier, budget_s,
                        seed, shard_id, order_index, state, attempt_number, approved_image_digest,
                        created_utc, updated_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'QUEUED', 1, ?, ?, ?)
                    ON CONFLICT(task_id) DO NOTHING
                    """,
                    (
                        task_id,
                        campaign_id,
                        off_val,
                        job.stage,
                        job.entrant_id,
                        job.dataset_id,
                        job.task_type,
                        cat,
                        str(ds_meta.get("primary_metric", "roc_auc")),
                        split_kind,
                        job.tier,
                        float(job.budget_s),
                        int(job.seed),
                        int(shard_id),
                        int(job.order_index),
                        entrant_digests.get(job.entrant_id),
                        now,
                        now,
                    ),
                )
                inserted += int(cur.rowcount or 0)
        return {
            "campaign_id": campaign_id,
            "officiality": off_val,
            "stage": st.value,
            "scheduled": len(schedule),
            "inserted": inserted,
            "num_shards": num_shards,
        }

    def _campaign_budget_counts(self, conn: sqlite3.Connection, campaign_id: str) -> tuple[int, int, int, int]:
        camp = conn.execute(
            "SELECT max_budget, scheduled_budget, contingency_reserve FROM campaigns WHERE campaign_id = ?",
            (campaign_id,),
        ).fetchone()
        max_b = int(camp["max_budget"]) if camp else MAX_CAMPAIGN_EXECUTIONS
        cont_res = int(camp["contingency_reserve"]) if camp else 17
        run_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM runs WHERE campaign_id = ?", (campaign_id,)).fetchone()["c"])
        cont_cnt = int(
            conn.execute(
                "SELECT COUNT(*) AS c FROM runs WHERE campaign_id = ? AND attempt_number > 1",
                (campaign_id,),
            ).fetchone()["c"]
        )
        return run_cnt, cont_cnt, max_b, cont_res

    def lease_next_task(
        self,
        *,
        worker_id: str,
        campaign_id: str | None = None,
        officiality: DataOfficiality | str | None = None,
        shard_id: int | None = None,
        entrant_filter: Sequence[str] | None = None,
        lease_ttl_s: float = 480.0,
    ) -> dict[str, Any] | None:
        now_dt = _utc_now_dt()
        now = _utc_iso(now_dt)
        expires = _utc_iso(now_dt + timedelta(seconds=max(30.0, float(lease_ttl_s))))

        with self.store._connect(immediate=True) as conn:
            worker = conn.execute("SELECT * FROM cluster_workers WHERE worker_id = ?", (worker_id,)).fetchone()
            if worker is None:
                raise WorkerAuthorizationError(f"Unregistered worker {worker_id!r}.")
            if str(worker["auth_state"]) != ProviderAuthState.AUTHENTICATED.value:
                raise WorkerAuthorizationError(f"Worker {worker_id!r} auth_state={worker['auth_state']} is not AUTHENTICATED.")

            active_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM cluster_tasks WHERE worker_id = ? AND state IN ('LEASED', 'RUNNING')",
                    (worker_id,),
                ).fetchone()["c"]
            )
            if active_cnt >= int(worker["max_concurrency"]):
                return None

            can_official = (
                str(worker["runtime_qualification"]) == RuntimeQualificationState.QUALIFIED_GVISOR_SANDBOXED.value
                and str(worker["official_auth"]) == OfficialExecutionAuth.OFFICIAL_AUTHORIZED.value
            )
            if officiality == DataOfficiality.OFFICIAL_SANDBOXED.value and not can_official:
                raise WorkerAuthorizationError(
                    f"Worker {worker_id!r} ({worker['runtime_qualification']} / {worker['official_auth']}) "
                    "is NOT authorized for OFFICIAL_SANDBOXED tasks."
                )
            if campaign_id and not can_official:
                cmp_row = conn.execute("SELECT officiality FROM campaigns WHERE campaign_id = ?", (campaign_id,)).fetchone()
                if cmp_row is not None and str(cmp_row["officiality"]) == DataOfficiality.OFFICIAL_SANDBOXED.value:
                    raise WorkerAuthorizationError(
                        f"Worker {worker_id!r} ({worker['runtime_qualification']} / {worker['official_auth']}) "
                        f"is NOT authorized for OFFICIAL_SANDBOXED campaign {campaign_id!r}."
                    )

            clauses = ["state = 'QUEUED'"]
            params: list[Any] = []
            if campaign_id:
                clauses.append("campaign_id = ?")
                params.append(campaign_id)
            if officiality:
                clauses.append("officiality = ?")
                params.append(DataOfficiality(officiality).value)
            elif not can_official:
                clauses.append("officiality = ?")
                params.append(DataOfficiality.DEMO_NON_OFFICIAL.value)
            if shard_id is not None:
                clauses.append("shard_id = ?")
                params.append(int(shard_id))
            if entrant_filter:
                placeholders = ",".join("?" for _ in entrant_filter)
                clauses.append(f"entrant_id IN ({placeholders})")
                params.extend(str(e) for e in entrant_filter)

            row = conn.execute(
                f"SELECT * FROM cluster_tasks WHERE {' AND '.join(clauses)} ORDER BY order_index ASC, task_id ASC LIMIT 1",
                params,
            ).fetchone()
            if row is None:
                return None

            cid = str(row["campaign_id"])
            total_used, cont_used, max_b, cont_res = self._campaign_budget_counts(conn, cid)
            if total_used + 1 > max_b:
                raise BudgetExhaustedError(f"Global budget cap {max_b} reached for campaign {cid!r}.")
            if int(row["is_contingency_retry"]) and cont_used + 1 > cont_res:
                raise BudgetExhaustedError(f"Contingency reserve {cont_res} exhausted for campaign {cid!r}.")

            lease_id = f"lease_{uuid.uuid4().hex[:16]}"
            upd = conn.execute(
                """
                UPDATE cluster_tasks
                SET state = 'LEASED', worker_id = ?, lease_id = ?, lease_expires_utc = ?, updated_utc = ?
                WHERE task_id = ? AND state = 'QUEUED'
                """,
                (worker_id, lease_id, expires, now, row["task_id"]),
            )
            if int(upd.rowcount or 0) != 1:
                return None

            attempt_no = int(row["attempt_number"])
            run_id = f"{cid}_{row['stage']}_{row['entrant_id']}_{row['dataset_id']}_s{int(row['seed'])}_a{attempt_no}"
            run_rec = {
                "run_id": run_id,
                "campaign_id": cid,
                "officiality": row["officiality"],
                "stage": row["stage"],
                "entrant_id": row["entrant_id"],
                "dataset_id": row["dataset_id"],
                "task_type": row["task_type"],
                "primary_metric_name": row["primary_metric"],
                "split_kind": row["split_kind"],
                "seed": int(row["seed"]),
                "attempt_number": attempt_no,
                "is_contingency_retry": bool(row["is_contingency_retry"]),
                "state": RunLifecycleState.QUEUED.value,
                "execution_stage_label": f"LEASED ({worker_id})",
                "worker_id": worker_id,
                "budget_s": float(row["budget_s"]),
                "updated_utc": now,
            }
            self.store._upsert_run_with_conn(conn, run_rec)
            self.store._append_event_with_conn(
                conn,
                {
                    "event_id": f"{run_id}_LEASE_{lease_id[-8:]}",
                    "timestamp_utc": now,
                    "campaign_id": cid,
                    "run_id": run_id,
                    "attempt_number": attempt_no,
                    "officiality": row["officiality"],
                    "stage": row["stage"],
                    "entrant_id": row["entrant_id"],
                    "dataset_id": row["dataset_id"],
                    "task_type": row["task_type"],
                    "seed": int(row["seed"]),
                    "worker_id": worker_id,
                    "event_type": "RUN_QUEUED",
                    "state": RunLifecycleState.QUEUED.value,
                    "execution_stage_label": f"Leased by {worker['provider']} ({worker_id})",
                    "progress_measurable": False,
                    "progress_pct": None,
                    "telemetry": {
                        "cpu_pct": 0.0,
                        "ram_mb": 0.0,
                        "gpu_pct": 0.0,
                        "vram_mb": 0.0,
                        "elapsed_s": 0.0,
                        "budget_s": float(row["budget_s"]),
                    },
                },
            )
            return {
                "task_id": row["task_id"],
                "lease_id": lease_id,
                "lease_expires_utc": expires,
                "run_id": run_id,
                "campaign_id": cid,
                "officiality": row["officiality"],
                "stage": row["stage"],
                "entrant_id": row["entrant_id"],
                "dataset_id": row["dataset_id"],
                "task_type": row["task_type"],
                "category": row["category"],
                "primary_metric": row["primary_metric"],
                "split_kind": row["split_kind"],
                "tier": row["tier"],
                "budget_s": float(row["budget_s"]),
                "seed": int(row["seed"]),
                "shard_id": int(row["shard_id"]),
                "attempt_number": attempt_no,
                "approved_image_digest": row["approved_image_digest"],
            }

    def heartbeat_worker(
        self,
        *,
        worker_id: str,
        active_leases: Sequence[Mapping[str, Any]] = (),
        active_task_ids: Sequence[str] = (),
        campaign_id: str | None = None,
        lease_extend_s: float = 180.0,
        available_ram_gb: float | None = None,
        recent_oom_rate: float = 0.0,
        state: str = "RUNNING",
    ) -> dict[str, Any]:
        del campaign_id  # validated by lease ownership per row
        now_dt = _utc_now_dt()
        now = _utc_iso(now_dt)
        expires = _utc_iso(now_dt + timedelta(seconds=max(30.0, float(lease_extend_s))))
        with self.store._connect(immediate=True) as conn:
            worker = conn.execute("SELECT * FROM cluster_workers WHERE worker_id = ?", (worker_id,)).fetchone()
            if worker is None:
                raise WorkerAuthorizationError(f"Unregistered worker {worker_id!r}.")
            eff_ram = float(available_ram_gb) if available_ram_gb is not None else float(worker["available_ram_gb"])
            new_conc = compute_adaptive_concurrency(
                vcpu_count=int(worker["vcpu_count"]),
                available_ram_gb=eff_ram,
                recent_oom_rate=float(recent_oom_rate),
            )
            conn.execute(
                """
                UPDATE cluster_workers
                SET last_heartbeat_utc = ?, available_ram_gb = ?, max_concurrency = ?, status = 'ONLINE'
                WHERE worker_id = ?
                """,
                (now, eff_ram, new_conc, worker_id),
            )
            extended = 0
            target_state = "RUNNING" if state == "RUNNING" else "LEASED"
            if active_leases:
                for item in active_leases:
                    tid = str(item.get("task_id") or "")
                    lid = str(item.get("lease_id") or "")
                    att = int(item.get("attempt_number") or 0)
                    if not tid or not lid or att <= 0:
                        continue
                    upd = conn.execute(
                        """
                        UPDATE cluster_tasks
                        SET state = ?, lease_expires_utc = ?, updated_utc = ?
                        WHERE task_id = ? AND worker_id = ? AND lease_id = ? AND attempt_number = ?
                          AND state IN ('LEASED', 'RUNNING')
                          AND (lease_expires_utc IS NULL OR lease_expires_utc >= ?)
                        """,
                        (target_state, expires, now, tid, worker_id, lid, att, now),
                    )
                    extended += int(upd.rowcount or 0)
            else:
                for tid in active_task_ids:
                    upd = conn.execute(
                        """
                        UPDATE cluster_tasks
                        SET state = ?, lease_expires_utc = ?, updated_utc = ?
                        WHERE task_id = ? AND worker_id = ?
                          AND state IN ('LEASED', 'RUNNING')
                          AND (lease_expires_utc IS NULL OR lease_expires_utc >= ?)
                        """,
                        (target_state, expires, now, tid, worker_id, now),
                    )
                    extended += int(upd.rowcount or 0)
        return {
            "worker_id": worker_id,
            "last_heartbeat_utc": now,
            "max_concurrency": new_conc,
            "extended_leases": extended,
        }

    def reap_expired_leases(self, *, now_utc: str | None = None, allow_contingency_retry: bool = True) -> dict[str, Any]:
        now_dt = _parse_iso(now_utc) if now_utc else _utc_now_dt()
        now = _utc_iso(now_dt)
        reaped: list[dict[str, Any]] = []
        with self.store._connect(immediate=True) as conn:
            rows = conn.execute(
                "SELECT * FROM cluster_tasks WHERE state IN ('LEASED', 'RUNNING') AND lease_expires_utc IS NOT NULL AND lease_expires_utc < ?",
                (now,),
            ).fetchall()
            reserved_by_camp: dict[str, int] = {}
            for row in rows:
                cid = str(row["campaign_id"])
                attempt_no = int(row["attempt_number"])
                lease_id = str(row["lease_id"] or "")
                run_id = f"{cid}_{row['stage']}_{row['entrant_id']}_{row['dataset_id']}_s{int(row['seed'])}_a{attempt_no}"
                fc = FailureClass.HARDWARE_INTERRUPT.value

                total_used, cont_used, max_b, cont_res = self._campaign_budget_counts(conn, cid)
                if cid not in reserved_by_camp:
                    task_cont = int(
                        conn.execute(
                            "SELECT COUNT(*) AS c FROM cluster_tasks WHERE campaign_id = ? AND (attempt_number > 1 OR is_contingency_retry = 1)",
                            (cid,),
                        ).fetchone()["c"]
                    )
                    reserved_by_camp[cid] = max(cont_used, task_cont)
                eff_cont_used = reserved_by_camp[cid]
                can_retry = (
                    allow_contingency_retry
                    and attempt_no == 1
                    and (total_used + 1 <= max_b)
                    and (eff_cont_used + 1 <= cont_res)
                )
                if can_retry:
                    upd = conn.execute(
                        """
                        UPDATE cluster_tasks
                        SET state = 'QUEUED', attempt_number = ?, is_contingency_retry = 1, retry_reason = ?,
                            worker_id = NULL, lease_id = NULL, lease_expires_utc = NULL, updated_utc = ?
                        WHERE task_id = ? AND state IN ('LEASED', 'RUNNING') AND COALESCE(lease_id, '') = ?
                        """,
                        (attempt_no + 1, fc, now, row["task_id"], lease_id),
                    )
                    if int(upd.rowcount or 0) != 1:
                        continue
                    reserved_by_camp[cid] = eff_cont_used + 1
                    action = "REQUEUED_CONTINGENCY"
                else:
                    upd = conn.execute(
                        """
                        UPDATE cluster_tasks
                        SET state = 'FAILED', worker_id = NULL, lease_id = NULL, lease_expires_utc = NULL, updated_utc = ?
                        WHERE task_id = ? AND state IN ('LEASED', 'RUNNING') AND COALESCE(lease_id, '') = ?
                        """,
                        (now, row["task_id"], lease_id),
                    )
                    if int(upd.rowcount or 0) != 1:
                        continue
                    action = "TERMINAL_FAILED"

                existing_run = conn.execute("SELECT payload_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
                if existing_run is not None:
                    rec = safe_json_loads(existing_run["payload_json"])
                    if rec.get("state") not in ("COMPLETED", "FAILED", "CANCELLED"):
                        rec.update(
                            {
                                "state": RunLifecycleState.FAILED.value,
                                "execution_stage_label": "FAILED (LEASE_EXPIRED)",
                                "error_class": fc,
                                "error_summary": f"Worker lease expired at {row['lease_expires_utc']}.",
                                "updated_utc": now,
                            }
                        )
                        self.store._upsert_run_with_conn(conn, rec)
                        self.store._append_event_with_conn(
                            conn,
                            {
                                "event_id": f"{run_id}_LEASE_EXPIRED_{attempt_no}",
                                "timestamp_utc": now,
                                "campaign_id": cid,
                                "run_id": run_id,
                                "attempt_number": attempt_no,
                                "officiality": row["officiality"],
                                "stage": row["stage"],
                                "entrant_id": row["entrant_id"],
                                "dataset_id": row["dataset_id"],
                                "task_type": row["task_type"],
                                "seed": int(row["seed"]),
                                "worker_id": str(row["worker_id"] or "lease-reaper"),
                                "event_type": "RUN_FAILED",
                                "state": RunLifecycleState.FAILED.value,
                                "execution_stage_label": "FAILED (LEASE_EXPIRED)",
                                "progress_measurable": False,
                                "progress_pct": None,
                                "telemetry": {
                                    "cpu_pct": 0.0,
                                    "ram_mb": 0.0,
                                    "gpu_pct": 0.0,
                                    "vram_mb": 0.0,
                                    "elapsed_s": 0.0,
                                    "budget_s": float(row["budget_s"]),
                                },
                                "error_class": fc,
                                "error_summary": f"Worker lease expired at {row['lease_expires_utc']}.",
                            },
                        )
                reaped.append({"task_id": row["task_id"], "run_id": run_id, "action": action})
        return {"reaped_count": len(reaped), "reaped": reaped}

    def submit_worker_prediction_artifact(
        self,
        *,
        task_id: str,
        worker_id: str,
        lease_id: str,
        attempt_number: int,
        artifact: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Stage a worker-produced prediction artifact for trusted referee scoring (never accepts worker scores)."""
        from .runner import compute_prediction_artifact_sha256

        art = scrub_secrets(dict(artifact))
        exec_kind = str(art.get("execution_kind") or "")
        art_sha = str(art.get("prediction_artifact_sha256") or "").lower()
        if len(art_sha) != 64:
            raise ValueError("prediction_artifact_sha256 must be a valid 64-char SHA-256 hex digest.")
        expected_sha = compute_prediction_artifact_sha256(art)
        if art_sha != expected_sha:
            raise ValueError(f"Prediction artifact SHA-256 mismatch: expected={expected_sha}, got={art_sha}")

        now_dt = _utc_now_dt()
        now = _utc_iso(now_dt)
        with self.store._connect(immediate=True) as conn:
            row = conn.execute("SELECT * FROM cluster_tasks WHERE task_id = ?", (task_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown task_id {task_id!r}")
            if str(row["state"]) not in ("LEASED", "RUNNING"):
                raise DuplicateSubmissionError(f"Task {task_id!r} in state {row['state']!r} cannot accept prediction artifact.")
            if str(row["worker_id"] or "") != worker_id or str(row["lease_id"] or "") != lease_id:
                raise DuplicateSubmissionError(f"Stale or mismatched lease for task {task_id!r}.")
            if int(row["attempt_number"]) != int(attempt_number):
                raise DuplicateSubmissionError(f"Attempt mismatch for task {task_id!r}.")
            if row["lease_expires_utc"] and _parse_iso(str(row["lease_expires_utc"])) < now_dt:
                raise DuplicateSubmissionError(f"Expired lease for task {task_id!r} at {row['lease_expires_utc']}.")
            if str(row["officiality"]) == DataOfficiality.OFFICIAL_SANDBOXED.value:
                if exec_kind == "SYNTHETIC_CONNECTIVITY_PING" or art.get("synthetic_demo_only"):
                    raise WorkerAuthorizationError("Refusing synthetic telemetry on OFFICIAL_SANDBOXED task.")
                if exec_kind != "REAL_GVISOR_CONTAINER" or str(art.get("docker_runtime") or "") != "runsc":
                    raise WorkerAuthorizationError("OFFICIAL_SANDBOXED prediction artifact requires REAL_GVISOR_CONTAINER + runsc.")
                if row["approved_image_digest"] and str(art.get("image_digest") or "").lower() != str(row["approved_image_digest"]).lower():
                    raise WorkerAuthorizationError(
                        f"Artifact image_digest mismatch: expected={row['approved_image_digest']}, got={art.get('image_digest')!r}"
                    )

            upd = conn.execute(
                """
                UPDATE cluster_tasks
                SET state = 'EVALUATING', updated_utc = ?
                WHERE task_id = ? AND state IN ('LEASED', 'RUNNING') AND lease_id = ? AND attempt_number = ?
                """,
                (now, task_id, lease_id, int(attempt_number)),
            )
            if int(upd.rowcount or 0) != 1:
                raise DuplicateSubmissionError(f"Concurrent state transition blocked artifact submission for {task_id!r}.")

            cid = str(row["campaign_id"])
            run_id = f"{cid}_{row['stage']}_{row['entrant_id']}_{row['dataset_id']}_s{int(row['seed'])}_a{int(attempt_number)}"
            conn.execute(
                """
                INSERT INTO cluster_prediction_artifacts (
                    task_id, campaign_id, officiality, attempt_number, worker_id, lease_id,
                    prediction_artifact_sha256, artifact_json, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    attempt_number=excluded.attempt_number,
                    worker_id=excluded.worker_id,
                    lease_id=excluded.lease_id,
                    prediction_artifact_sha256=excluded.prediction_artifact_sha256,
                    artifact_json=excluded.artifact_json,
                    created_utc=excluded.created_utc
                """,
                (task_id, cid, row["officiality"], int(attempt_number), worker_id, lease_id, art_sha, safe_json_dumps(art, indent=None), now),
            )
            base_run = {
                "run_id": run_id,
                "campaign_id": cid,
                "officiality": row["officiality"],
                "stage": row["stage"],
                "entrant_id": row["entrant_id"],
                "dataset_id": row["dataset_id"],
                "task_type": row["task_type"],
                "primary_metric_name": row["primary_metric"],
                "split_kind": row["split_kind"],
                "seed": int(row["seed"]),
                "attempt_number": int(attempt_number),
                "is_contingency_retry": bool(row["is_contingency_retry"]),
                "worker_id": worker_id,
                "budget_s": float(row["budget_s"]),
                "updated_utc": now,
            }
            cur_row = conn.execute("SELECT state FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            cur_st = str(cur_row["state"]) if cur_row else RunLifecycleState.QUEUED.value
            chain = [
                RunLifecycleState.QUEUED.value,
                RunLifecycleState.INITIALIZING.value,
                RunLifecycleState.RUNNING.value,
                RunLifecycleState.EVALUATING.value,
            ]
            if cur_st in chain:
                for inter_st in chain[chain.index(cur_st) + 1 :]:
                    self.store._upsert_run_with_conn(conn, {**base_run, "state": inter_st, "execution_stage_label": inter_st})
            self.store._append_event_with_conn(
                conn,
                {
                    "event_id": f"{run_id}_EVALUATING_{attempt_number}",
                    "timestamp_utc": now,
                    "campaign_id": cid,
                    "run_id": run_id,
                    "attempt_number": int(attempt_number),
                    "officiality": row["officiality"],
                    "stage": row["stage"],
                    "entrant_id": row["entrant_id"],
                    "dataset_id": row["dataset_id"],
                    "task_type": row["task_type"],
                    "seed": int(row["seed"]),
                    "worker_id": worker_id,
                    "event_type": "EVALUATION_STARTED",
                    "state": RunLifecycleState.EVALUATING.value,
                    "execution_stage_label": f"EVALUATING ({art_sha[:12]})",
                    "progress_measurable": False,
                    "progress_pct": None,
                    "telemetry": {
                        "cpu_pct": 0.0,
                        "ram_mb": float(art.get("peak_rss_mb") or 0.0),
                        "gpu_pct": 0.0,
                        "vram_mb": 0.0,
                        "elapsed_s": float(art.get("host_wall_time_s") or 0.0),
                        "budget_s": float(row["budget_s"]),
                    },
                },
            )
            return {"task_id": task_id, "state": "EVALUATING", "prediction_artifact_sha256": art_sha}

    def referee_evaluate_task(
        self,
        *,
        task_id: str,
        y_test: Any,
        y_train: Any,
        repo_root: Path,
        evidence_root: Path | None = None,
        referee_id: str = "gc2_trusted_referee",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Trusted referee reads staged prediction artifact, scores against protected y_test, and finalizes task."""
        from .runner import referee_score_prediction_artifact

        with self.store._connect() as conn:
            trow = conn.execute("SELECT * FROM cluster_tasks WHERE task_id = ?", (task_id,)).fetchone()
            arow = conn.execute("SELECT * FROM cluster_prediction_artifacts WHERE task_id = ?", (task_id,)).fetchone()
        if trow is None or arow is None:
            raise KeyError(f"Missing task or prediction artifact for {task_id!r}")
        art = safe_json_loads(arow["artifact_json"])
        scored = referee_score_prediction_artifact(
            art,
            y_test=y_test,
            y_train=y_train,
            repo_root=repo_root,
            evidence_root=evidence_root,
            referee_id=referee_id,
            expected_task_type=str(trow["task_type"]),
            expected_primary_metric=str(trow["primary_metric"]),
            expected_dataset_id=str(trow["dataset_id"]),
            expected_campaign_id=str(trow["campaign_id"]),
            expected_stage=str(trow["stage"]),
            expected_officiality=str(trow["officiality"]),
            expected_seed=int(trow["seed"]),
            expected_entrant_id=str(trow["entrant_id"]),
        )
        idem = idempotency_key or f"ref_{task_id}_a{int(trow['attempt_number'])}_{arow['prediction_artifact_sha256'][:12]}"
        return self.submit_task_result(
            task_id=task_id,
            worker_id=str(arow["worker_id"]),
            lease_id=str(arow["lease_id"]),
            attempt_number=int(trow["attempt_number"]),
            idempotency_key=idem,
            state=scored["state"],
            bundle_sha256=scored["bundle_sha256"],
            score=scored.get("score"),
            skill_score=scored.get("skill_score"),
            baseline_score=scored.get("baseline_score"),
            train_time_s=float(scored.get("train_time_s", 0.0)),
            peak_rss_mb=float(scored.get("peak_rss_mb", 0.0)),
            cpu_pct=float(scored.get("cpu_pct", 0.0)),
            error_class=scored.get("error_class"),
            error_summary=scored.get("error_summary"),
            evidence_payload=scored.get("evidence_payload"),
            referee_evaluated=True,
        )

    def submit_task_result(
        self,
        *,
        task_id: str,
        worker_id: str,
        lease_id: str,
        attempt_number: int,
        idempotency_key: str,
        state: RunLifecycleState | str,
        bundle_sha256: str,
        score: float | None = None,
        skill_score: float | None = None,
        baseline_score: float | None = None,
        train_time_s: float = 0.0,
        peak_rss_mb: float = 0.0,
        cpu_pct: float = 0.0,
        error_class: str | None = None,
        error_summary: str | None = None,
        evidence_payload: Mapping[str, Any] | None = None,
        referee_evaluated: bool = False,
    ) -> dict[str, Any]:
        target_state = RunLifecycleState(state)
        if target_state not in (RunLifecycleState.COMPLETED, RunLifecycleState.FAILED, RunLifecycleState.CANCELLED):
            raise ValueError(f"Result submission must use terminal state, got {target_state.value}")
        if not str(idempotency_key or "").strip():
            raise ValueError("idempotency_key must be non-empty.")

        clean_payload = scrub_secrets(dict(evidence_payload or {}))
        computed_payload_hash = canonical_json_sha256(
            {
                "task_id": task_id,
                "attempt_number": int(attempt_number),
                "state": target_state.value,
                "score": score,
                "skill_score": skill_score,
                "bundle_sha256": bundle_sha256,
            }
        )
        if len(str(bundle_sha256 or "")) != 64:
            raise ValueError("bundle_sha256 must be a valid 64-char SHA-256 hex digest.")
        if clean_payload:
            if "expected_sha256" in clean_payload:
                exp_h = str(clean_payload["expected_sha256"])
                if exp_h != bundle_sha256:
                    raise ValueError(f"Artifact checksum mismatch: expected={exp_h}, got={bundle_sha256}")
            content_for_hash = {k: v for k, v in clean_payload.items() if k != "expected_sha256"}
            computed_content_sha = canonical_json_sha256(content_for_hash)
            if computed_content_sha != bundle_sha256:
                raise ValueError(
                    f"Evidence payload content SHA-256 mismatch: computed={computed_content_sha}, got={bundle_sha256}"
                )

        now_dt = _utc_now_dt()
        now = _utc_iso(now_dt)
        with self.store._connect(immediate=True) as conn:
            idem = conn.execute(
                "SELECT payload_sha256, response_json FROM cluster_idempotency WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if idem is not None:
                if idem["payload_sha256"] != computed_payload_hash:
                    raise DuplicateSubmissionError(
                        f"Idempotency key {idempotency_key!r} reused with conflicting payload digest."
                    )
                cached = safe_json_loads(idem["response_json"])
                cached["already_recorded"] = True
                cached["idempotent_replay"] = True
                return cached

            row = conn.execute("SELECT * FROM cluster_tasks WHERE task_id = ?", (task_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown task_id {task_id!r}")
            if str(row["state"]) in ("COMPLETED", "FAILED", "CANCELLED"):
                raise DuplicateSubmissionError(f"Task {task_id!r} already in terminal state {row['state']}.")
            if str(row["state"]) not in ("LEASED", "RUNNING", "EVALUATING"):
                raise DuplicateSubmissionError(f"Task {task_id!r} in non-active state {row['state']!r}.")
            if str(row["worker_id"] or "") != worker_id or str(row["lease_id"] or "") != lease_id:
                raise DuplicateSubmissionError(f"Stale or mismatched lease for task {task_id!r} by worker {worker_id!r}.")
            if int(row["attempt_number"]) != int(attempt_number):
                raise DuplicateSubmissionError(
                    f"Attempt mismatch for task {task_id!r}: expected={row['attempt_number']}, got={attempt_number}."
                )
            if row["lease_expires_utc"] and _parse_iso(str(row["lease_expires_utc"])) < now_dt:
                raise DuplicateSubmissionError(
                    f"Lease for task {task_id!r} expired at {row['lease_expires_utc']}; stale submission rejected."
                )

            exec_kind = str(clean_payload.get("execution_kind") or "")
            is_referee = bool(referee_evaluated or clean_payload.get("referee_evaluated") is True)
            if str(row["officiality"]) == DataOfficiality.OFFICIAL_SANDBOXED.value:
                if exec_kind == "SYNTHETIC_CONNECTIVITY_PING" or clean_payload.get("synthetic_demo_only"):
                    raise WorkerAuthorizationError("SYNTHETIC_CONNECTIVITY_PING is strictly forbidden in OFFICIAL_SANDBOXED.")
                if target_state == RunLifecycleState.COMPLETED:
                    if not is_referee:
                        raise WorkerAuthorizationError(
                            "OFFICIAL_SANDBOXED completion requires trusted referee evaluation (referee_evaluated=True)."
                        )
                    if exec_kind != "REAL_GVISOR_CONTAINER" or clean_payload.get("docker_runtime") != "runsc":
                        raise WorkerAuthorizationError(
                            "OFFICIAL_SANDBOXED completion requires REAL_GVISOR_CONTAINER under docker_runtime='runsc'."
                        )
                    if clean_payload.get("y_test_absent_verified") is not True:
                        raise WorkerAuthorizationError(
                            "OFFICIAL_SANDBOXED completion requires y_test_absent_verified=True."
                        )
                    if not str(clean_payload.get("image_digest") or "").startswith("sha256:"):
                        raise WorkerAuthorizationError("OFFICIAL_SANDBOXED completion requires verified sha256 image_digest.")
                    if row["approved_image_digest"] and str(clean_payload.get("image_digest") or "").lower() != str(row["approved_image_digest"]).lower():
                        raise WorkerAuthorizationError(
                            f"Result image_digest mismatch: expected={row['approved_image_digest']}, got={clean_payload.get('image_digest')!r}"
                        )
                    if len(str(clean_payload.get("prediction_artifact_sha256") or "")) != 64:
                        raise WorkerAuthorizationError("OFFICIAL_SANDBOXED completion requires 64-char prediction_artifact_sha256.")

            cid = str(row["campaign_id"])
            run_id = f"{cid}_{row['stage']}_{row['entrant_id']}_{row['dataset_id']}_s{int(row['seed'])}_a{int(attempt_number)}"
            bundle_id = f"evb_{run_id}"

            upd = conn.execute(
                """
                UPDATE cluster_tasks
                SET state = ?, bundle_sha256 = ?, updated_utc = ?
                WHERE task_id = ? AND state IN ('LEASED', 'RUNNING', 'EVALUATING') AND lease_id = ? AND attempt_number = ?
                """,
                (target_state.value, bundle_sha256, now, task_id, lease_id, int(attempt_number)),
            )
            if int(upd.rowcount or 0) != 1:
                raise DuplicateSubmissionError(f"Atomic CAS failed for task {task_id!r}; concurrent state change.")
            base_run = {
                "run_id": run_id,
                "campaign_id": cid,
                "officiality": row["officiality"],
                "stage": row["stage"],
                "entrant_id": row["entrant_id"],
                "dataset_id": row["dataset_id"],
                "task_type": row["task_type"],
                "primary_metric_name": row["primary_metric"],
                "split_kind": row["split_kind"],
                "seed": int(row["seed"]),
                "attempt_number": int(attempt_number),
                "is_contingency_retry": bool(row["is_contingency_retry"]),
                "worker_id": worker_id,
                "budget_s": float(row["budget_s"]),
                "updated_utc": now,
            }
            if target_state == RunLifecycleState.COMPLETED:
                cur_row = conn.execute("SELECT state FROM runs WHERE run_id = ?", (run_id,)).fetchone()
                cur_st = str(cur_row["state"]) if cur_row else RunLifecycleState.QUEUED.value
                chain = [
                    RunLifecycleState.QUEUED.value,
                    RunLifecycleState.INITIALIZING.value,
                    RunLifecycleState.RUNNING.value,
                    RunLifecycleState.EVALUATING.value,
                ]
                if cur_st in chain:
                    start_idx = chain.index(cur_st) + 1
                    for inter_st in chain[start_idx:]:
                        self.store._upsert_run_with_conn(
                            conn,
                            {**base_run, "state": inter_st, "execution_stage_label": inter_st},
                        )

            run_rec = {
                **base_run,
                "state": target_state.value,
                "execution_stage_label": target_state.value,
                "score": score,
                "skill_score": skill_score,
                "baseline_score": baseline_score,
                "train_time_s": float(train_time_s),
                "peak_rss_mb": float(peak_rss_mb),
                "cpu_pct": float(cpu_pct),
                "error_class": error_class,
                "error_summary": scrub_secrets(error_summary) if error_summary else None,
                "leakage_audit_passed": (
                    bool(clean_payload.get("y_test_absent_verified"))
                    if str(row["officiality"]) == DataOfficiality.OFFICIAL_SANDBOXED.value
                    else bool(clean_payload.get("y_test_absent_verified", True))
                ),
                "execution_kind": exec_kind or None,
                "referee_evaluated": is_referee,
                "prediction_artifact_sha256": clean_payload.get("prediction_artifact_sha256"),
                "image_digest": clean_payload.get("image_digest"),
                "docker_runtime": clean_payload.get("docker_runtime"),
                "synthetic_demo_only": bool(clean_payload.get("synthetic_demo_only", False)),
            }
            self.store._upsert_run_with_conn(conn, run_rec)

            ev_type = (
                "RUN_COMPLETED"
                if target_state == RunLifecycleState.COMPLETED
                else ("RUN_CANCELLED" if target_state == RunLifecycleState.CANCELLED else "RUN_FAILED")
            )
            ev = self.store._append_event_with_conn(
                conn,
                {
                    "event_id": f"{run_id}_{ev_type}_{attempt_number}",
                    "timestamp_utc": now,
                    "campaign_id": cid,
                    "run_id": run_id,
                    "attempt_number": int(attempt_number),
                    "officiality": row["officiality"],
                    "stage": row["stage"],
                    "entrant_id": row["entrant_id"],
                    "dataset_id": row["dataset_id"],
                    "task_type": row["task_type"],
                    "seed": int(row["seed"]),
                    "worker_id": worker_id,
                    "event_type": ev_type,
                    "state": target_state.value,
                    "execution_stage_label": target_state.value,
                    "progress_measurable": False,
                    "progress_pct": None,
                    "telemetry": {
                        "cpu_pct": float(cpu_pct),
                        "ram_mb": float(peak_rss_mb),
                        "gpu_pct": 0.0,
                        "vram_mb": 0.0,
                        "elapsed_s": float(train_time_s),
                        "budget_s": float(row["budget_s"]),
                    },
                    "error_class": error_class,
                    "error_summary": scrub_secrets(error_summary) if error_summary else None,
                },
            )

            blob_json = safe_json_dumps(
                {
                    "bundle_id": bundle_id,
                    "run_id": run_id,
                    "task_id": task_id,
                    "officiality": row["officiality"],
                    "bundle_sha256": bundle_sha256,
                    "payload": clean_payload,
                },
                indent=None,
            )
            conn.execute(
                """
                INSERT INTO cluster_evidence_blobs (
                    bundle_id, campaign_id, task_id, officiality, bundle_sha256, size_bytes, payload_json, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(bundle_id) DO NOTHING
                """,
                (bundle_id, cid, task_id, row["officiality"], bundle_sha256, len(blob_json.encode("utf-8")), blob_json, now),
            )
            conn.execute(
                """
                INSERT INTO evidence_bundles (bundle_id, campaign_id, officiality, bundle_dir, result_hash, verified, payload_json)
                VALUES (?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(bundle_id) DO NOTHING
                """,
                (bundle_id, cid, row["officiality"], f"remote://{bundle_id}", bundle_sha256, blob_json),
            )

            resp = {
                "accepted": True,
                "already_recorded": False,
                "idempotent_replay": False,
                "state": target_state.value,
                "task_id": task_id,
                "run_id": run_id,
                "bundle_id": bundle_id,
                "bundle_sha256": bundle_sha256,
                "event_seq": ev["seq"],
                "event_hash": ev["event_hash"],
            }
            conn.execute(
                """
                INSERT INTO cluster_idempotency (idempotency_key, task_id, attempt_number, payload_sha256, response_json, created_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (idempotency_key, task_id, int(attempt_number), computed_payload_hash, safe_json_dumps(resp, indent=None), now),
            )
            return resp

    def get_cluster_status(self, *, campaign_id: str | None = None, include_demo: bool = True) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []
        if campaign_id:
            clauses.append("campaign_id = ?")
            params.append(campaign_id)
        if not include_demo:
            clauses.append("officiality = 'OFFICIAL_SANDBOXED'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        worker_where = "" if include_demo else "WHERE official_auth = 'OFFICIAL_AUTHORIZED'"
        with self.store._connect() as conn:
            workers = conn.execute(f"SELECT * FROM cluster_workers {worker_where} ORDER BY last_heartbeat_utc DESC").fetchall()
            task_rows = conn.execute(f"SELECT state, shard_id, updated_utc, created_utc FROM cluster_tasks {where}", params).fetchall()
            blob_stats = conn.execute(
                f"SELECT COUNT(*) AS c, COALESCE(SUM(size_bytes), 0) AS bytes FROM cluster_evidence_blobs {where}",
                params,
            ).fetchone()

        by_state: dict[str, int] = {s.value: 0 for s in ClusterTaskState}
        by_shard: dict[str, int] = {}
        completed_times: list[datetime] = []
        for r in task_rows:
            st = str(r["state"])
            by_state[st] = by_state.get(st, 0) + 1
            sk = str(r["shard_id"])
            by_shard[sk] = by_shard.get(sk, 0) + 1
            if st in ("COMPLETED", "FAILED", "CANCELLED"):
                completed_times.append(_parse_iso(r["updated_utc"]))

        tasks_per_hour = 0.0
        if len(completed_times) >= 2:
            span_h = max(1.0 / 3600.0, (max(completed_times) - min(completed_times)).total_seconds() / 3600.0)
            tasks_per_hour = round(len(completed_times) / span_h, 2)

        return {
            "workers": [
                {
                    "worker_id": w["worker_id"],
                    "provider": w["provider"],
                    "auth_state": w["auth_state"],
                    "runtime_qualification": w["runtime_qualification"],
                    "official_auth": w["official_auth"],
                    "max_concurrency": int(w["max_concurrency"]),
                    "vcpu_count": int(w["vcpu_count"]),
                    "available_ram_gb": float(w["available_ram_gb"]),
                    "status": w["status"],
                    "last_heartbeat_utc": w["last_heartbeat_utc"],
                }
                for w in workers
            ],
            "task_counts": by_state,
            "total_tasks": len(task_rows),
            "shard_distribution": by_shard,
            "measured_tasks_per_hour": tasks_per_hour,
            "evidence_blobs_count": int(blob_stats["c"]),
            "evidence_blobs_bytes": int(blob_stats["bytes"]),
        }


class FederatedWorkerClient:
    """Provider-independent worker client supporting local ClusterTaskRegistry or remote HTTP Control Plane."""

    def __init__(
        self,
        *,
        worker_id: str,
        provider: str,
        auth_state: ProviderAuthState | str,
        runtime_qualification: RuntimeQualificationState | str,
        official_auth: OfficialExecutionAuth | str,
        vcpu_count: int = 4,
        available_ram_gb: float = 8.0,
        registry: ClusterTaskRegistry | None = None,
        control_plane_url: str | None = None,
        control_token: str | None = None,
        allow_insecure_http: bool = False,
        allowed_r2_hosts: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        self.worker_id = worker_id
        self.provider = provider
        self.auth_state = ProviderAuthState(auth_state).value
        self.runtime_qualification = RuntimeQualificationState(runtime_qualification).value
        self.official_auth = OfficialExecutionAuth(official_auth).value
        self.vcpu_count = int(vcpu_count)
        self.available_ram_gb = float(available_ram_gb)
        self.registry = registry
        self.allow_insecure_http = bool(allow_insecure_http)
        self.allowed_r2_hosts = tuple(allowed_r2_hosts) if allowed_r2_hosts is not None else None
        if control_plane_url:
            from .remote_referee import _validate_https_or_test_url

            _validate_https_or_test_url(
                control_plane_url,
                allow_insecure_http=self.allow_insecure_http,
                context="control_plane_url",
            )
        self.control_plane_url = control_plane_url.rstrip("/") if control_plane_url else None
        self.control_token = control_token
        self._active_leases: dict[str, dict[str, Any]] = {}
        if self.registry is None and not self.control_plane_url:
            raise ValueError("Either local registry or remote control_plane_url must be supplied.")

    def exchange_oidc_token(
        self,
        *,
        oidc_token: str,
        campaign_id: str,
        officiality: str,
        approved_image_digest: str | None = None,
    ) -> dict[str, Any]:
        """Exchange a GitHub OIDC JWT with Cloudflare /api/v2/control/worker-token for a short-lived scoped credential."""
        if not self.control_plane_url:
            raise RuntimeError("exchange_oidc_token requires control_plane_url.")
        from .remote_referee import _http_call, _raise_for_control_status

        st, raw, _ = _http_call(
            "POST",
            f"{self.control_plane_url}/api/v2/control/worker-token",
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "Authorization": f"Bearer {oidc_token}",
            },
            json_body={
                "worker_id": self.worker_id,
                "campaign_id": campaign_id,
                "officiality": DataOfficiality(officiality).value,
                "approved_image_digest": approved_image_digest,
            },
            timeout_s=30.0,
            allow_insecure_http=self.allow_insecure_http,
        )
        data = _raise_for_control_status(st, raw)
        tok = data.get("worker_token") or data.get("token")
        if tok:
            self.control_token = str(tok)
        return data

    def _http_post(self, path: str, body: Mapping[str, Any]) -> dict[str, Any]:
        from .remote_referee import _http_call, _raise_for_control_status

        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.control_token:
            headers["Authorization"] = f"Bearer {self.control_token}"
        st, raw, _ = _http_call(
            "POST",
            f"{self.control_plane_url}{path}",
            headers=headers,
            json_body=body,
            timeout_s=30.0,
            allow_insecure_http=self.allow_insecure_http,
        )
        return _raise_for_control_status(st, raw)

    def register(self, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        payload = {
            "worker_id": self.worker_id,
            "provider": self.provider,
            "auth_state": self.auth_state,
            "runtime_qualification": self.runtime_qualification,
            "official_auth": self.official_auth,
            "vcpu_count": self.vcpu_count,
            "available_ram_gb": self.available_ram_gb,
            "metadata": dict(metadata or {}),
        }
        if self.registry is not None:
            return self.registry.register_worker(**payload)
        return self._http_post("/api/v2/control/workers/register", payload)

    def lease_next(
        self,
        *,
        campaign_id: str | None = None,
        officiality: str | None = None,
        shard_id: int | None = None,
        entrant_filter: Sequence[str] | None = None,
        lease_ttl_s: float = 480.0,
    ) -> dict[str, Any] | None:
        if self.registry is not None:
            task = self.registry.lease_next_task(
                worker_id=self.worker_id,
                campaign_id=campaign_id,
                officiality=officiality,
                shard_id=shard_id,
                entrant_filter=entrant_filter,
                lease_ttl_s=lease_ttl_s,
            )
        else:
            out = self._http_post(
                "/api/v2/control/tasks/lease",
                {
                    "worker_id": self.worker_id,
                    "campaign_id": campaign_id,
                    "officiality": officiality,
                    "shard_id": shard_id,
                    "entrant_filter": list(entrant_filter) if entrant_filter else None,
                    "lease_ttl_s": lease_ttl_s,
                },
            )
            task = out.get("task")
        if isinstance(task, Mapping) and task.get("task_id") and task.get("lease_id"):
            self._active_leases[str(task["task_id"])] = {
                "task_id": str(task["task_id"]),
                "lease_id": str(task["lease_id"]),
                "attempt_number": int(task.get("attempt_number", 1)),
                "campaign_id": str(task.get("campaign_id") or campaign_id or ""),
            }
        return task

    def heartbeat(
        self,
        *,
        active_leases: Sequence[Mapping[str, Any]] = (),
        active_task_ids: Sequence[str] = (),
        campaign_id: str | None = None,
        lease_extend_s: float = 180.0,
    ) -> dict[str, Any]:
        leases_payload: list[dict[str, Any]] = [
            {
                "task_id": str(item["task_id"]),
                "lease_id": str(item["lease_id"]),
                "attempt_number": int(item["attempt_number"]),
            }
            for item in active_leases
            if item.get("task_id") and item.get("lease_id")
        ]
        if not leases_payload:
            for tid in active_task_ids:
                cached = self._active_leases.get(str(tid))
                if cached is not None:
                    leases_payload.append(
                        {
                            "task_id": cached["task_id"],
                            "lease_id": cached["lease_id"],
                            "attempt_number": cached["attempt_number"],
                        }
                    )
        eff_cid = campaign_id
        if not eff_cid and active_task_ids:
            for tid in active_task_ids:
                cached = self._active_leases.get(str(tid))
                if cached and cached.get("campaign_id"):
                    eff_cid = str(cached["campaign_id"])
                    break
        if self.registry is not None:
            return self.registry.heartbeat_worker(
                worker_id=self.worker_id,
                active_leases=leases_payload,
                active_task_ids=() if leases_payload else active_task_ids,
                campaign_id=eff_cid,
                lease_extend_s=lease_extend_s,
            )
        http_body: dict[str, Any] = {
            "worker_id": self.worker_id,
            "active_leases": leases_payload,
            "lease_extend_s": lease_extend_s,
        }
        if eff_cid:
            http_body["campaign_id"] = eff_cid
        return self._http_post("/api/v2/control/workers/heartbeat", http_body)

    def submit_prediction_artifact(
        self,
        *,
        task_id: str,
        attempt_number: int,
        artifact: Mapping[str, Any],
        transport: str = "auto",
    ) -> dict[str, Any]:
        self._active_leases.pop(str(task_id), None)
        if self.registry is not None:
            return self.registry.submit_worker_prediction_artifact(
                task_id=task_id,
                worker_id=self.worker_id,
                lease_id=str(artifact["lease_id"]),
                attempt_number=int(attempt_number),
                artifact=artifact,
            )
        from .remote_referee import upload_prediction_artifact_remote

        return upload_prediction_artifact_remote(
            control_plane_url=str(self.control_plane_url),
            worker_token=self.control_token,
            worker_id=self.worker_id,
            task_id=task_id,
            attempt_number=int(attempt_number),
            artifact=artifact,
            transport=transport,
            allow_insecure_http=self.allow_insecure_http,
            allowed_r2_hosts=self.allowed_r2_hosts,
        )

    def submit_result(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if payload.get("task_id"):
            self._active_leases.pop(str(payload["task_id"]), None)
        if self.registry is not None:
            return self.registry.submit_task_result(**payload)
        return self._http_post("/api/v2/control/tasks/result", payload)

    def run_until_empty(
        self,
        *,
        executor: Callable[[dict[str, Any]], dict[str, Any]],
        campaign_id: str | None = None,
        officiality: str | None = None,
        shard_id: int | None = None,
        max_tasks: int = 10,
        heartbeat_interval_s: float = 15.0,
    ) -> list[dict[str, Any]]:
        self.register()
        results: list[dict[str, Any]] = []
        for _ in range(max(1, int(max_tasks))):
            task = self.lease_next(campaign_id=campaign_id, officiality=officiality, shard_id=shard_id)
            if task is None:
                break
            stop_hb = threading.Event()
            lease_entry = {
                "task_id": str(task["task_id"]),
                "lease_id": str(task["lease_id"]),
                "attempt_number": int(task.get("attempt_number", 1)),
            }
            hb_cid = str(task.get("campaign_id") or campaign_id or "")

            def _hb_loop(
                _stop: threading.Event = stop_hb,
                _lease: dict[str, Any] = lease_entry,
                _cid: str = hb_cid,
            ) -> None:
                while not _stop.wait(heartbeat_interval_s):
                    try:
                        resp = self.heartbeat(active_leases=[_lease], campaign_id=_cid or None)
                        if int(resp.get("extended_leases", 1)) == 0:
                            break
                    except (OSError, RuntimeError, ValueError, WorkerAuthorizationError):
                        break

            hb_thread = threading.Thread(target=_hb_loop, daemon=True)
            hb_thread.start()
            try:
                try:
                    out = executor(task)
                    if out.get("artifact_only") and isinstance(out.get("artifact"), Mapping):
                        sub = self.submit_prediction_artifact(
                            task_id=str(task["task_id"]),
                            attempt_number=int(task["attempt_number"]),
                            artifact=out["artifact"],
                        )
                        results.append(sub)
                        continue
                    res_payload: dict[str, Any] = {
                        "task_id": task["task_id"],
                        "worker_id": self.worker_id,
                        "lease_id": task["lease_id"],
                        "attempt_number": task["attempt_number"],
                        "idempotency_key": f"idem_{task['task_id']}_a{task['attempt_number']}_{self.worker_id}",
                        "state": out.get("state", RunLifecycleState.COMPLETED.value),
                        "bundle_sha256": out["bundle_sha256"],
                        "score": out.get("score"),
                        "skill_score": out.get("skill_score"),
                        "baseline_score": out.get("baseline_score"),
                        "train_time_s": float(out.get("train_time_s", 0.0)),
                        "peak_rss_mb": float(out.get("peak_rss_mb", 0.0)),
                        "cpu_pct": float(out.get("cpu_pct", 0.0)),
                        "error_class": out.get("error_class"),
                        "error_summary": out.get("error_summary"),
                        "evidence_payload": out.get("evidence_payload") or {},
                    }
                    if self.registry is not None and out.get("referee_evaluated") is not None:
                        res_payload["referee_evaluated"] = bool(out.get("referee_evaluated"))
                except (RuntimeError, ValueError, OSError, LookupError, ArithmeticError, TypeError, PermissionError) as exc:
                    err_msg = scrub_secrets(f"{type(exc).__name__}: {exc}")
                    fail_ev = {
                        "task_id": task["task_id"],
                        "worker_id": self.worker_id,
                        "error_class": FailureClass.MODEL_FAILURE.value,
                        "error_summary": err_msg,
                    }
                    res_payload = {
                        "task_id": task["task_id"],
                        "worker_id": self.worker_id,
                        "lease_id": task["lease_id"],
                        "attempt_number": task["attempt_number"],
                        "idempotency_key": f"idem_{task['task_id']}_a{task['attempt_number']}_{self.worker_id}_fail",
                        "state": RunLifecycleState.FAILED.value,
                        "bundle_sha256": canonical_json_sha256(fail_ev),
                        "error_class": FailureClass.MODEL_FAILURE.value,
                        "error_summary": err_msg,
                        "evidence_payload": fail_ev,
                    }
                sub = self.submit_result(res_payload)
                results.append(sub)
            finally:
                stop_hb.set()
                hb_thread.join(timeout=2.0)
        return results
