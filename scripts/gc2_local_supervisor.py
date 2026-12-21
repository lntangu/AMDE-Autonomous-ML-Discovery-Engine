"""Deterministic unattended supervisor for Self-Hosted AMDE Global Championship II.

Implements the persisted SELF_HOSTED_LOCAL state machine cleanly without AI polling or
broad cloud credentials:
  PREFLIGHT -> CANARY -> QUALIFICATION -> READY_FOR_OPENING ->
  OFFICIAL_OPEN -> RUNNING -> PAUSED -> FINALIZING -> COMPLETED
Fail-closed error states: SUSPENDED (integrity/trust violation) / BLOCKED (prereq).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from amde.arena.gc2.adaptive import (
    TIER_ORDER,
    AdaptiveBenchmarkController,
    ScheduledJob,
    _dataset_tier,
    derive_split_kind,
)
from amde.arena.gc2.budget import validate_campaign_budget_spec
from amde.arena.gc2.cluster import (
    FederatedWorkerClient,
    OfficialExecutionAuth,
    ProviderAuthState,
    RuntimeQualificationState,
)
from amde.arena.gc2.protocol import DataOfficiality, get_tier_resource_policy
from amde.arena.gc2.registry import validate_competitor_registry
from amde.arena.gc2.remote_referee import RemoteRefereeClient, _scrub_text_and_urls
from amde.arena.gc2.runner import (
    GC2CampaignRunner,
    _current_head_sha,
    compute_prediction_artifact_sha256,
    probe_live_gvisor_runtime,
)
from amde.arena.gc2.statistics import compute_gc2_leaderboards_and_verdict
from amde.arena.gc2.store import ObservatoryStore

STATES = (
    "PREFLIGHT",
    "CANARY",
    "QUALIFICATION",
    "READY_FOR_OPENING",
    "OFFICIAL_OPEN",
    "OFFICIALLY_OPENED",
    "RUNNING",
    "PAUSED",
    "FINALIZING",
    "COMPLETED",
    "SUSPENDED",
    "BLOCKED",
)

TRANSIENT_FAILURE_CAP = 3
MIN_FREE_DISK_BYTES = 10 * 1024 * 1024 * 1024


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class SupervisorJournal:
    """Durable transactional SQLite state & checkpoint store for local campaign."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS supervisor_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS supervisor_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc TEXT NOT NULL,
                    state TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    detail_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS supervisor_checkpoints (
                    task_id TEXT PRIMARY KEY,
                    campaign_id TEXT NOT NULL,
                    attempt_number INTEGER NOT NULL,
                    worker_state TEXT NOT NULL,
                    referee_state TEXT NOT NULL,
                    artifact_sha256 TEXT,
                    prediction_artifact_sha256 TEXT,
                    updated_utc TEXT NOT NULL
                );
                """
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def get_state(self) -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM supervisor_meta WHERE key='state'").fetchone()
            return str(row["value"]) if row else "PREFLIGHT"

    def set_meta(self, key: str, value: str) -> None:
        now = utc_now()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO supervisor_meta (key, value, updated_utc) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_utc=excluded.updated_utc",
                (key, value, now),
            )

    def get_meta(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM supervisor_meta WHERE key=?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def list_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT seq, ts_utc, state, event_type, detail_json FROM supervisor_events ORDER BY seq DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            return [
                {
                    "seq": int(r["seq"]),
                    "ts_utc": str(r["ts_utc"]),
                    "state": str(r["state"]),
                    "event_type": str(r["event_type"]),
                    "detail": json.loads(str(r["detail_json"])),
                }
                for r in rows
            ]

    def record_event(self, state: str, event_type: str, detail: dict[str, Any]) -> None:
        if state not in STATES:
            raise ValueError(f"Unsupported supervisor state: {state!r}")
        now = utc_now()
        safe_detail = _scrub_text_and_urls(json.dumps(detail, sort_keys=True, default=str))
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO supervisor_meta (key, value, updated_utc) VALUES ('state', ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_utc=excluded.updated_utc",
                (state, now),
            )
            conn.execute(
                "INSERT INTO supervisor_events (ts_utc, state, event_type, detail_json) VALUES (?, ?, ?, ?)",
                (now, state, event_type, safe_detail),
            )

    def upsert_checkpoint(
        self,
        *,
        task_id: str,
        campaign_id: str,
        attempt_number: int,
        worker_state: str,
        referee_state: str,
        artifact_sha256: str | None = None,
        prediction_artifact_sha256: str | None = None,
    ) -> None:
        now = utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO supervisor_checkpoints
                  (task_id, campaign_id, attempt_number, worker_state, referee_state, artifact_sha256, prediction_artifact_sha256, updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                  attempt_number=excluded.attempt_number,
                  worker_state=excluded.worker_state,
                  referee_state=excluded.referee_state,
                  artifact_sha256=COALESCE(excluded.artifact_sha256, supervisor_checkpoints.artifact_sha256),
                  prediction_artifact_sha256=COALESCE(excluded.prediction_artifact_sha256, supervisor_checkpoints.prediction_artifact_sha256),
                  updated_utc=excluded.updated_utc
                """,
                (
                    task_id,
                    campaign_id,
                    attempt_number,
                    worker_state,
                    referee_state,
                    artifact_sha256,
                    prediction_artifact_sha256,
                    now,
                ),
            )


def _setup_logger(log_path: Path) -> tuple[logging.Logger, logging.Handler]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("gc2_local_supervisor")
    logger.setLevel(logging.INFO)
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
        try:
            existing.close()
        except Exception:
            pass
    handler = RotatingFileHandler(log_path, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8")
    fmt = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s")
    handler.setFormatter(fmt)
    logger.addHandler(handler)
    return logger, handler


def _local_http_json(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    timeout_s: float = 20.0,
) -> tuple[int, dict[str, Any]]:
    parsed = urllib.parse.urlparse(url)
    if parsed.hostname not in ("127.0.0.1", "localhost"):
        raise ValueError(f"Self-hosted supervisor refuses non-localhost URL: {parsed.scheme}://{parsed.netloc}")
    req_headers = {"Accept": "application/json", **(headers or {})}
    raw_data = None
    if body is not None:
        req_headers["Content-Type"] = "application/json"
        raw_data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=raw_data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_text = _scrub_text_and_urls(exc.read().decode("utf-8", errors="replace"))
        raise RuntimeError(f"Control Plane HTTP {exc.code} at {parsed.path}: {err_text}") from None


def _available_ram_gb() -> float:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    return 8.0


def _load_frozen_metadata(repo_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    global_v2 = repo_root / "docs" / "championship" / "global-v2"
    reg_doc = json.loads((global_v2 / "competitor_registry_draft.json").read_text(encoding="utf-8"))
    schema_doc = json.loads((global_v2 / "competitor_registry.schema.json").read_text(encoding="utf-8"))
    reg_summary = validate_competitor_registry(reg_doc, schema_doc)
    if not reg_summary.get("valid"):
        raise ValueError("Frozen competitor registry validation failed.")
    eligible_entrants = sorted(str(eid) for eid in reg_summary["eligible_main_track_ids"])
    ds_manifest = json.loads((global_v2 / "dataset_staging_manifest.json").read_text(encoding="utf-8"))
    datasets = list(ds_manifest.get("datasets", []))
    if len(datasets) != 62:
        raise RuntimeError(f"Expected 62 staged datasets, found {len(datasets)}")
    competitors = sorted(list(reg_doc.get("entrants", [])), key=lambda e: str(e.get("entrant_id") or ""))
    return competitors, datasets, eligible_entrants


def _canonical_frozen_config_digest(
    *,
    eligible_entrants: list[str],
    datasets: list[dict[str, Any]],
    budget_doc: dict[str, Any],
) -> str:
    canonical_payload = {
        "eligible_entrants": sorted(str(e) for e in eligible_entrants),
        "datasets": [
            {
                "dataset_id": str(d["dataset_id"]),
                "stage": str(d["stage"]),
                "tier": _dataset_tier(d),
                "task_type": str(d.get("task_type", "")),
                "primary_metric": str(d.get("primary_metric", "")),
                "split_kind": derive_split_kind(d),
                "budget_s": int(d.get("budget_s") or get_tier_resource_policy(_dataset_tier(d))["time_budget_s"]),
            }
            for d in sorted(datasets, key=lambda item: (str(item["stage"]), TIER_ORDER.get(_dataset_tier(item), 1), str(item["dataset_id"])))
        ],
        "seeds_by_stage": {
            str(k): sorted(int(s) for s in v)
            for k, v in sorted((budget_doc.get("seeds_by_stage") or {}).items())
        },
        "stage_c_conditions": [
            str(c.get("condition_id", ""))
            for c in ((budget_doc.get("stages", {}).get("stage_c_robustness") or {}).get("conditions") or [])
        ],
        "stage_d_cases": [
            str(case_id)
            for case_id in ((budget_doc.get("stages", {}).get("stage_d_independent_replay") or {}).get("cases") or [])
        ],
    }
    return hashlib.sha256(
        json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _job_to_control_task(
    job: ScheduledJob,
    *,
    campaign_id: str,
    digests: dict[str, str],
) -> dict[str, Any]:
    if job.stage == "stage_c_robustness":
        tid = f"{campaign_id}_c_{job.entrant_id}_{job.condition_id}"[:128]
    elif job.stage == "stage_d_independent_replay":
        tid = f"{campaign_id}_d_{job.entrant_id}_{job.replay_case_id}"[:128]
    else:
        tid = f"{campaign_id}_{job.stage}_{job.entrant_id}_{job.dataset_id}_s{job.seed}"[:128]

    task: dict[str, Any] = {
        "task_id": tid,
        "stage": job.stage,
        "entrant_id": job.entrant_id,
        "dataset_id": job.dataset_id,
        "task_type": job.task_type,
        "category": job.category,
        "primary_metric": job.primary_metric,
        "split_kind": job.split_kind,
        "tier": job.tier,
        "budget_s": job.budget_s,
        "seed": job.seed,
        "shard_id": (job.order_index - 1) % 4,
        "order_index": job.order_index,
        "cohort_id": job.cohort_id,
        "cohort_index": job.cohort_index,
        "cohort_position": job.cohort_position,
        "approved_image_digest": digests.get(job.entrant_id),
    }
    if job.condition_id:
        task["condition_id"] = job.condition_id
    if job.replay_case_id:
        task["replay_case_id"] = job.replay_case_id
    return task


def build_frozen_schedule_plan(
    repo_root: Path,
    campaign_id: str,
    *,
    require_qualified_digests: bool = True,
) -> dict[str, Any]:
    """Build and verify the 1,350-task neutral balanced schedule across Stages A-D."""
    import yaml

    global_v2 = repo_root / "docs" / "championship" / "global-v2"
    budget_doc = yaml.safe_load((global_v2 / "benchmark_campaign_1367.yaml").read_text(encoding="utf-8"))
    budget_summary = validate_campaign_budget_spec(budget_doc)
    if not budget_summary.get("valid"):
        raise ValueError(f"Frozen budget spec invalid: {budget_summary}")

    competitors, datasets, eligible_entrants = _load_frozen_metadata(repo_root)
    if len(eligible_entrants) != 10:
        raise RuntimeError(f"Expected 10 eligible Main Track entrants, found {len(eligible_entrants)}")

    img_doc = json.loads((repo_root / "docker" / "gc2" / "image_manifest.json").read_text(encoding="utf-8"))
    digests: dict[str, str] = {}
    for img in img_doc.get("images", []):
        eid = str(img.get("entrant_id") or "")
        if eid in eligible_entrants and img.get("container_smoke_passed") is True and img.get("predictive_qualified", True):
            dig = str(img.get("image_digest") or "").lower()
            if dig.startswith("sha256:") and len(dig) == 71:
                digests[eid] = dig

    if require_qualified_digests:
        missing_img = [e for e in eligible_entrants if e not in digests]
        if missing_img:
            raise RuntimeError(f"Eligible entrants lack qualified image digests: {missing_img}")

    eligible_set = set(eligible_entrants)
    entrant_records = sorted(
        [dict(comp) for comp in competitors if str(comp.get("entrant_id") or "") in eligible_set],
        key=lambda e: str(e["entrant_id"]),
    )

    tier_budgets_s = {
        t: int(get_tier_resource_policy(t)["time_budget_s"])
        for t in ("small", "medium", "large")
    }
    controller = AdaptiveBenchmarkController(campaign_id=campaign_id, tier_budgets_s=tier_budgets_s)

    def _enrich_ds(ds: dict[str, Any]) -> dict[str, Any]:
        tier = _dataset_tier(ds)
        out = dict(ds)
        out["tier"] = tier
        out["budget_s"] = int(ds.get("budget_s") or tier_budgets_s.get(tier, 180))
        return out

    seeds_by_stage = budget_doc.get("seeds_by_stage", {"stage_a_screening": [101, 202], "stage_b_confirmatory": [303, 404]})
    stage_a_raw = [_enrich_ds(d) for d in datasets if d.get("stage") == "stage_a_screening"]
    stage_b_raw = [_enrich_ds(d) for d in datasets if d.get("stage") == "stage_b_confirmatory"]
    stage_a_ds = sorted(stage_a_raw, key=lambda d: (TIER_ORDER.get(d["tier"], 1), str(d["dataset_id"])))
    n_entrants = len(entrant_records)

    # Stage A (640 jobs = 64 cohorts x 10 entrants)
    stage_a_seeds = [int(s) for s in seeds_by_stage.get("stage_a_screening", [101, 202])]
    stage_a_jobs = controller.plan_stage_schedule(
        stage="stage_a_screening",
        datasets=stage_a_ds,
        seeds=stage_a_seeds,
        entrants=entrant_records,
        container_batching=False,
        start_order_index=1,
        cohort_start_index=0,
        remainder_offset=0,
    )
    rem_after_a = (len(stage_a_ds) * len(stage_a_seeds)) % n_entrants

    # Stage B (600 jobs = 60 cohorts x 10 entrants)
    stage_b_seeds = [int(s) for s in seeds_by_stage.get("stage_b_confirmatory", [303, 404])]
    stage_b_jobs = controller.plan_stage_schedule(
        stage="stage_b_confirmatory",
        datasets=stage_b_raw,
        seeds=stage_b_seeds,
        entrants=entrant_records,
        container_batching=False,
        start_order_index=len(stage_a_jobs) + 1,
        cohort_start_index=len(stage_a_ds) * len(stage_a_seeds),
        remainder_offset=rem_after_a,
    )
    rem_after_b = rem_after_a + ((len(stage_b_raw) * len(stage_b_seeds)) % n_entrants)

    # Stage C Robustness (8 conditions x 10 entrants = 80)
    stage_c_conditions = list((budget_doc.get("stages", {}).get("stage_c_robustness") or {}).get("conditions") or [])
    if len(stage_c_conditions) != 8:
        raise RuntimeError(f"Expected 8 Stage C conditions, found {len(stage_c_conditions)}")
    stage_c_cohorts: list[dict[str, Any]] = []
    for c_idx, cond in enumerate(stage_c_conditions):
        cond_id = str(cond["condition_id"])
        ds = stage_a_ds[c_idx % len(stage_a_ds)]
        stage_c_cohorts.append(
            {
                "cohort_id": f"stage_c_robustness:{cond_id}",
                "condition_id": cond_id,
                "dataset": ds,
                "seed": 501 + c_idx,
                "budget_s": int(ds["budget_s"]),
            }
        )
    stage_c_jobs = controller.plan_cohort_list_schedule(
        stage_key="stage_c_robustness",
        cohorts=stage_c_cohorts,
        entrants=entrant_records,
        start_order_index=len(stage_a_jobs) + len(stage_b_jobs) + 1,
        cohort_start_index=(len(stage_a_ds) * len(stage_a_seeds)) + (len(stage_b_raw) * len(stage_b_seeds)),
        remainder_offset=rem_after_b,
    )
    rem_after_c = rem_after_b + (len(stage_c_cohorts) % n_entrants)

    # Stage D Independent Replay (3 cases x 10 entrants = 30)
    stage_d_cases = list((budget_doc.get("stages", {}).get("stage_d_independent_replay") or {}).get("cases") or [])
    if len(stage_d_cases) != 3:
        raise RuntimeError(f"Expected 3 Stage D replay cases, found {len(stage_d_cases)}")
    by_cat = {
        "clean_worker_replay_iid_classification": next((d for d in stage_a_ds if d.get("category") == "iid_classification"), stage_a_ds[0]),
        "clean_worker_replay_iid_regression": next((d for d in stage_a_ds if d.get("category") == "iid_regression"), stage_a_ds[0]),
        "clean_worker_replay_beyond_iid_temporal": next((d for d in stage_a_ds if d.get("category") == "temporal_generalization"), stage_a_ds[0]),
    }
    stage_d_cohorts: list[dict[str, Any]] = []
    for d_idx, case_id in enumerate(stage_d_cases):
        ds = by_cat.get(str(case_id), stage_a_ds[d_idx % len(stage_a_ds)])
        stage_d_cohorts.append(
            {
                "cohort_id": f"stage_d_independent_replay:{case_id}",
                "replay_case_id": str(case_id),
                "dataset": ds,
                "seed": 601 + d_idx,
                "budget_s": int(ds["budget_s"]),
            }
        )
    stage_d_jobs = controller.plan_cohort_list_schedule(
        stage_key="stage_d_independent_replay",
        cohorts=stage_d_cohorts,
        entrants=entrant_records,
        start_order_index=len(stage_a_jobs) + len(stage_b_jobs) + len(stage_c_jobs) + 1,
        cohort_start_index=(len(stage_a_ds) * len(stage_a_seeds)) + (len(stage_b_raw) * len(stage_b_seeds)) + len(stage_c_cohorts),
        remainder_offset=rem_after_c,
    )

    all_jobs = stage_a_jobs + stage_b_jobs + stage_c_jobs + stage_d_jobs
    fairness = controller.verify_fairness_invariants(all_jobs, require_position_balance=True)
    stage_summaries = {
        stage_name: AdaptiveBenchmarkController.summarize_position_balance(stage_jobs)
        for stage_name, stage_jobs in (
            ("stage_a_screening", stage_a_jobs),
            ("stage_b_confirmatory", stage_b_jobs),
            ("stage_c_robustness", stage_c_jobs),
            ("stage_d_independent_replay", stage_d_jobs),
        )
    }
    if not all(summary["balanced"] for summary in stage_summaries.values()):
        raise RuntimeError(f"Per-stage positional balance invariant failed: {stage_summaries}")

    tasks = [_job_to_control_task(job, campaign_id=campaign_id, digests=digests) for job in all_jobs]
    if len(tasks) != 1350:
        raise RuntimeError(f"Frozen scheduled task total mismatch: expected 1350, got {len(tasks)}")

    frozen_config_sha256 = _canonical_frozen_config_digest(
        eligible_entrants=eligible_entrants,
        datasets=datasets,
        budget_doc=budget_doc,
    )
    task_manifest_sha256 = AdaptiveBenchmarkController.compute_task_manifest_digest(tasks)
    return {
        "campaign_id": campaign_id,
        "scheduler_version": controller.scheduler_version,
        "frozen_config_sha256": frozen_config_sha256,
        "schedule_sha256": fairness["schedule_sha256"],
        "task_manifest_sha256": task_manifest_sha256,
        "total_tasks": len(tasks),
        "total_cohorts": fairness["total_cohorts"],
        "eligible_entrants": eligible_entrants,
        "fairness": fairness,
        "stage_summaries": stage_summaries,
        "decision_log": list(controller.decision_log),
        "tasks": tasks,
        "digests": digests,
    }


def build_frozen_tasks(
    repo_root: Path,
    campaign_id: str,
    *,
    require_qualified_digests: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Build the full 1,350-task frozen GC2 schedule (640 A + 600 B + 80 C + 30 D)."""
    plan = build_frozen_schedule_plan(
        repo_root,
        campaign_id,
        require_qualified_digests=require_qualified_digests,
    )
    return plan["tasks"], plan["digests"]


def write_status_files(
    *,
    runtime_dir: Path,
    journal: SupervisorJournal,
    control_plane_url: str,
    campaign_id: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    state = journal.get_state()
    overview: dict[str, Any] = {}
    health: dict[str, Any] = {}
    cp_ok = False
    try:
        _, health = _local_http_json("GET", f"{control_plane_url}/api/v2/health", timeout_s=5.0)
        _, overview = _local_http_json(
            "GET",
            f"{control_plane_url}/api/v2/overview?campaign_id={urllib.parse.quote(campaign_id)}",
            timeout_s=5.0,
        )
        cp_ok = True
    except Exception as exc:
        overview = {"error": _scrub_text_and_urls(str(exc))}

    disk = shutil.disk_usage(runtime_dir)
    status_doc = {
        "updated_utc": utc_now(),
        "deployment_profile": "SELF_HOSTED_LOCAL",
        "access_mode": "LOCAL_PRIVATE_127_0_0_1",
        "supervisor_state": state,
        "campaign_id": campaign_id,
        "control_plane_reachable": cp_ok,
        "control_plane_url": control_plane_url,
        "read_only": health.get("read_only"),
        "event_chain": health.get("event_chain"),
        "overview": overview,
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "ram_available_gb": round(_available_ram_gb(), 2),
        "blocker_reason": journal.get_meta("blocker_reason", ""),
        "canary_campaign_id": journal.get_meta("canary_campaign_id", ""),
        "canary_status": journal.get_meta("canary_status", ""),
        "qualification_status": journal.get_meta("qualification_status", ""),
        "recent_events": journal.list_events(10),
        **(extra or {}),
    }
    json_path = runtime_dir / "GC2_LOCAL_STATUS.json"
    md_path = runtime_dir / "GC2_LOCAL_STATUS.md"
    json_path.write_text(json.dumps(status_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    counts = overview.get("state_counts", {})
    md_lines = [
        "# AMDE GC2 Self-Hosted Local Status",
        "",
        f"- **Updated UTC:** `{status_doc['updated_utc']}`",
        f"- **Deployment Profile:** `SELF_HOSTED_LOCAL` (`{status_doc['access_mode']}`)",
        f"- **Supervisor State:** `{state}`",
        f"- **Campaign ID:** `{campaign_id}`",
        f"- **Control Plane Reachable:** `{cp_ok}` (`{control_plane_url}`)",
        f"- **Event Chain Valid:** `{(health.get('event_chain') or {}).get('valid')}` (checked `{((health.get('event_chain') or {}).get('checked_events'))}` events)",
        f"- **Disk Free:** `{status_doc['disk_free_gb']} GiB` | **RAM Available:** `{status_doc['ram_available_gb']} GiB`",
        f"- **Tasks:** Queued `{counts.get('QUEUED', 0)}` | Running `{overview.get('running_jobs', 0)}` | Completed `{overview.get('completed_jobs', 0)}` | Failed `{overview.get('failed_jobs', 0)}`",
    ]
    if status_doc["canary_status"]:
        md_lines.append(f"- **Canary Status:** `{status_doc['canary_status']}` (`{status_doc['canary_campaign_id']}`)")
    if status_doc["blocker_reason"]:
        md_lines.append(f"- **Blocker / Hold Reason:** `{status_doc['blocker_reason']}`")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return status_doc


def seed_control_plane_metadata(
    *,
    repo_root: Path,
    control_plane_url: str,
    admin_token: str,
) -> dict[str, Any]:
    competitors, datasets, _ = _load_frozen_metadata(repo_root)
    _, res = _local_http_json(
        "POST",
        f"{control_plane_url}/api/v2/control/seed-metadata",
        headers={"Authorization": f"Bearer {admin_token}"},
        body={"competitors": competitors, "datasets": datasets},
    )
    return res


def run_preflight(
    *,
    repo_root: Path,
    staging_dir: Path,
    runtime_dir: Path,
    control_plane_url: str,
    admin_token: str,
    referee_secret: str,
    journal: SupervisorJournal,
    require_gvisor: bool = True,
) -> tuple[bool, str]:
    journal.record_event("PREFLIGHT", "PREFLIGHT_START", {"staging_dir": str(staging_dir)})
    if not admin_token or not referee_secret or len(admin_token) < 24 or len(referee_secret) < 24 or admin_token == referee_secret:
        return False, "Missing or non-distinct local admin/referee secrets (>=24 chars each required)."

    disk = shutil.disk_usage(runtime_dir)
    if disk.free < MIN_FREE_DISK_BYTES:
        return False, f"Insufficient free disk space: {disk.free / (1024**3):.2f} GiB < 10 GiB required."

    if not staging_dir.exists() or len(list(staging_dir.glob("oml_*"))) < 62:
        return False, f"Protected local staging directory incomplete at {staging_dir}."

    try:
        _, health = _local_http_json("GET", f"{control_plane_url}/api/v2/health", timeout_s=10.0)
    except Exception as exc:
        return False, f"Local Control Plane unreachable at {control_plane_url}: {exc}"

    if health.get("deployment_profile") != "SELF_HOSTED_LOCAL" or health.get("read_only") is not False:
        return False, "Control Plane is not running in writable SELF_HOSTED_LOCAL mode."
    if not (health.get("event_chain") or {}).get("valid"):
        return False, "Control Plane D1 event chain failed integrity verification."
    if not health.get("local_d1") or not health.get("local_r2"):
        return False, "Control Plane reported missing local D1 or local R2 binding."

    try:
        build_frozen_tasks(repo_root, "AMDE-GC2-ULTIMATE-001", require_qualified_digests=require_gvisor)
    except Exception as exc:
        return False, f"Frozen registry/manifest/image verification failed: {exc}"

    if require_gvisor:
        gvisor_ok, gvisor_detail = probe_live_gvisor_runtime()
        if not gvisor_ok:
            return False, f"gVisor runsc runtime verification failed closed: {gvisor_detail}"
        journal.set_meta("gvisor_probe", gvisor_detail)

    journal.set_meta("blocker_reason", "")
    journal.record_event("PREFLIGHT", "PREFLIGHT_PASSED", {"require_gvisor": require_gvisor})
    return True, "OK"


def run_canary(
    *,
    repo_root: Path,
    staging_dir: Path,
    runtime_dir: Path,
    control_plane_url: str,
    admin_token: str,
    referee_secret: str,
    journal: SupervisorJournal,
    canary_campaign_id: str | None = None,
    use_container: bool = True,
    require_gvisor: bool = True,
) -> dict[str, Any]:
    """Run a separate DEMO_NON_OFFICIAL canary through Worker API -> R2 -> RemoteReferee -> D1."""
    cid = canary_campaign_id or f"GC2-CANARY-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    journal.record_event("CANARY", "CANARY_START", {"canary_campaign_id": cid, "require_gvisor": require_gvisor})
    seed_control_plane_metadata(repo_root=repo_root, control_plane_url=control_plane_url, admin_token=admin_token)

    if use_container and require_gvisor:
        ok, detail = probe_live_gvisor_runtime()
        if not ok:
            raise RuntimeError(f"Canary gVisor runtime check failed closed: {detail}")

    _, official_before = _local_http_json("GET", f"{control_plane_url}/api/v2/overview", timeout_s=10.0)
    task_id = f"{cid}_stage_a_screening_amde_v7_1_automl_oml_diabetes_s101"
    task_def = {
        "task_id": task_id[:128],
        "stage": "stage_a_screening",
        "entrant_id": "amde_v7_1_automl",
        "dataset_id": "oml_diabetes",
        "task_type": "binary",
        "category": "iid_classification",
        "primary_metric": "roc_auc",
        "split_kind": "iid",
        "tier": "small",
        "budget_s": 10,
        "seed": 101,
        "shard_id": 0,
        "order_index": 1,
    }
    _local_http_json(
        "POST",
        f"{control_plane_url}/api/v2/control/campaigns/enqueue",
        headers={"Authorization": f"Bearer {admin_token}"},
        body={"campaign_id": cid, "officiality": "DEMO_NON_OFFICIAL", "tasks": [task_def]},
    )
    _, wt_resp = _local_http_json(
        "POST",
        f"{control_plane_url}/api/v2/control/local/worker-token",
        headers={"Authorization": f"Bearer {admin_token}"},
        body={"worker_id": "w_local_canary_1", "campaign_id": cid, "officiality": "DEMO_NON_OFFICIAL"},
    )
    _, rt_resp = _local_http_json(
        "POST",
        f"{control_plane_url}/api/v2/control/local/referee-session",
        headers={"Authorization": f"Bearer {admin_token}", "X-GC2-Referee-Secret": referee_secret},
        body={"referee_id": "gc2_local_canary_referee", "campaign_id": cid},
    )

    worker = FederatedWorkerClient(
        worker_id="w_local_canary_1",
        provider="self_hosted_wsl2_canary",
        auth_state=ProviderAuthState.AUTHENTICATED,
        runtime_qualification=(
            RuntimeQualificationState.QUALIFIED_GVISOR_SANDBOXED
            if (use_container and require_gvisor)
            else RuntimeQualificationState.UNQUALIFIED
        ),
        official_auth=OfficialExecutionAuth.NON_OFFICIAL_ONLY,
        control_plane_url=control_plane_url,
        control_token=str(wt_resp["worker_token"]),
        allow_insecure_http=True,
    )
    leased = worker.lease_next(campaign_id=cid, officiality="DEMO_NON_OFFICIAL", lease_ttl_s=300)
    if not leased:
        raise RuntimeError(f"Failed to lease canary task from {cid}")

    runner = GC2CampaignRunner(
        repo_root=repo_root,
        store=ObservatoryStore(runtime_dir / "canary_runner_local.sqlite"),
        evidence_root=runtime_dir / "canary_evidence",
        campaign_id=cid,
        officiality=DataOfficiality.DEMO_NON_OFFICIAL.value,
        staging_dir=staging_dir,
    )
    executed = runner.execute_worker_task(
        leased,
        worker_id="w_local_canary_1",
        use_container=use_container,
        require_gvisor=require_gvisor,
    )
    art = executed["artifact"]
    art["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(art)
    up = worker.submit_prediction_artifact(
        task_id=str(leased["task_id"]),
        attempt_number=int(leased["attempt_number"]),
        artifact=art,
        transport="r2",
    )

    ref_cli = RemoteRefereeClient(
        control_plane_url=control_plane_url,
        referee_token=str(rt_resp["referee_token"]),
        repo_root=repo_root,
        staging_dir=staging_dir,
        evidence_root=runtime_dir / "canary_referee_evidence",
        referee_id="gc2_local_canary_referee",
        allow_insecure_http=True,
    )
    eval_res = ref_cli.run_until_empty(
        task_id=str(leased["task_id"]),
        campaign_id=cid,
        officiality="DEMO_NON_OFFICIAL",
        max_tasks=1,
    )
    if not eval_res or eval_res[0].get("state") != "COMPLETED":
        raise RuntimeError(f"Canary referee evaluation did not complete cleanly: {eval_res}")

    # Verify runs + publish non-official Option-A snapshot to demo leaderboard view
    _, demo_runs = _local_http_json(
        "GET",
        f"{control_plane_url}/api/v2/runs?officiality=demo&campaign_id={urllib.parse.quote(cid)}",
        timeout_s=10.0,
    )
    _, _, _ = None, None, None
    runs_list = demo_runs.get("runs") or []
    if not runs_list or runs_list[0].get("referee_evaluated") is not True:
        raise RuntimeError(f"Canary run missing referee_evaluated=True in D1: {demo_runs}")

    _, _, eligible_entrants = _load_frozen_metadata(repo_root)
    analysis = compute_gc2_leaderboards_and_verdict(
        runs_list,
        eligible_entrants=eligible_entrants,
        expected_stage_b_datasets=["oml_diabetes"],
    )
    lb_payload = {
        "verdict": analysis.get("verdict", "INCOMPLETE"),
        "exploratory_only": True,
        "reason": f"Non-official canary verification ({cid})",
        "refereed_run_count": len(runs_list),
        "leaderboards": analysis.get("leaderboards", {}),
        "pairwise_vs_leader": analysis.get("pairwise_vs_leader", {}),
    }
    _local_http_json(
        "POST",
        f"{control_plane_url}/api/v2/control/local/leaderboards/publish",
        headers={"Authorization": f"Bearer {admin_token}", "X-GC2-Referee-Secret": referee_secret},
        body={
            "campaign_id": cid,
            "officiality": "DEMO_NON_OFFICIAL",
            "stage": "StageB",
            "payload": lb_payload,
        },
    )
    _, demo_lb = _local_http_json(
        "GET",
        f"{control_plane_url}/api/v2/leaderboards?officiality=demo&campaign_id={urllib.parse.quote(cid)}&stage=StageB",
        timeout_s=10.0,
    )
    _, official_after = _local_http_json("GET", f"{control_plane_url}/api/v2/overview", timeout_s=10.0)
    _, health_after = _local_http_json("GET", f"{control_plane_url}/api/v2/health", timeout_s=10.0)

    if int(official_after.get("total_recorded_runs", 0)) != int(official_before.get("total_recorded_runs", 0)):
        raise RuntimeError("Canary polluted official overview total_recorded_runs!")

    summary = {
        "canary_campaign_id": cid,
        "task_id": str(leased["task_id"]),
        "execution_kind": art.get("execution_kind"),
        "upload_state": up.get("state"),
        "artifact_sha256": up.get("artifact_sha256"),
        "prediction_artifact_sha256": art.get("prediction_artifact_sha256"),
        "referee_state": eval_res[0].get("state"),
        "score": runs_list[0].get("score"),
        "skill_score": runs_list[0].get("skill_score"),
        "leaderboard_status": demo_lb.get("analysis_status"),
        "event_chain_valid": (health_after.get("event_chain") or {}).get("valid"),
        "checked_events": (health_after.get("event_chain") or {}).get("checked_events"),
        "official_runs_before": official_before.get("total_recorded_runs"),
        "official_runs_after": official_after.get("total_recorded_runs"),
    }
    journal.set_meta("canary_campaign_id", cid)
    journal.set_meta("canary_status", f"PASSED ({art.get('execution_kind')})")
    journal.record_event("CANARY", "CANARY_PASSED", summary)
    return summary


def run_qualification(
    *,
    repo_root: Path,
    control_plane_url: str,
    admin_token: str,
    journal: SupervisorJournal,
) -> dict[str, Any]:
    journal.record_event("QUALIFICATION", "QUALIFICATION_START", {})
    gvisor_ok, gvisor_detail = probe_live_gvisor_runtime()
    if not gvisor_ok:
        raise RuntimeError(f"gVisor qualification failed closed: {gvisor_detail}")

    img_doc = json.loads((repo_root / "docker" / "gc2" / "image_manifest.json").read_text(encoding="utf-8"))
    _, _, eligible_entrants = _load_frozen_metadata(repo_root)
    qualified_images = [
        img
        for img in img_doc.get("images", [])
        if img.get("entrant_id") in eligible_entrants
        and img.get("runtime_used") == "runsc"
        and img.get("container_smoke_passed") is True
        and str(img.get("image_digest") or "").startswith("sha256:")
    ]
    if len(qualified_images) != len(eligible_entrants):
        raise RuntimeError(f"Expected {len(eligible_entrants)} runsc-qualified images, found {len(qualified_images)}")

    head_sha = _current_head_sha(repo_root) or ("0" * 40)
    first_ref = str(qualified_images[0].get("image_ref") or qualified_images[0].get("image_tag") or "")
    canary_ok, canary_detail = probe_live_gvisor_runtime(verify_canary=True, canary_image=first_ref)
    if not canary_ok:
        raise RuntimeError(f"Live runsc container execution failed: {canary_detail}")

    report = {
        "qualification_status": "QUALIFIED_GVISOR_SANDBOXED",
        "local_gvisor_verified": True,
        "candidate_sha": head_sha,
        "images": qualified_images,
    }
    _, res = _local_http_json(
        "POST",
        f"{control_plane_url}/api/v2/control/local/qualifications/register",
        headers={"Authorization": f"Bearer {admin_token}"},
        body={"report": report},
    )
    journal.set_meta("qualification_status", "QUALIFIED_GVISOR_SANDBOXED")
    journal.record_event("READY_FOR_OPENING", "QUALIFICATION_PASSED", res)
    return res


def _verify_neutral_resume_provenance(
    *,
    repo_root: Path,
    campaign_id: str,
    provenance: dict[str, Any],
    runtime_dir: Path | None,
) -> dict[str, Any]:
    sched_ver = str(provenance.get("scheduler_version") or "")
    if sched_ver != AdaptiveBenchmarkController.scheduler_version:
        raise ValueError(
            f"Unsupported scheduler_version={sched_ver!r} on resume of {campaign_id!r}; "
            f"open a new campaign_id with {AdaptiveBenchmarkController.scheduler_version!r}."
        )
    stored_sched_sha = str(provenance.get("stored_schedule_sha256") or "").lower()
    stored_manifest_sha = str(provenance.get("stored_task_manifest_sha256") or "").lower()
    stored_cfg_sha = str(provenance.get("stored_frozen_config_sha256") or "").lower()
    recomp_sched_sha = str(provenance.get("recomputed_schedule_sha256") or "").lower()
    recomp_manifest_sha = str(provenance.get("recomputed_task_manifest_sha256") or "").lower()

    if len(stored_sched_sha) != 64 or len(stored_manifest_sha) != 64 or len(stored_cfg_sha) != 64:
        raise ValueError(f"Incomplete neutral provenance hashes on resume of {campaign_id!r}; fail closed.")
    if not provenance.get("order_indices_contiguous"):
        raise ValueError(f"Non-contiguous D1 order_index detected on resume of {campaign_id!r}; fail closed.")
    if stored_sched_sha != recomp_sched_sha:
        raise ValueError(
            f"D1 schedule_sha256 mismatch on resume of {campaign_id!r}: "
            f"stored={stored_sched_sha} != recomputed={recomp_sched_sha}"
        )
    if stored_manifest_sha != recomp_manifest_sha:
        raise ValueError(
            f"D1 task_manifest_sha256 mismatch on resume of {campaign_id!r}: "
            f"stored={stored_manifest_sha} != recomputed={recomp_manifest_sha}"
        )

    canonical_plan = build_frozen_schedule_plan(repo_root, campaign_id, require_qualified_digests=False)
    if stored_cfg_sha != canonical_plan["frozen_config_sha256"]:
        raise ValueError(
            f"frozen_config_sha256 mismatch on resume of {campaign_id!r}: "
            f"stored={stored_cfg_sha} != expected={canonical_plan['frozen_config_sha256']}"
        )
    if stored_sched_sha != canonical_plan["schedule_sha256"]:
        raise ValueError(
            f"Neutral schedule_sha256 differs from canonical plan on resume of {campaign_id!r}."
        )

    if runtime_dir is not None:
        sched_path = runtime_dir / f"frozen_schedule_{campaign_id}.json"
        if not sched_path.exists():
            raise ValueError(
                f"Persisted frozen schedule artifact missing at {sched_path}; cannot verify neutral resume provenance."
            )
        persisted = json.loads(sched_path.read_text(encoding="utf-8"))
        persisted_tasks = list(persisted.get("tasks") or [])
        persisted_sched_sha = AdaptiveBenchmarkController.compute_schedule_digest(persisted_tasks)
        persisted_manifest_sha = AdaptiveBenchmarkController.compute_task_manifest_digest(persisted_tasks)
        if (
            persisted.get("scheduler_version") != AdaptiveBenchmarkController.scheduler_version
            or persisted.get("schedule_sha256") != stored_sched_sha
            or persisted.get("task_manifest_sha256") != stored_manifest_sha
            or persisted.get("frozen_config_sha256") != stored_cfg_sha
            or persisted_sched_sha != stored_sched_sha
            or persisted_manifest_sha != stored_manifest_sha
        ):
            raise ValueError(f"Persisted schedule artifact {sched_path} failed provenance verification on resume.")

    return {
        "resumed": True,
        "campaign_id": campaign_id,
        "classification": "NEUTRAL_PROVENANCE_VERIFIED",
        "neutral_scheduler_verified": True,
        "scheduler_version": sched_ver,
        "schedule_sha256": stored_sched_sha,
        "task_manifest_sha256": stored_manifest_sha,
        "frozen_config_sha256": stored_cfg_sha,
    }


def ensure_official_campaign_opened(
    *,
    repo_root: Path,
    control_plane_url: str,
    admin_token: str,
    campaign_id: str,
    journal: SupervisorJournal,
    runtime_dir: Path | None = None,
    require_neutral_on_resume: bool = False,
) -> dict[str, Any]:
    seed_control_plane_metadata(repo_root=repo_root, control_plane_url=control_plane_url, admin_token=admin_token)
    _, overview = _local_http_json(
        "GET",
        f"{control_plane_url}/api/v2/overview?campaign_id={urllib.parse.quote(campaign_id)}",
        timeout_s=10.0,
    )
    if overview.get("campaign_id") == campaign_id and overview.get("officiality") == "OFFICIAL_SANDBOXED":
        _, provenance = _local_http_json(
            "GET",
            f"{control_plane_url}/api/v2/campaigns/schedule-provenance?campaign_id={urllib.parse.quote(campaign_id)}",
            timeout_s=10.0,
        )
        raw_ver = provenance.get("scheduler_version")
        raw_prov = provenance.get("schedule_provenance")
        has_any_neutral = any(
            [
                raw_ver not in (None, "", "LEGACY_FIXED_ORDER", "2.0.0"),
                provenance.get("stored_schedule_sha256") is not None,
                provenance.get("stored_task_manifest_sha256") is not None,
                provenance.get("stored_frozen_config_sha256") is not None,
                raw_prov not in (None, "", "LEGACY_FIXED_ORDER"),
            ]
        )
        if has_any_neutral:
            res = _verify_neutral_resume_provenance(
                repo_root=repo_root,
                campaign_id=campaign_id,
                provenance=provenance,
                runtime_dir=runtime_dir,
            )
            journal.set_meta("schedule_classification", res["classification"])
            journal.set_meta("neutral_scheduler_verified", "true")
            journal.record_event("OFFICIALLY_OPENED", "OFFICIAL_CAMPAIGN_RESUMED", res)
            return res

        # Case B: Existing legacy campaign without neutral scheduler claims (e.g., AMDE-GC2-ULTIMATE-001)
        task_count = int(provenance.get("task_count") or 0)
        if task_count != 1350 or not provenance.get("order_indices_contiguous"):
            raise ValueError(
                f"Campaign {campaign_id!r} lacks complete valid tasks or provenance (task_count={task_count}); "
                "fail closed rather than claiming neutral or valid legacy state. Use a new campaign_id."
            )
        if require_neutral_on_resume:
            raise ValueError(
                f"Campaign {campaign_id!r} is LEGACY_FIXED_ORDER and does not satisfy neutral scheduler provenance; "
                "create a new campaign_id with 2.2.0-neutral-balanced-latin."
            )
        legacy_res = {
            "resumed": True,
            "campaign_id": campaign_id,
            "classification": "LEGACY_FIXED_ORDER",
            "neutral_scheduler_verified": False,
            "legacy_fixed_order": True,
            "scheduler_version": "LEGACY_FIXED_ORDER",
            "task_count": task_count,
            "recomputed_task_manifest_sha256": provenance.get("recomputed_task_manifest_sha256"),
        }
        journal.set_meta("schedule_classification", "LEGACY_FIXED_ORDER")
        journal.set_meta("neutral_scheduler_verified", "false")
        journal.record_event("OFFICIALLY_OPENED", "OFFICIAL_CAMPAIGN_RESUMED", legacy_res)
        return legacy_res

    plan = build_frozen_schedule_plan(repo_root, campaign_id, require_qualified_digests=True)
    tasks = plan["tasks"]
    if runtime_dir is not None:
        sched_path = runtime_dir / f"frozen_schedule_{campaign_id}.json"
        sched_payload = {
            "campaign_id": campaign_id,
            "scheduler_version": plan["scheduler_version"],
            "frozen_config_sha256": plan["frozen_config_sha256"],
            "schedule_sha256": plan["schedule_sha256"],
            "task_manifest_sha256": plan["task_manifest_sha256"],
            "total_tasks": plan["total_tasks"],
            "total_cohorts": plan["total_cohorts"],
            "fairness": plan["fairness"],
            "stage_summaries": plan["stage_summaries"],
            "tasks": tasks,
        }
        tmp_sched = sched_path.with_suffix(".tmp")
        tmp_sched.write_text(json.dumps(sched_payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_sched, sched_path)

    _, enq = _local_http_json(
        "POST",
        f"{control_plane_url}/api/v2/control/campaigns/enqueue",
        headers={"Authorization": f"Bearer {admin_token}"},
        body={
            "campaign_id": campaign_id,
            "officiality": "OFFICIAL_SANDBOXED",
            "scheduler_version": plan["scheduler_version"],
            "schedule_sha256": plan["schedule_sha256"],
            "task_manifest_sha256": plan["task_manifest_sha256"],
            "frozen_config_sha256": plan["frozen_config_sha256"],
            "spec": {
                "officiality": "OFFICIAL_SANDBOXED",
                "scheduler_version": plan["scheduler_version"],
                "schedule_sha256": plan["schedule_sha256"],
                "task_manifest_sha256": plan["task_manifest_sha256"],
                "frozen_config_sha256": plan["frozen_config_sha256"],
                "total_cohorts": plan["total_cohorts"],
                "stage_summaries": plan["stage_summaries"],
                "fairness_verified": plan["fairness"]["fair"],
                "position_balance_max_min_diff": plan["fairness"]["max_min_diff_overall"],
            },
            "tasks": tasks,
        },
        timeout_s=60.0,
    )
    journal.set_meta("schedule_classification", "NEUTRAL_PROVENANCE_VERIFIED")
    journal.set_meta("neutral_scheduler_verified", "true")
    journal.record_event("OFFICIALLY_OPENED", "OFFICIAL_CAMPAIGN_OPENED", enq)
    return enq


def publish_provisional_leaderboard(
    *,
    repo_root: Path,
    runtime_dir: Path,
    control_plane_url: str,
    admin_token: str,
    referee_secret: str,
    campaign_id: str,
) -> dict[str, Any] | None:
    """Publish genuine Referee-verified provisional standings without marking INCOMPLETE campaigns as final."""
    import gc2_final_report as gfr

    lb_doc, _, _, _ = gfr.compute_campaign_leaderboard_doc(
        repo_root=repo_root,
        control_plane_url=control_plane_url,
        campaign_id=campaign_id,
        provisional=True,
    )
    if int(lb_doc.get("refereed_run_count", 0)) < 1:
        return None
    try:
        _, existing_lb = _local_http_json(
            "GET",
            f"{control_plane_url.rstrip('/')}/api/v2/leaderboards?campaign_id={urllib.parse.quote(campaign_id)}&stage=StageB",
            timeout_s=10.0,
        )
        new_ver = str(lb_doc.get("ranking_implementation_version") or "2.1.0-common-cohort")
        old_ver = str(existing_lb.get("ranking_implementation_version") or "2.0.0-legacy")
        if existing_lb.get("leaderboards") and int(existing_lb.get("refereed_run_count") or 0) > 0 and old_ver != new_ver:
            hist_dir = runtime_dir / "leaderboard_history"
            hist_dir.mkdir(parents=True, exist_ok=True)
            ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            hist_path = hist_dir / f"StageB_{old_ver}_{ts_tag}.json"
            hist_path.write_text(json.dumps(existing_lb, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except Exception:
        pass
    (runtime_dir / "provisional_leaderboard.json").write_text(
        json.dumps(lb_doc, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _local_http_json(
        "POST",
        f"{control_plane_url.rstrip('/')}/api/v2/control/local/leaderboards/publish",
        headers={"Authorization": f"Bearer {admin_token}", "X-GC2-Referee-Secret": referee_secret},
        body={
            "campaign_id": campaign_id,
            "officiality": "OFFICIAL_SANDBOXED",
            "stage": "StageB",
            "payload": lb_doc,
        },
    )
    return lb_doc


def finalize_campaign(
    *,
    repo_root: Path,
    runtime_dir: Path,
    control_plane_url: str,
    admin_token: str,
    referee_secret: str,
    campaign_id: str,
    journal: SupervisorJournal,
    allow_incomplete_snapshot: bool = False,
) -> dict[str, Any]:
    import gc2_final_report as gfr

    journal.record_event("FINALIZING", "FINALIZATION_START", {"campaign_id": campaign_id})
    out_dir = runtime_dir / "final_bundle"
    lb_doc = gfr.generate_final_bundle(
        repo_root=repo_root,
        control_plane_url=control_plane_url,
        campaign_id=campaign_id,
        out_dir=out_dir,
        allow_incomplete_snapshot=allow_incomplete_snapshot,
    )
    _local_http_json(
        "POST",
        f"{control_plane_url}/api/v2/control/local/leaderboards/publish",
        headers={"Authorization": f"Bearer {admin_token}", "X-GC2-Referee-Secret": referee_secret},
        body={
            "campaign_id": campaign_id,
            "officiality": "OFFICIAL_SANDBOXED",
            "stage": "StageB",
            "payload": lb_doc,
        },
    )
    journal.record_event("COMPLETED", "FINALIZATION_COMPLETED", {"verdict": lb_doc.get("verdict"), "out_dir": str(out_dir)})
    return lb_doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GC2 Self-Hosted Deterministic Campaign Supervisor")
    parser.add_argument(
        "command",
        nargs="?",
        default="start",
        choices=["preflight", "canary", "qualify", "start", "status", "pause", "resume", "finalize"],
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--staging-dir", type=Path, default=Path("/mnt/c/Users/Admin/Downloads/AMDE_GC2_STAGED_DATA"))
    parser.add_argument("--runtime-dir", type=Path, default=REPO_ROOT / ".gc2_local_runtime")
    parser.add_argument("--control-plane-url", default="http://127.0.0.1:8787")
    parser.add_argument("--campaign-id", default="AMDE-GC2-ULTIMATE-001")
    parser.add_argument("--max-iterations", type=int, default=0, help="0 = run until terminal completion or pause")
    parser.add_argument("--dry-preflight-only", action="store_true")
    parser.add_argument("--allow-adapter-canary", action="store_true", help="Non-official canary without runsc container")
    parser.add_argument("--allow-incomplete-snapshot", action="store_true")
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    runtime_dir = args.runtime_dir.resolve()
    runtime_dir.mkdir(parents=True, exist_ok=True)
    cp_url = args.control_plane_url.rstrip("/")
    logger, log_handler = _setup_logger(runtime_dir / "logs" / "gc2_supervisor.log")
    try:
        return _run_main_command(args, repo_root=repo_root, runtime_dir=runtime_dir, cp_url=cp_url, logger=logger)
    finally:
        logger.removeHandler(log_handler)
        try:
            log_handler.close()
        except Exception:
            pass


def _load_local_dev_vars(repo_root: Path, cp_url: str) -> tuple[str, str]:
    admin_tok = os.environ.get("GC2_ADMIN_TOKEN", "").strip()
    ref_sec = os.environ.get("GC2_SELF_HOSTED_REFEREE_SECRET", "").strip()
    parsed = urllib.parse.urlparse(cp_url)
    if (not admin_tok or not ref_sec) and parsed.hostname in ("127.0.0.1", "localhost"):
        dev_vars = repo_root / "infra" / "cloudflare-gc2" / ".dev.vars"
        if dev_vars.is_file():
            for line in dev_vars.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip()
                if k == "GC2_ADMIN_TOKEN" and not admin_tok:
                    admin_tok = v
                elif k == "GC2_SELF_HOSTED_REFEREE_SECRET" and not ref_sec:
                    ref_sec = v
    return admin_tok, ref_sec


def _run_main_command(
    args: argparse.Namespace,
    *,
    repo_root: Path,
    runtime_dir: Path,
    cp_url: str,
    logger: logging.Logger,
) -> int:
    journal = SupervisorJournal(runtime_dir / "supervisor_state.sqlite")
    admin_tok, ref_sec = _load_local_dev_vars(repo_root, cp_url)
    pause_flag = runtime_dir / "PAUSE.flag"

    if args.command == "status":
        doc = write_status_files(runtime_dir=runtime_dir, journal=journal, control_plane_url=cp_url, campaign_id=args.campaign_id)
        print(json.dumps(doc, indent=2, sort_keys=True))
        return 0

    if args.command == "pause":
        pause_flag.write_text(utc_now() + "\n", encoding="utf-8")
        journal.record_event("PAUSED", "PAUSE_REQUESTED", {})
        doc = write_status_files(runtime_dir=runtime_dir, journal=journal, control_plane_url=cp_url, campaign_id=args.campaign_id)
        print(json.dumps({"state": doc["supervisor_state"], "pause_flag": str(pause_flag)}))
        return 0

    if args.command == "resume":
        if pause_flag.exists():
            pause_flag.unlink()
        args.command = "start"

    if args.command == "canary":
        ok, msg = run_preflight(
            repo_root=repo_root,
            staging_dir=args.staging_dir.resolve(),
            runtime_dir=runtime_dir,
            control_plane_url=cp_url,
            admin_token=admin_tok,
            referee_secret=ref_sec,
            journal=journal,
            require_gvisor=not args.allow_adapter_canary,
        )
        if not ok:
            journal.set_meta("blocker_reason", msg)
            journal.record_event("BLOCKED", "CANARY_PREFLIGHT_BLOCKED", {"reason": msg})
            write_status_files(runtime_dir=runtime_dir, journal=journal, control_plane_url=cp_url, campaign_id=args.campaign_id)
            print(json.dumps({"state": "BLOCKED", "reason": msg}))
            return 2
        res = run_canary(
            repo_root=repo_root,
            staging_dir=args.staging_dir.resolve(),
            runtime_dir=runtime_dir,
            control_plane_url=cp_url,
            admin_token=admin_tok,
            referee_secret=ref_sec,
            journal=journal,
            use_container=not args.allow_adapter_canary,
            require_gvisor=not args.allow_adapter_canary,
        )
        write_status_files(runtime_dir=runtime_dir, journal=journal, control_plane_url=cp_url, campaign_id=args.campaign_id)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.command == "finalize":
        doc = finalize_campaign(
            repo_root=repo_root,
            runtime_dir=runtime_dir,
            control_plane_url=cp_url,
            admin_token=admin_tok,
            referee_secret=ref_sec,
            campaign_id=args.campaign_id,
            journal=journal,
            allow_incomplete_snapshot=bool(args.allow_incomplete_snapshot),
        )
        write_status_files(runtime_dir=runtime_dir, journal=journal, control_plane_url=cp_url, campaign_id=args.campaign_id)
        print(json.dumps({"verdict": doc.get("verdict"), "refereed_run_count": doc.get("refereed_run_count")}))
        return 0

    ok, msg = run_preflight(
        repo_root=repo_root,
        staging_dir=args.staging_dir.resolve(),
        runtime_dir=runtime_dir,
        control_plane_url=cp_url,
        admin_token=admin_tok,
        referee_secret=ref_sec,
        journal=journal,
        require_gvisor=True,
    )
    if not ok:
        journal.set_meta("blocker_reason", msg)
        journal.record_event("BLOCKED", "PREFLIGHT_BLOCKED", {"reason": msg})
        write_status_files(runtime_dir=runtime_dir, journal=journal, control_plane_url=cp_url, campaign_id=args.campaign_id)
        logger.error("PREFLIGHT BLOCKED: %s", _scrub_text_and_urls(msg))
        print(json.dumps({"state": "BLOCKED", "reason": msg}))
        return 2

    if args.dry_preflight_only or args.command == "preflight":
        write_status_files(runtime_dir=runtime_dir, journal=journal, control_plane_url=cp_url, campaign_id=args.campaign_id)
        print(json.dumps({"state": journal.get_state(), "preflight": "PASS"}))
        return 0

    try:
        if not journal.get_meta("canary_status", "").startswith("PASSED"):
            run_canary(
                repo_root=repo_root,
                staging_dir=args.staging_dir.resolve(),
                runtime_dir=runtime_dir,
                control_plane_url=cp_url,
                admin_token=admin_tok,
                referee_secret=ref_sec,
                journal=journal,
                use_container=True,
                require_gvisor=True,
            )
        run_qualification(repo_root=repo_root, control_plane_url=cp_url, admin_token=admin_tok, journal=journal)
    except Exception as exc:
        err = _scrub_text_and_urls(str(exc))
        journal.set_meta("blocker_reason", err)
        journal.record_event("BLOCKED", "QUALIFICATION_OR_CANARY_BLOCKED", {"reason": err})
        write_status_files(runtime_dir=runtime_dir, journal=journal, control_plane_url=cp_url, campaign_id=args.campaign_id)
        logger.error("BLOCKED: %s", err)
        print(json.dumps({"state": "BLOCKED", "reason": err}))
        return 2

    if args.command == "qualify":
        write_status_files(runtime_dir=runtime_dir, journal=journal, control_plane_url=cp_url, campaign_id=args.campaign_id)
        print(json.dumps({"state": journal.get_state(), "qualification": "PASS"}))
        return 0

    ensure_official_campaign_opened(
        repo_root=repo_root,
        control_plane_url=cp_url,
        admin_token=admin_tok,
        campaign_id=args.campaign_id,
        journal=journal,
        runtime_dir=runtime_dir,
    )

    consecutive_transient = 0
    iterations = 0
    synced_provisional = False
    runner = GC2CampaignRunner(
        repo_root=repo_root,
        store=ObservatoryStore(runtime_dir / "runner_local.sqlite"),
        evidence_root=runtime_dir / "evidence",
        campaign_id=args.campaign_id,
        officiality=DataOfficiality.OFFICIAL_SANDBOXED.value,
        staging_dir=args.staging_dir.resolve(),
    )

    while True:
        if pause_flag.exists():
            journal.record_event("PAUSED", "PAUSE_FLAG_DETECTED", {})
            write_status_files(runtime_dir=runtime_dir, journal=journal, control_plane_url=cp_url, campaign_id=args.campaign_id)
            return 0
        if args.max_iterations and iterations >= args.max_iterations:
            write_status_files(runtime_dir=runtime_dir, journal=journal, control_plane_url=cp_url, campaign_id=args.campaign_id)
            return 0
        iterations += 1

        try:
            _, wt_resp = _local_http_json(
                "POST",
                f"{cp_url}/api/v2/control/local/worker-token",
                headers={"Authorization": f"Bearer {admin_tok}"},
                body={"worker_id": "w_local_wsl2_1", "campaign_id": args.campaign_id, "officiality": "OFFICIAL_SANDBOXED"},
            )
            _, rt_resp = _local_http_json(
                "POST",
                f"{cp_url}/api/v2/control/local/referee-session",
                headers={"Authorization": f"Bearer {admin_tok}", "X-GC2-Referee-Secret": ref_sec},
                body={"referee_id": "gc2_local_referee", "campaign_id": args.campaign_id},
            )
            worker = FederatedWorkerClient(
                worker_id="w_local_wsl2_1",
                provider="self_hosted_wsl2_gvisor",
                auth_state=ProviderAuthState.AUTHENTICATED,
                runtime_qualification=RuntimeQualificationState.QUALIFIED_GVISOR_SANDBOXED,
                official_auth=OfficialExecutionAuth.OFFICIAL_AUTHORIZED,
                control_plane_url=cp_url,
                control_token=str(wt_resp["worker_token"]),
                allow_insecure_http=True,
            )
            _local_http_json(
                "POST",
                f"{cp_url}/api/v2/control/tasks/reap",
                headers={"Authorization": f"Bearer {admin_tok}"},
                body={},
            )
            ref_cli = RemoteRefereeClient(
                control_plane_url=cp_url,
                referee_token=str(rt_resp["referee_token"]),
                repo_root=repo_root,
                staging_dir=args.staging_dir.resolve(),
                evidence_root=runtime_dir / "referee_evidence",
                referee_id="gc2_local_referee",
                allow_insecure_http=True,
            )
            # Drain any tasks left in EVALUATING from an interrupted run before leasing new work.
            drained = ref_cli.run_until_empty(
                campaign_id=args.campaign_id,
                officiality="OFFICIAL_SANDBOXED",
                max_tasks=10,
            )
            if not synced_provisional or drained:
                publish_provisional_leaderboard(
                    repo_root=repo_root,
                    runtime_dir=runtime_dir,
                    control_plane_url=cp_url,
                    admin_token=admin_tok,
                    referee_secret=ref_sec,
                    campaign_id=args.campaign_id,
                )
                synced_provisional = True
            leased = worker.lease_next(campaign_id=args.campaign_id, officiality="OFFICIAL_SANDBOXED", lease_ttl_s=900)
            if leased is None:
                _, ov_check = _local_http_json(
                    "GET",
                    f"{cp_url}/api/v2/overview?campaign_id={urllib.parse.quote(args.campaign_id)}",
                    timeout_s=10.0,
                )
                pending_jobs = int(ov_check.get("queued_jobs", 0)) + int(ov_check.get("running_jobs", 0))
                if pending_jobs > 0:
                    time.sleep(10.0)
                    continue
                finalize_campaign(
                    repo_root=repo_root,
                    runtime_dir=runtime_dir,
                    control_plane_url=cp_url,
                    admin_token=admin_tok,
                    referee_secret=ref_sec,
                    campaign_id=args.campaign_id,
                    journal=journal,
                    allow_incomplete_snapshot=False,
                )
                write_status_files(runtime_dir=runtime_dir, journal=journal, control_plane_url=cp_url, campaign_id=args.campaign_id)
                return 0

            planned_order_idx = leased.get("planned_order_index") or leased.get("order_index")
            lease_acquired_utc = str(leased.get("lease_acquired_utc") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
            retry_attempt = int(leased.get("retry_attempt") or leased["attempt_number"])
            journal.record_event(
                "RUNNING",
                "TASK_LEASED",
                {
                    "task_id": leased["task_id"],
                    "attempt": int(leased["attempt_number"]),
                    "retry_attempt": retry_attempt,
                    "planned_order_index": planned_order_idx,
                    "lease_acquired_utc": lease_acquired_utc,
                    "execution_concurrency_profile": "SERIAL_SINGLE_WORKER",
                },
            )
            hb_stop = threading.Event()

            def _heartbeat_loop() -> None:
                lease_ref = {
                    "task_id": str(leased["task_id"]),
                    "lease_id": str(leased["lease_id"]),
                    "attempt_number": int(leased["attempt_number"]),
                }
                while not hb_stop.wait(60.0):
                    try:
                        worker.heartbeat(active_leases=[lease_ref], lease_extend_s=600)
                    except Exception:
                        pass

            execution_started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
            hb_thread.start()
            try:
                executed = runner.execute_worker_task(
                    leased,
                    worker_id="w_local_wsl2_1",
                    use_container=True,
                    require_gvisor=True,
                )
            finally:
                hb_stop.set()
                hb_thread.join(timeout=2.0)
            execution_completed_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            journal.record_event(
                "RUNNING",
                "TASK_EXECUTION_TIMING",
                {
                    "task_id": str(leased["task_id"]),
                    "planned_order_index": planned_order_idx,
                    "lease_acquired_utc": lease_acquired_utc,
                    "execution_started_utc": execution_started_utc,
                    "execution_completed_utc": execution_completed_utc,
                    "retry_attempt": retry_attempt,
                    "execution_concurrency_profile": "SERIAL_SINGLE_WORKER",
                },
            )
            art = executed["artifact"]
            art["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(art)
            up = worker.submit_prediction_artifact(
                task_id=str(leased["task_id"]),
                attempt_number=int(leased["attempt_number"]),
                artifact=art,
                transport="r2",
            )
            eval_res = ref_cli.run_until_empty(
                task_id=str(leased["task_id"]),
                campaign_id=args.campaign_id,
                officiality="OFFICIAL_SANDBOXED",
                max_tasks=1,
            )
            if eval_res:
                publish_provisional_leaderboard(
                    repo_root=repo_root,
                    runtime_dir=runtime_dir,
                    control_plane_url=cp_url,
                    admin_token=admin_tok,
                    referee_secret=ref_sec,
                    campaign_id=args.campaign_id,
                )
            journal.upsert_checkpoint(
                task_id=str(leased["task_id"]),
                campaign_id=args.campaign_id,
                attempt_number=int(leased["attempt_number"]),
                worker_state=str(up.get("state", "EVALUATING")),
                referee_state=str(eval_res[0].get("state", "UNKNOWN")) if eval_res else "NONE",
                artifact_sha256=up.get("artifact_sha256"),
                prediction_artifact_sha256=art.get("prediction_artifact_sha256"),
            )
            consecutive_transient = 0
            write_status_files(runtime_dir=runtime_dir, journal=journal, control_plane_url=cp_url, campaign_id=args.campaign_id)
        except (ValueError, PermissionError) as integrity_exc:
            journal.set_meta("blocker_reason", str(integrity_exc))
            journal.record_event("SUSPENDED", "INTEGRITY_OR_TRUST_VIOLATION", {"error": str(integrity_exc)})
            write_status_files(runtime_dir=runtime_dir, journal=journal, control_plane_url=cp_url, campaign_id=args.campaign_id)
            logger.error("SUSPENDED: %s", _scrub_text_and_urls(str(integrity_exc)))
            return 3
        except Exception as transient_exc:
            consecutive_transient += 1
            logger.warning("Transient failure %d/%d: %s", consecutive_transient, TRANSIENT_FAILURE_CAP, _scrub_text_and_urls(str(transient_exc)))
            if consecutive_transient >= TRANSIENT_FAILURE_CAP:
                journal.set_meta("blocker_reason", str(transient_exc))
                journal.record_event("SUSPENDED", "REPEATED_TRANSIENT_FAILURE", {"error": str(transient_exc)})
                write_status_files(runtime_dir=runtime_dir, journal=journal, control_plane_url=cp_url, campaign_id=args.campaign_id)
                return 4
            time.sleep(min(120.0, 10.0 * (2 ** (consecutive_transient - 1))))


if __name__ == "__main__":
    raise SystemExit(main())
