"""Canonical AIM <-> V7.5 <-> V8 Integration Bridge & Closed-Loop Domain Discovery.

Unifies previously decoupled islands (`src/amde/aim_ultra/` and `src/amde_v75/` + `src/amde_v8/`)
WITHOUT duplicating ledgers, resource controllers, world models, or failure stores:

1. `UnifiedScopedExecutor` — keeps AIM `resource_v2.ResourceControllerV2` multi-dimensional
   accounting/leases while delegating real OS cgroup v2 containment exclusively to
   `amde_v75.resources.ResourceControllerV2.run_scoped_subprocess(...)` (single enforcement
   authority; zero double reservation; zero fake enforcement claims).
2. `project_aim_wal_to_v8` — fail-closed, idempotent WAL event projection preserving source
   ledger ID, original seq, original SHA-256, timestamp, and schema version (handles retries,
   duplicate delivery, interrupted projections, and source tampering).
3. `sync_failure_atlas_to_frontier` — projects verified `FailureAtlas` negative/failed records
   into `FailureFrontierStore` without merging responsibilities or promoting failures to success.
4. `record_advisory_wm_observation` — records advisory-only AIM surrogate predictions into V8's
   `WorldModelEngine` (`overrides_verifier=False`, never grants `VERIFIED` state).
5. `ClosedLoopDomainDiscoveryController` — bounded, SLM-free, GPU-free closed discovery loop
   supporting pluggable `DomainDiscoveryAdapter`s with failure-aware anti-cycling, conditional
   reconsideration, independent verification, and deterministic replay provenance.

Zero eager heavy-ML imports at module load (`PR-010`).
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Protocol, Sequence

from amde_v75.core import ValidationError, strict_json_dumps, strict_json_loads
from amde_v75.data import sha256_bytes
from amde_v75.ledger import IdempotencyConflictError, WalEventLedger as V75WalEventLedger
from amde_v75.resources import ResourceControllerV2 as V75ResourceControllerV2, ScopedRunResult
from amde_v8.failure_frontier import FailureFrontierStore, FrontierEntry
from amde_v8.replay_contract import (
    TaskReplaySpec,
    TolerancePolicy,
    TruthfulVerificationStatus,
    VerificationReceipt,
    canonical_digest_sha256,
    compare_metric_with_tolerance,
    default_environment_fingerprint,
    make_verification_receipt,
    resolve_truthful_status,
)
from amde_v8.world_model import WorldModelEngine

BRIDGE_SCHEMA_VERSION = "amde-v8-aim-bridge/1.0.0"

FAILURE_CATEGORY_TO_FRONTIER_STATE = {
    "FAILED": "FAILED_IMPLEMENTATION",
    "TIMEOUT": "INSUFFICIENT_EVIDENCE",
    "OOM_KILLED": "UNSUPPORTED_ENVIRONMENT",
    "DIVERGED": "FAILED_IMPLEMENTATION",
    "INVALID_TASK": "FAILED_IMPLEMENTATION",
    "SKIPPED": "NOT_YET_TESTED",
    "SKIPPED_BY_WORLD_MODEL": "NOT_YET_TESTED",
    "BLOCKED_PLATFORM": "UNSUPPORTED_ENVIRONMENT",
    "INCOMPLETE": "INSUFFICIENT_EVIDENCE",
    "CORRUPT_CACHE": "FAILED_IMPLEMENTATION",
    "CONTRACT_VIOLATION": "FAILED_IMPLEMENTATION",
    "SECURITY_REJECTED": "KNOWN_IMPOSSIBLE",
}
_FAILURE_CATEGORY_TO_FRONTIER_STATE = FAILURE_CATEGORY_TO_FRONTIER_STATE


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(strict_json_dumps(data, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


class UnifiedScopedExecutor:
    """Single-authority OS enforcement adapter preserving AIM multi-dimensional accounting.

    - AIM `aim_controller` (`amde.aim_ultra.resource_v2.ResourceControllerV2`) owns thread,
      process, VRAM, disk, token, and cost leases.
    - V7.5 `V75ResourceControllerV2.run_scoped_subprocess` exclusively owns Linux cgroup v2
      `MemoryMax` / `MemorySwapMax` / `CPUQuota` / `OOMPolicy=kill` containment and cause
      attribution (`Result=oom-kill` vs `external_sigkill` vs `timeout`).
    """

    def __init__(self, aim_controller: Any | None = None) -> None:
        self.aim_controller = aim_controller

    def execute(
        self,
        command: Sequence[str],
        *,
        component: str = "aim_scoped_worker",
        threads: int = 1,
        memory_mb: int = 256,
        timeout_s: float = 30.0,
        cpu_quota_pct: int | None = None,
        swap_max_mb: int = 0,
        require_hard_limit: bool = True,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        # Reserve thread lease once on AIM controller (NEVER double-reserving on V7.5 controller).
        lease_ctx: Any = nullcontext()
        if self.aim_controller is not None:
            if hasattr(self.aim_controller, "reserve"):
                lease_ctx = self.aim_controller.reserve(component, threads=threads, processes=1)
            elif hasattr(self.aim_controller, "reserve_threads"):
                lease_ctx = self.aim_controller.reserve_threads(component, threads=threads)

        with lease_ctx:
            run_res: ScopedRunResult = V75ResourceControllerV2.run_scoped_subprocess(
                command,
                memory_mb=memory_mb,
                timeout_s=timeout_s,
                cpu_quota_pct=cpu_quota_pct,
                swap_max_mb=swap_max_mb,
                require_hard_limit=require_hard_limit,
                cwd=cwd,
                env=env,
            )

        aim_snap: dict[str, Any] | None = None
        if self.aim_controller is not None and hasattr(self.aim_controller, "snapshot"):
            raw_snap = self.aim_controller.snapshot()
            aim_snap = raw_snap.to_dict() if hasattr(raw_snap, "to_dict") else dict(raw_snap)

        return {
            "schema": BRIDGE_SCHEMA_VERSION,
            "component": component,
            "threads_reserved": int(threads),
            "enforcement_authority": "amde_v75.resources.ResourceControllerV2",
            "accounting_authority": "amde.aim_ultra.resource_v2.ResourceControllerV2" if self.aim_controller is not None else "none",
            "scoped_run": run_res.to_dict(),
            "aim_resource_snapshot": aim_snap,
            "double_reservation_prevented": True,
        }


def project_aim_wal_to_v8(
    source_ledger: Any,
    target_ledger: V75WalEventLedger,
    *,
    source_ledger_id: str,
    from_seq: int = 1,
    max_events: int | None = None,
    event_type_filter: str | None = None,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fail-closed, idempotent, resumable event projection from AIM WAL to V7.5/V8 WAL.

    Verifies the source ledger's cryptographic chain BEFORE projecting any event.
    Validates required event fields, strict monotonic sequence order, and optional
    checkpoint integrity (failing closed on corrupt/mismatched checkpoints). Uses
    `V75WalEventLedger.append`'s `BEGIN IMMEDIATE` idempotency guard (no TOCTOU race).
    """
    if not source_ledger_id:
        raise ValidationError("source_ledger_id must be non-empty")
    if from_seq < 1:
        raise ValidationError("from_seq must be >= 1")
    if max_events is not None and max_events < 0:
        raise ValidationError("max_events must be >= 0")

    effective_from_seq = int(from_seq)
    ckpt_last_seq = 0
    ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else None
    if ckpt_file is not None and ckpt_file.is_file():
        try:
            ckpt = strict_json_loads(ckpt_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise ValidationError(f"Corrupt WAL projection checkpoint {ckpt_file}: {exc}") from exc
        if (
            not isinstance(ckpt, dict)
            or ckpt.get("schema") != BRIDGE_SCHEMA_VERSION
            or ckpt.get("source_ledger_id") != source_ledger_id
            or isinstance(ckpt.get("last_projected_seq"), bool)
            or not isinstance(ckpt.get("last_projected_seq"), int)
            or ckpt["last_projected_seq"] < 0
        ):
            raise ValidationError(f"Invalid WAL projection checkpoint metadata in {ckpt_file}: {ckpt!r}")
        if ckpt.get("event_type_filter") != event_type_filter:
            raise ValidationError(
                f"WAL projection checkpoint event_type_filter mismatch: "
                f"checkpoint={ckpt.get('event_type_filter')!r}, requested={event_type_filter!r}"
            )
        ckpt_last_seq = int(ckpt["last_projected_seq"])
        if int(from_seq) > ckpt_last_seq + 1:
            raise ValidationError(
                f"Non-contiguous WAL projection jump rejected: from_seq={from_seq} > checkpoint+1={ckpt_last_seq + 1}"
            )
        effective_from_seq = max(effective_from_seq, ckpt_last_seq + 1)

    # Fail-closed tamper check on source WAL ledger!
    chain_check = source_ledger.verify_chain_streaming()
    if isinstance(chain_check, dict):
        src_ok = bool(chain_check.get("valid", False))
        if not src_ok:
            raise RuntimeError(f"Source AIM WAL integrity check failed: {chain_check}")
    else:
        src_ok, _, src_msg = chain_check
        if not src_ok:
            raise RuntimeError(f"Source WAL integrity check failed: {src_msg}")

    required_keys = ("seq", "event_id", "event_sha256", "event_type")
    scanned = 0
    projected = 0
    skipped_existing = 0
    last_seq = effective_from_seq - 1
    prev_seen_seq = effective_from_seq - 1
    head_before, _ = target_ledger.fast_head()

    for ev in source_ledger.iter_events(event_type=event_type_filter, from_seq=effective_from_seq):
        if max_events is not None and scanned >= max_events:
            break
        if not isinstance(ev, dict):
            raise ValidationError(f"Malformed source WAL event (expected dict): {type(ev).__name__}")
        missing = [k for k in required_keys if k not in ev or ev[k] in (None, "")]
        if missing:
            raise ValidationError(f"Malformed source WAL event missing fields: {missing}")
        if isinstance(ev["seq"], bool) or not isinstance(ev["seq"], int):
            raise ValidationError(f"Malformed source WAL seq (expected int): {ev['seq']!r}")
        orig_seq = int(ev["seq"])
        if orig_seq <= prev_seen_seq:
            raise ValidationError(
                f"Out-of-order or duplicate source WAL seq: got {orig_seq}, previous {prev_seen_seq}"
            )
        prev_seen_seq = orig_seq
        raw_payload = ev.get("payload", {})
        if not isinstance(raw_payload, dict):
            raise ValidationError(f"Malformed source WAL payload at seq={orig_seq} (expected dict)")
        scanned += 1
        orig_id = str(ev["event_id"])
        orig_hash = str(ev["event_sha256"])
        proj_id = f"proj:{source_ledger_id}:{orig_seq}:{orig_id}"
        payload = {
            "schema_version": BRIDGE_SCHEMA_VERSION,
            "source_ledger_id": source_ledger_id,
            "original_seq": orig_seq,
            "original_event_id": orig_id,
            "original_hash": orig_hash,
            "original_timestamp": str(ev.get("ts", ev.get("created_at", ""))),
            "original_event_type": str(ev["event_type"]),
            "original_schema_version": str(ev.get("schema_version", "unknown")),
            "evidence_pointer": f"wal://{source_ledger_id}/seq/{orig_seq}/sha256/{orig_hash}",
            "payload": dict(raw_payload),
        }
        try:
            row = target_ledger.append(proj_id, "AIM_PROJECTED_EVENT", payload, actor="amde_v8.aim_integration")
        except IdempotencyConflictError:
            raise
        row_seq = int(row["seq"])
        if row_seq <= head_before:
            skipped_existing += 1
        else:
            projected += 1
            head_before = row_seq
        last_seq = orig_seq

    ok_t, head_t, msg_t = target_ledger.verify_chain_streaming()
    if not ok_t:
        raise RuntimeError(f"Target V8 WAL verification failed after projection: {msg_t}")
    # Never advance checkpoint past skipped events when nothing was scanned or filter is active without match.
    new_ckpt_seq = last_seq if scanned > 0 else ckpt_last_seq
    if ckpt_file is not None and (scanned > 0 or not ckpt_file.is_file()):
        _atomic_write_json(
            ckpt_file,
            {
                "schema": BRIDGE_SCHEMA_VERSION,
                "source_ledger_id": source_ledger_id,
                "event_type_filter": event_type_filter,
                "last_projected_seq": new_ckpt_seq,
                "target_head_seq": head_t,
            },
        )
    return {
        "schema": BRIDGE_SCHEMA_VERSION,
        "source_ledger_id": source_ledger_id,
        "effective_from_seq": effective_from_seq,
        "events_scanned": scanned,
        "projected_new": projected,
        "skipped_idempotent_duplicates": skipped_existing,
        "last_projected_seq": last_seq,
        "target_head_seq": head_t,
        "checkpoint_path": str(ckpt_file) if ckpt_file is not None else None,
    }


def sync_failure_atlas_to_frontier(
    failure_atlas: Any,
    frontier_store: FailureFrontierStore,
    *,
    conditions_tag: str = "default",
) -> dict[str, Any]:
    """Project verified `FailureAtlas` negative/failed records into `FailureFrontierStore`.

    Preserves separation of duties:
    - `FailureAtlas` records actual execution failures (verified SHA-256 custody).
    - `FailureFrontierStore` tracks research branches to prevent unchanged cycling.
    - Failed records NEVER become verified positive findings.
    """
    records = failure_atlas.query()
    existing_ids = {e.entry_id for e in frontier_store.entries}
    added = 0
    skipped = 0
    for rec in records:
        fid = str(rec.get("failure_id") or "").strip()
        if not fid:
            continue
        custody = rec.get("_custody", {})
        if custody.get("ledger_status") == "PENDING_LEDGER":
            skipped += 1
            continue
        entry_id = f"fa:{fid}"
        if entry_id in existing_ids:
            skipped += 1
            continue
        cat = str(rec.get("category", "RUNTIME_ERROR"))
        state = _FAILURE_CATEGORY_TO_FRONTIER_STATE.get(cat, "FAILED_IMPLEMENTATION")
        rec_sha = str(custody.get("record_sha256", "unknown"))
        comp = str(rec.get("component", "unknown"))
        tfam = str(rec.get("task_family", "general"))
        summary = str(rec.get("summary") or rec.get("reason") or rec.get("error_type") or cat)
        meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
        cond = str(meta.get("conditions_tag") or rec.get("conditions_tag") or conditions_tag)
        entry = FrontierEntry(
            entry_id=entry_id,
            domain=tfam,
            statement=f"{comp}:{tfam}:{summary}"[:240],
            state=state,
            root_cause=f"FailureAtlas[{cat}]: {summary}"[:240],
            assumptions=f"Observed under conditions_tag={cond}; reconsider when assumptions change.",
            evidence_ref=f"failure_atlas:{fid}:{rec_sha[:16]}",
            next_experiment="Re-evaluate only after changing candidate, hyperparameters, data regime, or runtime envelope.",
            conditions_tag=cond,
        )
        frontier_store.add(entry, persist=False)
        existing_ids.add(entry_id)
        added += 1
    if added > 0:
        frontier_store.save()
    return {
        "schema": BRIDGE_SCHEMA_VERSION,
        "source_failures_scanned": len(records),
        "frontier_entries_added": added,
        "skipped_existing": skipped,
        "total_frontier_entries": len(frontier_store.entries),
        "negative_evidence_preserved": True,
    }


def record_advisory_wm_observation(
    wm_engine: WorldModelEngine,
    *,
    entity_id: str,
    entity_type: str = "Hypothesis",
    predicted_improvement: float,
    uncertainty: float,
    ood_flag: bool,
    source_model: str = "aim_ultra.CalibratedDiscoveryWorldModel",
    evidence_ref: str,
) -> dict[str, Any]:
    """Record an advisory-only AIM world-model prediction in V8's `WorldModelEngine`.

    Never sets `validity_state='VERIFIED'` and explicitly records `overrides_verifier=False`.
    """
    prov = {
        "source": source_model,
        "evidence_ref": evidence_ref,
        "authority": "ADVISORY_ONLY",
        "overrides_verifier": False,
    }
    if wm_engine.get_entity(entity_id) is None:
        wm_engine.create_entity(
            entity_id,
            entity_type,
            {"source_model": source_model, "advisory_only": True},
            provenance=prov,
            validity_state="PROPOSED",
            confidence_semantics="UNCALIBRATED_SURROGATE_ADVISORY",
            evidence_refs=[evidence_ref],
        )
    obs = {
        "kind": "AIM_SURROGATE_PREDICTION",
        "predicted_improvement": float(predicted_improvement),
        "uncertainty": float(uncertainty),
        "ood_flag": bool(ood_flag),
        "advisory_only": True,
        "overrides_verifier": False,
    }
    ent = wm_engine.record_observation(entity_id, obs, provenance=prov)
    return {
        "entity_id": ent.entity_id,
        "version": ent.version,
        "validity_state": ent.validity_state,
        "observation_count": len(ent.observations),
        "overrides_verifier": False,
    }


def record_verified_wm_observation(
    wm_engine: WorldModelEngine,
    *,
    entity_id: str,
    entity_type: str = "Algorithm",
    score: float,
    metrics: dict[str, Any] | None = None,
    source_verifier: str = "amde_v8.aim_integration.independent_verifier",
    evidence_ref: str,
) -> dict[str, Any]:
    """Record an independently verified evaluation outcome (distinct from advisory surrogates)."""
    prov = {
        "source": source_verifier,
        "evidence_ref": evidence_ref,
        "authority": "VERIFIED_EVAL",
        "overrides_verifier": False,
    }
    existing = wm_engine.get_entity(entity_id)
    if existing is None:
        wm_engine.create_entity(
            entity_id,
            entity_type,
            {"source_verifier": source_verifier, "advisory_only": False},
            provenance=prov,
            validity_state="OBSERVED",
            confidence_semantics="INDEPENDENTLY_VERIFIED_METRIC",
            evidence_refs=[evidence_ref],
        )
    elif existing.validity_state in ("REFUTED", "ARCHIVED", "SUPERSEDED"):
        raise ValidationError(f"Cannot record verified eval on terminal entity {entity_id!r} (state={existing.validity_state})")
    elif existing.validity_state == "PROPOSED" and existing.attributes.get("advisory_only") is True:
        raise ValidationError(f"Cannot conflate advisory entity {entity_id!r} with verified eval; use distinct entity_id")
    obs = {
        "kind": "INDEPENDENTLY_VERIFIED_EVAL",
        "score": float(score),
        "metrics": dict(metrics or {}),
        "advisory_only": False,
        "overrides_verifier": False,
    }
    ent = wm_engine.record_observation(entity_id, obs, provenance=prov)
    return {
        "entity_id": ent.entity_id,
        "version": ent.version,
        "validity_state": ent.validity_state,
        "observation_count": len(ent.observations),
        "advisory_only": False,
    }


@dataclass(frozen=True)
class DiscoveryCandidate:
    candidate_id: str
    statement: str
    params: dict[str, Any] = field(default_factory=dict)
    conditions_tag: str = "default"


@dataclass(frozen=True)
class DiscoveryEvalResult:
    candidate_id: str
    ok: bool
    score: float | None  # higher is better
    elapsed_ms: float
    failure_reason: str | None = None
    failure_state: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


class DomainDiscoveryAdapter(Protocol):
    domain_name: str
    conditions_tag: str

    def propose_candidates(self, history: Sequence[dict[str, Any]]) -> list[DiscoveryCandidate]: ...

    def evaluate(self, candidate: DiscoveryCandidate) -> DiscoveryEvalResult: ...

    def verify(self, candidate: DiscoveryCandidate, result: DiscoveryEvalResult) -> bool: ...


def build_controller_replay_spec(
    *,
    domain_name: str,
    conditions_tag: str,
    candidate: DiscoveryCandidate,
    max_evaluations: int,
    adapter_version: str = "1.0.0",
    seed: int = 0,
    input_digest_sha256: str | None = None,
    tolerance_policy: TolerancePolicy | None = None,
) -> TaskReplaySpec:
    eff_input_sha = input_digest_sha256 or canonical_digest_sha256(
        {"domain": domain_name, "conditions_tag": conditions_tag, "candidate_id": candidate.candidate_id, "params": candidate.params}
    )
    return TaskReplaySpec(
        orchestrator_id="closed_loop_aim_controller",
        task_id=f"{domain_name}:{conditions_tag}:{candidate.candidate_id}",
        objective=f"domain:{domain_name}:maximize_score",
        adapter_id=domain_name,
        adapter_version=adapter_version,
        input_digest_sha256=eff_input_sha,
        preprocessing_spec={"kind": "adapter_defined", "conditions_tag": conditions_tag},
        split_spec={"kind": "adapter_defined", "conditions_tag": conditions_tag},
        seed=int(seed),
        resource_budget={"max_evaluations": int(max_evaluations)},
        search_space={"params": dict(candidate.params)},
        constraints={"conditions_tag": conditions_tag},
        environment_fingerprint=default_environment_fingerprint(),
        output_contract={"metric_id": "score", "direction": "maximize"},
        tolerance_policy=tolerance_policy or TolerancePolicy(mode="deterministic_fp", abs_tol=1e-12, rel_tol=0.0),
    )


def make_replay_verified_receipt(
    candidate: DiscoveryCandidate,
    result: DiscoveryEvalResult,
    replayed_result: DiscoveryEvalResult,
    spec: TaskReplaySpec,
    *,
    verifier_id: str = "independent-adapter-verifier",
    verifier_version: str = "1.0.0",
    isolated_replay: bool = False,
) -> VerificationReceipt:
    """Emit a canonical `VerificationReceipt` comparing an evaluation against an independent replay."""
    cand_digest = canonical_digest_sha256(
        {"candidate_id": candidate.candidate_id, "statement": candidate.statement, "params": candidate.params, "conditions_tag": candidate.conditions_tag}
    )
    if (not result.ok) or (not replayed_result.ok) or result.score is None or replayed_result.score is None:
        return make_verification_receipt(
            receipt_id=f"aim:{candidate.candidate_id}:{spec.spec_sha256()[:12]}",
            spec=spec,
            candidate_id=candidate.candidate_id,
            candidate_digest_sha256=cand_digest,
            verifier_id=verifier_id,
            verifier_version=verifier_version,
            verdict="REJECTED",
            reported_metric=result.score,
            replayed_metric=replayed_result.score,
            abs_diff=None,
            within_tolerance=False,
            checks=[{"check": "independent_adapter_replay", "ok": False, "reason": "missing_or_failed_score"}],
            reason="missing_or_failed_score",
            source_role="VERIFIER",
            isolated_replay=isolated_replay,
        )
    ok, diff = compare_metric_with_tolerance(float(result.score), float(replayed_result.score), spec.tolerance_policy)
    return make_verification_receipt(
        receipt_id=f"aim:{candidate.candidate_id}:{spec.spec_sha256()[:12]}",
        spec=spec,
        candidate_id=candidate.candidate_id,
        candidate_digest_sha256=cand_digest,
        verifier_id=verifier_id,
        verifier_version=verifier_version,
        verdict="VERIFIED" if ok else "REJECTED",
        reported_metric=float(result.score),
        replayed_metric=float(replayed_result.score),
        abs_diff=diff,
        within_tolerance=ok,
        checks=[{"check": "independent_adapter_replay", "ok": ok, "reported": float(result.score), "replayed": float(replayed_result.score), "abs_diff": diff}],
        reason="verified" if ok else "independent_adapter_replay_mismatch",
        source_role="VERIFIER",
        isolated_replay=isolated_replay,
    )


class ClosedLoopDomainDiscoveryController:
    """Bounded, SLM-free, GPU-free closed discovery controller uniting AIM memory + V8 adapters.

    Loop:
      Propose -> Anti-Cycling Frontier Check -> Budgeted Eval -> Independent Verify ->
      Record Outcome (WAL + FailureFrontier + WorldModel) -> Adapt Next Proposals.
    """

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        frontier_store: FailureFrontierStore | None = None,
        wm_engine: WorldModelEngine | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.frontier = frontier_store or FailureFrontierStore(self.workspace_dir / "failure_frontier.json")
        self._owns_wm = wm_engine is None
        self.wm = wm_engine or WorldModelEngine(self.workspace_dir / "world_model.sqlite3")
        self.ledger = self.wm.ledger

    def close(self) -> None:
        if self._owns_wm:
            self.wm.close()

    def __enter__(self) -> "ClosedLoopDomainDiscoveryController":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _restore_from_ledger(self, run_id: str, domain_name: str) -> tuple[list[dict[str, Any]], set[str], int, int, int, int, DiscoveryCandidate | None, DiscoveryEvalResult | None]:
        history: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        evals_used = 0
        skipped_redundant = 0
        failures_recorded = 0
        reconsidered = 0
        best_cand: DiscoveryCandidate | None = None
        best_res: DiscoveryEvalResult | None = None
        conn = self.ledger._conn
        if conn is None:
            return history, seen_ids, evals_used, skipped_redundant, failures_recorded, reconsidered, best_cand, best_res
        prefix_eval = f"{run_id}:eval:"
        prefix_skip = f"{run_id}:skip:"
        # Case-sensitive literal prefix match (avoids SQLite LIKE %/_ wildcard injection & ASCII folding!).
        rows = conn.execute(
            "SELECT event_id, event_type, payload_json FROM events "
            "WHERE ((substr(event_id, 1, length(?)) = ? AND event_type = 'AIM_CANDIDATE_EVALUATED') "
            "OR (substr(event_id, 1, length(?)) = ? AND event_type = 'AIM_CANDIDATE_SKIPPED')) "
            "ORDER BY seq ASC",
            (prefix_eval, prefix_eval, prefix_skip, prefix_skip),
        ).fetchall()
        existing_frontier_ids = {e.entry_id for e in self.frontier.entries}
        for row in rows:
            pl = strict_json_loads(row["payload_json"])
            cid = str(pl.get("candidate_id", ""))
            if not cid:
                continue
            seen_ids.add(cid)
            if row["event_type"] == "AIM_CANDIDATE_SKIPPED":
                skipped_redundant += 1
                history.append({"candidate_id": cid, "status": "SKIPPED_ANTI_CYCLING", "conditions_tag": pl.get("conditions_tag", "default")})
            elif row["event_type"] == "AIM_CANDIDATE_EVALUATED":
                evals_used += 1
                history.append(dict(pl))
                if pl.get("reconsidered"):
                    reconsidered += 1
                st_str = str(pl.get("status", ""))
                if (not pl.get("ok")) or st_str in ("REJECTED", "ERROR", "FAILED"):
                    failures_recorded += 1
                    fid = f"{run_id}:fail:{cid}"
                    if fid not in existing_frontier_ids and pl.get("statement"):
                        self.frontier.add(
                            FrontierEntry(
                                entry_id=fid,
                                domain=domain_name,
                                statement=str(pl["statement"]),
                                state=str(pl.get("failure_state") or "FAILED_IMPLEMENTATION"),
                                root_cause=str(pl.get("failure_reason") or "verification_rejected"),
                                assumptions=f"domain={domain_name};conditions_tag={pl.get('conditions_tag', 'default')}",
                                evidence_ref=f"wal://{run_id}/eval/{cid}",
                                next_experiment="Select alternative hypothesis or reconsider under modified conditions_tag.",
                                conditions_tag=str(pl.get("conditions_tag", "default")),
                            ),
                            persist=False,
                        )
                        existing_frontier_ids.add(fid)
                elif pl.get("verified") is True and st_str == "VERIFIED":
                    raw_rec = pl.get("verification_receipt")
                    raw_spec = pl.get("replay_spec")
                    want_spec_sha = pl.get("replay_spec_sha256")
                    sc = pl.get("score")
                    rec_ok = False
                    if (
                        isinstance(raw_rec, dict)
                        and isinstance(raw_spec, dict)
                        and isinstance(want_spec_sha, str)
                        and len(want_spec_sha) == 64
                        and not isinstance(sc, bool)
                        and isinstance(sc, (int, float))
                        and math.isfinite(float(sc))
                    ):
                        try:
                            parsed_spec = TaskReplaySpec.from_dict(raw_spec)
                            parsed_rec = VerificationReceipt.from_dict(raw_rec)
                            rec_ok = (
                                parsed_spec.spec_sha256() == want_spec_sha
                                and parsed_rec.verdict == "VERIFIED"
                                and parsed_rec.verify_integrity(parsed_spec)[0]
                                and parsed_rec.reported_metric is not None
                                and abs(float(parsed_rec.reported_metric) - float(sc)) <= (0.0 if parsed_spec.tolerance_policy.mode == "exact" else 1e-12)
                            )
                        except ValidationError:
                            rec_ok = False
                    if rec_ok and (best_res is None or best_res.score is None or float(sc) > best_res.score):
                        best_cand = DiscoveryCandidate(cid, str(pl.get("statement", "")), dict(pl.get("params") or {}), str(pl.get("conditions_tag", "default")))
                        best_res = DiscoveryEvalResult(cid, True, float(sc), float(pl.get("elapsed_ms", 0.0)), metrics=dict(pl.get("metrics") or {}))
        return history, seen_ids, evals_used, skipped_redundant, failures_recorded, reconsidered, best_cand, best_res

    def run(
        self,
        adapter: DomainDiscoveryAdapter,
        *,
        run_id: str = "aim-closed-loop-001",
        max_evaluations: int = 8,
        use_anti_cycling: bool = True,
        anti_cycling_threshold: float = 0.85,
        conditions_tag: str | None = None,
        resume_from_ledger: bool = False,
        seed: int = 0,
        input_digest_sha256: str | None = None,
        tolerance_policy: TolerancePolicy | None = None,
        require_verification_receipt: bool = True,
    ) -> dict[str, Any]:
        if max_evaluations < 1:
            raise ValidationError("max_evaluations must be >= 1")
        cond = conditions_tag or adapter.conditions_tag
        if resume_from_ledger:
            history, seen_ids, evals_used, skipped_redundant, failures_recorded, reconsidered_on_new_cond, best_cand, best_res = self._restore_from_ledger(run_id, adapter.domain_name)
        else:
            history = []
            seen_ids = set()
            evals_used = 0
            skipped_redundant = 0
            failures_recorded = 0
            reconsidered_on_new_cond = 0
            best_cand = None
            best_res = None

        # Bounded outer rounds (never an infinite agent loop!)
        max_rounds = max_evaluations + 2
        try:
            for _round_idx in range(max_rounds):
                if evals_used >= max_evaluations:
                    break
                proposals = adapter.propose_candidates(history)
                made_progress = False
                for cand in proposals:
                    if evals_used >= max_evaluations:
                        break
                    if cand.candidate_id in seen_ids:
                        continue
                    seen_ids.add(cand.candidate_id)
                    eff_cond = cand.conditions_tag if cand.conditions_tag != "default" else cond
                    cand_reconsidered = False

                    if use_anti_cycling:
                        risk = self.frontier.check_repeat_risk(
                            cand.statement,
                            conditions_tag=eff_cond,
                            similarity_threshold=anti_cycling_threshold,
                            domain=adapter.domain_name,
                        )
                        if risk.get("cycle_risk_detected"):
                            skipped_redundant += 1
                            made_progress = True
                            history.append({"candidate_id": cand.candidate_id, "status": "SKIPPED_ANTI_CYCLING", "conditions_tag": eff_cond, "matches": risk.get("matches", [])})
                            self.ledger.append(f"{run_id}:skip:{cand.candidate_id}", "AIM_CANDIDATE_SKIPPED", {"candidate_id": cand.candidate_id, "reason": "anti_cycling_frontier_match", "conditions_tag": eff_cond}, actor="amde_v8.aim_integration")
                            continue
                        # Count genuine reconsideration only when matching a prior blocking entry under a DIFFERENT conditions_tag!
                        if any(
                            not m.get("same_conditions") and m.get("state") != "NOT_YET_TESTED"
                            for m in risk.get("matches", [])
                        ):
                            reconsidered_on_new_cond += 1
                            cand_reconsidered = True

                    try:
                        res = adapter.evaluate(cand)
                    except Exception as exc:
                        res = DiscoveryEvalResult(
                            cand.candidate_id,
                            False,
                            None,
                            0.0,
                            failure_reason=f"{type(exc).__name__}:{exc}",
                            failure_state="FAILED_IMPLEMENTATION",
                        )
                    evals_used += 1
                    made_progress = True
                    replay_spec = build_controller_replay_spec(
                        domain_name=adapter.domain_name,
                        conditions_tag=eff_cond,
                        candidate=cand,
                        max_evaluations=max_evaluations,
                        adapter_version=str(getattr(adapter, "adapter_version", "1.0.0")),
                        seed=seed,
                        input_digest_sha256=input_digest_sha256,
                        tolerance_policy=tolerance_policy,
                    )
                    cand_digest = canonical_digest_sha256(
                        {"candidate_id": cand.candidate_id, "statement": cand.statement, "params": cand.params, "conditions_tag": cand.conditions_tag}
                    )
                    verified = False
                    status_val = TruthfulVerificationStatus.REJECTED.value
                    receipt_dict: dict[str, Any] | None = None
                    ver_error = False

                    if res.ok:
                        try:
                            if hasattr(adapter, "verify_with_spec") and callable(adapter.verify_with_spec):
                                v_out = adapter.verify_with_spec(cand, res, replay_spec)  # type: ignore[attr-defined]
                            else:
                                v_out = adapter.verify(cand, res)
                        except Exception as exc:
                            ver_error = True
                            res = DiscoveryEvalResult(
                                cand.candidate_id,
                                False,
                                res.score,
                                res.elapsed_ms,
                                failure_reason=f"verifier_exception:{type(exc).__name__}:{exc}",
                                failure_state="INSUFFICIENT_EVIDENCE",
                                metrics=res.metrics,
                            )
                            status_val = TruthfulVerificationStatus.ERROR.value
                        else:
                            if isinstance(v_out, VerificationReceipt) or isinstance(v_out, dict):
                                try:
                                    parsed_rec = v_out if isinstance(v_out, VerificationReceipt) else VerificationReceipt.from_dict(v_out)
                                except ValidationError as exc:
                                    status_val = TruthfulVerificationStatus.REJECTED.value
                                    res = DiscoveryEvalResult(
                                        cand.candidate_id,
                                        res.ok,
                                        res.score,
                                        res.elapsed_ms,
                                        failure_reason=f"invalid_receipt_schema:{exc}",
                                        failure_state="INSUFFICIENT_EVIDENCE",
                                        metrics=res.metrics,
                                    )
                                else:
                                    receipt_dict = parsed_rec.to_dict()
                                    score_valid = (
                                        res.score is not None
                                        and not isinstance(res.score, bool)
                                        and isinstance(res.score, (int, float))
                                        and math.isfinite(float(res.score))
                                    )
                                    if not score_valid:
                                        status_val = TruthfulVerificationStatus.REJECTED.value
                                        res = DiscoveryEvalResult(
                                            cand.candidate_id,
                                            res.ok,
                                            None,
                                            res.elapsed_ms,
                                            failure_reason="invalid_eval_score_for_receipt_verification",
                                            failure_state="INSUFFICIENT_EVIDENCE",
                                            metrics=res.metrics,
                                        )
                                    elif parsed_rec.reported_metric is None:
                                        status_val = TruthfulVerificationStatus.REJECTED.value
                                        res = DiscoveryEvalResult(
                                            cand.candidate_id,
                                            res.ok,
                                            float(res.score),
                                            res.elapsed_ms,
                                            failure_reason="receipt_missing_reported_metric",
                                            failure_state="INSUFFICIENT_EVIDENCE",
                                            metrics=res.metrics,
                                        )
                                    else:
                                        match_tol = 0.0 if replay_spec.tolerance_policy.mode == "exact" else 1e-12
                                        if abs(float(parsed_rec.reported_metric) - float(res.score)) > match_tol:
                                            status_val = TruthfulVerificationStatus.REJECTED.value
                                            res = DiscoveryEvalResult(
                                                cand.candidate_id,
                                                res.ok,
                                                float(res.score),
                                                res.elapsed_ms,
                                                failure_reason="receipt_reported_metric_mismatch",
                                                failure_state="INSUFFICIENT_EVIDENCE",
                                                metrics=res.metrics,
                                            )
                                        else:
                                            t_st, t_rsn = resolve_truthful_status(
                                                eval_ok=True,
                                                receipt=parsed_rec,
                                                expected_spec=replay_spec,
                                                expected_candidate_digest=cand_digest,
                                            )
                                            status_val = t_st.value
                                            verified = t_st == TruthfulVerificationStatus.VERIFIED
                                            if not verified:
                                                res = DiscoveryEvalResult(
                                                    cand.candidate_id,
                                                    res.ok,
                                                    float(res.score),
                                                    res.elapsed_ms,
                                                    failure_reason=t_rsn,
                                                    failure_state="INSUFFICIENT_EVIDENCE",
                                                    metrics=res.metrics,
                                                )
                            elif v_out is True:
                                # Bare bool(True) without an independent VerificationReceipt can NEVER claim VERIFIED!
                                status_val = TruthfulVerificationStatus.EVALUATED_UNVERIFIED.value
                                verified = False
                                if not require_verification_receipt:
                                    # Legacy opt-out records unverified advisory status ONLY (never VERIFIED).
                                    res = DiscoveryEvalResult(
                                        cand.candidate_id,
                                        res.ok,
                                        res.score,
                                        res.elapsed_ms,
                                        failure_reason="missing_independent_replay_receipt",
                                        failure_state=res.failure_state,
                                        metrics=res.metrics,
                                    )
                            elif v_out is False:
                                status_val = TruthfulVerificationStatus.REJECTED.value
                                verified = False
                            else:
                                status_val = TruthfulVerificationStatus.REJECTED.value
                                verified = False
                                res = DiscoveryEvalResult(
                                    cand.candidate_id,
                                    res.ok,
                                    res.score,
                                    res.elapsed_ms,
                                    failure_reason=f"unsupported_verifier_return_type:{type(v_out).__name__}",
                                    failure_state="INSUFFICIENT_EVIDENCE",
                                    metrics=res.metrics,
                                )
                    else:
                        status_val = TruthfulVerificationStatus.ERROR.value if (res.failure_reason and "Exception" in res.failure_reason) else TruthfulVerificationStatus.REJECTED.value

                    safe_score = (
                        float(res.score)
                        if (res.score is not None and not isinstance(res.score, bool) and isinstance(res.score, (int, float)) and math.isfinite(float(res.score)))
                        else None
                    )
                    rec = {
                        "candidate_id": cand.candidate_id,
                        "statement": cand.statement,
                        "params": dict(cand.params),
                        "conditions_tag": eff_cond,
                        "status": status_val,
                        "ok": res.ok,
                        "verified": verified,
                        "score": safe_score,
                        "elapsed_ms": round(res.elapsed_ms, 2),
                        "failure_reason": res.failure_reason,
                        "failure_state": res.failure_state,
                        "reconsidered": cand_reconsidered,
                        "metrics": res.metrics,
                        "replay_spec": replay_spec.to_dict(),
                        "replay_spec_sha256": replay_spec.spec_sha256(),
                        "verification_receipt": receipt_dict,
                    }
                    history.append(rec)
                    self.ledger.append(f"{run_id}:eval:{cand.candidate_id}", "AIM_CANDIDATE_EVALUATED", rec, actor="amde_v8.aim_integration")

                    if (not res.ok) or ver_error or status_val in (TruthfulVerificationStatus.REJECTED.value, TruthfulVerificationStatus.ERROR.value):
                        failures_recorded += 1
                        self.frontier.add(
                            FrontierEntry(
                                entry_id=f"{run_id}:fail:{cand.candidate_id}",
                                domain=adapter.domain_name,
                                statement=cand.statement,
                                state=res.failure_state or "FAILED_IMPLEMENTATION",
                                root_cause=res.failure_reason or "verification_rejected",
                                assumptions=f"domain={adapter.domain_name};conditions_tag={eff_cond}",
                                evidence_ref=f"wal://{run_id}/eval/{cand.candidate_id}",
                                next_experiment="Select alternative hypothesis or reconsider under modified conditions_tag.",
                                conditions_tag=eff_cond,
                            ),
                            persist=False,
                        )
                    elif verified and safe_score is not None:
                        record_verified_wm_observation(
                            self.wm,
                            entity_id=f"cand:{adapter.domain_name}:{cand.candidate_id}",
                            entity_type="Algorithm",
                            score=safe_score,
                            metrics=res.metrics,
                            evidence_ref=f"wal://{run_id}/eval/{cand.candidate_id}",
                        )
                        if best_res is None or best_res.score is None or safe_score > best_res.score:
                            best_cand = cand
                            best_res = res
                if not made_progress:
                    break
        finally:
            self.frontier.save()
        replay_payload = strict_json_dumps(
            {
                "domain": adapter.domain_name,
                "conditions_tag": cond,
                "evals_used": evals_used,
                "skipped_redundant": skipped_redundant,
                "best_candidate": best_cand.candidate_id if best_cand else None,
                "best_score": best_res.score if best_res else None,
                "outcomes": [{k: r.get(k) for k in ("candidate_id", "status", "score", "verified")} for r in history],
            }
        ).encode("utf-8")
        return {
            "schema": BRIDGE_SCHEMA_VERSION,
            "run_id": run_id,
            "domain": adapter.domain_name,
            "conditions_tag": cond,
            "evals_used": evals_used,
            "redundant_experiments_skipped": skipped_redundant,
            "failures_recorded": failures_recorded,
            "reconsidered_on_new_conditions": reconsidered_on_new_cond,
            "best_candidate": asdict(best_cand) if best_cand else None,
            "best_score": best_res.score if best_res else None,
            "best_metrics": best_res.metrics if best_res else {},
            "outcomes": history,
            "replay_sha256": sha256_bytes(replay_payload),
        }


class CallableDomainAdapter:
    """Reusable adapter wrapper connecting any AMDE task family to `ClosedLoopDomainDiscoveryController`."""

    def __init__(
        self,
        domain_name: str,
        propose_fn: Callable[[Sequence[dict[str, Any]]], list[DiscoveryCandidate]],
        eval_fn: Callable[[DiscoveryCandidate], DiscoveryEvalResult],
        verify_fn: Callable[[DiscoveryCandidate, DiscoveryEvalResult], Any] | None = None,
        *,
        conditions_tag: str = "default",
        verify_with_spec_fn: Callable[[DiscoveryCandidate, DiscoveryEvalResult, TaskReplaySpec], Any] | None = None,
        adapter_version: str = "1.0.0",
    ) -> None:
        self.domain_name = domain_name
        self.conditions_tag = conditions_tag
        self.adapter_version = adapter_version
        self._propose = propose_fn
        self._eval = eval_fn
        self._verify = verify_fn or (lambda _c, r: bool(r.ok and r.score is not None))
        self._verify_with_spec = verify_with_spec_fn

    def propose_candidates(self, history: Sequence[dict[str, Any]]) -> list[DiscoveryCandidate]:
        return self._propose(history)

    def evaluate(self, candidate: DiscoveryCandidate) -> DiscoveryEvalResult:
        return self._eval(candidate)

    def verify(self, candidate: DiscoveryCandidate, result: DiscoveryEvalResult) -> Any:
        return self._verify(candidate, result)

    def verify_with_spec(self, candidate: DiscoveryCandidate, result: DiscoveryEvalResult, spec: TaskReplaySpec) -> Any:
        if self._verify_with_spec is not None:
            return self._verify_with_spec(candidate, result, spec)
        return self._verify(candidate, result)


__all__ = [
    "BRIDGE_SCHEMA_VERSION",
    "FAILURE_CATEGORY_TO_FRONTIER_STATE",
    "CallableDomainAdapter",
    "ClosedLoopDomainDiscoveryController",
    "DiscoveryCandidate",
    "DiscoveryEvalResult",
    "DomainDiscoveryAdapter",
    "UnifiedScopedExecutor",
    "build_controller_replay_spec",
    "make_replay_verified_receipt",
    "project_aim_wal_to_v8",
    "record_advisory_wm_observation",
    "record_verified_wm_observation",
    "sync_failure_atlas_to_frontier",
]
