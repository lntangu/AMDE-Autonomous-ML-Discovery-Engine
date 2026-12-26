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
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from amde_v75.core import ValidationError, strict_json_dumps
from amde_v75.data import sha256_bytes
from amde_v75.ledger import IdempotencyConflictError, WalEventLedger as V75WalEventLedger
from amde_v75.resources import ResourceControllerV2 as V75ResourceControllerV2, ScopedRunResult
from amde_v8.failure_frontier import FailureFrontierStore, FrontierEntry
from amde_v8.world_model import WorldModelEngine

BRIDGE_SCHEMA_VERSION = "amde-v8-aim-bridge/1.0.0"

_FAILURE_CATEGORY_TO_FRONTIER_STATE = {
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
        require_hard_limit: bool = False,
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
) -> dict[str, Any]:
    """Fail-closed, idempotent event projection from AIM `WalEventLedger` to V7.5/V8 `WalEventLedger`.

    Verifies the source ledger's cryptographic chain BEFORE projecting any event.
    Each projected event gets deterministic ID `proj:<source_ledger_id>:<seq>:<event_id>` and
    preserves original sequence, hash, timestamp, schema version, and evidence pointer.
    """
    if not source_ledger_id:
        raise ValidationError("source_ledger_id must be non-empty")
    if from_seq < 1:
        raise ValidationError("from_seq must be >= 1")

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

    events = source_ledger.iter_events(event_type=event_type_filter, from_seq=from_seq)
    if max_events is not None:
        if max_events < 0:
            raise ValidationError("max_events must be >= 0")
        events = events[:max_events]

    projected = 0
    skipped_existing = 0
    last_seq = from_seq - 1
    target_conn = target_ledger._conn
    assert target_conn is not None
    for ev in events:
        orig_seq = int(ev["seq"])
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
            "payload": dict(ev.get("payload", {})),
        }
        existing = target_conn.execute("SELECT event_type, payload_json FROM events WHERE event_id = ?", (proj_id,)).fetchone()
        if existing is not None:
            exp_json = strict_json_dumps(payload)
            if existing["event_type"] == "AIM_PROJECTED_EVENT" and existing["payload_json"] == exp_json:
                skipped_existing += 1
                last_seq = max(last_seq, orig_seq)
                continue
            raise IdempotencyConflictError(f"Projected event conflict for {proj_id!r}")
        target_ledger.append(proj_id, "AIM_PROJECTED_EVENT", payload, actor="amde_v8.aim_integration")
        projected += 1
        last_seq = max(last_seq, orig_seq)

    ok_t, head_t, msg_t = target_ledger.verify_chain_streaming()
    if not ok_t:
        raise RuntimeError(f"Target V8 WAL verification failed after projection: {msg_t}")
    return {
        "schema": BRIDGE_SCHEMA_VERSION,
        "source_ledger_id": source_ledger_id,
        "events_scanned": len(events),
        "projected_new": projected,
        "skipped_idempotent_duplicates": skipped_existing,
        "last_projected_seq": last_seq,
        "target_head_seq": head_t,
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
        fid = str(rec.get("failure_id", ""))
        entry_id = f"fa:{fid}"
        if entry_id in existing_ids:
            skipped += 1
            continue
        cat = str(rec.get("category", "RUNTIME_ERROR"))
        state = _FAILURE_CATEGORY_TO_FRONTIER_STATE.get(cat, "FAILED_IMPLEMENTATION")
        custody = rec.get("_custody", {})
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
        frontier_store.add(entry)
        existing_ids.add(entry_id)
        added += 1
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
        self.wm = wm_engine or WorldModelEngine(self.workspace_dir / "world_model.sqlite3")
        self.ledger = self.wm.ledger

    def run(
        self,
        adapter: DomainDiscoveryAdapter,
        *,
        run_id: str = "aim-closed-loop-001",
        max_evaluations: int = 8,
        use_anti_cycling: bool = True,
        anti_cycling_threshold: float = 0.85,
        conditions_tag: str | None = None,
    ) -> dict[str, Any]:
        if max_evaluations < 1:
            raise ValidationError("max_evaluations must be >= 1")
        cond = conditions_tag or adapter.conditions_tag
        history: list[dict[str, Any]] = []
        evals_used = 0
        skipped_redundant = 0
        failures_recorded = 0
        reconsidered_on_new_cond = 0
        best_cand: DiscoveryCandidate | None = None
        best_res: DiscoveryEvalResult | None = None
        seen_ids: set[str] = set()

        # Bounded outer rounds (never an infinite agent loop!)
        max_rounds = max_evaluations + 2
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

                if use_anti_cycling:
                    risk = self.frontier.check_repeat_risk(
                        cand.statement,
                        conditions_tag=eff_cond,
                        similarity_threshold=anti_cycling_threshold,
                    )
                    if risk.get("repeat_risk") or any(m.get("same_conditions") for m in risk.get("matches", [])):
                        skipped_redundant += 1
                        history.append({"candidate_id": cand.candidate_id, "status": "SKIPPED_ANTI_CYCLING", "conditions_tag": eff_cond, "matches": risk.get("matches", [])})
                        self.ledger.append(f"{run_id}:skip:{cand.candidate_id}", "AIM_CANDIDATE_SKIPPED", {"candidate_id": cand.candidate_id, "reason": "anti_cycling_frontier_match", "conditions_tag": eff_cond}, actor="amde_v8.aim_integration")
                        continue
                    # Track legitimate reconsideration when same statement existed under a DIFFERENT conditions_tag!
                    other_risk = self.frontier.check_repeat_risk(
                        cand.statement,
                        conditions_tag="__probe_any__",
                        similarity_threshold=anti_cycling_threshold,
                    )
                    if other_risk.get("matches") or any(
                        e.conditions_tag != eff_cond and e.statement == cand.statement for e in self.frontier.entries
                    ):
                        reconsidered_on_new_cond += 1

                res = adapter.evaluate(cand)
                evals_used += 1
                made_progress = True
                verified = bool(res.ok and adapter.verify(cand, res))
                rec = {
                    "candidate_id": cand.candidate_id,
                    "statement": cand.statement,
                    "conditions_tag": eff_cond,
                    "status": "VERIFIED" if verified else ("UNVERIFIED_OK" if res.ok else "FAILED"),
                    "ok": res.ok,
                    "verified": verified,
                    "score": res.score,
                    "elapsed_ms": round(res.elapsed_ms, 2),
                    "failure_reason": res.failure_reason,
                    "metrics": res.metrics,
                }
                history.append(rec)
                self.ledger.append(f"{run_id}:eval:{cand.candidate_id}", "AIM_CANDIDATE_EVALUATED", rec, actor="amde_v8.aim_integration")

                if not res.ok or not verified:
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
                        )
                    )
                else:
                    record_advisory_wm_observation(
                        self.wm,
                        entity_id=f"cand:{adapter.domain_name}:{cand.candidate_id}",
                        entity_type="Algorithm",
                        predicted_improvement=float(res.score or 0.0),
                        uncertainty=0.0,
                        ood_flag=False,
                        source_model="amde_v8.aim_integration.verified_eval",
                        evidence_ref=f"wal://{run_id}/eval/{cand.candidate_id}",
                    )
                    if res.score is not None and (best_res is None or best_res.score is None or res.score > best_res.score):
                        best_cand = cand
                        best_res = res
            if not made_progress:
                break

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
        verify_fn: Callable[[DiscoveryCandidate, DiscoveryEvalResult], bool] | None = None,
        *,
        conditions_tag: str = "default",
    ) -> None:
        self.domain_name = domain_name
        self.conditions_tag = conditions_tag
        self._propose = propose_fn
        self._eval = eval_fn
        self._verify = verify_fn or (lambda _c, r: bool(r.ok and r.score is not None))

    def propose_candidates(self, history: Sequence[dict[str, Any]]) -> list[DiscoveryCandidate]:
        return self._propose(history)

    def evaluate(self, candidate: DiscoveryCandidate) -> DiscoveryEvalResult:
        return self._eval(candidate)

    def verify(self, candidate: DiscoveryCandidate, result: DiscoveryEvalResult) -> bool:
        return bool(self._verify(candidate, result))


__all__ = [
    "BRIDGE_SCHEMA_VERSION",
    "CallableDomainAdapter",
    "ClosedLoopDomainDiscoveryController",
    "DiscoveryCandidate",
    "DiscoveryEvalResult",
    "DomainDiscoveryAdapter",
    "UnifiedScopedExecutor",
    "project_aim_wal_to_v8",
    "record_advisory_wm_observation",
    "sync_failure_atlas_to_frontier",
]
