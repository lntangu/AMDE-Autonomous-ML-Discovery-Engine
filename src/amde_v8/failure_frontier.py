"""Structured Failure Frontier & Anti-Cycling Research Memory.

Explicitly distinguishes:
- KNOWN_IMPOSSIBLE (under stated assumptions)
- NOT_YET_SOLVED
- NOT_YET_TESTED
- INSUFFICIENT_EVIDENCE
- FAILED_IMPLEMENTATION
- UNSUPPORTED_ENVIRONMENT

Detects near-duplicate hypotheses/experiments to prevent cycling, WITHOUT ever silently
suppressing new evidence or blocking reconsideration when conditions change.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any, Sequence

from amde_v75.core import ValidationError

VALID_FRONTIER_STATES = frozenset({
    "KNOWN_IMPOSSIBLE",
    "NOT_YET_SOLVED",
    "NOT_YET_TESTED",
    "INSUFFICIENT_EVIDENCE",
    "FAILED_IMPLEMENTATION",
    "UNSUPPORTED_ENVIRONMENT",
})


def _tokenize(text: str) -> frozenset[str]:
    return frozenset(t for t in re.split(r"[^a-z0-9_]+", text.lower()) if len(t) >= 2)


def jaccard_similarity(a: str, b: str) -> float:
    ta, tb = _tokenize(a), _tokenize(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


@dataclass(frozen=True)
class FrontierEntry:
    entry_id: str
    domain: str
    statement: str
    state: str
    root_cause: str
    assumptions: str
    evidence_ref: str
    next_experiment: str
    conditions_tag: str = "default"

    def validate(self) -> None:
        if not self.entry_id or not self.statement or not self.evidence_ref:
            raise ValidationError("entry_id, statement, and evidence_ref are required")
        if self.state not in VALID_FRONTIER_STATES:
            raise ValidationError(f"Invalid frontier state: {self.state!r}")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


class FailureFrontierStore:
    """JSON-backed structured frontier & anti-cycling detector (stdlib-only)."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.entries: list[FrontierEntry] = []
        if self.path and (self.path.is_file() or self.path.is_symlink()):
            from amde_v75.core import SecurityBoundaryError, strict_json_loads

            if self.path.is_symlink():
                raise SecurityBoundaryError(f"Symlink rejected at FailureFrontier path: {self.path}")
            if self.path.stat().st_size > 16 * 1024 * 1024:
                raise SecurityBoundaryError(f"FailureFrontier exceeds 16 MiB cap: {self.path}")
            raw = strict_json_loads(self.path.read_text(encoding="utf-8"))
            loaded = [FrontierEntry(**row) for row in raw.get("entries", [])]
            for entry in loaded:
                entry.validate()
            self.entries = loaded

    def save(self) -> None:
        if self.path is None:
            return
        import os
        import tempfile

        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema": "amde-v8-failure-frontier/1.0.0", "entries": [e.to_dict() for e in self.entries]}
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{self.path.name}.", suffix=".tmp", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def add(self, entry: FrontierEntry, *, persist: bool = True) -> dict[str, Any]:
        entry.validate()
        dup = self.check_repeat_risk(entry.statement, conditions_tag=entry.conditions_tag, domain=entry.domain)
        self.entries.append(entry)
        if persist:
            try:
                self.save()
            except BaseException:
                self.entries.pop()
                raise
        return {"added": entry.entry_id, "repeat_warning": dup}

    def check_repeat_risk(
        self,
        candidate_statement: str,
        *,
        conditions_tag: str = "default",
        similarity_threshold: float = 0.65,
        domain: str | None = None,
        blocking_states: frozenset[str] = frozenset({"FAILED_IMPLEMENTATION", "KNOWN_IMPOSSIBLE", "UNSUPPORTED_ENVIRONMENT", "INSUFFICIENT_EVIDENCE"}),
    ) -> dict[str, Any]:
        """Flag near-duplicate prior failure attempts while allowing reconsideration if conditions changed.

        Never treats `NOT_YET_TESTED` (skipped/deferred-unrun) entries as blocking failures.
        """
        matches = []
        for e in self.entries:
            if domain is not None and e.domain != domain:
                continue
            sim = jaccard_similarity(candidate_statement, e.statement)
            if sim >= similarity_threshold:
                same_cond = e.conditions_tag == conditions_tag
                blocks = e.state in blocking_states
                matches.append({
                    "entry_id": e.entry_id,
                    "domain": e.domain,
                    "state": e.state,
                    "conditions_tag": e.conditions_tag,
                    "similarity": round(sim, 4),
                    "same_conditions": same_cond,
                    "blocks_repeat": bool(same_cond and blocks),
                    "allow_reconsideration": (not same_cond) or (not blocks),
                    "evidence_ref": e.evidence_ref,
                })
        return {
            "cycle_risk_detected": any(m["blocks_repeat"] for m in matches),
            "reconsideration_allowed": bool(matches) and all(m["allow_reconsideration"] for m in matches),
            "matches": matches,
        }

    def summarize(self) -> dict[str, Any]:
        counts = {s: 0 for s in sorted(VALID_FRONTIER_STATES)}
        for e in self.entries:
            counts[e.state] += 1
        return {"total_entries": len(self.entries), "by_state": counts}


def seed_default_v8_frontier(entries_extra: Sequence[FrontierEntry] = ()) -> list[FrontierEntry]:
    """Verified AMDE V8 failure-frontier entries anchored to actual committed evidence."""
    base = [
        FrontierEntry(
            "FF-VOI-CAL-001", "voi_calibration",
            "VOI probability calibration across independent classification datasets Brier CI95 < 0.25 and ECE <= 0.12",
            "INSUFFICIENT_EVIDENCE",
            "n=23 clusters yields MDE~0.105 Brier; blind n=12 CI95_hi=0.2710 >= 0.25; combined LODO ECE=0.1901 > 0.12.",
            "Binary RF-vs-LogReg target, OpenML/UCI benchmark distribution",
            "evidence/phase_ac_results.json",
            "Acquire n>=42 (MDE=0.08) to n~104 (delta_Brier=0.05) independent field-log clusters.",
        ),
        FrontierEntry(
            "FF-OPT-LBFGS-NOISY-001", "optimization",
            "Quasi-Newton L-BFGS-B outperforming adaptive first-order norm_mom_rms under noisy mini-batch gradients",
            "KNOWN_IMPOSSIBLE",
            "Stochastic mini-batch noise corrupts curvature pairs and line-search descent checks (lost 8/10 tasks at batch=32).",
            "Fixed random mini-batch batch_size=32 without variance reduction",
            "evidence/phase_ae_results.json",
            "Reconsider only with variance-reduced SVRG/L-BFGS or full-batch smooth Regime A.",
            conditions_tag="minibatch_noisy_b32",
        ),
        FrontierEntry(
            "FF-OPT-RMSE-SKEW-001", "optimizer_selection",
            "Symmetric z*inner_loocv_rmse abstention band on heavy-tailed positive gain distributions",
            "FAILED_IMPLEMENTATION",
            "Skewness +2.376 (66.65x upside/downside extreme ratio) inflated RMSE 3.51x causing 12/13 false abstentions.",
            "Linear Ridge predictor trained on heterogeneous tasks including banknote/elevators",
            "evidence/phase_ad_failure_reproduction.json",
            "Use AsymmetricMADSelector or explore Huber/quantile gain predictors.",
        ),
        FrontierEntry(
            "FF-MEM-HARD-001", "runtime_isolation",
            "Enforced physical RAM hard limit on standard POSIX/Windows without cgroup v2 or Job Object memory cap",
            "UNSUPPORTED_ENVIRONMENT",
            "RLIMIT_AS limits virtual address space, not physical RSS; polling cannot prevent transient spikes.",
            "Standard WSL2/POSIX/Windows user-space without cgroup v2 controller",
            "src/amde_v75/resources.py",
            "Truthfully report memory_limit_enforced=false; enable cgroup v2 only where host exposes controller.",
        ),
        FrontierEntry(
            "FF-MM-NEURAL-001", "multimodal",
            "End-to-end neural video, audio, 3D volumetric, and 4D spatiotemporal understanding models",
            "NOT_YET_TESTED",
            "Contracts and streaming reducers implemented; neural backbone training/evaluation deferred out of V8 core scope.",
            "CPU-first zero-GPU core distribution",
            "src/amde_v8/nd_data.py",
            "Qualify individual modality pipelines with optional GPU extras before cross-modal fusion.",
        ),
    ]
    return base + list(entries_extra)
