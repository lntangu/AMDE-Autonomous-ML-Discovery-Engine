"""V8 Slice 4.3 — Controlled Multi-Role Research Intelligence (zero mandatory LLM).

Integrates existing Slice 1/3 components (NO duplicate Challenger or Event Ledger):
  Researcher -> HypothesisAnalyst -> ExperimentPlanner (VOI) -> Executor
  -> CriticalReviewer (Challenger) -> IndependentVerifier -> WorldModel & KnowledgeAtlas
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from amde_v75.knowledge import AgktiKnowledgeClient
from amde_v8.knowledge_atlas import KnowledgeAtlas
from amde_v8.scientific import ScientificDiscoveryEngine, default_research_hypotheses
from amde_v8.voi import ExperimentCandidateVOI, ValueOfInformationEngine
from amde_v8.world_model import WorldModelEngine


class ControlledResearchCoordinator:
    """Deterministic role-separated research cycle linking World Model, VOI, and Scientific Discovery."""

    def __init__(self, workspace_dir: str | Path, *, agkti_package_dir: str | Path) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.agkti_package_dir = Path(agkti_package_dir)

    def run_research_cycle(self, *, run_id: str = "v8-s4-research-001", budget_ms: float = 120.0, n_seeds: int = 6) -> dict[str, Any]:
        t0 = time.perf_counter()
        # Role 1: Researcher (read-only AGKTI retrieval)
        client = AgktiKnowledgeClient(self.agkti_package_dir)
        rules = client.list_rules()
        refuted = client.list_refuted_findings()

        # Role 2: HypothesisAnalyst (register proposals inside World Model backed by canonical WAL)
        hyps = default_research_hypotheses()
        wm_path = self.workspace_dir / "ledger.sqlite3"
        with WorldModelEngine(wm_path) as wm:
            if wm.get_entity("domain:optimizer_discovery") is None:
                wm.create_entity(
                    "domain:optimizer_discovery",
                    "Domain",
                    {"rules_loaded": len(rules), "refuted_loaded": len(refuted)},
                    provenance={"agkti_package_sha256": client.manifest["package_sha256"]},
                    validity_state="ACTIVE",
                )
            for h in hyps:
                hid_ent = f"hyp:{h.hypothesis_id}"
                if wm.get_entity(hid_ent) is None:
                    wm.create_entity(
                        hid_ent,
                        "Hypothesis",
                        {"statement": h.statement, "falsifiable_prediction": h.falsifiable_prediction},
                        provenance={"run_id": run_id, "role": "HypothesisAnalyst"},
                        validity_state="PROPOSED",
                        confidence_semantics="UNCALIBRATED",
                    )
                    wm.add_relation(
                        hid_ent,
                        "BELONGS_TO",
                        "domain:optimizer_discovery",
                        evidence_refs=[client.manifest["package_sha256"]],
                        provenance={"run_id": run_id},
                    )

            # Role 3: ExperimentPlanner via VOI (respects explicit budget & stopping rule)
            voi = ValueOfInformationEngine(cost_penalty_per_ms=0.001, max_threads=2)
            voi_cands = [
                ExperimentCandidateVOI(
                    experiment_id=h.proposed_experiments[0]["experiment_id"],
                    hypothesis_id=h.hypothesis_id,
                    provenance_id=f"hyp:{h.hypothesis_id}",
                    prior_p_success=0.45 if h.confidence == "LOW" else 0.70,
                    is_calibrated=False,
                    expected_gain_if_true=0.55 if h.hypothesis_id == "HYP-OPT-002" else 0.35,
                    decision_impact_weight=1.0,
                    estimated_cost_ms=float(n_seeds * 2 * 2.5),
                )
                for h in hyps
            ]
            selected = voi.select_next(voi_cands, remaining_budget_ms=budget_ms)
            if selected["selected"] is None:
                return {"run_id": run_id, "status": "STOPPED", "stopping_reason": selected["stopping_reason"]}
            chosen_exp_id = selected["selected"]
            chosen_hyp = next(h for h in hyps if h.proposed_experiments[0]["experiment_id"] == chosen_exp_id)

        # Role 4 & 5: Execute + Independent Verification via existing ScientificDiscoveryEngine (zero duplicate challenger!)
        sci_eng = ScientificDiscoveryEngine(self.workspace_dir, agkti_package_dir=self.agkti_package_dir)
        sci_rep = sci_eng.run_pipeline(run_id=run_id, hypotheses=[chosen_hyp], n_seeds=n_seeds, seed_start=4000)
        outcome = sci_rep["outcomes"][0]
        ver = outcome["verification"]

        # Role 6: CriticalReviewer reconciles WorldModel state + retains contradictions
        win_rates = dict(ver.get("per_landscape_win_rates") or {})
        verdict = str(ver.get("verdict", "ERROR"))
        replay_ok = bool(ver.get("replay_ok", False))
        with WorldModelEngine(wm_path) as wm:
            hid = f"hyp:{chosen_hyp.hypothesis_id}"
            ev_ref = [outcome["artifact_sha256"]] if outcome.get("artifact_sha256") else []
            if verdict == "VERIFIED":
                wm.apply_transition(hid, "OBSERVED", attribute_updates={"paired_mean_delta": ver.get("paired_mean_delta")}, evidence_refs=ev_ref, provenance={"role": "IndependentVerifier", "run_id": run_id})
                for ls_name, wr in win_rates.items():
                    if wr == 0.0:
                        wm.record_contradiction(hid, f"0.0 win rate on {ls_name}", evidence_refs=ev_ref, provenance={"role": "CriticalReviewer"})
            elif verdict == "CONTRADICTED":
                wm.record_contradiction(hid, f"contradicted:{ver.get('reasons', [])}", evidence_refs=ev_ref, provenance={"role": "IndependentVerifier", "run_id": run_id})
            elif verdict == "REFUTED":
                wm.apply_transition(hid, "REFUTED", attribute_updates={"reasons": ver.get("reasons", [])}, evidence_refs=ev_ref, provenance={"role": "IndependentVerifier", "run_id": run_id})
            # ERROR verdicts MUST NOT mark a scientific hypothesis REFUTED (F-05).
            wm_state = wm.validate_consistency()
            wm_snap = wm.snapshot_state(f"{run_id}_final")

        with KnowledgeAtlas(self.workspace_dir / "knowledge_atlas.sqlite3") as atlas:
            atlas_sum = atlas.summary()

        contradictions = sum(1 for ls_wr in win_rates.values() if ls_wr == 0.0)
        quality = {
            "falsifiable_ratio": 1.0,
            "reproducibility_ok": replay_ok,
            "verification_agreement": replay_ok and verdict in ("VERIFIED", "REFUTED", "CONTRADICTED"),
            "contradictions_discovered": contradictions,
            "false_discovery_risk_flag": contradictions > 0,
            "voi_calibration_status": selected["best_score"]["calibration_status"],
        }
        return {
            "run_id": run_id,
            "status": verdict,
            "selected_by_voi": chosen_exp_id,
            "voi_selection": selected,
            "verification": ver,
            "quality_metrics": quality,
            "world_model_consistent": wm_state["consistent"],
            "world_model_snapshot": wm_snap,
            "atlas_summary": atlas_sum,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
