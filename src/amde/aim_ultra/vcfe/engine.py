"""Minimum real VCFE engine, 4 baselines, 4 ablations, privileged upper-bound oracle, and replay."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import time
from typing import Any, Mapping, Sequence

from ..contracts import (
    AuthorityRole,
    CanonicalRecord,
    EvidencePointer,
    SCHEMA_VERSION,
    sha256_canonical,
    utc_now_iso,
)
from ..evidence import AppendOnlyEventLedger, ArtifactStore
from .benchmark import (
    ALL_INTERVENTIONS,
    BlindCaseHandle,
    CANONICAL_CAUSES,
    CAUSE_TO_INTERVENTION,
    HiddenCaseSpec,
    INTERVENTION_COSTS,
)

FAULT_CAUSES: tuple[str, ...] = tuple(c for c in CANONICAL_CAUSES if c != "NO_FAULT")

ALL_METHODS: tuple[str, ...] = (
    "random_prior",
    "majority_prior",
    "symptom_heuristic",
    "static_rule_probes",
    "vcfe_mvi",
    "vcfe_no_active_exp",
    "vcfe_no_abstention",
    "vcfe_no_causal_evidence",
    "vcfe_no_multicause_recheck",
    "oracle_upper_bound",
)


@dataclass(frozen=True)
class ProbeRecord(CanonicalRecord):
    action: str
    cost: float
    predicted_hit_causes: tuple[str, ...]
    observed_positive: bool
    observed_reached_target: bool
    observed_final_loss: float
    entropy_before: float
    entropy_after: float


@dataclass(frozen=True)
class VcfeDiagnosticCertificate(CanonicalRecord):
    """Machine-readable, evidence-linked capability-gap certificate."""

    certificate_id: str
    case_token: str
    method: str
    predicted_causes: tuple[str, ...]  # ("ABSTAIN",) when abstained; sorted tuple of 2 causes for multi-cause
    abstained: bool
    probabilities: dict[str, float]
    confidence: float
    probes: tuple[ProbeRecord, ...]
    total_probe_cost: float
    info_gain_per_cost: float
    wall_seconds: float
    cpu_seconds: float
    evidence_pointer: EvidencePointer | None = None
    ambiguity_candidates: tuple[str, ...] = ()
    baseline_reached_target: bool = False
    issued_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION


def _entropy(probs: Mapping[str, float]) -> float:
    h = 0.0
    for p in probs.values():
        if p > 1e-12:
            h -= p * math.log2(p)
    return h


def _normalize(weights: Mapping[str, float]) -> dict[str, float]:
    total = sum(max(0.0, v) for v in weights.values())
    if total <= 0.0:
        n = max(1, len(weights))
        return {k: 1.0 / n for k in weights}
    return {k: max(0.0, v) / total for k, v in weights.items()}


def _symptom_prior(obs: Mapping[str, Any]) -> dict[str, float]:
    """Weak, honest symptom-informed prior (intentionally fallible on confounders!)."""
    w = {c: 1.0 for c in FAULT_CAUSES}
    if obs["diverged"]:
        w["HYPERPARAM_SEARCH_POLICY"] = 2.0
        w["BACKEND_DEFECT"] = 2.0
        w["DATA_CORRUPTION_OR_NOISE"] = 2.0
        w["STATE_MEMORY_INTERFERENCE"] = 1.6
    elif obs["final_loss"] > 20.0:
        w["EVALUATOR_VERIFIER_FAULT"] = 2.2
        w["DISTRIBUTION_SHIFT"] = 1.8
        w["STATE_MEMORY_INTERFERENCE"] = 1.5
    elif obs["oscillation_count"] >= 4:
        w["DATA_CORRUPTION_OR_NOISE"] = 2.0
        w["HYPERPARAM_SEARCH_POLICY"] = 1.6
        w["REPRESENTATION_SCALING_DEFECT"] = 1.4
    elif obs["steps_executed"] <= 6:
        w["RESOURCE_BUDGET_LIMIT"] = 2.5
    else:
        w["REPRESENTATION_SCALING_DEFECT"] = 1.5
        w["ALGORITHMIC_EXPRESSIVITY_LIMIT"] = 1.5
    return _normalize(w)


def _is_positive_causal_signal(action: str, base_obs: Mapping[str, Any], post_obs: Mapping[str, Any]) -> bool:
    if action == "do_independent_evaluator_check" and post_obs.get("eval_discrepancy_detected"):
        return True
    if action == "do_switch_reference_backend" and post_obs.get("backend_discrepancy_detected"):
        return True
    if action == "do_check_shift_reference" and post_obs.get("shift_detected"):
        return True
    if post_obs.get("reached_target") and not base_obs.get("reached_target"):
        return True
    base_l = float(base_obs.get("final_loss", 1e6))
    post_l = float(post_obs.get("final_loss", 1e6))
    if post_l < base_l * 0.5 and post_l < base_l - 0.5:
        return True
    return False


def _expected_info_gain(probs: Mapping[str, float], cause_for_action: str) -> float:
    """Binary-outcome expected Shannon information gain (bits) for probing one causal hypothesis."""
    # Single-cause probe resolves its matching cause cleanly (TPR ~0.95, FPR ~0.05).
    p_match = probs.get(cause_for_action, 0.0)
    p_pos = p_match * 0.95 + (1.0 - p_match) * 0.05
    p_neg = 1.0 - p_pos
    h_cur = _entropy(probs)
    post_pos = _normalize({c: p * (0.95 if c == cause_for_action else 0.05) for c, p in probs.items()})
    post_neg = _normalize({c: p * (0.05 if c == cause_for_action else 0.95) for c, p in probs.items()})
    return max(0.0, h_cur - (p_pos * _entropy(post_pos) + p_neg * _entropy(post_neg)))


def _symptom_heuristic_guess(obs: Mapping[str, Any]) -> tuple[str, float]:
    """Symptom-only baseline (ZERO interventions; vulnerable to misleading symptoms & confounders)."""
    if obs["reached_target"]:
        return "NO_FAULT", 0.95
    if obs["final_loss"] > 20.0 and obs["oscillation_count"] == 0:
        return "EVALUATOR_VERIFIER_FAULT", 0.55
    if obs["diverged"]:
        return "HYPERPARAM_SEARCH_POLICY", 0.50
    if obs["steps_executed"] <= 6:
        return "RESOURCE_BUDGET_LIMIT", 0.65
    if obs["oscillation_count"] >= 4:
        return "DATA_CORRUPTION_OR_NOISE", 0.50
    return "REPRESENTATION_SCALING_DEFECT", 0.45


def run_vcfe_method(
    method: str,
    handle: BlindCaseHandle,
    *,
    rng_seed: int = 0,
    tau_abstain: float = 0.55,
    hidden_oracle_spec: HiddenCaseSpec | None = None,
    artifact_store: ArtifactStore | None = None,
    ledger: AppendOnlyEventLedger | None = None,
) -> VcfeDiagnosticCertificate:
    """Run any VCFE method, baseline, ablation, or privileged upper-bound oracle on a BlindCaseHandle."""
    if method not in ALL_METHODS:
        raise ValueError(f"Unknown VCFE method: {method!r}")
    t0_wall = time.perf_counter()
    t0_cpu = time.process_time()
    rng = random.Random(rng_seed)
    base = handle.baseline_obs
    inv_to_cause = {v: k for k, v in CAUSE_TO_INTERVENTION.items()}
    cert_id = f"vcfe_{method}_{handle.case_token}"
    probes: list[ProbeRecord] = []
    abstained = False
    ambig: tuple[str, ...] = ()
    probs: dict[str, float]
    pred_causes: tuple[str, ...]
    conf: float

    # Privileged upper bound (EXPLICITLY NOT a competitor — reads ground truth directly!)
    if method == "oracle_upper_bound":
        if hidden_oracle_spec is None:
            raise ValueError("oracle_upper_bound requires hidden_oracle_spec")
        if hidden_oracle_spec.category == "non_identifiable":
            pred_causes = ("ABSTAIN",)
            abstained = True
            ambig = tuple(sorted(hidden_oracle_spec.ground_truth_causes + hidden_oracle_spec.twin_causes))
            probs = _normalize({c: 0.5 for c in ambig})
            conf = 0.5
        else:
            pred_causes = tuple(sorted(hidden_oracle_spec.ground_truth_causes))
            probs = {c: (1.0 if c in pred_causes else 0.0) for c in CANONICAL_CAUSES}
            conf = 1.0
    elif base["reached_target"]:
        # Healthy control detected immediately with 0 wasted probes!
        pred_causes = ("NO_FAULT",)
        probs = {c: (1.0 if c == "NO_FAULT" else 0.0) for c in CANONICAL_CAUSES}
        conf = 0.98
    elif method == "random_prior":
        choice = rng.choice(FAULT_CAUSES)
        pred_causes = (choice,)
        probs = {c: (1.0 / len(FAULT_CAUSES) if c != "NO_FAULT" else 0.0) for c in CANONICAL_CAUSES}
        conf = probs[choice]
    elif method == "majority_prior":
        pred_causes = ("HYPERPARAM_SEARCH_POLICY",)
        probs = {c: (0.2 if c == "HYPERPARAM_SEARCH_POLICY" else 0.8 / (len(FAULT_CAUSES) - 1)) for c in CANONICAL_CAUSES if c != "NO_FAULT"}
        probs["NO_FAULT"] = 0.0
        conf = probs["HYPERPARAM_SEARCH_POLICY"]
    elif method == "symptom_heuristic":
        guess, g_conf = _symptom_heuristic_guess(base)
        pred_causes = (guess,)
        rem = (1.0 - g_conf) / max(1, len(FAULT_CAUSES) - 1)
        probs = {c: (g_conf if c == guess else (0.0 if c == "NO_FAULT" else rem)) for c in CANONICAL_CAUSES}
        conf = g_conf
    elif method == "static_rule_probes":
        # Fixed non-adaptive order of allowed probes up to budget B
        hits: list[str] = []
        prior = _symptom_prior(base)
        cur_p = dict(prior)
        for act in handle.allowed_interventions:
            if handle.remaining_budget() <= 0:
                break
            h_b = _entropy(cur_p)
            obs = handle.execute_intervention(act)
            pos = _is_positive_causal_signal(act, base, obs)
            c_name = inv_to_cause[act]
            cur_p = _normalize({c: p * ((0.95 if c == c_name else 0.05) if pos else (0.05 if c == c_name else 0.95)) for c, p in cur_p.items()})
            probes.append(ProbeRecord(act, float(obs["cost"]), (c_name,), pos, bool(obs["reached_target"]), float(obs["final_loss"]), round(h_b, 6), round(_entropy(cur_p), 6)))
            if pos:
                hits.append(c_name)
                if obs["reached_target"]:
                    break
        probs = {**cur_p, "NO_FAULT": 0.0}
        if hits:
            pred_causes = tuple(sorted(set(hits))[:2])
            conf = max(0.55, min(0.95, max(cur_p[h] for h in pred_causes)))
        else:
            pred_causes = ("ABSTAIN",)
            abstained = True
            ambig = tuple(sorted(c for c, p in cur_p.items() if p >= 0.08))
            conf = max(cur_p.values())
    else:
        # VCFE MVI + ablations!
        use_active = method != "vcfe_no_active_exp"
        allow_abstain = method != "vcfe_no_abstention"
        use_causal = method != "vcfe_no_causal_evidence"
        check_multi = method != "vcfe_no_multicause_recheck"

        cur_p = _symptom_prior(base)
        residual_p = dict(cur_p)
        found_causes: list[str] = []
        tried: set[str] = set()
        resolved = False

        while handle.remaining_budget() > 0 and not resolved:
            candidates = [a for a in handle.allowed_interventions if a not in tried]
            if not candidates:
                break
            search_belief = residual_p if (found_causes and check_multi) else cur_p
            if use_active:
                best_act = max(
                    candidates,
                    key=lambda a: (_expected_info_gain(search_belief, inv_to_cause[a]), -INTERVENTION_COSTS[a], a),
                )
            else:
                best_act = rng.choice(candidates)
            tried.add(best_act)
            c_name = inv_to_cause[best_act]
            h_before = _entropy(search_belief)
            obs = handle.execute_intervention(best_act)
            pos = _is_positive_causal_signal(best_act, base, obs)
            if use_causal:
                cur_p = _normalize(
                    {c: p * ((0.95 if c == c_name else 0.05) if pos else (0.05 if c == c_name else 0.95)) for c, p in cur_p.items()}
                )
                if pos:
                    found_causes.append(c_name)
                    if obs["reached_target"] or not check_multi:
                        resolved = True
                    else:
                        # Residual failure persists: renormalize belief over unfound causes for next probe.
                        residual_p = _normalize({c: (0.0 if c in found_causes else p) for c, p in residual_p.items()})
                else:
                    residual_p = _normalize(
                        {c: (0.0 if c in found_causes else p * (0.05 if c == c_name else 0.95)) for c, p in residual_p.items()}
                    )
            h_after = _entropy(residual_p if (found_causes and check_multi) else cur_p)
            probes.append(
                ProbeRecord(
                    action=best_act,
                    cost=float(obs["cost"]),
                    predicted_hit_causes=(c_name,),
                    observed_positive=(pos if use_causal else False),
                    observed_reached_target=bool(obs["reached_target"]),
                    observed_final_loss=float(obs["final_loss"]),
                    entropy_before=round(h_before, 6),
                    entropy_after=round(h_after, 6),
                )
            )

        probs = {**cur_p, "NO_FAULT": 0.0}
        # Identify un-probed/blocked hypotheses still consistent with all negative evidence!
        blocked_causes = [c for c in FAULT_CAUSES if CAUSE_TO_INTERVENTION[c] not in handle.allowed_interventions]

        if found_causes:
            uniq = tuple(sorted(set(found_causes))[:2])
            pred_causes = uniq
            if resolved:
                conf = max(0.82, max(cur_p.get(c, 0.0) for c in uniq))
            else:
                # Residual failure remains after found remedy -> cap confidence honestly (possible unprobed 2nd cause).
                conf = min(0.65, max(0.50, max(cur_p.get(c, 0.0) for c in uniq)))
        else:
            top_c = max(cur_p, key=lambda k: cur_p[k])
            top_p = cur_p[top_c]
            # If distinguishing probes were blocked (multiple hypotheses remain unprobed/tied) -> ABSTAIN!
            if allow_abstain and (len(blocked_causes) >= 2 or top_p < tau_abstain):
                pred_causes = ("ABSTAIN",)
                abstained = True
                ambig = tuple(sorted(blocked_causes if len(blocked_causes) >= 2 else [c for c, p in cur_p.items() if p >= top_p * 0.6]))
                conf = min(0.49, top_p)
            else:
                pred_causes = (top_c,)
                conf = top_p

    wall_s = round(max(0.0, time.perf_counter() - t0_wall), 6)
    cpu_s = round(max(0.0, time.process_time() - t0_cpu), 6)
    tot_cost = round(sum(pr.cost for pr in probes), 4)
    ig = (probes[0].entropy_before - probes[-1].entropy_after) if probes else 0.0
    ig_per_cost = round(max(0.0, ig) / tot_cost, 6) if tot_cost > 0.0 else 0.0

    cert_draft = VcfeDiagnosticCertificate(
        certificate_id=cert_id,
        case_token=handle.case_token,
        method=method,
        predicted_causes=pred_causes,
        abstained=abstained,
        probabilities={k: round(float(v), 6) for k, v in sorted(probs.items())},
        confidence=round(float(max(0.0, min(1.0, conf))), 6),
        probes=tuple(probes),
        total_probe_cost=tot_cost,
        info_gain_per_cost=ig_per_cost,
        wall_seconds=wall_s,
        cpu_seconds=cpu_s,
        ambiguity_candidates=ambig,
        baseline_reached_target=bool(base["reached_target"]),
    )
    if artifact_store is not None:
        art_sha = artifact_store.put_json(cert_draft.to_dict(), kind="vcfe_certificate")
        lseq = None
        lsha = None
        if ledger is not None:
            ev = ledger.append(
                "VCFE_CERTIFICATE_ISSUED",
                {"certificate_id": cert_id, "case_token": handle.case_token, "method": method, "artifact_sha256": art_sha},
                actor_role=AuthorityRole.VERIFIER,
            )
            lseq = int(ev["seq"])
            lsha = str(ev["event_sha256"])
        ptr = EvidencePointer(art_sha, "vcfe_certificate", cert_id, lseq, lsha)
        return VcfeDiagnosticCertificate(**{**cert_draft.__dict__, "evidence_pointer": ptr})
    return cert_draft


def replay_vcfe_certificate(
    cert: VcfeDiagnosticCertificate,
    spec: HiddenCaseSpec,
    *,
    artifact_store: ArtifactStore | None = None,
) -> dict[str, Any]:
    """Independently replay the exact probe sequence recorded in a VCFE certificate and verify outcome parity."""
    mismatches: list[str] = []
    if artifact_store is not None:
        if cert.evidence_pointer is None:
            mismatches.append("missing_evidence_pointer")
        else:
            stored = artifact_store.get_json(cert.evidence_pointer.artifact_sha256)
            expected_draft = {**cert.to_dict(), "evidence_pointer": None}
            if stored != expected_draft:
                mismatches.append("artifact_draft_mismatch")
    if cert.case_token != spec.case_token:
        mismatches.append("case_token_mismatch")
    if not cert.predicted_causes:
        mismatches.append("empty_predicted_causes")
    handle = BlindCaseHandle(spec)
    for pr in cert.probes:
        if pr.action not in handle.allowed_interventions:
            mismatches.append(f"{pr.action}:disallowed_action")
            continue
        obs = handle.execute_intervention(pr.action)
        pos = _is_positive_causal_signal(pr.action, handle.baseline_obs, obs)
        if abs(float(obs["cost"]) - pr.cost) > 1e-6:
            mismatches.append(f"{pr.action}:cost_mismatch")
        if bool(obs["reached_target"]) != pr.observed_reached_target:
            mismatches.append(f"{pr.action}:reached_mismatch")
        if abs(float(obs["final_loss"]) - pr.observed_final_loss) > 1e-6:
            mismatches.append(f"{pr.action}:loss_mismatch")
        if cert.method != "vcfe_no_causal_evidence" and pos != pr.observed_positive:
            mismatches.append(f"{pr.action}:signal_mismatch")
    return {
        "certificate_id": cert.certificate_id,
        "outcome": "VERIFIED_MATCH" if not mismatches else "VALUE_MISMATCH",
        "mismatches": mismatches,
        "probes_replayed": len(cert.probes),
    }
