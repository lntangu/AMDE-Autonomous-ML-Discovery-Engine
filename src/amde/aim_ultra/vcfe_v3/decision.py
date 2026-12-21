"""FIX-007 — Independently calibrated abstention & cost-sensitive Bayes decision rules.

All thresholds (`tau_risk`, `tau_cov`) are calibrated STRICTLY on `DECISION_CAL_SEEDS_V3`,
never tuned or cherry-picked on evaluation seeds!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..contracts import CanonicalRecord, SCHEMA_VERSION
from ..vcfe_v2.engine import _KEY_TO_SET, hyp_key
from .benchmark import HiddenCaseSpecV3


@dataclass(frozen=True)
class DecisionCostModel(CanonicalRecord):
    """Transparent decision-loss matrix (zero hidden tuning parameters)."""

    loss_correct: float = 0.0
    loss_wrong_single: float = 1.0
    loss_wrong_multi: float = 1.25
    loss_wrong_ni_commit: float = 1.50
    loss_abstain_ident: float = 0.45
    loss_abstain_ni: float = 0.0
    weight_probe_cost: float = 0.05
    loss_unnecessary_post_y2: float = 0.25
    schema_version: str = SCHEMA_VERSION


def expected_commit_loss(probs: Mapping[str, float], cost_model: DecisionCostModel) -> tuple[str, float]:
    """Return `(best_hyp_key, expected_loss_of_committing)` over the 46-hypothesis posterior."""
    best_k = ""
    best_loss = 1e18
    for k, p in probs.items():
        if k == "NO_FAULT":
            continue
        err_w = cost_model.loss_wrong_single if len(_KEY_TO_SET[k]) == 1 else cost_model.loss_wrong_multi
        exp_l = (1.0 - float(p)) * err_w + float(p) * cost_model.loss_correct
        if exp_l < best_loss - 1e-12 or (abs(exp_l - best_loss) <= 1e-12 and k < best_k):
            best_loss = exp_l
            best_k = k
    return best_k, best_loss


def apply_decision_rule(
    probs: Mapping[str, float],
    *,
    rule: str,
    cost_model: DecisionCostModel,
    tau: float = 0.55,
) -> tuple[tuple[str, ...], bool, float]:
    """Apply a decision rule to a marginal hypothesis posterior (returns preds, abstained, conf)."""
    top_k, top_p = max(probs.items(), key=lambda kv: (kv[1], kv[0]))
    if rule == "cost_sensitive_bayes":
        best_k, exp_commit = expected_commit_loss(probs, cost_model)
        if exp_commit > cost_model.loss_abstain_ident:
            return ("ABSTAIN",), True, float(top_p)
        return tuple(sorted(_KEY_TO_SET[best_k])), False, float(probs.get(best_k, top_p))
    # Threshold-based rules: fixed_tau_055, calibrated_selective_risk, coverage_constrained
    if top_p < tau:
        return ("ABSTAIN",), True, float(top_p)
    return tuple(sorted(_KEY_TO_SET[top_k])), False, float(top_p)


def realized_decision_loss(
    spec: HiddenCaseSpecV3,
    *,
    predicted_causes: tuple[str, ...],
    abstained: bool,
    total_probe_cost: float,
    unnecessary_post_y2_probes: int,
    cost_model: DecisionCostModel,
) -> float:
    if spec.category == "non_identifiable":
        diag_loss = cost_model.loss_abstain_ni if abstained else cost_model.loss_wrong_ni_commit
    elif abstained:
        diag_loss = cost_model.loss_abstain_ident
    else:
        gt = tuple(sorted(spec.ground_truth_causes))
        if predicted_causes == gt:
            diag_loss = cost_model.loss_correct
        else:
            diag_loss = cost_model.loss_wrong_single if spec.category == "single" else cost_model.loss_wrong_multi
    return (
        diag_loss
        + cost_model.weight_probe_cost * float(total_probe_cost)
        + cost_model.loss_unnecessary_post_y2 * float(unnecessary_post_y2_probes)
    )


def evaluate_threshold_curve(
    posteriors: Sequence[tuple[HiddenCaseSpecV3, Mapping[str, float], float, int]],
    *,
    cost_model: DecisionCostModel,
    taus: Sequence[float] = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.65, 0.75, 0.85, 0.90),
) -> list[dict[str, Any]]:
    """Compute selective risk, coverage, ECA, NI false-conf, and expected decision loss across `taus`."""
    n = len(posteriors)
    rows: list[dict[str, Any]] = []
    for tau in taus:
        non_abst = 0
        correct_all = 0
        correct_committed = 0
        ni_n = 0
        fc_ni = 0
        loss_sum = 0.0
        for spec, probs, pcost, unnec in posteriors:
            preds, abst, _ = apply_decision_rule(probs, rule="threshold", cost_model=cost_model, tau=float(tau))
            if not abst:
                non_abst += 1
            if spec.category == "non_identifiable":
                ni_n += 1
                if abst:
                    correct_all += 1
                else:
                    fc_ni += 1
            else:
                gt = tuple(sorted(spec.ground_truth_causes))
                ok = (not abst) and (preds == gt)
                if ok:
                    correct_all += 1
                    correct_committed += 1
            loss_sum += realized_decision_loss(
                spec,
                predicted_causes=preds,
                abstained=abst,
                total_probe_cost=pcost,
                unnecessary_post_y2_probes=unnec,
                cost_model=cost_model,
            )
        cov = (non_abst / n) if n > 0 else None
        sel_risk = (1.0 - (correct_committed / non_abst)) if non_abst > 0 else None
        rows.append(
            {
                "tau": round(float(tau), 4),
                "coverage": round(cov, 6) if cov is not None else None,
                "selective_risk": round(sel_risk, 6) if sel_risk is not None else None,
                "eca": round(correct_all / n, 6) if n > 0 else None,
                "false_conf_ni_rate": round(fc_ni / ni_n, 6) if ni_n > 0 else None,
                "expected_decision_loss": round(loss_sum / n, 6) if n > 0 else None,
            }
        )
    return rows


def calibrate_decision_thresholds(
    decision_cal_posteriors: Sequence[tuple[HiddenCaseSpecV3, Mapping[str, float], float, int]],
    *,
    cost_model: DecisionCostModel,
    max_fc_ni: float = 0.05,
    target_min_coverage: float = 0.70,
) -> dict[str, Any]:
    """Select `tau_selective_risk` and `tau_coverage` strictly on `DECISION_CAL_SEEDS_V3`."""
    curve = evaluate_threshold_curve(decision_cal_posteriors, cost_model=cost_model)
    feasible_risk = [r for r in curve if r["false_conf_ni_rate"] is not None and r["false_conf_ni_rate"] <= max_fc_ni]
    if feasible_risk:
        best_risk = min(feasible_risk, key=lambda r: (r["expected_decision_loss"], -(r["coverage"] or 0.0), r["tau"]))
        tau_risk = float(best_risk["tau"])
        risk_feasible = True
    else:
        best_risk = min(curve, key=lambda r: (r["expected_decision_loss"], r["tau"]))
        tau_risk = float(best_risk["tau"])
        risk_feasible = False

    feasible_cov = [r for r in curve if r["coverage"] is not None and r["coverage"] >= target_min_coverage]
    if feasible_cov:
        best_cov = min(feasible_cov, key=lambda r: (r["expected_decision_loss"], -r["tau"]))
        tau_cov = float(best_cov["tau"])
        cov_feasible = True
    else:
        best_cov = max(curve, key=lambda r: (r["coverage"] or 0.0, -r["tau"]))
        tau_cov = float(best_cov["tau"])
        cov_feasible = False

    return {
        "tau_fixed_055": 0.55,
        "tau_selective_risk": tau_risk,
        "tau_selective_risk_feasible": risk_feasible,
        "tau_coverage_constrained": tau_cov,
        "tau_coverage_feasible": cov_feasible,
        "target_min_coverage": target_min_coverage,
        "max_fc_ni": max_fc_ni,
        "decision_cal_curve": curve,
    }
