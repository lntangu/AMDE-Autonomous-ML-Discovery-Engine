"""FIX-011 & FIX-013 — NI-aware hierarchical priors & exact 52-action × 48-state Bayes decision loss.

PURE module (ZERO `benchmark_v4` / `HiddenCaseSpecV4` imports) so `_worker_v4.py` can import it
safely inside the isolated candidate subprocess without pulling in any privileged evaluator module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..contracts import CanonicalRecord, ContractValidationError, SCHEMA_VERSION, require_finite_float

AMBIG_PREFIX_V4 = "AMBIG::"
NI_PAIRS_CANON_V4: tuple[tuple[str, str], ...] = (
    ("BACKEND_DEFECT", "EVALUATOR_VERIFIER_FAULT"),
    ("RESOURCE_BUDGET_LIMIT", "STATE_MEMORY_INTERFERENCE"),
)
FAULT_CAUSES_V4: tuple[str, ...] = (
    "ALGORITHMIC_EXPRESSIVITY_LIMIT",
    "BACKEND_DEFECT",
    "DATA_CORRUPTION_OR_NOISE",
    "DISTRIBUTION_SHIFT",
    "EVALUATOR_VERIFIER_FAULT",
    "HYPERPARAM_SEARCH_POLICY",
    "REPRESENTATION_SCALING_DEFECT",
    "RESOURCE_BUDGET_LIMIT",
    "STATE_MEMORY_INTERFERENCE",
)


def _pair_key(a: str, b: str) -> str:
    x, y = sorted((a, b))
    return f"{x}|{y}"


def _ambig_key(a: str, b: str) -> str:
    x, y = sorted((a, b))
    return f"{AMBIG_PREFIX_V4}{x}|{y}"


SINGLE_KEYS_V4: tuple[str, ...] = tuple(sorted(FAULT_CAUSES_V4))
MULTI_KEYS_V4: tuple[str, ...] = tuple(
    sorted(
        _pair_key(FAULT_CAUSES_V4[i], FAULT_CAUSES_V4[j])
        for i in range(len(FAULT_CAUSES_V4))
        for j in range(i + 1, len(FAULT_CAUSES_V4))
    )
)
AMBIG_KEYS_V4: tuple[str, ...] = tuple(sorted(_ambig_key(a, b) for a, b in NI_PAIRS_CANON_V4))
ALL_KEYS_V4: tuple[str, ...] = ("NO_FAULT",) + SINGLE_KEYS_V4 + MULTI_KEYS_V4 + AMBIG_KEYS_V4
SINGLE_KEY_SET_V4: frozenset[str] = frozenset(SINGLE_KEYS_V4)
MULTI_KEY_SET_V4: frozenset[str] = frozenset(MULTI_KEYS_V4)
AMBIG_KEY_SET_V4: frozenset[str] = frozenset(AMBIG_KEYS_V4)

PRIOR_VERSION_V4 = "vcfe-v3-hier-prior-4.0.0"


@dataclass(frozen=True)
class HierarchicalPriorV4(CanonicalRecord):
    """Explicit 4-category prior: `p_healthy + p_single + p_multi + p_ni == 1.0`."""

    prior_id: str
    interpretation: str
    p_healthy: float
    p_single: float
    p_multi: float
    p_ni: float
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        for nm, val in (
            ("p_healthy", self.p_healthy),
            ("p_single", self.p_single),
            ("p_multi", self.p_multi),
            ("p_ni", self.p_ni),
        ):
            require_finite_float(val, nm, min_value=0.0, max_value=1.0)
        tot = self.p_healthy + self.p_single + self.p_multi + self.p_ni
        if abs(tot - 1.0) > 1e-9:
            raise ContractValidationError(f"HierarchicalPriorV4 mass must sum to 1.0, got {tot}")

    def full_hypothesis_prior(self) -> dict[str, float]:
        out: dict[str, float] = {"NO_FAULT": float(self.p_healthy)}
        ps = float(self.p_single) / len(SINGLE_KEYS_V4)
        pm = float(self.p_multi) / len(MULTI_KEYS_V4)
        pn = float(self.p_ni) / len(AMBIG_KEYS_V4)
        for k in SINGLE_KEYS_V4:
            out[k] = ps
        for k in MULTI_KEYS_V4:
            out[k] = pm
        for k in AMBIG_KEYS_V4:
            out[k] = pn
        return out

    def to_ipc_payload(self) -> dict[str, Any]:
        return {
            "prior_id": self.prior_id,
            "interpretation": self.interpretation,
            "p_healthy": self.p_healthy,
            "p_single": self.p_single,
            "p_multi": self.p_multi,
            "p_ni": self.p_ni,
        }


def get_prior_presets_v4() -> dict[str, HierarchicalPriorV4]:
    """Prespecified Iteration #4 priors (96 cases/seed = 12 healthy, 54 single, 18 multi, 12 NI)."""
    return {
        "benchmark_prevalence_v4": HierarchicalPriorV4(
            prior_id="benchmark_prevalence_v4",
            interpretation="benchmark_prevalence_only_not_deployment_claim",
            p_healthy=12.0 / 96.0,
            p_single=54.0 / 96.0,
            p_multi=18.0 / 96.0,
            p_ni=12.0 / 96.0,
        ),
        "equal_category_v4": HierarchicalPriorV4(
            prior_id="equal_category_v4",
            interpretation="neutral_4category_reference_control",
            p_healthy=0.25,
            p_single=0.25,
            p_multi=0.25,
            p_ni=0.25,
        ),
        "conservative_multi_v4": HierarchicalPriorV4(
            prior_id="conservative_multi_v4",
            interpretation="parsimonious_single_fault_preference",
            p_healthy=0.125,
            p_single=0.65,
            p_multi=0.10,
            p_ni=0.125,
        ),
    }


@dataclass(frozen=True)
class DecisionCostModelV4(CanonicalRecord):
    """Transparent NI-aware decision-cost matrix incorporating `loss_wrong_ni_commit` directly."""

    loss_correct: float = 0.0
    loss_correct_ni_class: float = 0.0
    loss_wrong_single: float = 1.0
    loss_wrong_multi: float = 1.25
    loss_wrong_healthy: float = 1.0  # Saying NO_FAULT when faulty or vice versa
    loss_wrong_ni_commit: float = 1.50  # Any wrong non-abstain commit on AMBIG::*
    loss_wrong_ambig_on_multi: float = 1.25  # Labeling genuine BOTH(A,B) as ONE_OF(A,B)
    loss_abstain_ident: float = 0.45
    loss_abstain_ni: float = 0.10
    weight_probe_cost: float = 0.05
    loss_unnecessary_post_y2: float = 0.25
    schema_version: str = SCHEMA_VERSION

    def to_ipc_payload(self) -> dict[str, float]:
        return {
            "loss_correct": self.loss_correct,
            "loss_correct_ni_class": self.loss_correct_ni_class,
            "loss_wrong_single": self.loss_wrong_single,
            "loss_wrong_multi": self.loss_wrong_multi,
            "loss_wrong_healthy": self.loss_wrong_healthy,
            "loss_wrong_ni_commit": self.loss_wrong_ni_commit,
            "loss_wrong_ambig_on_multi": self.loss_wrong_ambig_on_multi,
            "loss_abstain_ident": self.loss_abstain_ident,
            "loss_abstain_ni": self.loss_abstain_ni,
            "weight_probe_cost": self.weight_probe_cost,
            "loss_unnecessary_post_y2": self.loss_unnecessary_post_y2,
        }


def _causes_and_kind_for_key(k: str) -> tuple[tuple[str, ...], str]:
    if k == "NO_FAULT":
        return ("NO_FAULT",), "healthy"
    if k in AMBIG_KEY_SET_V4:
        a, b = k[len(AMBIG_PREFIX_V4) :].split("|", 1)
        return tuple(sorted((a, b))), "ambiguous_class"
    return tuple(sorted(k.split("|"))), "exact"


def expected_decision_losses_v4(
    probs: Mapping[str, float],
    cm: DecisionCostModelV4,
) -> dict[str, float]:
    """Compute exact expected loss for all 48 hypothesis commits + `ABSTAIN`, explicitly using `P(NI | obs)`."""
    p_ni_mass = sum(float(probs.get(k, 0.0)) for k in AMBIG_KEYS_V4)
    p_h = float(probs.get("NO_FAULT", 0.0))
    p_single_mass = sum(float(probs.get(k, 0.0)) for k in SINGLE_KEYS_V4)
    p_multi_mass = sum(float(probs.get(k, 0.0)) for k in MULTI_KEYS_V4)

    losses: dict[str, float] = {
        "ABSTAIN": (1.0 - p_ni_mass) * cm.loss_abstain_ident + p_ni_mass * cm.loss_abstain_ni
    }
    # Commit NO_FAULT (healthy)
    losses["NO_FAULT"] = (
        p_h * cm.loss_correct
        + p_ni_mass * cm.loss_wrong_ni_commit
        + p_single_mass * cm.loss_wrong_healthy
        + p_multi_mass * cm.loss_wrong_multi
    )
    # Commit exact single
    for k in SINGLE_KEYS_V4:
        pk = float(probs.get(k, 0.0))
        losses[k] = (
            pk * cm.loss_correct
            + p_ni_mass * cm.loss_wrong_ni_commit
            + p_h * cm.loss_wrong_healthy
            + (p_single_mass - pk) * cm.loss_wrong_single
            + p_multi_mass * cm.loss_wrong_multi
        )
    # Commit exact multi BOTH(A, B)
    for k in MULTI_KEYS_V4:
        pk = float(probs.get(k, 0.0))
        losses[k] = (
            pk * cm.loss_correct
            + p_ni_mass * cm.loss_wrong_ni_commit
            + p_h * cm.loss_wrong_healthy
            + p_single_mass * cm.loss_wrong_single
            + (p_multi_mass - pk) * cm.loss_wrong_multi
        )
    # Commit ambiguous equivalence class ONE_OF(A, B)
    for k in AMBIG_KEYS_V4:
        pk = float(probs.get(k, 0.0))
        pair_multi_k = k[len(AMBIG_PREFIX_V4) :]
        p_both = float(probs.get(pair_multi_k, 0.0))
        losses[k] = (
            pk * cm.loss_correct_ni_class
            + (p_ni_mass - pk) * cm.loss_wrong_ni_commit
            + p_both * cm.loss_wrong_ambig_on_multi
            + p_h * cm.loss_wrong_healthy
            + p_single_mass * cm.loss_wrong_single
            + (p_multi_mass - p_both) * cm.loss_wrong_multi
        )
    return losses


def apply_decision_rule_v4(
    probs: Mapping[str, float],
    *,
    rule: str,
    cost_model: DecisionCostModelV4,
    tau: float = 0.55,
) -> tuple[tuple[str, ...], str, bool, float]:
    """Apply decision rule over 48 hypotheses -> `(predicted_causes, prediction_kind, abstained, confidence)`."""
    top_k, top_p = max(((k, float(probs.get(k, 0.0))) for k in ALL_KEYS_V4), key=lambda kv: (kv[1], kv[0]))
    if rule == "ni_aware_bayes":
        losses = expected_decision_losses_v4(probs, cost_model)
        best_a = min(losses.keys(), key=lambda a: (losses[a], a))
        if best_a == "ABSTAIN":
            return ("ABSTAIN",), "abstain", True, top_p
        preds, pkind = _causes_and_kind_for_key(best_a)
        return preds, pkind, False, float(probs.get(best_a, top_p))
    if rule == "no_abstain":
        preds, pkind = _causes_and_kind_for_key(top_k)
        return preds, pkind, False, top_p
    # Threshold-based rules (`fixed_tau_055`, `threshold`, `selective_risk`, `coverage_constrained`)
    if top_p < tau:
        return ("ABSTAIN",), "abstain", True, top_p
    preds, pkind = _causes_and_kind_for_key(top_k)
    return preds, pkind, False, top_p


def evaluate_threshold_curve_v4(
    records: Sequence[tuple[str, tuple[str, ...], tuple[str, ...], Mapping[str, float], float, int]],
    *,
    cost_model: DecisionCostModelV4,
    taus: Sequence[float] = (0.10, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.65, 0.75, 0.85, 0.90),
) -> list[dict[str, Any]]:
    """Evaluate selective risk, coverage, ECA, NI exact/false-conf, and expected loss across `taus`.

    Each item is `(category, gt_causes, eq_class, probs, probe_cost, unnec_post_y2)`.
    """
    n = len(records)
    rows: list[dict[str, Any]] = []
    for tau in taus:
        non_abst = correct_all = correct_committed = ni_n = fc_ni = ni_exact = 0
        loss_sum = 0.0
        for cat, gt, eq_cls, probs, pcost, unnec in records:
            preds, pkind, abst, _ = apply_decision_rule_v4(probs, rule="threshold", cost_model=cost_model, tau=float(tau))
            if not abst:
                non_abst += 1
            if cat == "non_identifiable":
                ni_n += 1
                if abst:
                    correct_all += 1
                    d_loss = cost_model.loss_abstain_ni
                elif pkind == "ambiguous_class" and preds == tuple(sorted(eq_cls)):
                    correct_all += 1
                    correct_committed += 1
                    ni_exact += 1
                    d_loss = cost_model.loss_correct_ni_class
                else:
                    fc_ni += 1
                    d_loss = cost_model.loss_wrong_ni_commit
            elif abst:
                d_loss = cost_model.loss_abstain_ident
            elif cat == "healthy":
                ok = pkind == "healthy" and preds == ("NO_FAULT",)
                if ok:
                    correct_all += 1
                    correct_committed += 1
                d_loss = cost_model.loss_correct if ok else cost_model.loss_wrong_healthy
            elif cat == "single":
                ok = pkind == "exact" and preds == tuple(sorted(gt))
                if ok:
                    correct_all += 1
                    correct_committed += 1
                d_loss = cost_model.loss_correct if ok else cost_model.loss_wrong_single
            else:  # multi
                ok = pkind == "exact" and preds == tuple(sorted(gt))
                if ok:
                    correct_all += 1
                    correct_committed += 1
                d_loss = (
                    cost_model.loss_correct
                    if ok
                    else (
                        cost_model.loss_wrong_ambig_on_multi
                        if pkind == "ambiguous_class"
                        else cost_model.loss_wrong_multi
                    )
                )
            loss_sum += d_loss + cost_model.weight_probe_cost * pcost + cost_model.loss_unnecessary_post_y2 * unnec
        cov = (non_abst / n) if n > 0 else None
        sel_risk = (1.0 - (correct_committed / non_abst)) if non_abst > 0 else None
        rows.append(
            {
                "tau": round(float(tau), 4),
                "coverage": round(cov, 6) if cov is not None else None,
                "selective_risk": round(sel_risk, 6) if sel_risk is not None else None,
                "eca": round(correct_all / n, 6) if n > 0 else None,
                "ni_exact_rate": round(ni_exact / ni_n, 6) if ni_n > 0 else None,
                "false_conf_ni_rate": round(fc_ni / ni_n, 6) if ni_n > 0 else None,
                "expected_decision_loss": round(loss_sum / n, 6) if n > 0 else None,
            }
        )
    return rows


def calibrate_decision_thresholds_v4(
    dec_cal_records: Sequence[tuple[str, tuple[str, ...], tuple[str, ...], Mapping[str, float], float, int]],
    *,
    cost_model: DecisionCostModelV4,
    max_fc_ni: float = 0.05,
    target_min_coverage: float = 0.70,
) -> dict[str, Any]:
    """Select thresholds strictly on `DECISION_CAL_SEEDS_V4`; report `FEASIBLE` vs `INFEASIBLE` honestly."""
    curve = evaluate_threshold_curve_v4(dec_cal_records, cost_model=cost_model)
    feas_risk = [r for r in curve if r["false_conf_ni_rate"] is not None and r["false_conf_ni_rate"] <= max_fc_ni]
    if feas_risk:
        best_r = min(feas_risk, key=lambda r: (r["expected_decision_loss"], -(r["coverage"] or 0.0), r["tau"]))
        tau_risk, risk_status = float(best_r["tau"]), "FEASIBLE"
    else:
        best_r = min(curve, key=lambda r: (r["expected_decision_loss"], r["tau"]))
        tau_risk, risk_status = float(best_r["tau"]), "INFEASIBLE"

    feas_cov = [r for r in curve if r["coverage"] is not None and r["coverage"] >= target_min_coverage]
    if feas_cov:
        best_c = min(feas_cov, key=lambda r: (r["expected_decision_loss"], -r["tau"]))
        tau_cov, cov_status = float(best_c["tau"]), "FEASIBLE"
    else:
        best_c = max(curve, key=lambda r: (r["coverage"] or 0.0, -r["tau"]))
        tau_cov, cov_status = float(best_c["tau"]), "INFEASIBLE"

    return {
        "tau_fixed_055": 0.55,
        "tau_selective_risk": tau_risk,
        "selective_risk_constraint_status": risk_status,
        "tau_coverage_constrained": tau_cov,
        "coverage_constraint_status": cov_status,
        "max_fc_ni": max_fc_ni,
        "target_min_coverage": target_min_coverage,
        "decision_cal_curve": curve,
    }
