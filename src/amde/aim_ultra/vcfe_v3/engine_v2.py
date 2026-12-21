"""VCFE v3 Iteration #3 engine operating strictly over zero-privilege `CandidateSessionProxy`."""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

from ..vcfe.benchmark import ALL_INTERVENTIONS, CAUSE_TO_INTERVENTION, INTERVENTION_COSTS
from ..vcfe_v2.engine import _dynamic_rule_order, _entropy, hyp_key
from .calibration_v2 import ActionConditionedModelV3, observable_base_context
from .decision import DecisionCostModel, apply_decision_rule
from .engine import ProbeRecordV3, VcfeV3Certificate
from .isolation_ipc import CandidateSessionProxy
from .priors import HierarchicalPriorV3

_INV_TO_CAUSE: dict[str, str] = {v: k for k, v in CAUSE_TO_INTERVENTION.items()}

ITER3_CAL_METHODS: tuple[str, ...] = (
    "vcfe_v3_ac_eig",
    "vcfe_v3_ac_vod",
    "vcfe_v3_ac_ec2",
    "vcfe_v3_ac_vod_cost_bayes",
    "vcfe_v3_ac_vod_no_immediate_stop",
    "vcfe_v3_ac_vod_no_abstain",
)


def _ac_eig(joint: Mapping[str, Mapping[str, float]], model: ActionConditionedModelV3, action: str, rem: frozenset[str], bctx: str) -> float:
    h_cur = _entropy(model.marginal_hypothesis_probs(joint))
    exp_h = 0.0
    for y1 in (False, True):
        for y2 in (False, True):
            marg, post_m, _ = model.marginal_outcome_prob(joint, action, rem, bctx, y1, y2)
            if marg > 1e-12:
                exp_h += marg * _entropy(post_m)
    return max(0.0, h_cur - exp_h)


def _ac_ec2(joint: Mapping[str, Mapping[str, float]], model: ActionConditionedModelV3, action: str, rem: frozenset[str], bctx: str) -> float:
    cur_m = model.marginal_hypothesis_probs(joint)
    tot_mass = 1.0 - sum(p * p for p in cur_m.values())
    if tot_mass <= 1e-12:
        return 0.0
    exp_res = 0.0
    for y1 in (False, True):
        for y2 in (False, True):
            marg, post_m, _ = model.marginal_outcome_prob(joint, action, rem, bctx, y1, y2)
            if marg > 1e-12:
                exp_res += marg * (1.0 - sum(p * p for p in post_m.values()))
    return max(0.0, tot_mass - exp_res)


def _ac_vod_1step(
    joint: Mapping[str, Mapping[str, float]],
    model: ActionConditionedModelV3,
    action: str,
    rem: frozenset[str],
    bctx: str,
    lam_cost: float,
) -> float:
    cur_max = max(model.marginal_hypothesis_probs(joint).values())
    exp_max = 0.0
    for y1 in (False, True):
        for y2 in (False, True):
            marg, post_m, _ = model.marginal_outcome_prob(joint, action, rem, bctx, y1, y2)
            if marg > 1e-12:
                exp_max += marg * max(post_m.values())
    return max(0.0, exp_max - cur_max) - lam_cost * INTERVENTION_COSTS[action]


def _ac_vod_2step(
    joint: Mapping[str, Mapping[str, float]],
    model: ActionConditionedModelV3,
    candidates: Sequence[str],
    rem: frozenset[str],
    bctx: str,
    remaining_budget: int,
    *,
    lam_cost: float = 0.03,
    top_k: int = 4,
) -> str:
    if remaining_budget <= 1 or len(candidates) <= 1:
        return max(candidates, key=lambda a: (_ac_vod_1step(joint, model, a, rem, bctx, lam_cost), -INTERVENTION_COSTS[a], a))
    ranked = sorted(
        candidates,
        key=lambda a: (_ac_vod_1step(joint, model, a, rem, bctx, lam_cost), -INTERVENTION_COSTS[a], a),
        reverse=True,
    )
    shortlist = ranked[: min(top_k, len(ranked))]
    best_act = shortlist[0]
    best_val = -1e18
    cur_max = max(model.marginal_hypothesis_probs(joint).values())
    for a1 in shortlist:
        c1 = _INV_TO_CAUSE[a1]
        exp_val = -lam_cost * INTERVENTION_COSTS[a1]
        rem_acts = [a for a in candidates if a != a1]
        for y1 in (False, True):
            for y2 in (False, True):
                marg, post_m, post_j = model.marginal_outcome_prob(joint, a1, rem, bctx, y1, y2)
                if marg <= 1e-12:
                    continue
                gain1 = max(0.0, max(post_m.values()) - cur_max)
                if y2 or not rem_acts:
                    exp_val += marg * gain1
                else:
                    next_rem = (rem | {c1}) if y1 else rem
                    step2 = max(_ac_vod_1step(post_j, model, a2, next_rem, bctx, lam_cost) for a2 in rem_acts)
                    exp_val += marg * (gain1 + max(0.0, step2))
        if exp_val > best_val + 1e-12 or (abs(exp_val - best_val) <= 1e-12 and a1 < best_act):
            best_val = exp_val
            best_act = a1
    return best_act


def run_ac_calibrated_candidate(
    method: str,
    proxy: CandidateSessionProxy,
    model: ActionConditionedModelV3,
    prior: HierarchicalPriorV3,
    *,
    decision_rule: str = "fixed_tau_055",
    cost_model: DecisionCostModel | None = None,
    tau: float = 0.55,
    lam_cost: float = 0.03,
    allow_pair_override: bool | None = None,
) -> VcfeV3Certificate:
    """Execute one action-conditioned candidate strictly over `CandidateSessionProxy` (zero hidden spec!)."""
    if method not in ITER3_CAL_METHODS:
        raise ValueError(f"Unknown Iter3 method: {method!r}")
    cm = cost_model or DecisionCostModel()
    t0_w = time.perf_counter()
    t0_c = time.process_time()
    base = proxy.baseline_obs
    bctx = observable_base_context(base)
    probes: list[ProbeRecordV3] = []
    saw_y2 = False
    unnec = 0

    if base["reached_target"]:
        preds: tuple[str, ...] = ("NO_FAULT",)
        abstained = False
        conf = 0.99
        marg_p: dict[str, float] = {k: (1.0 if k == "NO_FAULT" else 0.0) for k in model.marginal_hypothesis_probs(model.init_joint_belief(base, prior))}
    else:
        immediate_stop = method != "vcfe_v3_ac_vod_no_immediate_stop"
        eff_rule = "cost_sensitive_bayes" if method == "vcfe_v3_ac_vod_cost_bayes" else decision_rule
        allow_abstain = method != "vcfe_v3_ac_vod_no_abstain"

        joint = model.init_joint_belief(base, prior, allow_multi=True, allow_pair_override=allow_pair_override)
        remediated: set[str] = set()
        tried: set[str] = set()
        while proxy.remaining_budget() > 0:
            cands = [a for a in proxy.allowed_interventions if a not in tried]
            if not cands:
                break
            if method == "vcfe_v3_ac_eig":
                best_act = max(cands, key=lambda a: (_ac_eig(joint, model, a, frozenset(remediated), bctx), -INTERVENTION_COSTS[a], a))
            elif method == "vcfe_v3_ac_ec2":
                best_act = max(
                    cands,
                    key=lambda a: (_ac_ec2(joint, model, a, frozenset(remediated), bctx) - lam_cost * INTERVENTION_COSTS[a], -INTERVENTION_COSTS[a], a),
                )
            else:
                best_act = _ac_vod_2step(joint, model, cands, frozenset(remediated), bctx, proxy.remaining_budget(), lam_cost=lam_cost)
            tried.add(best_act)
            was_post = saw_y2
            if was_post:
                unnec += 1
            obs = proxy.execute_intervention(best_act)
            y1 = bool(obs["incremental_positive"])
            y2 = bool(obs["reached_target"])
            c_name = _INV_TO_CAUSE[best_act]
            joint = model.update_joint_belief(joint, best_act, frozenset(remediated), bctx, y1, y2)
            if y1:
                remediated.add(c_name)
            probes.append(ProbeRecordV3(best_act, float(obs["cost"]), c_name, y1, y2, float(obs["final_loss"]), was_post))
            if y2:
                saw_y2 = True
                if immediate_stop or max(model.marginal_hypothesis_probs(joint).values()) >= 0.96:
                    break

        marg_p = model.marginal_hypothesis_probs(joint)
        if not allow_abstain:
            preds, abstained, conf = apply_decision_rule(marg_p, rule="threshold", cost_model=cm, tau=0.0)
        else:
            preds, abstained, conf = apply_decision_rule(marg_p, rule=eff_rule, cost_model=cm, tau=tau)

    wall_s = round(max(0.0, time.perf_counter() - t0_w), 6)
    cpu_s = round(max(0.0, time.process_time() - t0_c), 6)
    tot_cost = round(sum(p.cost for p in probes), 4)
    return VcfeV3Certificate(
        certificate_id=f"vcfe3_i3_{method}_{prior.prior_id}_{proxy.case_token}",
        case_token=proxy.case_token,
        method=method,
        predicted_causes=preds,
        abstained=abstained,
        posterior_used=True,
        calibrated_model_sha256=model.calibration_config_sha256,
        hypothesis_probs={k: round(float(v), 6) for k, v in sorted(marg_p.items())},
        confidence=round(float(max(0.0, min(1.0, conf))), 6),
        probes=tuple(probes),
        total_probe_cost=tot_cost,
        unnecessary_post_y2_probes=unnec,
        wall_seconds=wall_s,
        cpu_seconds=cpu_s,
    )
