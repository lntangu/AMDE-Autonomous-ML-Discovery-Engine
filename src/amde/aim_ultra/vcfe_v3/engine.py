"""VCFE v3 engine: Value-of-Diagnosis 2-step lookahead, EC2, immediate stopping, and posterior-free rule baselines."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Mapping, Sequence

from ..contracts import AuthorityRole, CanonicalRecord, SCHEMA_VERSION, utc_now_iso
from ..ledger_wal import WalEventLedger
from ..vcfe.benchmark import ALL_INTERVENTIONS, CAUSE_TO_INTERVENTION, INTERVENTION_COSTS
from ..vcfe_v2.benchmark import FAULT_CAUSES
from ..vcfe_v2.engine import (
    HYPOTHESIS_KEYS,
    _KEY_TO_SET,
    _bayes_update,
    _dynamic_rule_order,
    _entropy,
    _initial_gde_prior,
    _likelihood_2bit,
    hyp_key,
    run_vcfe_v2_method,
)
from .benchmark import BlindCaseHandleV3, HiddenCaseSpecV3

_INV_TO_CAUSE: dict[str, str] = {v: k for k, v in CAUSE_TO_INTERVENTION.items()}

ALL_METHODS_V3: tuple[str, ...] = (
    "posterior_free_static_rules",
    "posterior_free_dynamic_rules",
    "dynamic_rule_probes",
    "vcfe_v2_gde_eig_frozen",
    "vcfe_v3_vod_no_lookahead",
    "vcfe_v3_vod_no_immediate_stop",
    "vcfe_v3_vod_no_abstain",
    "vcfe_v3_vod_lookahead",
    "vcfe_v3_ec2",
    "oracle_upper_bound",
)


@dataclass(frozen=True)
class ProbeRecordV3(CanonicalRecord):
    action: str
    cost: float
    target_cause: str
    observed_y1_signal: bool
    observed_y2_reached: bool
    observed_final_loss: float
    was_post_y2_probe: bool


@dataclass(frozen=True)
class VcfeV3Certificate(CanonicalRecord):
    certificate_id: str
    case_token: str
    method: str
    predicted_causes: tuple[str, ...]
    abstained: bool
    posterior_used: bool
    hypothesis_probs: dict[str, float] | None  # None for posterior-free baselines!
    confidence: float
    probes: tuple[ProbeRecordV3, ...]
    total_probe_cost: float
    unnecessary_post_y2_probes: int
    wall_seconds: float
    cpu_seconds: float
    split_tag: str = "DEV_EXPLORATORY_ONLY"
    issued_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION


def _ec2_cut_weight(probs: Mapping[str, float], target_cause: str, remediated: frozenset[str]) -> float:
    """Equivalence-Class Cutting (EC2-inspired) edge-weight reduction minus cost penalty."""
    # Total mass of active hypotheses split by outcome (y1, y2) weighted by cross-region mass.
    expected_cut = 0.0
    total_pairs_mass = 1.0 - sum(p * p for p in probs.values())
    if total_pairs_mass <= 1e-12:
        return 0.0
    for y1 in (False, True):
        for y2 in (False, True):
            marg = 0.0
            post_sq = 0.0
            for k, p in probs.items():
                if p <= 0.0 or k == "NO_FAULT":
                    continue
                lk = p * _likelihood_2bit(_KEY_TO_SET[k], target_cause, remediated, y1, y2)
                marg += lk
                post_sq += lk * lk
            if marg > 1e-12:
                # Residual edge weight in posterior = marg * (1 - sum(post^2)) = marg - post_sq / marg.
                expected_cut += marg * (1.0 - post_sq / (marg * marg))
    return max(0.0, total_pairs_mass - expected_cut)


def _vod_1step(probs: Mapping[str, float], action: str, remediated: frozenset[str], lam_cost: float) -> float:
    """Expected Value of Diagnosis: expected max-posterior drop minus cost penalty."""
    c_target = _INV_TO_CAUSE[action]
    cost = INTERVENTION_COSTS[action]
    cur_max = max(probs.values())
    exp_max = 0.0
    for y1 in (False, True):
        for y2 in (False, True):
            marg = 0.0
            best_lk = 0.0
            for k, p in probs.items():
                if p <= 0.0 or k == "NO_FAULT":
                    continue
                lk = p * _likelihood_2bit(_KEY_TO_SET[k], c_target, remediated, y1, y2)
                marg += lk
                if lk > best_lk:
                    best_lk = lk
            exp_max += best_lk  # Note: marg * (best_lk / marg) == best_lk!
    return max(0.0, exp_max - cur_max) - lam_cost * cost


def _vod_2step_lookahead(
    probs: Mapping[str, float],
    candidates: Sequence[str],
    remediated: frozenset[str],
    remaining_budget: int,
    *,
    lam_cost: float = 0.03,
    top_k: int = 4,
) -> str:
    """Bounded 2-step lookahead VoD over top-K informative actions (fixes myopic EIG starvation)."""
    if remaining_budget <= 1 or len(candidates) <= 1:
        return max(candidates, key=lambda a: (_vod_1step(probs, a, remediated, lam_cost), -INTERVENTION_COSTS[a], a))
    # Narrow branching factor to top-K by 1-step VoD for deterministic bounded CPU cost.
    ranked = sorted(
        candidates,
        key=lambda a: (_vod_1step(probs, a, remediated, lam_cost), -INTERVENTION_COSTS[a], a),
        reverse=True,
    )
    shortlist = ranked[: min(top_k, len(ranked))]
    best_act = shortlist[0]
    best_val = -1e18
    for a1 in shortlist:
        c1 = _INV_TO_CAUSE[a1]
        cost1 = INTERVENTION_COSTS[a1]
        cur_max = max(probs.values())
        exp_val = -lam_cost * cost1
        rem_acts = [a for a in candidates if a != a1]
        for y1 in (False, True):
            for y2 in (False, True):
                post_w: dict[str, float] = {}
                marg = 0.0
                for k, p in probs.items():
                    if p <= 0.0 or k == "NO_FAULT":
                        continue
                    lk = p * _likelihood_2bit(_KEY_TO_SET[k], c1, remediated, y1, y2)
                    if lk > 0.0:
                        post_w[k] = lk
                        marg += lk
                if marg <= 1e-12:
                    continue
                post = {k: v / marg for k, v in post_w.items()}
                step1_gain = max(0.0, max(post.values()) - cur_max)
                if y2 or not rem_acts:
                    exp_val += marg * step1_gain
                else:
                    next_rem = (remediated | {c1}) if y1 else remediated
                    step2_best = max(_vod_1step(post, a2, next_rem, lam_cost) for a2 in rem_acts)
                    exp_val += marg * (step1_gain + max(0.0, step2_best))
        if exp_val > best_val + 1e-12 or (abs(exp_val - best_val) <= 1e-12 and a1 < best_act):
            best_val = exp_val
            best_act = a1
    return best_act


def run_vcfe_v3_method(
    method: str,
    handle: BlindCaseHandleV3,
    *,
    tau_abstain: float = 0.55,
    pair_parsimony: float = 0.55,
    lam_cost: float = 0.03,
    hidden_oracle_spec: HiddenCaseSpecV3 | None = None,
    ledger: WalEventLedger | None = None,
) -> VcfeV3Certificate:
    if method not in ALL_METHODS_V3:
        raise ValueError(f"Unknown VCFE v3 method: {method!r}")
    t0_w = time.perf_counter()
    t0_c = time.process_time()
    base = handle.baseline_obs
    cert_id = f"vcfe3_{method}_{handle.case_token}"
    probes: list[ProbeRecordV3] = []
    abstained = False
    posterior_used = True
    probs: dict[str, float] | None = {k: 0.0 for k in HYPOTHESIS_KEYS}
    pred_causes: tuple[str, ...]
    conf = 0.0
    saw_y2 = False
    unnec_post_y2 = 0

    if method == "oracle_upper_bound":
        if hidden_oracle_spec is None:
            raise ValueError("oracle_upper_bound requires hidden_oracle_spec")
        if hidden_oracle_spec.category == "non_identifiable":
            pred_causes = ("ABSTAIN",)
            abstained = True
            k1 = hyp_key(hidden_oracle_spec.ground_truth_causes)
            k2 = hyp_key(hidden_oracle_spec.twin_causes)
            probs = {k: (0.5 if k in (k1, k2) else 0.0) for k in HYPOTHESIS_KEYS}
            conf = 0.5
        else:
            pred_causes = tuple(sorted(hidden_oracle_spec.ground_truth_causes))
            probs = {k: (1.0 if k == hyp_key(pred_causes) else 0.0) for k in HYPOTHESIS_KEYS}
            conf = 1.0
    elif base["reached_target"]:
        pred_causes = ("NO_FAULT",)
        if method in ("posterior_free_static_rules", "posterior_free_dynamic_rules"):
            posterior_used = False
            probs = None
        else:
            probs = {k: (1.0 if k == "NO_FAULT" else 0.0) for k in HYPOTHESIS_KEYS}
        conf = 0.99
    elif method == "vcfe_v2_gde_eig_frozen":
        # Direct unchanged call to frozen v2 engine on identical BlindCaseHandleV3!
        v2_cert = run_vcfe_v2_method("vcfe_v2_gde_eig", handle, tau_abstain=tau_abstain, pair_parsimony=pair_parsimony)  # type: ignore[arg-type]
        for pr in v2_cert.probes:
            was_post = saw_y2
            if was_post:
                unnec_post_y2 += 1
            probes.append(ProbeRecordV3(pr.action, pr.cost, pr.target_cause, pr.observed_y1_signal, pr.observed_y2_reached, pr.observed_final_loss, was_post))
            if pr.observed_y2_reached:
                saw_y2 = True
        pred_causes = v2_cert.predicted_causes
        abstained = v2_cert.abstained
        probs = dict(v2_cert.hypothesis_probs)
        conf = v2_cert.confidence
    elif method in ("posterior_free_static_rules", "posterior_free_dynamic_rules"):
        # ZERO posterior usage — pure deterministic rule-only baseline!
        posterior_used = False
        probs = None
        allowed_set = set(handle.allowed_interventions)
        order = (
            [a for a in ALL_INTERVENTIONS if a in allowed_set]
            if method == "posterior_free_static_rules"
            else _dynamic_rule_order(base, handle.allowed_interventions)
        )
        hits: list[str] = []
        for act in order:
            if handle.remaining_budget() <= 0:
                break
            was_post = saw_y2
            if was_post:
                unnec_post_y2 += 1
            obs = handle.execute_intervention(act)
            y1 = bool(obs["incremental_positive"])
            y2 = bool(obs["reached_target"])
            c_name = _INV_TO_CAUSE[act]
            probes.append(ProbeRecordV3(act, float(obs["cost"]), c_name, y1, y2, float(obs["final_loss"]), was_post))
            if y1:
                hits.append(c_name)
                if y2:
                    saw_y2 = True
                    break
            elif y2:
                saw_y2 = True
                break
        if hits:
            pred_causes = tuple(sorted(set(hits))[:2])
            conf = 0.85 if saw_y2 else 0.60
        else:
            pred_causes = ("ABSTAIN",)
            abstained = True
            conf = 0.25
    elif method == "dynamic_rule_probes":
        order = _dynamic_rule_order(base, handle.allowed_interventions)
        cur_p = _initial_gde_prior(base, allow_multi=True, pair_parsimony=pair_parsimony)
        remediated: set[str] = set()
        hits = []
        for act in order:
            if handle.remaining_budget() <= 0:
                break
            was_post = saw_y2
            if was_post:
                unnec_post_y2 += 1
            obs = handle.execute_intervention(act)
            y1 = bool(obs["incremental_positive"])
            y2 = bool(obs["reached_target"])
            c_name = _INV_TO_CAUSE[act]
            cur_p = _bayes_update(cur_p, c_name, frozenset(remediated), y1, y2)
            probes.append(ProbeRecordV3(act, float(obs["cost"]), c_name, y1, y2, float(obs["final_loss"]), was_post))
            if y1:
                remediated.add(c_name)
                hits.append(c_name)
                if y2:
                    saw_y2 = True
                    break
        probs = cur_p
        if hits:
            pred_causes = tuple(sorted(set(hits))[:2])
            conf = float(cur_p.get(hyp_key(pred_causes), max(cur_p.values())))
        else:
            pred_causes = ("ABSTAIN",)
            abstained = True
            conf = float(max(cur_p.values()))
    else:
        # VCFE v3 VoD-lookahead / EC2 policies + clean ablations.
        use_lookahead = method in ("vcfe_v3_vod_lookahead", "vcfe_v3_vod_no_immediate_stop", "vcfe_v3_vod_no_abstain")
        use_ec2 = method == "vcfe_v3_ec2"
        immediate_stop = method != "vcfe_v3_vod_no_immediate_stop"
        allow_abstain = method != "vcfe_v3_vod_no_abstain"

        cur_p = _initial_gde_prior(base, allow_multi=True, pair_parsimony=pair_parsimony)
        remediated = set()
        tried: set[str] = set()
        while handle.remaining_budget() > 0:
            cands = [a for a in handle.allowed_interventions if a not in tried]
            if not cands:
                break
            if use_ec2:
                best_act = max(
                    cands,
                    key=lambda a: (
                        _ec2_cut_weight(cur_p, _INV_TO_CAUSE[a], frozenset(remediated)) - lam_cost * INTERVENTION_COSTS[a],
                        -INTERVENTION_COSTS[a],
                        a,
                    ),
                )
            elif use_lookahead:
                best_act = _vod_2step_lookahead(cur_p, cands, frozenset(remediated), handle.remaining_budget(), lam_cost=lam_cost)
            else:
                best_act = max(
                    cands,
                    key=lambda a: (_vod_1step(cur_p, a, frozenset(remediated), lam_cost), -INTERVENTION_COSTS[a], a),
                )
            tried.add(best_act)
            was_post = saw_y2
            if was_post:
                unnec_post_y2 += 1
            obs = handle.execute_intervention(best_act)
            y1 = bool(obs["incremental_positive"])
            y2 = bool(obs["reached_target"])
            c_name = _INV_TO_CAUSE[best_act]
            cur_p = _bayes_update(cur_p, c_name, frozenset(remediated), y1, y2)
            if y1:
                remediated.add(c_name)
            probes.append(ProbeRecordV3(best_act, float(obs["cost"]), c_name, y1, y2, float(obs["final_loss"]), was_post))
            if y2:
                saw_y2 = True
                if immediate_stop or max(cur_p.values()) >= 0.96:
                    break
        probs = cur_p
        top_k, top_p = max(cur_p.items(), key=lambda kv: (kv[1], kv[0]))
        if allow_abstain and top_p < tau_abstain:
            pred_causes = ("ABSTAIN",)
            abstained = True
            conf = float(top_p)
        else:
            pred_causes = tuple(sorted(_KEY_TO_SET[top_k]))
            conf = float(top_p)

    wall_s = round(max(0.0, time.perf_counter() - t0_w), 6)
    cpu_s = round(max(0.0, time.process_time() - t0_c), 6)
    tot_cost = round(sum(p.cost for p in probes), 4)
    rounded_probs = None if probs is None else {k: round(float(v), 6) for k, v in sorted(probs.items())}
    cert = VcfeV3Certificate(
        certificate_id=cert_id,
        case_token=handle.case_token,
        method=method,
        predicted_causes=pred_causes,
        abstained=abstained,
        posterior_used=posterior_used,
        hypothesis_probs=rounded_probs,
        confidence=round(float(max(0.0, min(1.0, conf))), 6),
        probes=tuple(probes),
        total_probe_cost=tot_cost,
        unnecessary_post_y2_probes=unnec_post_y2,
        wall_seconds=wall_s,
        cpu_seconds=cpu_s,
    )
    if ledger is not None:
        ledger.append(
            "VCFE_V3_DEV_CERT_ISSUED",
            {"certificate_id": cert_id, "method": method, "case_token": handle.case_token, "split_tag": "DEV_EXPLORATORY_ONLY"},
            actor_role=AuthorityRole.VERIFIER,
        )
    return cert
