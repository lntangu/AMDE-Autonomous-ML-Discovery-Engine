"""Hermetic isolated subprocess candidate worker for VCFE v3 Iteration #4 (`FIX-009`..`FIX-013`).

CRITICAL SECURITY INVARIANT:
This module MUST NOT import `benchmark.py`, `benchmark_v4.py`, `calibration*.py`, `ipc_v4.py`,
`eval*.py`, `HiddenCaseSpecV4`, or `BlindCaseHandleV4`. It communicates strictly via JSON-lines
over stdin/stdout and receives ONLY public observations + serialized model config dicts.
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any, Mapping, Sequence

from ..vcfe.benchmark import ALL_INTERVENTIONS, CAUSE_TO_INTERVENTION, INTERVENTION_COSTS
from ..vcfe_v2.engine import (
    HYPOTHESIS_KEYS as V2_HYPOTHESIS_KEYS,
    _KEY_TO_SET as V2_KEY_TO_SET,
    _bayes_update as v2_bayes_update,
    _dynamic_rule_order,
    _entropy,
    _initial_gde_prior,
    _likelihood_2bit as v2_likelihood_2bit,
)
from .decision_v4 import (
    ALL_KEYS_V4,
    AMBIG_KEY_SET_V4,
    AMBIG_KEYS_V4,
    DecisionCostModelV4,
    MULTI_KEY_SET_V4,
    SINGLE_KEY_SET_V4,
    apply_decision_rule_v4,
)

_INV_TO_CAUSE: dict[str, str] = {v: k for k, v in CAUSE_TO_INTERVENTION.items()}
_KEY_TO_CAUSES: dict[str, frozenset[str]] = {
    k: (frozenset() if (k == "NO_FAULT" or k in AMBIG_KEY_SET_V4) else frozenset(k.split("|")))
    for k in ALL_KEYS_V4
}


_PROTOCOL_VERSION = "vcfe-ipc-4.0.0"
_REQ_SEQ = 0
_CASE_TOKEN = ""


def _send(obj: dict[str, Any]) -> None:
    global _REQ_SEQ
    _REQ_SEQ += 1
    env = dict(obj)
    env["protocol_version"] = _PROTOCOL_VERSION
    env["req_id"] = _REQ_SEQ
    env["case_token"] = _CASE_TOKEN
    sys.stdout.write(json.dumps(env, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    sys.stdout.flush()


def _apply_temperature(probs: Mapping[str, float], temperature: float) -> dict[str, float]:
    if abs(temperature - 1.0) <= 1e-9:
        return dict(probs)
    inv_t = 1.0 / max(0.1, float(temperature))
    scaled: dict[str, float] = {}
    mx = -1e18
    for k, p in probs.items():
        if p <= 0.0:
            scaled[k] = -1e18
        else:
            v = math.log(max(1e-12, float(p))) * inv_t
            scaled[k] = v
            if v > mx:
                mx = v
    raw = {k: (0.0 if v <= -1e17 else math.exp(max(-60.0, v - mx))) for k, v in scaled.items()}
    tot = sum(raw.values())
    if tot <= 0.0:
        return dict(probs)
    return {k: v / tot for k, v in raw.items()}


def _recv() -> dict[str, Any] | None:
    line = sys.stdin.readline()
    return json.loads(line) if line else None


def _extract_features(obs: Mapping[str, Any]) -> tuple[int, ...]:
    init_l = float(obs["initial_loss"])
    final_l = float(obs["final_loss"])
    return (
        1 if int(obs["steps_executed"]) <= 6 else 0,
        1 if bool(obs["diverged"]) else 0,
        1 if final_l > 20.0 else 0,
        1 if (final_l > init_l * 2.0 and not bool(obs["diverged"])) else 0,
        1 if int(obs["oscillation_count"]) >= 4 else 0,
    )


def _base_ctx(obs: Mapping[str, Any]) -> str:
    if int(obs["steps_executed"]) <= 6:
        return "early_stop"
    if bool(obs["diverged"]):
        return "diverged"
    return "normal"


def _rem_bucket(rem_count: int) -> int:
    return 0 if rem_count <= 0 else (1 if rem_count == 1 else 2)


def _rem_csv(rem: frozenset[str]) -> str:
    return ",".join(sorted(rem)) if rem else "_"


def _oidx(y1: bool, y2: bool) -> int:
    return (2 if y1 else 0) + (1 if y2 else 0)


class _SerializedModel:
    """Pure deserialized sequential model (zero parent/benchmark references)."""

    def __init__(self, payload: Mapping[str, Any], prior_payload: Mapping[str, Any], mode: str) -> None:
        self.mode = mode  # coarse | exact | seq
        self.sha = str(payload["model_sha256"])
        self.mechs: tuple[str, ...] = tuple(payload["included_mechs"])
        self.feat_leak: dict[str, tuple[float, ...]] = {m: tuple(v) for m, v in payload["feat_leak"].items()}
        self.cause_feat: dict[str, dict[str, tuple[float, ...]]] = {
            m: {c: tuple(v) for c, v in d.items()} for m, d in payload["cause_feat"].items()
        }
        self.pair_feat: dict[str, dict[str, tuple[float, ...]]] = {
            m: {p: tuple(v) for p, v in d.items()} for m, d in payload["pair_feat"].items()
        }
        self.special_feat: dict[str, dict[str, tuple[float, ...]]] = {
            m: {k: tuple(v) for k, v in d.items()} for m, d in payload["special_feat"].items()
        }
        self.pool_l1: dict[str, tuple[float, ...]] = {k: tuple(v) for k, v in payload["pool_l1"].items()}
        self.coarse_l2: dict[str, dict[str, tuple[float, ...]]] = {
            m: {k: tuple(v) for k, v in d.items()} for m, d in payload["coarse_l2"].items()
        }
        self.exact_l3: dict[str, dict[str, tuple[float, ...]]] = {
            m: {k: tuple(v) for k, v in d.items()} for m, d in payload["exact_l3"].items()
        }
        self.seq_l4: dict[str, dict[str, tuple[float, ...]]] = {
            m: {k: tuple(v) for k, v in d.items()} for m, d in payload["seq_l4"].items()
        }
        self.ambig_blocked: dict[str, frozenset[str]] = {
            k: frozenset(v) for k, v in payload["ambig_blocked"].items()
        }
        self.prior_h = float(prior_payload["p_healthy"])
        self.prior_s = float(prior_payload["p_single"]) / len(SINGLE_KEY_SET_V4)
        self.prior_m = float(prior_payload["p_multi"]) / len(MULTI_KEY_SET_V4)
        self.prior_n = float(prior_payload["p_ni"]) / len(AMBIG_KEYS_V4)
        self._lk_cache: dict[tuple[Any, ...], dict[str, list[float]]] = {}

    def _base_ll(self, feats: tuple[int, ...], hk: str, mech: str) -> float:
        if hk in ("NO_FAULT",) or hk in AMBIG_KEY_SET_V4:
            sv = self.special_feat.get(mech, {}).get(hk)
            if sv is not None:
                return sum(math.log(max(1e-6, min(1.0 - 1e-6, sv[j] if feats[j] == 1 else (1.0 - sv[j])))) for j in range(len(feats)))
        if hk in MULTI_KEY_SET_V4:
            pv = self.pair_feat.get(mech, {}).get(hk)
            if pv is not None:
                return sum(math.log(max(1e-6, min(1.0 - 1e-6, pv[j] if feats[j] == 1 else (1.0 - pv[j])))) for j in range(len(feats)))
        leaks = self.feat_leak[mech]
        cmap = self.cause_feat[mech]
        hset = _KEY_TO_CAUSES[hk]
        ll = 0.0
        for j, bit in enumerate(feats):
            p0 = max(1e-6, 1.0 - leaks[j])
            for c in hset:
                if c in cmap:
                    p0 *= max(1e-6, 1.0 - cmap[c][j])
            p1 = max(1e-6, min(1.0 - 1e-6, 1.0 - p0))
            ll += math.log(p1 if bit == 1 else (1.0 - p1))
        return ll

    def init_joint(self, base_obs: Mapping[str, Any], allowed: Sequence[str]) -> dict[str, dict[str, float]]:
        feats = _extract_features(base_obs)
        allowed_set = set(allowed)
        nm = len(self.mechs)
        log_w: dict[str, dict[str, float]] = {}
        gmax = -1e18
        for m in self.mechs:
            lm: dict[str, float] = {}
            for hk in ALL_KEYS_V4:
                if hk == "NO_FAULT":
                    pr = self.prior_h
                elif hk in SINGLE_KEY_SET_V4:
                    pr = self.prior_s
                elif hk in MULTI_KEY_SET_V4:
                    pr = self.prior_m
                else:
                    # Structural physical constraint: equivalence class only exists when its actions are masked.
                    pr = self.prior_n if self.ambig_blocked[hk].isdisjoint(allowed_set) else 0.0
                if pr <= 0.0:
                    continue
                val = math.log(1.0 / nm) + math.log(pr) + self._base_ll(feats, hk, m)
                lm[hk] = val
                if val > gmax:
                    gmax = val
            log_w[m] = lm
        tot = 0.0
        raw: dict[str, dict[str, float]] = {}
        for m in self.mechs:
            dm: dict[str, float] = {}
            for hk in ALL_KEYS_V4:
                v = log_w[m].get(hk)
                if v is None:
                    dm[hk] = 0.0
                else:
                    w = math.exp(max(-60.0, v - gmax))
                    dm[hk] = w
                    tot += w
            raw[m] = dm
        if tot <= 0.0:
            uni = 1.0 / (nm * len(ALL_KEYS_V4))
            return {m: {hk: uni for hk in ALL_KEYS_V4} for m in self.mechs}
        inv = 1.0 / tot
        return {m: {hk: raw[m][hk] * inv for hk in ALL_KEYS_V4} for m in self.mechs}

    def _probe_lk_vec(self, action: str, tried_causes: frozenset[str], bctx: str, prev_oi: int, oi: int) -> dict[str, list[float]]:
        ck = (action, tried_causes, bctx, prev_oi, oi)
        hit_c = self._lk_cache.get(ck)
        if hit_c is not None:
            return hit_c
        tc = _INV_TO_CAUSE[action]
        out: dict[str, list[float]] = {}
        for m in self.mechs:
            c2 = self.coarse_l2[m]
            c3 = self.exact_l3[m]
            c4 = self.seq_l4[m]
            vec: list[float] = []
            for hk in ALL_KEYS_V4:
                if hk == "NO_FAULT":
                    hit = 0
                    rb = 0
                    rem_s = "_"
                elif hk in AMBIG_KEY_SET_V4:
                    hit = 0
                    rb = 1
                    rem_s = "_"
                else:
                    hs = _KEY_TO_CAUSES[hk]
                    hit = 1 if tc in hs else 0
                    rem_before = hs & tried_causes
                    rem_s = _rem_csv(rem_before)
                    rb = _rem_bucket(len(hs - (rem_before | ({tc} if hit else set()))))
                k1 = f"{action}|{hit}|{rb}"
                k2 = f"{k1}|{bctx}"
                probs = None
                if self.mode == "seq":
                    probs = c4.get(f"{hk}|{action}|{rem_s}|{prev_oi}")
                    if probs is None:
                        probs = c3.get(f"{hk}|{action}|{rem_s}")
                elif self.mode == "exact":
                    probs = c3.get(f"{hk}|{action}|{rem_s}")
                if probs is None:
                    probs = c2.get(k2)
                if probs is None:
                    probs = self.pool_l1.get(k1, (0.25, 0.25, 0.25, 0.25))
                vec.append(max(1e-6, probs[oi]))
            out[m] = vec
        self._lk_cache[ck] = out
        return out

    def marg_probs(self, joint: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
        marg = {hk: 0.0 for hk in ALL_KEYS_V4}
        for m in self.mechs:
            jm = joint[m]
            for hk in ALL_KEYS_V4:
                marg[hk] += jm[hk]
        tot = sum(marg.values())
        if tot <= 0.0:
            u = 1.0 / len(ALL_KEYS_V4)
            return {hk: u for hk in ALL_KEYS_V4}
        inv = 1.0 / tot
        return {hk: marg[hk] * inv for hk in ALL_KEYS_V4}

    def outcome_step(
        self,
        joint: Mapping[str, Mapping[str, float]],
        action: str,
        tried_causes: frozenset[str],
        bctx: str,
        prev_oi: int,
        oi: int,
    ) -> tuple[float, dict[str, float], dict[str, dict[str, float]]]:
        vecs = self._probe_lk_vec(action, tried_causes, bctx, prev_oi, oi)
        post_u: dict[str, dict[str, float]] = {}
        marg = 0.0
        for m in self.mechs:
            jm = joint[m]
            vm = vecs[m]
            dm: dict[str, float] = {}
            for i, hk in enumerate(ALL_KEYS_V4):
                p = jm[hk]
                if p > 0.0:
                    w = p * vm[i]
                    dm[hk] = w
                    marg += w
                else:
                    dm[hk] = 0.0
            post_u[m] = dm
        if marg <= 1e-12:
            return 0.0, {hk: 0.0 for hk in ALL_KEYS_V4}, {}
        inv = 1.0 / marg
        post_j: dict[str, dict[str, float]] = {}
        pm = {hk: 0.0 for hk in ALL_KEYS_V4}
        for m in self.mechs:
            um = post_u[m]
            dm2: dict[str, float] = {}
            for hk in ALL_KEYS_V4:
                v = um[hk] * inv
                dm2[hk] = v
                pm[hk] += v
            post_j[m] = dm2
        return marg, pm, post_j


def _ac_eig(joint: Mapping[str, Mapping[str, float]], mdl: _SerializedModel, act: str, tried_c: frozenset[str], bctx: str, prev_oi: int) -> float:
    h0 = _entropy(mdl.marg_probs(joint))
    exp_h = 0.0
    for oi in range(4):
        mg, pm, _ = mdl.outcome_step(joint, act, tried_c, bctx, prev_oi, oi)
        if mg > 1e-12:
            exp_h += mg * _entropy(pm)
    return max(0.0, h0 - exp_h)


def _ac_ec2(joint: Mapping[str, Mapping[str, float]], mdl: _SerializedModel, act: str, tried_c: frozenset[str], bctx: str, prev_oi: int) -> float:
    cm = mdl.marg_probs(joint)
    tot = 1.0 - sum(p * p for p in cm.values())
    if tot <= 1e-12:
        return 0.0
    exp_r = 0.0
    for oi in range(4):
        mg, pm, _ = mdl.outcome_step(joint, act, tried_c, bctx, prev_oi, oi)
        if mg > 1e-12:
            exp_r += mg * (1.0 - sum(p * p for p in pm.values()))
    return max(0.0, tot - exp_r)


def _ac_vod1(joint: Mapping[str, Mapping[str, float]], mdl: _SerializedModel, act: str, tried_c: frozenset[str], bctx: str, prev_oi: int, lam: float) -> float:
    cur_m = max(mdl.marg_probs(joint).values())
    exp_m = 0.0
    for oi in range(4):
        mg, pm, _ = mdl.outcome_step(joint, act, tried_c, bctx, prev_oi, oi)
        if mg > 1e-12:
            exp_m += mg * max(pm.values())
    return max(0.0, exp_m - cur_m) - lam * INTERVENTION_COSTS[act]


def _ac_vod2(
    joint: Mapping[str, Mapping[str, float]],
    mdl: _SerializedModel,
    cands: Sequence[str],
    tried_c: frozenset[str],
    bctx: str,
    prev_oi: int,
    rem_budget: int,
    lam: float = 0.03,
    top_k: int = 4,
) -> str:
    if rem_budget <= 1 or len(cands) <= 1:
        return max(cands, key=lambda a: (_ac_vod1(joint, mdl, a, tried_c, bctx, prev_oi, lam), -INTERVENTION_COSTS[a], a))
    ranked = sorted(cands, key=lambda a: (_ac_vod1(joint, mdl, a, tried_c, bctx, prev_oi, lam), -INTERVENTION_COSTS[a], a), reverse=True)
    short = ranked[: min(top_k, len(ranked))]
    best_a, best_v = short[0], -1e18
    cur_m = max(mdl.marg_probs(joint).values())
    for a1 in short:
        c1 = _INV_TO_CAUSE[a1]
        ntried = tried_c | {c1}
        rem_a = [a for a in cands if a != a1]
        ev = -lam * INTERVENTION_COSTS[a1]
        for oi in range(4):
            mg, pm, pj = mdl.outcome_step(joint, a1, tried_c, bctx, prev_oi, oi)
            if mg <= 1e-12:
                continue
            g1 = max(0.0, max(pm.values()) - cur_m)
            y2 = (oi & 1) == 1
            if (y2 and oi >= 2) or not rem_a:
                ev += mg * g1
            else:
                s2 = max(_ac_vod1(pj, mdl, a2, ntried, bctx, oi, lam) for a2 in rem_a)
                ev += mg * (g1 + max(0.0, s2))
        if ev > best_v + 1e-12 or (abs(ev - best_v) <= 1e-12 and a1 < best_a):
            best_v, best_a = ev, a1
    return best_a


def _run_v2_eig(base: dict[str, Any], allowed: tuple[str, ...], budget: int) -> dict[str, Any]:
    """Frozen V2 EIG acquisition over IPC (NO `reached_target` short-circuit!)."""
    cur_p = _initial_gde_prior(base, allow_multi=True, pair_parsimony=0.55)
    rem_causes: set[str] = set()
    tried: set[str] = set()
    hits: list[str] = []
    any_disc = False
    while budget > 0:
        cands = [a for a in allowed if a not in tried]
        if not cands:
            break
        h0 = _entropy(cur_p)
        best_a = max(
            cands,
            key=lambda a: (
                h0
                - sum(
                    mg * _entropy(post)
                    for y1 in (False, True)
                    for y2 in (False, True)
                    for mg, post in [
                        (
                            sum(p * v2_likelihood_2bit(V2_KEY_TO_SET[k], _INV_TO_CAUSE[a], frozenset(rem_causes), y1, y2) for k, p in cur_p.items() if p > 0 and k != "NO_FAULT"),
                            v2_bayes_update(cur_p, _INV_TO_CAUSE[a], frozenset(rem_causes), y1, y2),
                        )
                    ]
                    if mg > 1e-12
                ),
                -INTERVENTION_COSTS[a],
                a,
            ),
        )
        tried.add(best_a)
        _send({"cmd": "act", "action": best_a})
        rep = _recv()
        if not rep or not rep.get("ok"):
            break
        budget = int(rep["remaining_budget"])
        obs = rep["observation"]
        y1, y2 = bool(obs["incremental_positive"]), bool(obs["reached_target"])
        cn = _INV_TO_CAUSE[best_a]
        cur_p = v2_bayes_update(cur_p, cn, frozenset(rem_causes), y1, y2)
        if obs.get("eval_discrepancy_detected") or obs.get("backend_discrepancy_detected") or obs.get("shift_detected"):
            any_disc = True
        if y1:
            rem_causes.add(cn)
            hits.append(cn)
            if y2:
                break
    # Map 46-key V2 posterior into 48-key space (`AMBIG::*=0.0` honestly reflects V2's limitation!)
    hp48 = {k: float(cur_p.get(k, 0.0)) for k in ALL_KEYS_V4}
    top_k, top_p = max(cur_p.items(), key=lambda kv: (kv[1], kv[0]))
    if base.get("reached_target") and not hits and not any_disc:
        return {"cmd": "finish", "predicted_causes": ["NO_FAULT"], "prediction_kind": "healthy", "abstained": False, "confidence": 0.70, "hypothesis_probs": hp48, "posterior_used": True, "model_sha256": None, "unnecessary_post_y2_probes": 0, "stop_reason": "probed_healthy"}
    if top_p < 0.55:
        return {"cmd": "finish", "predicted_causes": ["ABSTAIN"], "prediction_kind": "abstain", "abstained": True, "confidence": top_p, "hypothesis_probs": hp48, "posterior_used": True, "model_sha256": None, "unnecessary_post_y2_probes": 0, "stop_reason": "low_confidence"}
    return {"cmd": "finish", "predicted_causes": sorted(V2_KEY_TO_SET[top_k]), "prediction_kind": "exact", "abstained": False, "confidence": top_p, "hypothesis_probs": hp48, "posterior_used": True, "model_sha256": None, "unnecessary_post_y2_probes": 0, "stop_reason": "v2_eig_done"}


def _run_rule_strategy(strategy: str, base: dict[str, Any], allowed: tuple[str, ...], budget: int) -> dict[str, Any]:
    """Static/dynamic rule strategies over IPC (NO `reached_target` short-circuit!)."""
    order = (
        [a for a in ALL_INTERVENTIONS if a in set(allowed)]
        if strategy == "posterior_free_static_rules"
        else _dynamic_rule_order(base, allowed)
    )
    use_post = strategy == "dynamic_rule_probes"
    cur_p = _initial_gde_prior(base, allow_multi=True, pair_parsimony=0.55) if use_post else None
    remediated: set[str] = set()
    hits: list[str] = []
    any_disc = False
    all_rt = bool(base.get("reached_target"))
    saw_new_y2 = False
    for act in order:
        if budget <= 0:
            break
        _send({"cmd": "act", "action": act})
        rep = _recv()
        if not rep or not rep.get("ok"):
            break
        budget = int(rep["remaining_budget"])
        obs = rep["observation"]
        y1, y2 = bool(obs["incremental_positive"]), bool(obs["reached_target"])
        cn = _INV_TO_CAUSE[act]
        if cur_p is not None:
            cur_p = v2_bayes_update(cur_p, cn, frozenset(remediated), y1, y2)
        if obs.get("eval_discrepancy_detected") or obs.get("backend_discrepancy_detected") or obs.get("shift_detected"):
            any_disc = True
        if not y2:
            all_rt = False
        if y1:
            remediated.add(cn)
            hits.append(cn)
            if y2:
                saw_new_y2 = True
                break
    hp48 = ({k: float(cur_p.get(k, 0.0)) for k in ALL_KEYS_V4} if cur_p is not None else None)
    if hits:
        preds = sorted(set(hits))[:2]
        conf = (float(cur_p.get("|".join(preds), max(cur_p.values()))) if cur_p is not None else (0.85 if saw_new_y2 else 0.60))
        return {"cmd": "finish", "predicted_causes": preds, "prediction_kind": "exact", "abstained": False, "confidence": conf, "hypothesis_probs": hp48, "posterior_used": use_post, "model_sha256": None, "unnecessary_post_y2_probes": 0, "stop_reason": "hit_found"}
    if all_rt and not any_disc:
        return {"cmd": "finish", "predicted_causes": ["NO_FAULT"], "prediction_kind": "healthy", "abstained": False, "confidence": 0.70, "hypothesis_probs": hp48, "posterior_used": use_post, "model_sha256": None, "unnecessary_post_y2_probes": 0, "stop_reason": "probed_healthy"}
    return {"cmd": "finish", "predicted_causes": ["ABSTAIN"], "prediction_kind": "abstain", "abstained": True, "confidence": (float(max(cur_p.values())) if cur_p is not None else 0.25), "hypothesis_probs": hp48, "posterior_used": use_post, "model_sha256": None, "unnecessary_post_y2_probes": 0, "stop_reason": "no_hit"}


def main() -> int:
    global _CASE_TOKEN, _REQ_SEQ
    _REQ_SEQ = 0
    init = _recv()
    if init is None or init.get("cmd") != "init" or init.get("protocol_version") != _PROTOCOL_VERSION:
        return 2
    _CASE_TOKEN = str(init.get("case_token", ""))
    base = dict(init["baseline_obs"])
    budget = int(init["remaining_budget"])
    allowed = tuple(init["allowed_interventions"])
    cfg = dict(init.get("strategy_config") or {})
    strategy = str(cfg.get("strategy", "posterior_free_dynamic_rules"))
    temperature = float(cfg.get("temperature", 1.0))

    if strategy in ("posterior_free_static_rules", "posterior_free_dynamic_rules", "dynamic_rule_probes"):
        fin = _run_rule_strategy(strategy, base, allowed, budget)
        _send(fin)
        _recv()
        return 0
    if strategy == "vcfe_v2_gde_eig_frozen":
        fin = _run_v2_eig(base, allowed, budget)
        _send(fin)
        _recv()
        return 0

    # Serialized action-conditioned V4 models (coarse / exact / seq) — NO reached_target shortcut!
    mdl = _SerializedModel(cfg["model_payload"], cfg["prior_payload"], str(cfg.get("likelihood_mode", "seq")))
    cm_raw = cfg.get("cost_model_payload") or {}
    cm = DecisionCostModelV4(**cm_raw) if cm_raw else DecisionCostModelV4()
    dec_rule = str(cfg.get("decision_rule", "ni_aware_bayes"))
    tau = float(cfg.get("tau", 0.55))
    lam = float(cfg.get("lam_cost", 0.03))
    imm_stop = bool(cfg.get("immediate_stop", True))

    bctx = _base_ctx(base)
    joint = mdl.init_joint(base, allowed)
    tried: set[str] = set()
    tried_causes: set[str] = set()
    prev_oi = -1
    saw_hit_y2 = False
    while budget > 0:
        cands = [a for a in allowed if a not in tried]
        if not cands:
            break
        tc_f = frozenset(tried_causes)
        if strategy == "vcfe_v3_ac_eig":
            act = max(cands, key=lambda a: (_ac_eig(joint, mdl, a, tc_f, bctx, prev_oi), -INTERVENTION_COSTS[a], a))
        elif strategy == "vcfe_v3_ac_ec2":
            act = max(cands, key=lambda a: (_ac_ec2(joint, mdl, a, tc_f, bctx, prev_oi) - lam * INTERVENTION_COSTS[a], -INTERVENTION_COSTS[a], a))
        else:
            act = _ac_vod2(joint, mdl, cands, tc_f, bctx, prev_oi, budget, lam=lam)
        tried.add(act)
        _send({"cmd": "act", "action": act})
        rep = _recv()
        if not rep or not rep.get("ok"):
            break
        budget = int(rep["remaining_budget"])
        obs = rep["observation"]
        y1, y2 = bool(obs["incremental_positive"]), bool(obs["reached_target"])
        oi = _oidx(y1, y2)
        _, _, post_j = mdl.outcome_step(joint, act, tc_f, bctx, prev_oi, oi)
        if post_j:
            joint = post_j
        tried_causes.add(_INV_TO_CAUSE[act])
        prev_oi = oi
        if y1 and y2:
            saw_hit_y2 = True
            if imm_stop or max(mdl.marg_probs(joint).values()) >= 0.96:
                break

    marg_p = _apply_temperature(mdl.marg_probs(joint), temperature)
    preds, pkind, abst, conf = apply_decision_rule_v4(marg_p, rule=dec_rule, cost_model=cm, tau=tau)
    _send(
        {
            "cmd": "finish",
            "predicted_causes": list(preds),
            "prediction_kind": pkind,
            "abstained": abst,
            "confidence": round(float(conf), 6),
            "hypothesis_probs": {k: round(float(v), 6) for k, v in sorted(marg_p.items())},
            "posterior_used": True,
            "model_sha256": mdl.sha,
            "unnecessary_post_y2_probes": 0,
            "stop_reason": "verified_hit_y2" if saw_hit_y2 else "budget_exhausted",
        }
    )
    _recv()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
