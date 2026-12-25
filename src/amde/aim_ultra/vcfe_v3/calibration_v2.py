"""FIX-006 — Action-conditioned mechanism-aware calibration + multi-cause interaction check.

Strict three-way disjoint seed split (compile-time asserted):
- `FIT_SEEDS_V3` (8 seeds × 72 identifiable = 576 cases, 5,184 probes): likelihood/interaction fitting.
- `DECISION_CAL_SEEDS_V3` (4 seeds × 84 = 336 cases): abstention/decision-cost calibration ONLY.
- `EVAL_SEEDS_V3_ITER3` (4 seeds × 84 = 336 cases): final dev evaluation ONLY (never peeked during fit/decision!).

Conditioning variables for probe likelihood:
    P(y1, y2 | S, action, rem_count_bucket, base_ctx, latent_mechanism m)
with hierarchical empirical-Bayes Dirichlet shrinkage:
    Level 1: global action pool P_pool(y1, y2 | action, hit, rem_bucket) (Laplace alpha=0.5)
    Level 2: mechanism + action pool (shrinks toward Level 1, kappa=2.0)
    Level 3: mechanism + action + base_ctx (shrinks toward Level 2 when n >= 5; else explicitly
             flags support status `LOW_SUPPORT_BACKOFF` / `ZERO_SUPPORT_POOLED`).

Baseline feature model ablation:
- `independent_noisy_or`: single-cause marginals composed under independence.
- `pair_interaction_corrected`: shrinks multi-cause baseline features toward empirical
  joint pair rates estimated from multi-cause fitting-seed cases (`n_pair`, `kappa_pair=2.0`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from ..contracts import CanonicalRecord, SCHEMA_VERSION, sha256_canonical
from ..vcfe.benchmark import ALL_INTERVENTIONS, CAUSE_TO_INTERVENTION
from ..vcfe_v2.benchmark import FAULT_CAUSES, compute_incremental_positive
from ..vcfe_v2.engine import ALL_HYPS, HYPOTHESIS_KEYS, _KEY_TO_SET, hyp_key
from .benchmark import (
    DEV_MECHANISMS_V3,
    GENERATOR_VERSION_V3,
    _simulate_mechanism_v3,
    build_vcfe_suite_v3,
)
from .calibration import BASELINE_FEATURES_V3, extract_baseline_features_v3
from .priors import HierarchicalPriorV3

CALIBRATION_VERSION_V3_2 = "vcfe-v3-calib-iter3-2.0.0"

# Three-way strictly disjoint seed partitions!
FIT_SEEDS_V3: tuple[int, ...] = (4101, 4102, 4103, 4104, 4105, 4106, 4107, 4108)
DECISION_CAL_SEEDS_V3: tuple[int, ...] = (6101, 6102, 6103, 6104)
EVAL_SEEDS_V3_ITER3: tuple[int, ...] = (3001, 5201, 5202, 5203)

assert set(FIT_SEEDS_V3).isdisjoint(DECISION_CAL_SEEDS_V3)
assert set(FIT_SEEDS_V3).isdisjoint(EVAL_SEEDS_V3_ITER3)
assert set(DECISION_CAL_SEEDS_V3).isdisjoint(EVAL_SEEDS_V3_ITER3)

_INV_TO_CAUSE: dict[str, str] = {v: k for k, v in CAUSE_TO_INTERVENTION.items()}
_BASE_CONTEXTS: tuple[str, ...] = ("early_stop", "diverged", "normal")


def _outcome_idx(y1: bool, y2: bool) -> int:
    return (2 if y1 else 0) + (1 if y2 else 0)


def observable_base_context(obs: Mapping[str, Any]) -> str:
    """Observable-only baseline context regime (zero hidden labels)."""
    if int(obs["steps_executed"]) <= 6:
        return "early_stop"
    if bool(obs["diverged"]):
        return "diverged"
    return "normal"


def _rem_bucket(rem_count: int) -> int:
    return 0 if rem_count <= 0 else (1 if rem_count == 1 else 2)


def _shrink_4(counts: Sequence[int], prior_probs: Sequence[float], kappa: float) -> tuple[float, ...]:
    tot = sum(counts)
    den = tot + kappa
    return tuple(round((counts[i] + kappa * prior_probs[i]) / den, 6) for i in range(4))


@dataclass(frozen=True)
class ActionConditionedModelV3(CanonicalRecord):
    """Frozen hierarchical action-conditioned likelihood & baseline interaction model."""

    calibration_version: str
    generator_version: str
    fit_seeds: tuple[int, ...]
    included_mechanisms: tuple[str, ...]
    excluded_mechanisms: tuple[str, ...]
    laplace_alpha: float
    shrink_kappa: float
    use_pair_interaction: bool
    # Baseline noisy-OR parameters (per mechanism)
    clean_feat_leak: dict[str, tuple[float, ...]]
    cause_feat_prob: dict[str, dict[str, tuple[float, ...]]]
    # Empirical multi-cause pair interaction corrections: mech -> pair_key -> (p_feat_0..4)
    pair_feat_prob: dict[str, dict[str, tuple[float, ...]]]
    pair_feat_counts: dict[str, dict[str, int]]
    # Hierarchical probe tables:
    # Level 1: global pool key = "action|hit|rem_b" -> (p00, p01, p10, p11)
    pool_action_probs: dict[str, tuple[float, ...]]
    # Level 2: mech -> "action|hit|rem_b" -> (p00, p01, p10, p11)
    mech_action_probs: dict[str, dict[str, tuple[float, ...]]]
    mech_action_counts: dict[str, dict[str, int]]
    # Level 3: mech -> "action|hit|rem_b|base_ctx" -> (p00, p01, p10, p11)
    mech_action_ctx_probs: dict[str, dict[str, tuple[float, ...]]]
    mech_action_ctx_counts: dict[str, dict[str, int]]
    support_summary: dict[str, int]
    total_fit_cases: int
    total_fit_probes: int
    calibration_config_sha256: str
    schema_version: str = SCHEMA_VERSION

    def baseline_log_likelihood(
        self,
        obs: Mapping[str, Any],
        hyp_set: frozenset[str],
        mechanism: str,
        *,
        allow_pair_override: bool | None = None,
    ) -> float:
        feats = extract_baseline_features_v3(obs)
        use_int = self.use_pair_interaction if allow_pair_override is None else bool(allow_pair_override)
        if use_int and len(hyp_set) == 2:
            pk = hyp_key(sorted(hyp_set))
            pvec = self.pair_feat_prob.get(mechanism, {}).get(pk)
            if pvec is not None:
                return sum(
                    math.log(max(1e-6, min(1.0 - 1e-6, pvec[j] if feats[j] == 1 else (1.0 - pvec[j]))))
                    for j in range(len(feats))
                )
        leaks = self.clean_feat_leak[mechanism]
        cmap = self.cause_feat_prob[mechanism]
        ll = 0.0
        for j, bit in enumerate(feats):
            p_zero = max(1e-6, 1.0 - leaks[j])
            for c in hyp_set:
                if c in cmap:
                    p_zero *= max(1e-6, 1.0 - cmap[c][j])
            p_one = max(1e-6, min(1.0 - 1e-6, 1.0 - p_zero))
            ll += math.log(p_one if bit == 1 else (1.0 - p_one))
        return ll

    def probe_likelihood(
        self,
        h_set: frozenset[str],
        action: str,
        remediated: frozenset[str],
        base_ctx: str,
        y1: bool,
        y2: bool,
        mechanism: str,
    ) -> float:
        target_cause = _INV_TO_CAUSE[action]
        hit = 1 if target_cause in h_set else 0
        rem_after = h_set - (remediated | ({target_cause} if hit else set()))
        rb = _rem_bucket(len(rem_after))
        k3 = f"{action}|{hit}|{rb}|{base_ctx}"
        n3 = self.mech_action_ctx_counts.get(mechanism, {}).get(k3, 0)
        if n3 >= 5 and k3 in self.mech_action_ctx_probs.get(mechanism, {}):
            probs = self.mech_action_ctx_probs[mechanism][k3]
        else:
            k2 = f"{action}|{hit}|{rb}"
            probs = self.mech_action_probs.get(mechanism, {}).get(k2)
            if probs is None:
                probs = self.pool_action_probs.get(k2, (0.25, 0.25, 0.25, 0.25))
        return max(1e-6, float(probs[_outcome_idx(y1, y2)]))

    def init_joint_belief(
        self,
        obs: Mapping[str, Any],
        prior: HierarchicalPriorV3,
        *,
        allow_multi: bool = True,
        allow_pair_override: bool | None = None,
    ) -> dict[str, dict[str, float]]:
        mechs = self.included_mechanisms
        n_m = len(mechs)
        h_prior = prior.full_hypothesis_prior(allow_multi=allow_multi)
        log_w: dict[str, dict[str, float]] = {}
        global_max = -1e18
        for m in mechs:
            lm: dict[str, float] = {}
            for h in ALL_HYPS:
                k = hyp_key(h)
                ps = h_prior.get(k, 0.0)
                if ps <= 0.0:
                    continue
                val = math.log(1.0 / n_m) + math.log(ps) + self.baseline_log_likelihood(
                    obs, frozenset(h), m, allow_pair_override=allow_pair_override
                )
                lm[k] = val
                if val > global_max:
                    global_max = val
            log_w[m] = lm
        raw: dict[str, dict[str, float]] = {}
        tot = 0.0
        for m in mechs:
            dm: dict[str, float] = {"NO_FAULT": 0.0}
            for k, v in log_w[m].items():
                w = math.exp(max(-60.0, v - global_max))
                dm[k] = w
                tot += w
            raw[m] = dm
        if tot <= 0.0:
            n = len(HYPOTHESIS_KEYS) - 1
            return {m: {k: (0.0 if k == "NO_FAULT" else 1.0 / (n_m * n)) for k in HYPOTHESIS_KEYS} for m in mechs}
        return {m: {k: raw[m].get(k, 0.0) / tot for k in HYPOTHESIS_KEYS} for m in mechs}

    def update_joint_belief(
        self,
        joint: Mapping[str, Mapping[str, float]],
        action: str,
        remediated: frozenset[str],
        base_ctx: str,
        y1: bool,
        y2: bool,
    ) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        tot = 0.0
        for m in self.included_mechanisms:
            jm = joint[m]
            dm: dict[str, float] = {"NO_FAULT": 0.0}
            for k in HYPOTHESIS_KEYS:
                if k == "NO_FAULT":
                    continue
                p = jm.get(k, 0.0)
                if p <= 0.0:
                    dm[k] = 0.0
                    continue
                w = p * self.probe_likelihood(_KEY_TO_SET[k], action, remediated, base_ctx, y1, y2, m)
                dm[k] = w
                tot += w
            out[m] = dm
        if tot <= 0.0:
            return {m: dict(joint[m]) for m in self.included_mechanisms}
        return {m: {k: v / tot for k, v in out[m].items()} for m in self.included_mechanisms}

    def marginal_hypothesis_probs(self, joint: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
        marg = {k: 0.0 for k in HYPOTHESIS_KEYS}
        for m in self.included_mechanisms:
            jm = joint[m]
            for k in HYPOTHESIS_KEYS:
                marg[k] += jm.get(k, 0.0)
        tot = sum(marg.values())
        if tot <= 0.0:
            n = len(HYPOTHESIS_KEYS) - 1
            return {k: (0.0 if k == "NO_FAULT" else 1.0 / n) for k in HYPOTHESIS_KEYS}
        return {k: v / tot for k, v in marg.items()}

    def marginal_outcome_prob(
        self,
        joint: Mapping[str, Mapping[str, float]],
        action: str,
        remediated: frozenset[str],
        base_ctx: str,
        y1: bool,
        y2: bool,
    ) -> tuple[float, dict[str, float], dict[str, dict[str, float]]]:
        post_u: dict[str, dict[str, float]] = {}
        marg = 0.0
        for m in self.included_mechanisms:
            jm = joint[m]
            dm: dict[str, float] = {"NO_FAULT": 0.0}
            for k in HYPOTHESIS_KEYS:
                if k == "NO_FAULT":
                    continue
                p = jm.get(k, 0.0)
                if p <= 0.0:
                    dm[k] = 0.0
                    continue
                lk = p * self.probe_likelihood(_KEY_TO_SET[k], action, remediated, base_ctx, y1, y2, m)
                dm[k] = lk
                marg += lk
            post_u[m] = dm
        if marg <= 1e-12:
            return 0.0, {k: 0.0 for k in HYPOTHESIS_KEYS}, {}
        post_j = {m: {k: v / marg for k, v in post_u[m].items()} for m in self.included_mechanisms}
        return marg, self.marginal_hypothesis_probs(post_j), post_j


def fit_action_conditioned_model_v3(
    fit_seeds: Sequence[int] = FIT_SEEDS_V3,
    *,
    exclude_families: Sequence[str] = (),
    laplace_alpha: float = 0.5,
    shrink_kappa: float = 2.0,
    use_pair_interaction: bool = True,
    disallowed_seeds: Sequence[int] = DECISION_CAL_SEEDS_V3 + EVAL_SEEDS_V3_ITER3,
) -> ActionConditionedModelV3:
    """Fit action-conditioned hierarchical model strictly from `fit_seeds` (zero decision/eval leak!)."""
    f_seeds = tuple(int(s) for s in fit_seeds)
    overlap = set(f_seeds) & set(int(s) for s in disallowed_seeds)
    if overlap:
        raise ValueError(f"Fit/decision/eval seed leakage detected: {sorted(overlap)}")
    excl = tuple(sorted(set(exclude_families)))
    incl = tuple(m for m in DEV_MECHANISMS_V3 if m not in excl)
    if not incl:
        raise ValueError("Need at least one included mechanism")

    n_feat = len(BASELINE_FEATURES_V3)
    clean_pos = {m: [0] * n_feat for m in incl}
    clean_cnt = {m: 0 for m in incl}
    feat_pos = {m: {c: [0] * n_feat for c in FAULT_CAUSES} for m in incl}
    base_cnt = {m: {c: 0 for c in FAULT_CAUSES} for m in incl}
    pair_pos: dict[str, dict[str, list[int]]] = {m: {} for m in incl}
    pair_cnt: dict[str, dict[str, int]] = {m: {} for m in incl}

    pool_cnt: dict[str, list[int]] = {}
    mech_cnt: dict[str, dict[str, list[int]]] = {m: {} for m in incl}
    mech_ctx_cnt: dict[str, dict[str, list[int]]] = {m: {} for m in incl}

    total_cases = 0
    total_probes = 0

    for s in f_seeds:
        for spec in build_vcfe_suite_v3(split="dev", seed=s):
            if spec.family not in incl or spec.category == "non_identifiable":
                continue
            m = spec.family
            gt = frozenset(spec.ground_truth_causes)
            total_cases += 1

            c_obs = _simulate_mechanism_v3(spec.objective, frozenset())
            cf = extract_baseline_features_v3(c_obs)
            clean_cnt[m] += 1
            for j in range(n_feat):
                clean_pos[m][j] += cf[j]

            b_obs = _simulate_mechanism_v3(spec.objective, gt)
            b_ctx = observable_base_context(b_obs)
            bf = extract_baseline_features_v3(b_obs)
            if spec.category == "single":
                c0 = spec.ground_truth_causes[0]
                base_cnt[m][c0] += 1
                for j in range(n_feat):
                    feat_pos[m][c0][j] += bf[j]
            elif spec.category == "multi":
                pk = hyp_key(sorted(gt))
                pair_pos[m].setdefault(pk, [0] * n_feat)
                pair_cnt[m][pk] = pair_cnt[m].get(pk, 0) + 1
                for j in range(n_feat):
                    pair_pos[m][pk][j] += bf[j]

            for act in ALL_INTERVENTIONS:
                tc = _INV_TO_CAUSE[act]
                hit = 1 if tc in gt else 0
                rem = gt - ({tc} if hit else set())
                rb = _rem_bucket(len(rem))
                post = _simulate_mechanism_v3(
                    spec.objective,
                    rem,
                    reveal_backend=(act == "do_switch_reference_backend" and bool(hit)),
                    reveal_eval=(act == "do_independent_evaluator_check" and bool(hit)),
                    reveal_shift=(act == "do_check_shift_reference" and bool(hit)),
                )
                y1 = bool(compute_incremental_positive(b_obs, post))
                y2 = bool(post["reached_target"])
                oidx = _outcome_idx(y1, y2)
                k2 = f"{act}|{hit}|{rb}"
                k3 = f"{act}|{hit}|{rb}|{b_ctx}"
                pool_cnt.setdefault(k2, [0, 0, 0, 0])[oidx] += 1
                mech_cnt[m].setdefault(k2, [0, 0, 0, 0])[oidx] += 1
                mech_ctx_cnt[m].setdefault(k3, [0, 0, 0, 0])[oidx] += 1
                total_probes += 1

    # Level 1: Global action pool probabilities (Laplace alpha)
    alpha = max(1e-3, float(laplace_alpha))
    kappa = max(1e-3, float(shrink_kappa))
    pool_probs: dict[str, tuple[float, ...]] = {}
    for act in ALL_INTERVENTIONS:
        for hit in (0, 1):
            for rb in (0, 1, 2):
                k2 = f"{act}|{hit}|{rb}"
                cnt = pool_cnt.get(k2, [0, 0, 0, 0])
                tot = sum(cnt)
                pool_probs[k2] = tuple(round((cnt[i] + alpha) / (tot + 4.0 * alpha), 6) for i in range(4))

    # Level 2 & Level 3 hierarchical shrinkage + explicit support accounting
    mech_probs: dict[str, dict[str, tuple[float, ...]]] = {}
    mech_counts_out: dict[str, dict[str, int]] = {}
    mech_ctx_probs: dict[str, dict[str, tuple[float, ...]]] = {}
    mech_ctx_counts_out: dict[str, dict[str, int]] = {}
    zero_support_l2 = 0
    low_support_l3 = 0
    well_supported_l3 = 0

    for m in incl:
        mech_probs[m] = {}
        mech_counts_out[m] = {}
        mech_ctx_probs[m] = {}
        mech_ctx_counts_out[m] = {}
        for act in ALL_INTERVENTIONS:
            for hit in (0, 1):
                for rb in (0, 1, 2):
                    k2 = f"{act}|{hit}|{rb}"
                    cnt2 = mech_cnt[m].get(k2, [0, 0, 0, 0])
                    n2 = sum(cnt2)
                    mech_counts_out[m][k2] = n2
                    if n2 == 0:
                        zero_support_l2 += 1
                    p2 = _shrink_4(cnt2, pool_probs[k2], kappa)
                    mech_probs[m][k2] = p2
                    for bctx in _BASE_CONTEXTS:
                        k3 = f"{act}|{hit}|{rb}|{bctx}"
                        cnt3 = mech_ctx_cnt[m].get(k3, [0, 0, 0, 0])
                        n3 = sum(cnt3)
                        mech_ctx_counts_out[m][k3] = n3
                        if n3 >= 5:
                            well_supported_l3 += 1
                        else:
                            low_support_l3 += 1
                        mech_ctx_probs[m][k3] = _shrink_4(cnt3, p2, kappa)

    # Baseline noisy-OR + empirical pair correction shrunk toward noisy-OR
    clean_leak: dict[str, tuple[float, ...]] = {}
    cause_prob: dict[str, dict[str, tuple[float, ...]]] = {}
    pair_prob: dict[str, dict[str, tuple[float, ...]]] = {}
    for m in incl:
        cc = clean_cnt[m]
        clean_leak[m] = tuple(round((clean_pos[m][j] + 0.5) / (cc + 4.0), 6) for j in range(n_feat))
        cause_prob[m] = {}
        for c in FAULT_CAUSES:
            nc = base_cnt[m][c]
            cause_prob[m][c] = tuple(round((feat_pos[m][c][j] + alpha) / (nc + 2.0 * alpha), 6) for j in range(n_feat))
        pair_prob[m] = {}
        for pk, n_pk in pair_cnt[m].items():
            c_a, c_b = pk.split("|")
            # Shrink observed multi-cause pair rate toward independent noisy-OR prediction!
            p_ind = [
                1.0 - (1.0 - clean_leak[m][j]) * (1.0 - cause_prob[m][c_a][j]) * (1.0 - cause_prob[m][c_b][j])
                for j in range(n_feat)
            ]
            pair_prob[m][pk] = tuple(
                round((pair_pos[m][pk][j] + kappa * p_ind[j]) / (n_pk + kappa), 6)
                for j in range(n_feat)
            )

    support_summary = {
        "l2_total_cells": len(incl) * len(ALL_INTERVENTIONS) * 2 * 3,
        "l2_zero_support_pooled": zero_support_l2,
        "l3_well_supported_ge5": well_supported_l3,
        "l3_low_support_backoff": low_support_l3,
    }
    cfg_sha = sha256_canonical(
        {
            "calibration_version": CALIBRATION_VERSION_V3_2,
            "generator_version": GENERATOR_VERSION_V3,
            "fit_seeds": list(f_seeds),
            "included_mechanisms": list(incl),
            "excluded_mechanisms": list(excl),
            "laplace_alpha": alpha,
            "shrink_kappa": kappa,
            "use_pair_interaction": bool(use_pair_interaction),
            "pool_probs": pool_probs,
            "mech_probs": mech_probs,
            "pair_prob": pair_prob,
        }
    )
    return ActionConditionedModelV3(
        calibration_version=CALIBRATION_VERSION_V3_2,
        generator_version=GENERATOR_VERSION_V3,
        fit_seeds=f_seeds,
        included_mechanisms=incl,
        excluded_mechanisms=excl,
        laplace_alpha=alpha,
        shrink_kappa=kappa,
        use_pair_interaction=bool(use_pair_interaction),
        clean_feat_leak=clean_leak,
        cause_feat_prob=cause_prob,
        pair_feat_prob=pair_prob,
        pair_feat_counts=pair_cnt,
        pool_action_probs=pool_probs,
        mech_action_probs=mech_probs,
        mech_action_counts=mech_counts_out,
        mech_action_ctx_probs=mech_ctx_probs,
        mech_action_ctx_counts=mech_ctx_counts_out,
        support_summary=support_summary,
        total_fit_cases=total_cases,
        total_fit_probes=total_probes,
        calibration_config_sha256=cfg_sha,
    )
