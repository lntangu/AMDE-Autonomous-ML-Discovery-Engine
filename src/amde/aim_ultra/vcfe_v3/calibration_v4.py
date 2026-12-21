"""FIX-012 — Full-state sequential action-conditioned calibration & coarse-pooling sufficiency audit.

Three-way strictly disjoint seed partitions (compile-time asserted):
- `FIT_SEEDS_V4`: `(7101..7106)` — `6 × 96 = 576` cases (healthy + single + multi + NI).
- `DECISION_CAL_SEEDS_V4`: `(8101..8103)` — `3 × 96 = 288` cases (threshold calibration ONLY).
- `EVAL_SEEDS_V4`: `(9101..9103)` — `3 × 96 = 288` cases (never peeked during fit or threshold cal!).

Hierarchy of likelihood tables (trained from REAL sequential `BlindCaseHandleV4` trajectories up to B=4):
- `L1`: global `(action, hit, rem_bucket)` pool (Laplace `alpha = 0.5`)
- `L2_coarse`: `(mech, action, hit, rem_bucket, base_ctx)` (shrunk toward L1)
- `L3_exact`: `(mech, h_key, action, rem_causes_csv)` (sparse observed exact-state cells, shrunk toward L2)
- `L4_seq`: `(mech, h_key, action, rem_causes_csv, prev_y1y2)` (real sequential history transitions, shrunk toward L3)

Zero forbidden IPC keys appear in `to_ipc_payload()`!
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import random
from typing import Any, Sequence

from ..contracts import CanonicalRecord, SCHEMA_VERSION, sha256_canonical
from ..vcfe.benchmark import ALL_INTERVENTIONS, CAUSE_TO_INTERVENTION
from ..vcfe_v2.benchmark import FAULT_CAUSES, compute_incremental_positive
from ..vcfe_v2.engine import hyp_key
from . import benchmark as _bm
from .benchmark import DEV_MECHANISMS_V3, NI_TWIN_PAIRS_V3, UNIFORM_BUDGET_V3
from .benchmark_v4 import (
    AMBIG_BLOCKED_ACTIONS_V4,
    BlindCaseHandleV4,
    GENERATOR_VERSION_V4,
    HiddenCaseSpecV4,
    ambig_key,
    build_vcfe_suite_v4,
)
from .calibration import BASELINE_FEATURES_V3, extract_baseline_features_v3
from .calibration_v2 import observable_base_context
from .decision_v4 import ALL_KEYS_V4, AMBIG_KEYS_V4

CALIBRATION_VERSION_V4 = "vcfe-v3-calib-iter4-4.0.0"

FIT_SEEDS_V4: tuple[int, ...] = (7101, 7102, 7103, 7104, 7105, 7106)
DECISION_CAL_SEEDS_V4: tuple[int, ...] = (8101, 8102, 8103)
EVAL_SEEDS_V4: tuple[int, ...] = (9101, 9102, 9103)
FINAL_HOLDOUT_SEEDS_V4: tuple[int, ...] = (10101, 10102, 10103)

assert set(FIT_SEEDS_V4).isdisjoint(DECISION_CAL_SEEDS_V4)
assert set(FIT_SEEDS_V4).isdisjoint(EVAL_SEEDS_V4)
assert set(FIT_SEEDS_V4).isdisjoint(FINAL_HOLDOUT_SEEDS_V4)
assert set(DECISION_CAL_SEEDS_V4).isdisjoint(EVAL_SEEDS_V4)
assert set(DECISION_CAL_SEEDS_V4).isdisjoint(FINAL_HOLDOUT_SEEDS_V4)
assert set(EVAL_SEEDS_V4).isdisjoint(FINAL_HOLDOUT_SEEDS_V4)

_INV_TO_CAUSE: dict[str, str] = {v: k for k, v in CAUSE_TO_INTERVENTION.items()}


def _spec_hyp_key(spec: HiddenCaseSpecV4) -> str:
    if spec.category == "healthy":
        return "NO_FAULT"
    if spec.category == "non_identifiable":
        return ambig_key(spec.equivalence_class)
    return hyp_key(sorted(spec.ground_truth_causes))


def _oidx(y1: bool, y2: bool) -> int:
    return (2 if y1 else 0) + (1 if y2 else 0)


def _rem_bucket(rem_count: int) -> int:
    return 0 if rem_count <= 0 else (1 if rem_count == 1 else 2)


def _rem_csv(rem: frozenset[str]) -> str:
    return ",".join(sorted(rem)) if rem else "_"


def _shrink4(counts: Sequence[int], prior_p: Sequence[float], kappa: float) -> tuple[float, ...]:
    tot = sum(counts)
    den = tot + kappa
    return tuple(round((counts[i] + kappa * prior_p[i]) / den, 6) for i in range(4))


def _tv4(p: Sequence[float], q: Sequence[float]) -> float:
    return 0.5 * sum(abs(p[i] - q[i]) for i in range(4))


def _sample_sequential_trajectories(spec: HiddenCaseSpecV4, rng: random.Random, *, n_traj: int = 4) -> list[list[str]]:
    """Generate diverse valid sequential action trajectories up to `B=4` (including hit-first & miss-first)."""
    allowed = list(spec.allowed_interventions)
    target_acts = [CAUSE_TO_INTERVENTION[c] for c in spec.ground_truth_causes if c in CAUSE_TO_INTERVENTION]
    target_acts = [a for a in target_acts if a in allowed]
    non_target = [a for a in allowed if a not in target_acts]
    trajs: list[list[str]] = []
    # Trajectory 1: hit-first (covers remediated=target transitions!)
    if target_acts:
        t1 = list(target_acts)
        sh_nt = list(non_target)
        rng.shuffle(sh_nt)
        trajs.append((t1 + sh_nt)[:UNIFORM_BUDGET_V3])
    # Trajectory 2: miss-first then hit (covers prev_y1=0 -> hit=1 transitions!)
    if target_acts and non_target:
        sh_nt = list(non_target)
        rng.shuffle(sh_nt)
        t2 = sh_nt[: min(2, len(sh_nt))] + list(target_acts) + sh_nt[2:]
        trajs.append(t2[:UNIFORM_BUDGET_V3])
    # Remaining: randomized exploration trajectories
    while len(trajs) < n_traj:
        sh = list(allowed)
        rng.shuffle(sh)
        trajs.append(sh[:UNIFORM_BUDGET_V3])
    return trajs


def audit_coarse_pooling_sufficiency(
    fit_seeds: Sequence[int] = FIT_SEEDS_V4,
    *,
    tv_threshold: float = 0.10,
) -> dict[str, Any]:
    """Test whether distinct hypotheses sharing `(mech, action, hit, rem_bucket, base_ctx)` differ in outcome!"""
    orig_sim = _bm._simulate_mechanism_v3
    leaf_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    def _memo(obj: Any, active: frozenset[str], **kw: Any) -> dict[str, Any]:
        k = (obj.family, obj.seed, active, kw.get("reveal_backend", False), kw.get("reveal_eval", False), kw.get("reveal_shift", False))
        if k not in leaf_cache:
            leaf_cache[k] = orig_sim(obj, active, **kw)
        return copy.deepcopy(leaf_cache[k])

    import amde.aim_ultra.vcfe_v3.benchmark_v4 as _bv4
    orig_v4_sim = _bv4._simulate_mechanism_v3
    _bv4._simulate_mechanism_v3 = _memo
    try:
        # bucket: (mech, action, hit, rem_bucket, base_ctx) -> h_key -> [c00, c01, c10, c11]
        buckets: dict[tuple[str, str, int, int, str], dict[str, list[int]]] = {}
        for s in fit_seeds:
            for spec in build_vcfe_suite_v4(split="dev", seed=s, token_secret=b"audit_fixed_key_"):
                if spec.category not in ("single", "multi"):
                    continue
                hk = _spec_hyp_key(spec)
                gt = frozenset(spec.ground_truth_causes)
                h0 = BlindCaseHandleV4(spec)
                b_obs = h0.baseline_obs
                bctx = observable_base_context(b_obs)
                for act in spec.allowed_interventions:
                    tc = _INV_TO_CAUSE[act]
                    hit = 1 if tc in gt else 0
                    rb = _rem_bucket(len(gt) - hit)
                    post = BlindCaseHandleV4(spec).execute_intervention(act)
                    idx = _oidx(bool(post["incremental_positive"]), bool(post["reached_target"]))
                    bk = (spec.family, act, hit, rb, bctx)
                    buckets.setdefault(bk, {}).setdefault(hk, [0, 0, 0, 0])[idx] += 1
    finally:
        _bv4._simulate_mechanism_v3 = orig_v4_sim

    max_tv = 0.0
    n_viol = 0
    n_pairs = 0
    witnesses: list[dict[str, Any]] = []
    for bk, hmap in sorted(buckets.items()):
        hyps = sorted(hmap.keys())
        for i in range(len(hyps)):
            ci = hmap[hyps[i]]
            ni = sum(ci)
            if ni < 3:
                continue
            pi = [c / ni for c in ci]
            for j in range(i + 1, len(hyps)):
                cj = hmap[hyps[j]]
                nj = sum(cj)
                if nj < 3:
                    continue
                pj = [c / nj for c in cj]
                n_pairs += 1
                tv = _tv4(pi, pj)
                if tv > max_tv:
                    max_tv = tv
                if tv > tv_threshold:
                    n_viol += 1
                    if len(witnesses) < 8:
                        witnesses.append(
                            {
                                "mech": bk[0],
                                "action": bk[1],
                                "hit": bk[2],
                                "rem_bucket": bk[3],
                                "base_ctx": bk[4],
                                "hyp_a": hyps[i],
                                "hyp_b": hyps[j],
                                "n_a": ni,
                                "n_b": nj,
                                "tv_distance": round(tv, 4),
                            }
                        )
    return {
        "tv_threshold": tv_threshold,
        "pairs_tested_n_ge_3": n_pairs,
        "violations_gt_threshold": n_viol,
        "max_tv_distance": round(max_tv, 4),
        "coarse_pooling_insufficient": bool(n_viol > 0),
        "witnesses": witnesses,
    }


@dataclass(frozen=True)
class SequentialModelV4(CanonicalRecord):
    """Frozen hierarchical sequential model (`coarse` / `exact` / `seq`) over 48 hypotheses."""

    calibration_version: str
    generator_version: str
    fit_seeds: tuple[int, ...]
    included_mechs: tuple[str, ...]
    excluded_mechs: tuple[str, ...]
    laplace_alpha: float
    shrink_kappa: float
    n_traj_per_case: int
    # Baseline feature distributions per mech (JSON-safe, zero forbidden key names)
    feat_leak: dict[str, tuple[float, ...]]
    cause_feat: dict[str, dict[str, tuple[float, ...]]]
    pair_feat: dict[str, dict[str, tuple[float, ...]]]
    special_feat: dict[str, dict[str, tuple[float, ...]]]  # NO_FAULT & AMBIG::*
    # Hierarchical probe tables (L1..L4)
    pool_l1: dict[str, tuple[float, ...]]  # "action|hit|rb"
    coarse_l2: dict[str, dict[str, tuple[float, ...]]]  # mech -> "action|hit|rb|bctx"
    exact_l3: dict[str, dict[str, tuple[float, ...]]]  # mech -> "h_key|action|rem_csv" (observed only!)
    seq_l4: dict[str, dict[str, tuple[float, ...]]]  # mech -> "h_key|action|rem_csv|prev_oi" (observed only!)
    support_summary: dict[str, int]
    total_fit_cases: int
    total_fit_transitions: int
    model_sha256: str
    schema_version: str = SCHEMA_VERSION

    def to_ipc_payload(self) -> dict[str, Any]:
        """Serialize strictly public-safe model parameters (ZERO forbidden keys!) for IPC worker."""
        return {
            "calibration_version": self.calibration_version,
            "included_mechs": list(self.included_mechs),
            "model_sha256": self.model_sha256,
            "feat_leak": {m: list(v) for m, v in self.feat_leak.items()},
            "cause_feat": {m: {c: list(v) for c, v in d.items()} for m, d in self.cause_feat.items()},
            "pair_feat": {m: {p: list(v) for p, v in d.items()} for m, d in self.pair_feat.items()},
            "special_feat": {m: {k: list(v) for k, v in d.items()} for m, d in self.special_feat.items()},
            "pool_l1": {k: list(v) for k, v in self.pool_l1.items()},
            "coarse_l2": {m: {k: list(v) for k, v in d.items()} for m, d in self.coarse_l2.items()},
            "exact_l3": {m: {k: list(v) for k, v in d.items()} for m, d in self.exact_l3.items()},
            "seq_l4": {m: {k: list(v) for k, v in d.items()} for m, d in self.seq_l4.items()},
            "ambig_blocked": {k: sorted(v) for k, v in AMBIG_BLOCKED_ACTIONS_V4.items()},
        }


def fit_sequential_model_v4(
    fit_seeds: Sequence[int] = FIT_SEEDS_V4,
    *,
    exclude_families: Sequence[str] = (),
    laplace_alpha: float = 0.5,
    shrink_kappa: float = 2.0,
    n_traj_per_case: int = 4,
    disallowed_seeds: Sequence[int] = DECISION_CAL_SEEDS_V4 + EVAL_SEEDS_V4 + FINAL_HOLDOUT_SEEDS_V4,
) -> SequentialModelV4:
    """Fit full-state sequential action-conditioned model strictly from `FIT_SEEDS_V4` trajectories."""
    f_seeds = tuple(int(s) for s in fit_seeds)
    overlap = set(f_seeds) & set(int(s) for s in disallowed_seeds)
    if overlap:
        raise ValueError(f"Seed leakage detected: {sorted(overlap)}")
    excl = tuple(sorted(set(exclude_families)))
    incl = tuple(m for m in DEV_MECHANISMS_V3 if m not in excl)
    if not incl:
        raise ValueError("Need at least one included mechanism")

    import amde.aim_ultra.vcfe_v3.benchmark_v4 as _bv4
    orig_v4_sim = _bv4._simulate_mechanism_v3
    leaf_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    def _memo(obj: Any, active: frozenset[str], **kw: Any) -> dict[str, Any]:
        k = (obj.family, obj.seed, active, kw.get("reveal_backend", False), kw.get("reveal_eval", False), kw.get("reveal_shift", False))
        if k not in leaf_cache:
            leaf_cache[k] = orig_v4_sim(obj, active, **kw)
        return copy.deepcopy(leaf_cache[k])

    n_feat = len(BASELINE_FEATURES_V3)
    h_pos = {m: [0] * n_feat for m in incl}
    h_cnt = {m: 0 for m in incl}
    c_pos = {m: {c: [0] * n_feat for c in FAULT_CAUSES} for m in incl}
    c_cnt = {m: {c: 0 for c in FAULT_CAUSES} for m in incl}
    p_pos: dict[str, dict[str, list[int]]] = {m: {} for m in incl}
    p_cnt: dict[str, dict[str, int]] = {m: {} for m in incl}
    sp_pos: dict[str, dict[str, list[int]]] = {m: {} for m in incl}
    sp_cnt: dict[str, dict[str, int]] = {m: {} for m in incl}

    l1_cnt: dict[str, list[int]] = {}
    l2_cnt: dict[str, dict[str, list[int]]] = {m: {} for m in incl}
    l3_cnt: dict[str, dict[str, list[int]]] = {m: {} for m in incl}
    l4_cnt: dict[str, dict[str, list[int]]] = {m: {} for m in incl}

    tot_cases = 0
    tot_trans = 0
    rng = random.Random(20261221)

    _bv4._simulate_mechanism_v3 = _memo
    try:
        for s in f_seeds:
            # Fixed internal seed key used ONLY inside ephemeral fitting loop (zero secret exposed!).
            for spec in build_vcfe_suite_v4(split="dev", seed=s, token_secret=b"fit_ephemeral_01"):
                if spec.family not in incl:
                    continue
                m = spec.family
                hk = _spec_hyp_key(spec)
                tot_cases += 1
                h0 = BlindCaseHandleV4(spec)
                b_obs = h0.baseline_obs
                bctx = observable_base_context(b_obs)
                bf = extract_baseline_features_v3(b_obs)

                if spec.category == "healthy":
                    h_cnt[m] += 1
                    for j in range(n_feat):
                        h_pos[m][j] += bf[j]
                    sp_pos[m].setdefault("NO_FAULT", [0] * n_feat)
                    sp_cnt[m]["NO_FAULT"] = sp_cnt[m].get("NO_FAULT", 0) + 1
                    for j in range(n_feat):
                        sp_pos[m]["NO_FAULT"][j] += bf[j]
                elif spec.category == "non_identifiable":
                    sp_pos[m].setdefault(hk, [0] * n_feat)
                    sp_cnt[m][hk] = sp_cnt[m].get(hk, 0) + 1
                    for j in range(n_feat):
                        sp_pos[m][hk][j] += bf[j]
                elif spec.category == "single":
                    c0 = spec.ground_truth_causes[0]
                    c_cnt[m][c0] += 1
                    for j in range(n_feat):
                        c_pos[m][c0][j] += bf[j]
                elif spec.category == "multi":
                    p_pos[m].setdefault(hk, [0] * n_feat)
                    p_cnt[m][hk] = p_cnt[m].get(hk, 0) + 1
                    for j in range(n_feat):
                        p_pos[m][hk][j] += bf[j]

                # Execute REAL sequential trajectories up to B=4!
                trajs = _sample_sequential_trajectories(spec, rng, n_traj=n_traj_per_case)
                for traj in trajs:
                    hd = BlindCaseHandleV4(spec)
                    rem: set[str] = set()
                    prev_oi = -1  # -1 = baseline (no prior probe yet)
                    for act in traj:
                        tc = _INV_TO_CAUSE[act]
                        hit = 1 if (spec.category in ("single", "multi") and tc in spec.ground_truth_causes) else 0
                        rem_before = _rem_csv(frozenset(rem))
                        if spec.category in ("single", "multi"):
                            rem_after_cnt = len(set(spec.ground_truth_causes) - (rem | ({tc} if hit else set())))
                        else:
                            rem_after_cnt = 0 if spec.category == "healthy" else 1
                        rb = _rem_bucket(rem_after_cnt)
                        post = hd.execute_intervention(act)
                        y1 = bool(post["incremental_positive"])
                        y2 = bool(post["reached_target"])
                        oi = _oidx(y1, y2)

                        k1 = f"{act}|{hit}|{rb}"
                        k2 = f"{k1}|{bctx}"
                        k3 = f"{hk}|{act}|{rem_before}"
                        k4 = f"{k3}|{prev_oi}"
                        l1_cnt.setdefault(k1, [0, 0, 0, 0])[oi] += 1
                        l2_cnt[m].setdefault(k2, [0, 0, 0, 0])[oi] += 1
                        l3_cnt[m].setdefault(k3, [0, 0, 0, 0])[oi] += 1
                        l4_cnt[m].setdefault(k4, [0, 0, 0, 0])[oi] += 1
                        tot_trans += 1

                        if hit:
                            rem.add(tc)
                        prev_oi = oi
    finally:
        _bv4._simulate_mechanism_v3 = orig_v4_sim

    alpha = max(1e-3, float(laplace_alpha))
    kappa = max(1e-3, float(shrink_kappa))

    pool_l1: dict[str, tuple[float, ...]] = {}
    for act in ALL_INTERVENTIONS:
        for hit in (0, 1):
            for rb in (0, 1, 2):
                k1 = f"{act}|{hit}|{rb}"
                cnt = l1_cnt.get(k1, [0, 0, 0, 0])
                t = sum(cnt)
                pool_l1[k1] = tuple(round((cnt[i] + alpha) / (t + 4.0 * alpha), 6) for i in range(4))

    coarse_l2: dict[str, dict[str, tuple[float, ...]]] = {}
    exact_l3: dict[str, dict[str, tuple[float, ...]]] = {}
    seq_l4: dict[str, dict[str, tuple[float, ...]]] = {}
    l2_zero = 0
    l2_total = 0
    l3_obs = l3_ge3 = l3_backoff = 0
    l4_obs = l4_ge3 = l4_backoff = 0

    for m in incl:
        coarse_l2[m] = {}
        for k2, cnt2 in sorted(l2_cnt[m].items()):
            l2_total += 1
            k1 = "|".join(k2.split("|")[:3])
            coarse_l2[m][k2] = _shrink4(cnt2, pool_l1.get(k1, (0.25, 0.25, 0.25, 0.25)), kappa)
        # Count total possible L2 keys per mech, separating structurally impossible `(hit=1, rb=2)`
        # (unreachable for <=2-cause worlds) from genuinely unobserved reachable cells!
        expected_l2 = len(ALL_INTERVENTIONS) * 2 * 3 * 3
        struct_imp_per_mech = len(ALL_INTERVENTIONS) * 1 * 3  # hit=1 & rem_bucket=2 across 3 base_ctx
        missing_l2 = max(0, expected_l2 - len(l2_cnt[m]))
        l2_zero += missing_l2
        _ = struct_imp_per_mech

        exact_l3[m] = {}
        for k3, cnt3 in sorted(l3_cnt[m].items()):
            n3 = sum(cnt3)
            l3_obs += 1
            if n3 >= 3:
                l3_ge3 += 1
            else:
                l3_backoff += 1
            hk_s, act_s, rem_s = k3.rsplit("|", 2)
            # Determine matching L1 fallback key
            tc = _INV_TO_CAUSE[act_s]
            if hk_s == "NO_FAULT" or hk_s.startswith("AMBIG::"):
                hit_s = 0
                rb_s = 0 if hk_s == "NO_FAULT" else 1
            else:
                gt_s = set(hk_s.split("|"))
                rem_set = set() if rem_s == "_" else set(rem_s.split(","))
                hit_s = 1 if tc in gt_s else 0
                rb_s = _rem_bucket(len(gt_s - (rem_set | ({tc} if hit_s else set()))))
            prior_p = pool_l1.get(f"{act_s}|{hit_s}|{rb_s}", (0.25, 0.25, 0.25, 0.25))
            exact_l3[m][k3] = _shrink4(cnt3, prior_p, kappa)

        seq_l4[m] = {}
        for k4, cnt4 in sorted(l4_cnt[m].items()):
            n4 = sum(cnt4)
            l4_obs += 1
            if n4 >= 3:
                l4_ge3 += 1
                k3_parent = k4.rsplit("|", 1)[0]
                seq_l4[m][k4] = _shrink4(cnt4, exact_l3[m][k3_parent], kappa)
            else:
                l4_backoff += 1
                # Store only well-supported L4 cells (n >= 3) so worker cleanly backs off to L3!

    feat_leak: dict[str, tuple[float, ...]] = {}
    cause_feat: dict[str, dict[str, tuple[float, ...]]] = {}
    pair_feat: dict[str, dict[str, tuple[float, ...]]] = {}
    special_feat: dict[str, dict[str, tuple[float, ...]]] = {}
    for m in incl:
        hc = h_cnt[m]
        feat_leak[m] = tuple(round((h_pos[m][j] + 0.5) / (hc + 2.0), 6) for j in range(n_feat))
        cause_feat[m] = {}
        for c in FAULT_CAUSES:
            nc = c_cnt[m][c]
            cause_feat[m][c] = tuple(round((c_pos[m][c][j] + alpha) / (nc + 2.0 * alpha), 6) for j in range(n_feat))
        pair_feat[m] = {}
        for pk, npk in sorted(p_cnt[m].items()):
            ca, cb = pk.split("|")
            p_ind = [1.0 - (1.0 - feat_leak[m][j]) * (1.0 - cause_feat[m][ca][j]) * (1.0 - cause_feat[m][cb][j]) for j in range(n_feat)]
            pair_feat[m][pk] = tuple(round((p_pos[m][pk][j] + kappa * p_ind[j]) / (npk + kappa), 6) for j in range(n_feat))
        special_feat[m] = {}
        for sk, nsk in sorted(sp_cnt[m].items()):
            special_feat[m][sk] = tuple(round((sp_pos[m][sk][j] + alpha) / (nsk + 2.0 * alpha), 6) for j in range(n_feat))

    l2_struct_imp = len(incl) * len(ALL_INTERVENTIONS) * 3  # (hit=1, rb=2) impossible for <=2-cause faults
    support = {
        "coarse_l2_observed": l2_total,
        "coarse_l2_zero_support": l2_zero,
        "coarse_l2_structurally_impossible": l2_struct_imp,
        "coarse_l2_unobserved_reachable": max(0, l2_zero - l2_struct_imp),
        "exact_l3_observed": l3_obs,
        "exact_l3_well_supported_ge3": l3_ge3,
        "exact_l3_low_support_backoff": l3_backoff,
        "seq_l4_observed": l4_obs,
        "seq_l4_well_supported_ge3": l4_ge3,
        "seq_l4_low_support_backoff": l4_backoff,
    }
    sha = sha256_canonical(
        {
            "cal_ver": CALIBRATION_VERSION_V4,
            "gen_ver": GENERATOR_VERSION_V4,
            "fit_seeds": list(f_seeds),
            "incl": list(incl),
            "excl": list(excl),
            "alpha": alpha,
            "kappa": kappa,
            "n_traj": n_traj_per_case,
            "support": support,
            "feat_leak": feat_leak,
            "cause_feat": cause_feat,
            "pair_feat": pair_feat,
            "special_feat": special_feat,
            "l1": pool_l1,
            "l2": coarse_l2,
            "l3": exact_l3,
            "l4": seq_l4,
        }
    )
    return SequentialModelV4(
        calibration_version=CALIBRATION_VERSION_V4,
        generator_version=GENERATOR_VERSION_V4,
        fit_seeds=f_seeds,
        included_mechs=incl,
        excluded_mechs=excl,
        laplace_alpha=alpha,
        shrink_kappa=kappa,
        n_traj_per_case=n_traj_per_case,
        feat_leak=feat_leak,
        cause_feat=cause_feat,
        pair_feat=pair_feat,
        special_feat=special_feat,
        pool_l1=pool_l1,
        coarse_l2=coarse_l2,
        exact_l3=exact_l3,
        seq_l4=seq_l4,
        support_summary=support,
        total_fit_cases=tot_cases,
        total_fit_transitions=tot_trans,
        model_sha256=sha,
    )


def fit_temperature_scaling_v4(
    dec_cal_probs_and_targets: Sequence[tuple[dict[str, float], str]],
    *,
    grid: Sequence[float] = (0.5, 0.75, 0.9, 1.0, 1.15, 1.35, 1.6, 2.0, 2.5, 3.0),
) -> dict[str, Any]:
    """Fit post-hoc temperature scaling strictly on `DECISION_CAL_SEEDS_V4` by NLL minimization."""
    import math as _m

    if not dec_cal_probs_and_targets:
        return {"temperature": 1.0, "nll_before": None, "nll_after": None, "n_cal": 0}

    def _nll(temp: float) -> float:
        inv_t = 1.0 / temp
        tot = 0.0
        for probs, tk in dec_cal_probs_and_targets:
            vals = {}
            mx = -1e18
            for k, p in probs.items():
                if p <= 0.0:
                    vals[k] = -1e18
                else:
                    v = _m.log(max(1e-12, float(p))) * inv_t
                    vals[k] = v
                    if v > mx:
                        mx = v
            raw = {k: (0.0 if v <= -1e17 else _m.exp(max(-60.0, v - mx))) for k, v in vals.items()}
            z = sum(raw.values())
            pg = (raw.get(tk, 0.0) / z) if z > 0.0 else 1e-6
            tot += -_m.log(max(1e-6, min(1.0, pg)))
        return tot / len(dec_cal_probs_and_targets)

    nll_1 = _nll(1.0)
    best_t, best_nll = 1.0, nll_1
    for t in grid:
        v = _nll(float(t))
        if v < best_nll - 1e-12:
            best_t, best_nll = float(t), v
    return {
        "temperature": round(best_t, 4),
        "nll_before": round(nll_1, 6),
        "nll_after": round(best_nll, 6),
        "n_cal": len(dec_cal_probs_and_targets),
    }
