"""Mechanism-aware VCFE v3 Bayesian likelihood calibration (FIX-003).

Scientific guarantees:
- Strict disjointness between calibration seeds and evaluation seeds.
- Zero hidden mechanism-family identity exposed to candidate policies at inference time:
  maintains a joint belief `P(m, S)` over `(latent_mechanism m, fault_hypothesis S)` initialized
  uniformly over included mechanisms, and marginalizes `P(S) = sum_m P(m, S)`.
- Uses Laplace/Beta smoothing (`alpha > 0`) so zero-likelihood collapse cannot occur.
- Supports Leave-One-Mechanism-Family-Out (`exclude_families`) sensitivity analysis.
- Produces frozen, SHA-256-digested calibration artifacts recording sample counts & SEs.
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

CALIBRATION_VERSION_V3 = "vcfe-v3-calib-1.0.0"

# Strictly disjoint deterministic seed sets!
CALIBRATION_SEEDS_V3: tuple[int, ...] = (4101, 4102, 4103)
EVALUATION_SEEDS_V3: tuple[int, ...] = (3001, 5201, 5202)
assert set(CALIBRATION_SEEDS_V3).isdisjoint(EVALUATION_SEEDS_V3)

BASELINE_FEATURES_V3: tuple[str, ...] = (
    "steps_le_6",
    "diverged",
    "loss_gt_20",
    "loss_gt_2init",
    "osc_ge_4",
)

_INV_TO_CAUSE: dict[str, str] = {v: k for k, v in CAUSE_TO_INTERVENTION.items()}
_OUTCOMES_2BIT: tuple[tuple[bool, bool], ...] = (
    (False, False),
    (False, True),
    (True, False),
    (True, True),
)


def extract_baseline_features_v3(obs: Mapping[str, Any]) -> tuple[int, ...]:
    """Extract observable-only 5-bit baseline signature (zero hidden labels!)."""
    init_l = float(obs["initial_loss"])
    final_l = float(obs["final_loss"])
    return (
        1 if int(obs["steps_executed"]) <= 6 else 0,
        1 if bool(obs["diverged"]) else 0,
        1 if final_l > 20.0 else 0,
        1 if (final_l > init_l * 2.0 and not bool(obs["diverged"])) else 0,
        1 if int(obs["oscillation_count"]) >= 4 else 0,
    )


def _outcome_idx(y1: bool, y2: bool) -> int:
    return (2 if y1 else 0) + (1 if y2 else 0)


@dataclass(frozen=True)
class CalibratedModelV3(CanonicalRecord):
    """Frozen mechanism-aware observation model P(obs | S, a, rem, m) marginalized over m."""

    calibration_version: str
    generator_version: str
    calibration_seeds: tuple[int, ...]
    included_mechanisms: tuple[str, ...]
    excluded_mechanisms: tuple[str, ...]
    laplace_alpha: float
    pair_parsimony: float
    # Per-mechanism noisy-OR baseline feature probabilities:
    # leak_prob[m][feat_idx] = P(feat=1 | no cause active triggers it, m)
    # cause_feat_prob[m][cause][feat_idx] = P(feat=1 | single cause c active, m)
    cause_feat_prob: dict[str, dict[str, tuple[float, ...]]]
    clean_feat_leak: dict[str, tuple[float, ...]]
    # Per-mechanism 4-outcome probe likelihood table keyed by "hit|rem_zero" -> (p00, p01, p10, p11)
    # where key in {"0|0", "0|1", "1|0", "1|1"}.
    probe_likelihood_2bit: dict[str, dict[str, tuple[float, ...]]]
    probe_counts: dict[str, dict[str, tuple[int, ...]]]
    probe_std_errors: dict[str, dict[str, tuple[float, ...]]]
    baseline_sample_counts: dict[str, dict[str, int]]
    total_baseline_samples: int
    total_probe_samples: int
    calibration_config_sha256: str
    schema_version: str = SCHEMA_VERSION

    def baseline_log_likelihood(self, obs: Mapping[str, Any], hyp_set: frozenset[str], mechanism: str) -> float:
        """Noisy-OR factorized Bernoulli log-likelihood P(baseline_feats | S, m)."""
        feats = extract_baseline_features_v3(obs)
        leaks = self.clean_feat_leak[mechanism]
        cmap = self.cause_feat_prob[mechanism]
        ll = 0.0
        for j, bit in enumerate(feats):
            # P(f_j = 0 | S, m) = (1 - leak_j) * prod_{c in S} (1 - q_{m,c,j})
            p_zero = max(1e-6, 1.0 - leaks[j])
            for c in hyp_set:
                if c in cmap:
                    p_zero *= max(1e-6, 1.0 - cmap[c][j])
            p_one = min(1.0 - 1e-6, max(1e-6, 1.0 - p_zero))
            ll += math.log(p_one if bit == 1 else (1.0 - p_one))
        return ll

    def probe_likelihood(
        self,
        h_set: frozenset[str],
        target_cause: str,
        remediated: frozenset[str],
        y1: bool,
        y2: bool,
        mechanism: str,
    ) -> float:
        """Calibrated 4-outcome causal observation likelihood P(y1, y2 | S, a, rem, m)."""
        hit = target_cause in h_set
        # When target is hit and y1 observed True, target leaves active set; if hit and y1 False,
        # handle may still have remediated it if it was in ground truth, wait: conservatively
        # model remaining set using target hit indicator consistent with the offline simulator!
        rem_after = h_set - (remediated | ({target_cause} if hit else set()))
        rem_zero = len(rem_after) == 0
        key = f"{1 if hit else 0}|{1 if rem_zero else 0}"
        probs = self.probe_likelihood_2bit[mechanism][key]
        return max(1e-6, float(probs[_outcome_idx(y1, y2)]))

    def init_joint_belief(self, obs: Mapping[str, Any], *, allow_multi: bool = True) -> dict[str, dict[str, float]]:
        """Initialize exact joint belief `P(m, S)` uniformly over latent mechanisms (NO family label!)."""
        mechs = self.included_mechanisms
        n_m = len(mechs)
        raw: dict[str, dict[str, float]] = {}
        total = 0.0
        for m in mechs:
            # Compute log-weights stably then exponentiate relative to global max.
            raw[m] = {}
        global_max = -1e18
        log_w: dict[str, dict[str, float]] = {}
        for m in mechs:
            lm: dict[str, float] = {}
            for h in ALL_HYPS:
                k = hyp_key(h)
                if k == "NO_FAULT":
                    continue
                if len(h) == 2 and not allow_multi:
                    continue
                prior_s = 1.0 if len(h) == 1 else self.pair_parsimony
                val = math.log(1.0 / n_m) + math.log(prior_s) + self.baseline_log_likelihood(obs, frozenset(h), m)
                lm[k] = val
                if val > global_max:
                    global_max = val
            log_w[m] = lm
        for m in mechs:
            dm: dict[str, float] = {"NO_FAULT": 0.0}
            for k, v in log_w[m].items():
                w = math.exp(max(-60.0, v - global_max))
                dm[k] = w
                total += w
            raw[m] = dm
        if total <= 0.0:
            # Uniform fallback (unreachable under Laplace smoothing)
            for m in mechs:
                raw[m] = {k: (0.0 if k == "NO_FAULT" else 1.0 / (n_m * (len(HYPOTHESIS_KEYS) - 1))) for k in HYPOTHESIS_KEYS}
            return raw
        return {
            m: {k: (raw[m].get(k, 0.0) / total) for k in HYPOTHESIS_KEYS}
            for m in mechs
        }

    def update_joint_belief(
        self,
        joint: Mapping[str, Mapping[str, float]],
        target_cause: str,
        remediated: frozenset[str],
        y1: bool,
        y2: bool,
    ) -> dict[str, dict[str, float]]:
        """Exact joint Bayes update over `(latent_mechanism m, hypothesis S)`."""
        out: dict[str, dict[str, float]] = {}
        total = 0.0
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
                w = p * self.probe_likelihood(_KEY_TO_SET[k], target_cause, remediated, y1, y2, m)
                dm[k] = w
                total += w
            out[m] = dm
        if total <= 0.0:
            return {m: dict(joint[m]) for m in self.included_mechanisms}
        return {m: {k: v / total for k, v in out[m].items()} for m in self.included_mechanisms}

    def marginal_hypothesis_probs(self, joint: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
        """Marginalize latent mechanism uncertainty: `P(S) = sum_m P(m, S)`."""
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
        target_cause: str,
        remediated: frozenset[str],
        y1: bool,
        y2: bool,
    ) -> tuple[float, dict[str, float], dict[str, dict[str, float]]]:
        """Compute predictive marginal `P(y1, y2)`, marginal posterior `P(S | y1, y2)`, and joint posterior."""
        post_joint_u: dict[str, dict[str, float]] = {}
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
                lk = p * self.probe_likelihood(_KEY_TO_SET[k], target_cause, remediated, y1, y2, m)
                dm[k] = lk
                marg += lk
            post_joint_u[m] = dm
        if marg <= 1e-12:
            return 0.0, {k: 0.0 for k in HYPOTHESIS_KEYS}, {}
        post_joint = {m: {k: v / marg for k, v in post_joint_u[m].items()} for m in self.included_mechanisms}
        post_marg = self.marginal_hypothesis_probs(post_joint)
        return marg, post_marg, post_joint


def fit_calibrated_model_v3(
    calibration_seeds: Sequence[int] = CALIBRATION_SEEDS_V3,
    *,
    exclude_families: Sequence[str] = (),
    laplace_alpha: float = 1.0,
    pair_parsimony: float = 0.55,
    disallowed_eval_seeds: Sequence[int] = EVALUATION_SEEDS_V3,
) -> CalibratedModelV3:
    """Fit a frozen V3 observation model strictly from calibration seeds (zero eval leakage!)."""
    cal_seeds = tuple(int(s) for s in calibration_seeds)
    overlap = set(cal_seeds) & set(int(s) for s in disallowed_eval_seeds)
    if overlap:
        raise ValueError(f"Calibration/evaluation seed leakage detected: {sorted(overlap)}")
    excl = tuple(sorted(set(exclude_families)))
    incl = tuple(m for m in DEV_MECHANISMS_V3 if m not in excl)
    if not incl:
        raise ValueError("Calibration requires at least one included mechanism family")

    n_feat = len(BASELINE_FEATURES_V3)
    # Accumulators per mechanism.
    feat_pos: dict[str, dict[str, list[int]]] = {m: {c: [0] * n_feat for c in FAULT_CAUSES} for m in incl}
    base_cnt: dict[str, dict[str, int]] = {m: {c: 0 for c in FAULT_CAUSES} for m in incl}
    clean_pos: dict[str, list[int]] = {m: [0] * n_feat for m in incl}
    clean_cnt: dict[str, int] = {m: 0 for m in incl}
    probe_cnt: dict[str, dict[str, list[int]]] = {
        m: {f"{h}|{r}": [0, 0, 0, 0] for h in (0, 1) for r in (0, 1)}
        for m in incl
    }
    total_base = 0
    total_probe = 0

    for s in cal_seeds:
        cases = build_vcfe_suite_v3(split="dev", seed=s)
        for spec in cases:
            # Exclude held-out mechanism(s) for LOMO AND exclude NI cases from supervised calibration!
            if spec.family not in incl or spec.category == "non_identifiable":
                continue
            m = spec.family
            gt = frozenset(spec.ground_truth_causes)

            # 1. Clean baseline sample (for leak rate estimation).
            clean_obs = _simulate_mechanism_v3(spec.objective, frozenset())
            c_feats = extract_baseline_features_v3(clean_obs)
            clean_cnt[m] += 1
            for j in range(n_feat):
                clean_pos[m][j] += c_feats[j]

            # 2. Faulty baseline sample (single-cause fits cause-specific noisy-OR directly).
            base_obs = _simulate_mechanism_v3(spec.objective, gt)
            total_base += 1
            if spec.category == "single":
                c0 = spec.ground_truth_causes[0]
                feats = extract_baseline_features_v3(base_obs)
                base_cnt[m][c0] += 1
                for j in range(n_feat):
                    feat_pos[m][c0][j] += feats[j]

            # 3. Offline single-step intervention probes across ALL 9 interventions (no test budget leak!).
            for act in ALL_INTERVENTIONS:
                tc = _INV_TO_CAUSE[act]
                hit = tc in gt
                rem = gt - ({tc} if hit else set())
                post = _simulate_mechanism_v3(
                    spec.objective,
                    rem,
                    reveal_backend=(act == "do_switch_reference_backend" and hit),
                    reveal_eval=(act == "do_independent_evaluator_check" and hit),
                    reveal_shift=(act == "do_check_shift_reference" and hit),
                )
                y1 = bool(compute_incremental_positive(base_obs, post))
                y2 = bool(post["reached_target"])
                key = f"{1 if hit else 0}|{1 if len(rem) == 0 else 0}"
                probe_cnt[m][key][_outcome_idx(y1, y2)] += 1
                total_probe += 1

    # Convert counts to Laplace/Beta-smoothed probabilities & SEs.
    alpha = max(1e-3, float(laplace_alpha))
    cause_feat_prob: dict[str, dict[str, tuple[float, ...]]] = {}
    clean_feat_leak: dict[str, tuple[float, ...]] = {}
    probe_probs: dict[str, dict[str, tuple[float, ...]]] = {}
    probe_counts_out: dict[str, dict[str, tuple[int, ...]]] = {}
    probe_se: dict[str, dict[str, tuple[float, ...]]] = {}

    for m in incl:
        cc = clean_cnt[m]
        clean_feat_leak[m] = tuple(
            round((clean_pos[m][j] + 0.5) / (cc + 4.0), 6) for j in range(n_feat)
        )
        cause_feat_prob[m] = {}
        for c in FAULT_CAUSES:
            n_c = base_cnt[m][c]
            cause_feat_prob[m][c] = tuple(
                round((feat_pos[m][c][j] + alpha) / (n_c + 2.0 * alpha), 6) for j in range(n_feat)
            )
        probe_probs[m] = {}
        probe_counts_out[m] = {}
        probe_se[m] = {}
        for key, counts in sorted(probe_cnt[m].items()):
            tot = sum(counts)
            ps = [(cnt + alpha) / (tot + 4.0 * alpha) for cnt in counts]
            ses = [math.sqrt(max(0.0, p * (1.0 - p)) / (tot + 4.0 * alpha + 1.0)) for p in ps]
            probe_probs[m][key] = tuple(round(p, 6) for p in ps)
            probe_counts_out[m][key] = tuple(counts)
            probe_se[m][key] = tuple(round(se, 6) for se in ses)

    cfg_sha = sha256_canonical(
        {
            "calibration_version": CALIBRATION_VERSION_V3,
            "generator_version": GENERATOR_VERSION_V3,
            "calibration_seeds": list(cal_seeds),
            "included_mechanisms": list(incl),
            "excluded_mechanisms": list(excl),
            "laplace_alpha": alpha,
            "pair_parsimony": float(pair_parsimony),
            "probe_probs": probe_probs,
            "cause_feat_prob": cause_feat_prob,
            "clean_feat_leak": clean_feat_leak,
        }
    )
    return CalibratedModelV3(
        calibration_version=CALIBRATION_VERSION_V3,
        generator_version=GENERATOR_VERSION_V3,
        calibration_seeds=cal_seeds,
        included_mechanisms=incl,
        excluded_mechanisms=excl,
        laplace_alpha=alpha,
        pair_parsimony=float(pair_parsimony),
        cause_feat_prob=cause_feat_prob,
        clean_feat_leak=clean_feat_leak,
        probe_likelihood_2bit=probe_probs,
        probe_counts=probe_counts_out,
        probe_std_errors=probe_se,
        baseline_sample_counts=base_cnt,
        total_baseline_samples=total_base,
        total_probe_samples=total_probe,
        calibration_config_sha256=cfg_sha,
    )
