"""Calibrated Discovery World Model & Policy/Value Model (WM-001).

Provides:
- `CalibratedDiscoveryWorldModel` (`DiscoveryWorldModelContract`):
  Feature-based Bayesian ridge ensemble surrogate with online conformal /
  prequential residual uncertainty calibration, Mahalanobis/standardized OOD
  distance guard, and adaptive UCB / Expected Improvement / value-per-second
  acquisition. Strictly advisory-only (`advisory_only=True`): NEVER certifies or
  promotes candidates; `IndependentVerificationAuthority` remains sole verifier.
- `EmpiricalDiscoveryWorldModel`: Backward-compatible alias for
  `CalibratedDiscoveryWorldModel`.
- `DiscoveryPolicyValueModel` (`PolicyValueContract`):
  Budget-aware policy prior and value-per-second estimator backed by the
  calibrated world model.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .contracts import (
    CanonicalRecord,
    ContractValidationError,
    DataLeakageError,
    SCHEMA_VERSION,
    SplitRole,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
)
from .data import OptimizationTaskSpec
from .interfaces import (
    PolicyValueEstimate,
    WorldModelPrediction,
)
from .ir import AlgIRNode, AlgIRProgram

_FORBIDDEN_WORLD_MODEL_SPLITS: frozenset[SplitRole] = frozenset(
    {SplitRole.SEALED_HOLDOUT, SplitRole.OOD_GENERATOR_HOLDOUT, SplitRole.VALIDATION}
)
_WORLD_MODEL_VERSION = "calibrated_bayes_ridge_ensemble_v2"
_WORLD_MODEL_FEATURE_DIM = 14


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def expected_improvement(mu: float, sigma: float, best_y: float, xi: float = 0.005) -> float:
    """Analytical Gaussian Expected Improvement (stdlib-only)."""
    s = max(1e-6, float(sigma))
    imp = float(mu) - float(best_y) - float(xi)
    z = imp / s
    ei = imp * _norm_cdf(z) + s * _norm_pdf(z)
    return max(0.0, float(ei))


def _quantile_sorted(values: Sequence[float], p: float) -> float:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 1.0
    prob = min(1.0, max(0.0, float(p)))
    pos = (len(ordered) - 1) * prob
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


# ---------------------------------------------------------------------------
# 1. Structural AlgIR + Task feature extraction (pure stdlib + NumPy)
# ---------------------------------------------------------------------------


def _count_ops(node: AlgIRNode, out: dict[str, int]) -> None:
    if node.op in ("const", "var"):
        return
    out[node.op] = out.get(node.op, 0) + 1
    for arg in node.args:
        _count_ops(arg, out)


def extract_discovery_features(program: AlgIRProgram, task: OptimizationTaskSpec) -> np.ndarray:
    """Extract deterministic 14-D structural + task feature vector for World Model."""
    op_counts: dict[str, int] = {}
    _count_ops(program.m_expr, op_counts)
    _count_ops(program.v_expr, op_counts)
    _count_ops(program.delta_expr, op_counts)
    total_nodes = max(1, program.total_nodes())
    max_depth = max(program.m_expr.depth(), program.v_expr.depth(), program.delta_expr.depth())
    has_momentum = float(program.m_expr.op != "var" or op_counts.get("lerp", 0) > 0)
    has_adaptive_v = float(program.v_expr.op != "var")
    has_div = float(op_counts.get("div_pos", 0) > 0)
    has_sqrt = float(op_counts.get("sqrt_abs", 0) > 0 or op_counts.get("rsqrt_safe", 0) > 0)
    has_sign = float(op_counts.get("sign", 0) > 0)
    has_clip = float(op_counts.get("clip_unit", 0) > 0 or op_counts.get("clip_sym", 0) > 0)
    has_square = float(op_counts.get("square", 0) > 0)
    has_tanh = float(op_counts.get("tanh", 0) > 0 or op_counts.get("softsign", 0) > 0)

    dim = max(1.0, float(task.x0.size))
    raw_cond = task.params.get("cond", task.params.get("scale", task.params.get("b", 1.0)))
    cond_f = require_finite_float(raw_cond, "cond")
    cond = max(1.0, cond_f)
    raw_shift = task.params.get("shift_scale", task.params.get("delta", task.params.get("noise_std", 0.5)))
    shift_scale = require_finite_float(raw_shift, "shift_scale")
    return np.asarray(
        [
            1.0,  # bias
            math.log1p(float(total_nodes)) / 4.0,
            float(max_depth) / 9.0,
            has_momentum,
            has_adaptive_v,
            has_div,
            has_sqrt,
            has_sign,
            has_clip,
            has_square,
            has_tanh,
            math.log10(cond) / 2.0,
            math.log2(dim) / 6.0,
            min(3.0, max(0.0, shift_scale)) / 3.0,
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# 2. Calibrated Discovery World Model (WM-001)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RankedCandidate:
    proposal_id: str
    candidate_hash: str
    program_name: str
    prediction: WorldModelPrediction
    acquisition_score: float
    decision: str  # PRIORITIZE | EVALUATE_FORCED_UNCERTAINTY | EVALUATE_FORCED_PROMOTION | EVALUATE_AUDIT_SAMPLE | DEFER_ADVISORY
    forced_eval_reason: str | None = None
    is_ood: bool = False
    ood_distance: float = 0.0
    value_per_second: float = 0.0


@dataclass(frozen=True)
class CalibratedPrediction(CanonicalRecord):
    prediction: WorldModelPrediction
    is_ood: bool
    ood_distance: float
    calibration_scale: float
    ensemble_std: float
    expected_improvement: float
    ucb_score: float
    value_per_second: float
    advisory_only: bool = True
    schema_version: str = SCHEMA_VERSION


class CalibratedDiscoveryWorldModel:
    """Calibrated Bayesian ridge ensemble surrogate (`DiscoveryWorldModelContract`).

    Hard invariants:
    1. Strictly advisory-only (`advisory_only=True`, `can_certify=False`, `can_promote=False`).
    2. Refuses non-training splits (`VALIDATION`, `SEALED_HOLDOUT`, `OOD_GENERATOR_HOLDOUT`)
       and registered holdout families during fitting (`DataLeakageError`).
    3. Conformal / prequential residual calibration scales epistemic + aleatoric
       uncertainty honestly without forcing 7/7 evaluations when in-distribution
       confidence is genuinely high.
    4. Mahalanobis + standardized feature distance OOD guard explicitly flags OOD
       candidates (`is_ood=True`) and elevates `uncertainty_std` so OOD candidates
       are never spuriously pruned.
    5. Tracks `pruned_count`, `executed_count`, `false_prune_checks`, `false_prune_count`,
       and `regret` transparently.
    """

    advisory_only: bool = True
    can_certify: bool = False
    can_promote: bool = False

    def __init__(
        self,
        *,
        ridge_lambda: float = 1.0,
        noise_var: float = 0.005,
        uncertainty_force_threshold: float = 0.25,
        audit_sample_rate: float = 0.20,
        exploration_beta: float = 0.5,
        ensemble_size: int = 5,
        ood_distance_threshold: float = 2.0,
        conformal_alpha: float = 0.15,
        acquisition_mode: str = "adaptive",
        warmup_observations: int = 3,
        max_residual_window: int = 128,
        min_noise_var: float = 0.001,
        max_noise_var: float = 0.5,
    ) -> None:
        require_finite_float(ridge_lambda, "ridge_lambda", min_value=1e-6)
        require_finite_float(noise_var, "noise_var", min_value=1e-6)
        require_finite_float(uncertainty_force_threshold, "uncertainty_force_threshold", min_value=0.0)
        require_finite_float(audit_sample_rate, "audit_sample_rate", min_value=0.0, max_value=1.0)
        require_finite_float(exploration_beta, "exploration_beta", min_value=0.0)
        require_int_not_bool(ensemble_size, "ensemble_size", min_value=1, max_value=16)
        require_finite_float(ood_distance_threshold, "ood_distance_threshold", min_value=0.1)
        require_finite_float(conformal_alpha, "conformal_alpha", min_value=0.01, max_value=0.5)
        require_int_not_bool(warmup_observations, "warmup_observations", min_value=1, max_value=100)
        require_int_not_bool(max_residual_window, "max_residual_window", min_value=8, max_value=4096)
        require_finite_float(min_noise_var, "min_noise_var", min_value=1e-8)
        require_finite_float(max_noise_var, "max_noise_var", min_value=min_noise_var)
        if acquisition_mode not in {"adaptive", "ucb", "ei", "ei_per_second", "value_per_second"}:
            raise ValueError(f"Unsupported acquisition_mode: {acquisition_mode!r}")

        self.ridge_lambda = float(ridge_lambda)
        self.noise_var = float(noise_var)
        self.uncertainty_force_threshold = float(uncertainty_force_threshold)
        self.audit_sample_rate = float(audit_sample_rate)
        self.exploration_beta = float(exploration_beta)
        self.ensemble_size = int(ensemble_size)
        self.ood_distance_threshold = float(ood_distance_threshold)
        self.conformal_alpha = float(conformal_alpha)
        self.acquisition_mode = str(acquisition_mode)
        self.warmup_observations = int(warmup_observations)
        self.min_noise_var = float(min_noise_var)
        self.max_noise_var = float(max_noise_var)
        self.model_version = _WORLD_MODEL_VERSION

        d = _WORLD_MODEL_FEATURE_DIM
        self._precisions: list[np.ndarray] = []
        self._rhs_scores: list[np.ndarray] = []
        for m in range(self.ensemble_size):
            # Member 0 uses exact isotropic ridge prior; extra members use mildly perturbed priors.
            if m == 0:
                prior_diag = np.full(d, self.ridge_lambda, dtype=np.float64)
            else:
                digest = hashlib.sha256(f"wm_member:{m}".encode("utf-8")).digest()
                scales = np.array(
                    [0.75 + 0.5 * (digest[i % len(digest)] / 255.0) for i in range(d)],
                    dtype=np.float64,
                )
                prior_diag = self.ridge_lambda * scales
            self._precisions.append(np.diag(prior_diag))
            self._rhs_scores.append(np.zeros(d, dtype=np.float64))

        self._precision = self._precisions[0]
        self._rhs_score = self._rhs_scores[0]
        self._rhs_cost = np.zeros(d, dtype=np.float64)
        self._n_obs = 0
        self._feature_cache: dict[tuple[str, str], np.ndarray] = {}
        self._train_families: set[str] = set()
        self._holdout_families: set[str] = set()
        self._observed_scores: deque[float] = deque(maxlen=max_residual_window)

        # Online Welford feature statistics for Mahalanobis / standardized OOD guard.
        self._phi_mean = np.zeros(d, dtype=np.float64)
        self._phi_m2 = np.zeros((d, d), dtype=np.float64)

        # Prequential residual calibration state.
        self._abs_residuals: deque[float] = deque(maxlen=max_residual_window)
        self._norm_residuals: deque[float] = deque(maxlen=max_residual_window)
        self._ema_sq_error: float = self.noise_var

        # Explicit guardrail & compute-savings telemetry.
        self._executed_count = 0
        self._pruned_count = 0
        self._deferred_count = 0
        self._budget_capped_count = 0
        self._audit_evaluated_count = 0
        self._false_prune_checks = 0
        self._false_prune_count = 0
        self._missed_frontier_regret_sum = 0.0
        self._max_missed_frontier_regret = 0.0
        self._audit_observations = 0
        self._ood_flagged_count = 0

    def register_holdout_family(self, family_id: str) -> None:
        require_non_empty_str(family_id, "family_id")
        self._holdout_families.add(family_id)

    def register_features(
        self,
        candidate_hash: str,
        task_fingerprint: str,
        features: np.ndarray,
    ) -> None:
        arr = np.asarray(features, dtype=np.float64)
        if arr.shape != (_WORLD_MODEL_FEATURE_DIM,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"Expected finite ({_WORLD_MODEL_FEATURE_DIM},) feature vector")
        self._feature_cache[(candidate_hash, task_fingerprint)] = arr.copy()

    def _effective_noise_var(self) -> float:
        if len(self._abs_residuals) < self.warmup_observations:
            return self.noise_var
        blended = 0.4 * self.noise_var + 0.6 * self._ema_sq_error
        return max(self.min_noise_var, min(self.max_noise_var, blended))

    def _current_calibration_scale(self) -> float:
        if len(self._norm_residuals) < max(4, self.warmup_observations):
            return 1.0
        q = _quantile_sorted(self._norm_residuals, 1.0 - self.conformal_alpha)
        return max(0.65, min(2.5, 0.5 + 0.5 * q))

    def _posterior(self) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        eff_var = self._effective_noise_var()
        cov = eff_var * np.linalg.inv(self._precisions[0])
        w_scores = [np.linalg.solve(p, r) for p, r in zip(self._precisions, self._rhs_scores)]
        w_cost = np.linalg.solve(self._precisions[0], self._rhs_cost)
        return w_scores, w_cost, cov

    def compute_ood_distance(self, features: np.ndarray) -> tuple[bool, float]:
        phi = np.asarray(features, dtype=np.float64)
        if phi.shape != (_WORLD_MODEL_FEATURE_DIM,) or not np.all(np.isfinite(phi)):
            raise ValueError(f"Expected finite ({_WORLD_MODEL_FEATURE_DIM},) feature vector")
        if self._n_obs < 2:
            norm = float(np.linalg.norm(phi)) / math.sqrt(float(_WORLD_MODEL_FEATURE_DIM))
            return True, round(norm, 6)
        d = float(_WORLD_MODEL_FEATURE_DIM)
        denom = float(max(1, self._n_obs - 1))
        sample_cov = self._phi_m2 / denom
        reg_cov = sample_cov + 0.02 * np.eye(_WORLD_MODEL_FEATURE_DIM, dtype=np.float64)
        delta = phi - self._phi_mean
        try:
            quad = float(delta @ np.linalg.solve(reg_cov, delta))
        except np.linalg.LinAlgError:
            quad = float(np.sum(delta * delta)) / 0.02
        d_mahal = math.sqrt(max(0.0, quad) / d)
        diag_var = np.maximum(0.02, np.diag(sample_cov))
        z_vec = np.abs(delta) / np.sqrt(diag_var)
        d_z = math.sqrt(float(np.mean(z_vec * z_vec)))
        d_max_z = float(np.max(z_vec))
        dist = max(d_mahal, 0.75 * d_z, 0.65 * d_max_z)
        return dist > self.ood_distance_threshold, round(dist, 6)

    def _raw_predict(self, phi: np.ndarray) -> tuple[float, float, float, float, float]:
        w_scores, w_cost, cov = self._posterior()
        eff_var = self._effective_noise_var()
        member_preds = [float(np.dot(w, phi)) for w in w_scores]
        pred_score = 0.5 * member_preds[0] + 0.5 * (sum(member_preds) / len(member_preds))
        ens_var = float(np.var(member_preds)) if len(member_preds) > 1 else 0.0
        pred_cost = max(0.001, float(np.dot(w_cost, phi)) if self._n_obs > 0 else 0.05)
        epistemic_var = max(0.0, float(phi @ cov @ phi)) + ens_var
        raw_std = math.sqrt(max(1e-12, eff_var + epistemic_var))
        return pred_score, pred_cost, raw_std, epistemic_var, math.sqrt(max(0.0, ens_var))

    def predict(self, candidate_hash: str, task_fingerprint: str) -> WorldModelPrediction:
        phi = self._feature_cache.get((candidate_hash, task_fingerprint))
        if phi is None:
            return WorldModelPrediction(
                predicted_score=0.0,
                predicted_cost_s=0.05,
                uncertainty_std=1.0,
                predicted_info_gain=0.5,
                model_version=self.model_version,
            )
        return self.predict_from_features(phi)

    def predict_detailed(self, candidate_hash: str, task_fingerprint: str) -> CalibratedPrediction:
        phi = self._feature_cache.get((candidate_hash, task_fingerprint))
        if phi is None:
            pred = WorldModelPrediction(
                predicted_score=0.0,
                predicted_cost_s=0.05,
                uncertainty_std=1.0,
                predicted_info_gain=0.5,
                model_version=self.model_version,
            )
            return CalibratedPrediction(
                prediction=pred,
                is_ood=True,
                ood_distance=float(self.ood_distance_threshold + 1.0),
                calibration_scale=1.0,
                ensemble_std=0.0,
                expected_improvement=expected_improvement(0.0, 1.0, 0.0),
                ucb_score=self.exploration_beta,
                value_per_second=self.exploration_beta / 0.05,
            )
        return self.predict_detailed_from_features(phi)

    def predict_detailed_from_features(self, features: np.ndarray) -> CalibratedPrediction:
        phi = np.asarray(features, dtype=np.float64)
        if phi.shape != (_WORLD_MODEL_FEATURE_DIM,) or not np.all(np.isfinite(phi)):
            raise ValueError(f"Expected finite ({_WORLD_MODEL_FEATURE_DIM},) feature vector")
        pred_score, pred_cost, raw_std, epistemic_var, ens_std = self._raw_predict(phi)
        eff_var = self._effective_noise_var()
        cal_scale = self._current_calibration_scale()
        calibrated_std = raw_std * cal_scale
        is_ood, ood_dist = self.compute_ood_distance(phi)
        if is_ood:
            ood_floor = max(
                self.uncertainty_force_threshold + 0.05,
                0.15 * (ood_dist / max(0.5, self.ood_distance_threshold)),
            )
            final_std = max(calibrated_std, ood_floor)
        else:
            final_std = calibrated_std

        info_gain = 0.5 * math.log1p(epistemic_var / max(1e-9, eff_var))
        if is_ood:
            info_gain = max(info_gain, 0.25)

        best_y = max(self._observed_scores) if self._observed_scores else 0.0
        ei = expected_improvement(pred_score, final_std, best_y, xi=0.005)
        ucb = pred_score + self.exploration_beta * final_std
        vps = (max(0.0, ucb) + ei) / max(1e-3, pred_cost)
        pred = WorldModelPrediction(
            predicted_score=pred_score,
            predicted_cost_s=pred_cost,
            uncertainty_std=final_std,
            predicted_info_gain=max(0.0, info_gain),
            model_version=self.model_version,
        )
        return CalibratedPrediction(
            prediction=pred,
            is_ood=is_ood,
            ood_distance=ood_dist,
            calibration_scale=round(cal_scale, 6),
            ensemble_std=round(ens_std, 6),
            expected_improvement=round(ei, 6),
            ucb_score=round(ucb, 6),
            value_per_second=round(vps, 6),
        )

    def predict_from_features(self, features: np.ndarray) -> WorldModelPrediction:
        return self.predict_detailed_from_features(features).prediction

    def _compute_acquisition(self, det: CalibratedPrediction) -> float:
        pred = det.prediction
        if self.acquisition_mode == "ucb":
            return det.ucb_score
        if self.acquisition_mode == "ei":
            return det.expected_improvement
        if self.acquisition_mode in ("ei_per_second", "value_per_second"):
            return (det.expected_improvement / max(1e-3, pred.predicted_cost_s)) + 1e-4 * det.ucb_score
        return 0.55 * det.ucb_score + 0.35 * det.expected_improvement + 0.10 * math.tanh(det.value_per_second / 20.0)

    def observe(
        self,
        *,
        program: AlgIRProgram,
        task: OptimizationTaskSpec,
        score: float,
        cost_s: float,
    ) -> None:
        """Online Bayesian + conformal residual update restricted strictly to training splits."""
        if task.split_role in _FORBIDDEN_WORLD_MODEL_SPLITS:
            raise DataLeakageError(
                f"World Model refused fitting on forbidden split {task.split_role.value} "
                f"(task={task.task_id}, family={task.generator_family})"
            )
        if task.generator_family in self._holdout_families:
            raise DataLeakageError(
                f"World Model refused fitting on registered holdout family {task.generator_family!r}"
            )
        require_finite_float(score, "score")
        require_finite_float(cost_s, "cost_s", min_value=0.0)
        phi = extract_discovery_features(program, task)
        self._feature_cache[(program.structural_hash(), task.task_fingerprint_sha256())] = phi

        # Prequential residual check BEFORE updating weights.
        if self._n_obs >= 2:
            mu_pre, _, raw_std_pre, _, _ = self._raw_predict(phi)
            abs_err = abs(float(score) - mu_pre)
            self._abs_residuals.append(abs_err)
            self._norm_residuals.append(abs_err / max(1e-4, raw_std_pre))
            self._ema_sq_error = 0.8 * self._ema_sq_error + 0.2 * min(abs_err * abs_err, 4.0)

        outer = np.outer(phi, phi)
        for m in range(self.ensemble_size):
            if m == 0:
                w = 1.0
            else:
                digest = hashlib.sha256(f"boot:{self._n_obs}:{m}".encode("utf-8")).digest()
                w = 0.5 + 0.5 * (digest[0] % 3)  # {0.5, 1.0, 1.5}
            self._precisions[m] = self._precisions[m] + w * outer
            self._rhs_scores[m] = self._rhs_scores[m] + (w * float(score)) * phi
        self._precision = self._precisions[0]
        self._rhs_score = self._rhs_scores[0]
        self._rhs_cost = self._rhs_cost + float(cost_s) * phi

        # Welford online mean & scatter update.
        self._n_obs += 1
        delta = phi - self._phi_mean
        self._phi_mean = self._phi_mean + delta / float(self._n_obs)
        delta2 = phi - self._phi_mean
        self._phi_m2 = self._phi_m2 + np.outer(delta, delta2)

        self._observed_scores.append(float(score))
        self._train_families.add(task.generator_family)

    def rank_candidates(
        self,
        candidates: Sequence[tuple[str, AlgIRProgram, bool]],
        task: OptimizationTaskSpec,
        *,
        top_k_prioritize: int = 2,
        seed: int = 0,
    ) -> list[RankedCandidate]:
        """Advisory ranking ONLY with calibrated uncertainty, OOD guard & regret auditing."""
        if not candidates:
            return []
        task_fp = task.task_fingerprint_sha256()
        scored: list[tuple[float, str, AlgIRProgram, bool, CalibratedPrediction]] = []
        for prop_id, prog, is_promotion in candidates:
            cand_hash = prog.structural_hash()
            phi = extract_discovery_features(prog, task)
            self.register_features(cand_hash, task_fp, phi)
            det = self.predict_detailed_from_features(phi)
            acq = self._compute_acquisition(det)
            scored.append((acq, prop_id, prog, is_promotion, det))

        scored.sort(key=lambda item: (-item[0], item[1]))
        ranked: list[RankedCandidate] = []
        prioritized_non_forced = 0
        for acq, prop_id, prog, is_promotion, det in scored:
            cand_hash = prog.structural_hash()
            pred = det.prediction
            if det.is_ood:
                self._ood_flagged_count += 1
            if is_promotion:
                decision, reason = "EVALUATE_FORCED_PROMOTION", "promotion_requires_real_eval"
                self._executed_count += 1
            elif self._n_obs < self.warmup_observations:
                decision, reason = "EVALUATE_FORCED_UNCERTAINTY", "warmup_observations_below_threshold"
                self._executed_count += 1
            elif det.is_ood:
                decision, reason = "EVALUATE_FORCED_UNCERTAINTY", "ood_feature_distance_guard"
                self._executed_count += 1
            elif pred.uncertainty_std >= self.uncertainty_force_threshold:
                decision, reason = "EVALUATE_FORCED_UNCERTAINTY", "epistemic_uncertainty_above_threshold"
                self._executed_count += 1
            elif prioritized_non_forced < top_k_prioritize:
                decision, reason = "PRIORITIZE", None
                prioritized_non_forced += 1
                self._executed_count += 1
            else:
                digest = hashlib.sha256(f"{seed}:{cand_hash}:{task_fp}".encode("utf-8")).digest()
                u = int.from_bytes(digest[:4], "big") / float(2**32)
                if u < self.audit_sample_rate:
                    decision, reason = "EVALUATE_AUDIT_SAMPLE", "audit_sample_for_regret_bound"
                    self._audit_evaluated_count += 1
                    self._executed_count += 1
                else:
                    decision, reason = "DEFER_ADVISORY", None
                    self._deferred_count += 1
                    self._pruned_count += 1
            ranked.append(
                RankedCandidate(
                    proposal_id=prop_id,
                    candidate_hash=cand_hash,
                    program_name=prog.name,
                    prediction=pred,
                    acquisition_score=round(acq, 6),
                    decision=decision,
                    forced_eval_reason=reason,
                    is_ood=det.is_ood,
                    ood_distance=det.ood_distance,
                    value_per_second=det.value_per_second,
                )
            )
        return ranked

    def record_budget_skip(self, count: int = 1) -> None:
        """Adjust executed_count when outer orchestrator caps execution via `max_evals`."""
        n = require_int_not_bool(count, "count", min_value=0)
        self._executed_count = max(0, self._executed_count - n)
        self._budget_capped_count += n

    def record_audit_outcome(self, *, audited_score: float, best_prioritized_score: float) -> None:
        """Track empirical false-prune rate & missed-frontier regret from real audit evaluations."""
        require_finite_float(audited_score, "audited_score")
        require_finite_float(best_prioritized_score, "best_prioritized_score")
        self._audit_observations += 1
        self._false_prune_checks += 1
        regret = max(0.0, audited_score - best_prioritized_score)
        if regret > 1e-9:
            self._false_prune_count += 1
            self._missed_frontier_regret_sum += regret
            self._max_missed_frontier_regret = max(self._max_missed_frontier_regret, regret)

    def telemetry(self) -> dict[str, Any]:
        fpr = None if self._audit_observations == 0 else round(self._false_prune_count / self._audit_observations, 6)
        mean_regret = (
            None
            if self._audit_observations == 0
            else round(self._missed_frontier_regret_sum / self._audit_observations, 6)
        )
        mean_abs_res = (
            None
            if not self._abs_residuals
            else round(sum(self._abs_residuals) / len(self._abs_residuals), 6)
        )
        total_decisions = self._pruned_count + self._executed_count
        savings_ratio = 0.0 if total_decisions == 0 else round(self._pruned_count / total_decisions, 6)
        return {
            "model_version": self.model_version,
            "n_train_observations": self._n_obs,
            "train_families": sorted(self._train_families),
            "holdout_families_blocked": sorted(self._holdout_families),
            "advisory_only": True,
            "can_certify": False,
            "can_promote": False,
            "executed_count": self._executed_count,
            "pruned_count": self._pruned_count,
            "deferred_count": self._deferred_count,
            "budget_capped_count": self._budget_capped_count,
            "compute_savings_ratio": savings_ratio,
            "audit_evaluated_count": self._audit_evaluated_count,
            "audit_observations": self._audit_observations,
            "false_prune_checks": self._false_prune_checks,
            "false_prune_count": self._false_prune_count,
            "false_prune_rate": fpr,
            "regret_sum": round(self._missed_frontier_regret_sum, 6),
            "mean_missed_frontier_regret": mean_regret,
            "max_missed_frontier_regret": round(self._max_missed_frontier_regret, 6),
            "calibration_scale": round(self._current_calibration_scale(), 6),
            "effective_noise_var": round(self._effective_noise_var(), 6),
            "mean_abs_residual": mean_abs_res,
            "ood_flagged_count": self._ood_flagged_count,
            "ensemble_size": self.ensemble_size,
            "acquisition_mode": self.acquisition_mode,
            "zero_frontier_loss_claimed": False,
        }


EmpiricalDiscoveryWorldModel = CalibratedDiscoveryWorldModel


class DiscoveryPolicyValueModel:
    """Budget-aware `PolicyValueContract` implementation backed by `CalibratedDiscoveryWorldModel`."""

    advisory_only: bool = True
    can_certify: bool = False
    can_promote: bool = False

    def __init__(
        self,
        world_model: CalibratedDiscoveryWorldModel | None = None,
        *,
        min_budget_remaining_s: float = 0.005,
        exploration_weight: float = 0.5,
    ) -> None:
        require_finite_float(min_budget_remaining_s, "min_budget_remaining_s", min_value=0.0)
        require_finite_float(exploration_weight, "exploration_weight", min_value=0.0)
        self.world_model = world_model or CalibratedDiscoveryWorldModel()
        self.min_budget_remaining_s = float(min_budget_remaining_s)
        self.exploration_weight = float(exploration_weight)
        self._action_value_ema: dict[str, float] = {}
        self._action_counts: dict[str, int] = {}

    def observe_outcome(self, action_id: str, reward: float) -> None:
        require_non_empty_str(action_id, "action_id")
        require_finite_float(reward, "reward")
        n = self._action_counts.get(action_id, 0) + 1
        self._action_counts[action_id] = n
        prev = self._action_value_ema.get(action_id, 0.0)
        alpha = max(0.1, 1.0 / float(n))
        self._action_value_ema[action_id] = (1.0 - alpha) * prev + alpha * float(reward)

    def evaluate(self, state_summary: Mapping[str, Any], candidates: Sequence[str]) -> list[PolicyValueEstimate]:
        if not candidates:
            return []
        task_fp = str(state_summary.get("task_fingerprint", "default_task"))
        raw_rem = state_summary.get("remaining_budget_s", float("inf"))
        if isinstance(raw_rem, bool):
            raise ContractValidationError("remaining_budget_s must not be bool")
        remaining_s = float("inf") if raw_rem == float("inf") else require_finite_float(raw_rem, "remaining_budget_s", min_value=0.0)
        budget_exhausted = bool(state_summary.get("budget_exhausted", False))
        feat_map = state_summary.get("candidate_features")
        prior_map = state_summary.get("candidate_priors")
        best_score = require_finite_float(state_summary.get("best_score", 0.0), "best_score")

        raw_logits: list[float] = []
        details: list[tuple[str, CalibratedPrediction, bool, float]] = []
        for cand_id in candidates:
            if isinstance(feat_map, Mapping) and cand_id in feat_map:
                det = self.world_model.predict_detailed_from_features(np.asarray(feat_map[cand_id], dtype=np.float64))
            else:
                det = self.world_model.predict_detailed(cand_id, task_fp)
            pred = det.prediction
            allowed = (
                (not budget_exhausted)
                and (remaining_s >= self.min_budget_remaining_s)
                and (pred.predicted_cost_s <= remaining_s or math.isinf(remaining_s))
            )
            ema_bonus = self._action_value_ema.get(cand_id, 0.0)
            # Reuse the same EI for both policy_prior and value_estimate (G-15).
            ei = expected_improvement(pred.predicted_score, pred.uncertainty_std, best_score, xi=0.005)
            val_est = pred.predicted_score + self.exploration_weight * ei + 0.25 * ema_bonus
            logit = val_est / max(0.05, pred.predicted_cost_s if pred.predicted_cost_s < 1.0 else math.sqrt(pred.predicted_cost_s))
            if isinstance(prior_map, Mapping) and cand_id in prior_map:
                p_val = require_finite_float(prior_map[cand_id], f"candidate_priors[{cand_id}]")
                logit += math.log(max(1e-6, p_val))
            if not math.isfinite(logit):
                raise ContractValidationError(f"Non-finite policy logit for candidate {cand_id!r}: {logit!r}")
            raw_logits.append(max(-20.0, min(20.0, logit)))
            details.append((cand_id, det, allowed, val_est))

        max_l = max(raw_logits)
        exps = [math.exp(l - max_l) for l in raw_logits]
        denom = max(1e-12, sum(exps))
        estimates: list[PolicyValueEstimate] = []
        for (cand_id, det, allowed, val_est), e in zip(details, exps, strict=True):
            pred = det.prediction
            estimates.append(
                PolicyValueEstimate(
                    action_id=str(cand_id),
                    policy_prior=round(e / denom, 6),
                    value_estimate=round(val_est, 6),
                    epistemic_uncertainty=round(pred.uncertainty_std, 6),
                    hard_budget_allowed=allowed,
                )
            )
        return estimates
