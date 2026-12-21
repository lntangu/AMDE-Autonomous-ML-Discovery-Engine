"""Unified AIM ULTRA closed-loop discovery orchestrator & core subsystems.

Integrates previously disconnected M0–M1.1 foundations and interface-only contracts
into one real, reproducible, fail-closed vertical slice:

  Objective
    -> StrategicReasonerContract (optional, default NoOpStrategicAdapter, ZERO authority)
    -> ValidatedChallengerEnv (disjoint TRAIN vs OOD_GENERATOR_HOLDOUT tasks, verified solvable)
    -> TypedDseEngine (AlgIR candidates + strict validate_dse_change gating)
    -> EmpiricalDiscoveryWorldModel (Bayesian/ridge surrogate; advisory ranking ONLY;
       forced eval for high uncertainty, promotion candidates & audit sample; holdout-isolated)
    -> Controlled Execution (single canonical ResourceControllerV2 +
     isolated subprocess worker + fail-closed ContentAddressedCache)
    -> IndependentVerificationAuthority (scalar ref + differential + determinism +
       property + metamorphic + replay)
    -> All-Outcome Persistence (single canonical WalEventLedger [synchronous=FULL] +
       ArtifactStore + FailureAtlas [all negative/failed/skipped outcomes] +
       ContinualKnowledgeStore [verified-only, holdout-isolated])
    -> Optional ControlledSelfEvolutionController (bounded config promotion & rollback)

Explicit limitations (never hidden):
- EmpiricalDiscoveryWorldModel is a compact ridge/Bayesian linear surrogate over static
  AlgIR + task features; it is advisory-only and NEVER guarantees zero frontier loss
  from a finite audit sample.
- Bare Windows hosts provide SOFTWARE_SELF_CAP_ONLY resource reporting, not Linux
  cgroup v2 hard memory enforcement.
- External LLM / dual-T4 model weights are not embedded here; StrategicReasonerContract
  remains pluggable with NoOpStrategicAdapter as the reproducible offline default.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from amde.research.hypotheses import HypothesisRegistry

from .cas_cache import (
    CacheKey,
    CacheStatus,
    ContentAddressedCache,
    ExecutionMode,
    bind_execution_mode,
)
from .contracts import (
    AuthorityRole,
    CanonicalRecord,
    DataLeakageError,
    DseChangeType,
    EvidencePointer,
    ResourceBudget,
    SCHEMA_VERSION,
    SplitRole,
    VerificationDecision,
    VerificationPolicy,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
    sha256_bytes,
    sha256_canonical,
    utc_now_iso,
)
from .data import (
    OptimizationTaskSpec,
    _build_probe_fingerprint,
    _quad_grad,
    _quad_loss,
    fingerprint_generator,
)
from .evidence import AppendOnlyEventLedger, ArtifactStore
from .failure_atlas import FailureAtlas, FailureCategory, FailureRecord
from .interfaces import (
    CapabilityGapCertificate,
    ChallengerTaskSpec,
    ControlledSelfEvolutionController,
    DseChangeProposal,
    NoOpStrategicAdapter,
    SelfEvolutionDecision,
    SelfEvolutionProposal,
    StrategicReasonerContract,
    WorldModelPrediction,
    validate_dse_change,
)
from .ir import (
    AlgIRNode,
    AlgIRProgram,
    IR_VERSION,
    OPERATOR_CONTRACT_VERSION,
    canonicalize_program,
    const_node,
    make_adam_like_program,
    make_momentum_program,
    make_sgd_program,
    make_sign_momentum_program,
    negotiate_backend,
    op_node,
    operator_registry_digest,
    rollout_program,
    validate_program,
    var_node,
)
from .isolation import run_isolated_candidate_worker
from .ledger_wal import WalEventLedger
from .memory import ContinualKnowledgeStore, KnowledgeEntry
from .resource_v2 import ResourceControllerV2, ResourceProfile, profile_dev_workstation
from .verification import IndependentVerificationAuthority

_FORBIDDEN_WORLD_MODEL_SPLITS: frozenset[SplitRole] = frozenset(
    {SplitRole.SEALED_HOLDOUT, SplitRole.OOD_GENERATOR_HOLDOUT, SplitRole.VALIDATION}
)
_WORLD_MODEL_VERSION = "empirical_bayes_ridge_v1"
_WORLD_MODEL_FEATURE_DIM = 14
_PROTOCOL_VERSION = "unified_slice_v1"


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
    cond = max(1.0, float(task.params.get("cond", 1.0)))
    shift_scale = float(task.params.get("shift_scale", 0.5))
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
            min(3.0, shift_scale) / 3.0,
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# 2. World Model (WM-001) — Bayesian Ridge, Advisory Ranking ONLY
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


class EmpiricalDiscoveryWorldModel:
    """Online Bayesian linear ridge surrogate implementing `DiscoveryWorldModelContract`.

    Hard guardrails:
    1. Rejects non-training splits (`VALIDATION`, `SEALED_HOLDOUT`, `OOD_GENERATOR_HOLDOUT`)
       during fitting to prevent holdout leakage.
    2. Epistemic uncertainty grows naturally on out-of-distribution features via
       predictive variance `sigma^2 * (1 + phi^T Sigma phi)`.
    3. Advisory ranking only: high-uncertainty, promotion-eligible, and audit-sample
       candidates are ALWAYS sent to real evaluation.
    4. Tracks observed false-prune rate and missed-frontier regret explicitly.
    """

    def __init__(
        self,
        *,
        ridge_lambda: float = 1.0,
        noise_var: float = 0.04,
        uncertainty_force_threshold: float = 0.35,
        audit_sample_rate: float = 0.20,
        exploration_beta: float = 0.5,
    ) -> None:
        require_finite_float(ridge_lambda, "ridge_lambda", min_value=1e-6)
        require_finite_float(noise_var, "noise_var", min_value=1e-6)
        require_finite_float(uncertainty_force_threshold, "uncertainty_force_threshold", min_value=0.0)
        require_finite_float(audit_sample_rate, "audit_sample_rate", min_value=0.0, max_value=1.0)
        require_finite_float(exploration_beta, "exploration_beta", min_value=0.0)

        self.ridge_lambda = float(ridge_lambda)
        self.noise_var = float(noise_var)
        self.uncertainty_force_threshold = float(uncertainty_force_threshold)
        self.audit_sample_rate = float(audit_sample_rate)
        self.exploration_beta = float(exploration_beta)
        self.model_version = _WORLD_MODEL_VERSION

        d = _WORLD_MODEL_FEATURE_DIM
        self._precision = self.ridge_lambda * np.eye(d, dtype=np.float64)
        self._rhs_score = np.zeros(d, dtype=np.float64)
        self._rhs_cost = np.zeros(d, dtype=np.float64)
        self._n_obs = 0
        self._feature_cache: dict[tuple[str, str], np.ndarray] = {}
        self._train_families: set[str] = set()
        self._holdout_families: set[str] = set()

        # Explicit guardrail telemetry (never claims zero frontier loss from finite audit).
        self._deferred_count = 0
        self._audit_evaluated_count = 0
        self._false_prune_count = 0
        self._missed_frontier_regret_sum = 0.0
        self._max_missed_frontier_regret = 0.0
        self._audit_observations = 0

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

    def _posterior(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cov = self.noise_var * np.linalg.inv(self._precision)
        w_score = np.linalg.solve(self._precision, self._rhs_score)
        w_cost = np.linalg.solve(self._precision, self._rhs_cost)
        return w_score, w_cost, cov

    def predict(self, candidate_hash: str, task_fingerprint: str) -> WorldModelPrediction:
        phi = self._feature_cache.get((candidate_hash, task_fingerprint))
        if phi is None:
            # Unknown pair gets high epistemic uncertainty so it forces real evaluation.
            return WorldModelPrediction(
                predicted_score=0.0,
                predicted_cost_s=0.05,
                uncertainty_std=1.0,
                predicted_info_gain=0.5,
                model_version=self.model_version,
            )
        return self.predict_from_features(phi)

    def predict_from_features(self, features: np.ndarray) -> WorldModelPrediction:
        phi = np.asarray(features, dtype=np.float64)
        if phi.shape != (_WORLD_MODEL_FEATURE_DIM,) or not np.all(np.isfinite(phi)):
            raise ValueError(f"Expected finite ({_WORLD_MODEL_FEATURE_DIM},) feature vector")
        w_score, w_cost, cov = self._posterior()
        pred_score = float(np.dot(w_score, phi))
        pred_cost = max(0.001, float(np.dot(w_cost, phi)) if self._n_obs > 0 else 0.05)
        epistemic_var = max(0.0, float(phi @ cov @ phi))
        pred_std = math.sqrt(self.noise_var + epistemic_var)
        info_gain = 0.5 * math.log1p(epistemic_var / self.noise_var)
        return WorldModelPrediction(
            predicted_score=pred_score,
            predicted_cost_s=pred_cost,
            uncertainty_std=pred_std,
            predicted_info_gain=max(0.0, info_gain),
            model_version=self.model_version,
        )

    def observe(
        self,
        *,
        program: AlgIRProgram,
        task: OptimizationTaskSpec,
        score: float,
        cost_s: float,
    ) -> None:
        """Online Bayesian update strictly restricted to verified training-split outcomes."""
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
        self._precision = self._precision + np.outer(phi, phi)
        self._rhs_score = self._rhs_score + score * phi
        self._rhs_cost = self._rhs_cost + cost_s * phi
        self._n_obs += 1
        self._train_families.add(task.generator_family)

    def rank_candidates(
        self,
        candidates: Sequence[tuple[str, AlgIRProgram, bool]],
        task: OptimizationTaskSpec,
        *,
        top_k_prioritize: int = 2,
        seed: int = 0,
    ) -> list[RankedCandidate]:
        """Advisory ranking ONLY with explicit forced-evaluation guardrails."""
        if not candidates:
            return []
        task_fp = task.task_fingerprint_sha256()
        scored: list[tuple[float, str, AlgIRProgram, bool, WorldModelPrediction]] = []
        for prop_id, prog, is_promotion in candidates:
            cand_hash = prog.structural_hash()
            phi = extract_discovery_features(prog, task)
            self.register_features(cand_hash, task_fp, phi)
            pred = self.predict_from_features(phi)
            acq = pred.predicted_score + self.exploration_beta * pred.uncertainty_std
            scored.append((acq, prop_id, prog, is_promotion, pred))

        scored.sort(key=lambda item: (-item[0], item[1]))
        ranked: list[RankedCandidate] = []
        for idx, (acq, prop_id, prog, is_promotion, pred) in enumerate(scored):
            cand_hash = prog.structural_hash()
            if is_promotion:
                decision, reason = "EVALUATE_FORCED_PROMOTION", "promotion_requires_real_eval"
            elif pred.uncertainty_std >= self.uncertainty_force_threshold or self._n_obs < 3:
                decision, reason = "EVALUATE_FORCED_UNCERTAINTY", "epistemic_uncertainty_above_threshold"
            elif idx < top_k_prioritize:
                decision, reason = "PRIORITIZE", None
            else:
                # Deterministic per-(seed, candidate, task) audit coin flip for regret monitoring.
                digest = hashlib.sha256(f"{seed}:{cand_hash}:{task_fp}".encode("utf-8")).digest()
                u = int.from_bytes(digest[:4], "big") / float(2**32)
                if u < self.audit_sample_rate:
                    decision, reason = "EVALUATE_AUDIT_SAMPLE", "audit_sample_for_regret_bound"
                    self._audit_evaluated_count += 1
                else:
                    decision, reason = "DEFER_ADVISORY", None
                    self._deferred_count += 1
            ranked.append(
                RankedCandidate(
                    proposal_id=prop_id,
                    candidate_hash=cand_hash,
                    program_name=prog.name,
                    prediction=pred,
                    acquisition_score=round(acq, 6),
                    decision=decision,
                    forced_eval_reason=reason,
                )
            )
        return ranked

    def record_audit_outcome(self, *, audited_score: float, best_prioritized_score: float) -> None:
        """Track empirical false-prune rate & missed-frontier regret from real audit evaluations."""
        require_finite_float(audited_score, "audited_score")
        require_finite_float(best_prioritized_score, "best_prioritized_score")
        self._audit_observations += 1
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
        return {
            "model_version": self.model_version,
            "n_train_observations": self._n_obs,
            "train_families": sorted(self._train_families),
            "holdout_families_blocked": sorted(self._holdout_families),
            "advisory_only": True,
            "deferred_count": self._deferred_count,
            "audit_evaluated_count": self._audit_evaluated_count,
            "audit_observations": self._audit_observations,
            "false_prune_count": self._false_prune_count,
            "false_prune_rate": fpr,
            "mean_missed_frontier_regret": mean_regret,
            "max_missed_frontier_regret": round(self._max_missed_frontier_regret, 6),
            "zero_frontier_loss_claimed": False,
        }


# ---------------------------------------------------------------------------
# 3. Challenger Environment (CHAL-001) — Validated, Diverse, Split-Isolated
# ---------------------------------------------------------------------------


_TRAIN_FAMILY_SPECS: tuple[tuple[str, int, float, float], ...] = (
    ("quad_well_cond", 6, 4.0, 0.5),
    ("quad_ill_cond", 8, 25.0, 0.8),
    ("quad_shifted", 6, 12.0, 1.8),
)
_OOD_HOLDOUT_FAMILY_SPECS: tuple[tuple[str, int, float, float], ...] = (
    ("quad_anisotropic_ood", 10, 64.0, 1.2),
    ("quad_high_dim_ood", 16, 40.0, 2.2),
)


class ValidatedChallengerEnv:
    """Implements `ChallengerEnvironmentContract` with solvability checks & split isolation."""

    def __init__(self) -> None:
        self._train_families: set[str] = {s[0] for s in _TRAIN_FAMILY_SPECS}
        self._holdout_families: set[str] = {s[0] for s in _OOD_HOLDOUT_FAMILY_SPECS}
        self._emitted_history: list[str] = []

    @property
    def train_families(self) -> frozenset[str]:
        return frozenset(self._train_families)

    @property
    def holdout_families(self) -> frozenset[str]:
        return frozenset(self._holdout_families)

    def _build_quad_task(
        self,
        *,
        task_id: str,
        family: str,
        split_role: SplitRole,
        dim: int,
        cond: float,
        shift_scale: float,
        seed: int,
    ) -> OptimizationTaskSpec:
        rng = np.random.default_rng(seed)
        weights = np.geomspace(1.0, cond, dim)
        target = rng.normal(0.0, shift_scale, size=dim)
        x0 = rng.normal(1.5, 0.5, size=dim)
        params = {"dim": dim, "cond": cond, "shift_scale": shift_scale}
        gfp = fingerprint_generator(_quad_loss, family_id=family, seed=seed, params=params)
        lf = lambda x, w=weights, t=target: _quad_loss(x, w, t)
        gf = lambda x, w=weights, t=target: _quad_grad(x, w, t)
        pfp = _build_probe_fingerprint(task_id, family, split_role, x0, lf, gf, seed, gfp)
        return OptimizationTaskSpec(task_id, family, split_role, x0, lf, gf, seed, params, gfp, pfp, 0.0)

    def verify_solvable_by_reference(self, task: OptimizationTaskSpec, *, steps: int = 12, lr: float = 0.02) -> bool:
        """Independently check task solvability via reference momentum rollout."""
        try:
            ref = rollout_program(
                make_momentum_program(beta=0.5),
                task.x0,
                task.grad_fn,
                task.loss_fn,
                steps=steps,
                lr=lr,
            )
            return math.isfinite(ref["final_loss"]) and ref["final_loss"] < ref["initial_loss"] * 0.99
        except Exception:
            return False

    def propose_task_family(self, frontier_summary: Mapping[str, Any], *, seed: int) -> ChallengerTaskSpec:
        """Protocol method returning validated `ChallengerTaskSpec` from TRAIN families only."""
        spec, _ = self.emit_task(frontier_summary, seed=seed, split_role=SplitRole.TRAIN)
        return spec

    def emit_task(
        self,
        frontier_summary: Mapping[str, Any],
        *,
        seed: int,
        split_role: SplitRole = SplitRole.TRAIN,
        family_index: int | None = None,
    ) -> tuple[ChallengerTaskSpec, OptimizationTaskSpec]:
        if split_role == SplitRole.OOD_GENERATOR_HOLDOUT:
            pool = _OOD_HOLDOUT_FAMILY_SPECS
        elif split_role in (SplitRole.TRAIN, SplitRole.DEVELOPMENT):
            pool = _TRAIN_FAMILY_SPECS
        else:
            raise ValueError(f"Unsupported split_role for ValidatedChallengerEnv: {split_role!r}")

        idx = (abs(int(seed)) if family_index is None else int(family_index)) % len(pool)
        family, dim, cond, shift_scale = pool[idx]
        # Slightly perturb condition number using seed so tasks are genuinely diverse.
        cond_eff = round(cond * (0.9 + 0.2 * ((abs(int(seed)) % 11) / 10.0)), 4)
        task_id = f"chal_{split_role.value.lower()}_{family}_s{seed}"
        task = self._build_quad_task(
            task_id=task_id,
            family=family,
            split_role=split_role,
            dim=dim,
            cond=cond_eff,
            shift_scale=shift_scale,
            seed=int(seed),
        )
        # Verify solvability using a conservative step size matching the max condition number.
        safe_lr = min(0.05, 0.5 / max(1.0, cond_eff))
        solvable = self.verify_solvable_by_reference(task, steps=16, lr=safe_lr)
        # Diversity measured as fraction of unseen family names + log-condition spread.
        seen_count = self._emitted_history.count(family)
        diversity = round(min(1.0, (1.0 / (1.0 + seen_count)) * 0.7 + min(0.3, math.log10(max(1.0, cond_eff)) / 8.0)), 6)
        self._emitted_history.append(family)
        parent_id = frontier_summary.get("best_task_id")
        chal_spec = ChallengerTaskSpec(
            task_id=task_id,
            generator_family=family,
            solvable_by_reference=solvable,
            diversity_score=diversity,
            stepping_stone_parent_id=str(parent_id) if parent_id is not None else None,
        )
        return chal_spec, task


# ---------------------------------------------------------------------------
# 4. Typed DSE Engine (DSE-001) — Real AlgIR Proposals + Strict Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DseCandidateBundle:
    proposal: DseChangeProposal
    program: AlgIRProgram
    rules_applied: tuple[str, ...]
    validation_result: dict[str, Any]
    is_promotion_candidate: bool = False


class TypedDseEngine:
    """Produces real, canonicalized AlgIR candidates gated strictly by `validate_dse_change`."""

    def __init__(self) -> None:
        self._space_digest = operator_registry_digest()

    @property
    def current_space_sha256(self) -> str:
        return self._space_digest

    def _wrap_and_validate(
        self,
        *,
        proposal_id: str,
        raw_program: AlgIRProgram,
        change_type: DseChangeType,
        description: str,
        claims_new_expressive_power: bool = False,
        vcfe_certificate_id: str | None = None,
        independent_verification_ref: EvidencePointer | None = None,
        is_promotion_candidate: bool = False,
    ) -> DseCandidateBundle:
        validate_program(raw_program)
        canon = canonicalize_program(raw_program)
        cand = canon.canonical_program
        new_space_sha = sha256_canonical(
            {
                "base_space": self._space_digest,
                "candidate_hash": cand.structural_hash(),
                "change_type": change_type.value,
            }
        )
        proposal = DseChangeProposal(
            proposal_id=proposal_id,
            change_type=change_type,
            description=description,
            claims_new_expressive_power=claims_new_expressive_power,
            old_space_sha256=self._space_digest,
            new_space_sha256=new_space_sha,
            vcfe_certificate_id=vcfe_certificate_id,
            independent_verification_ref=independent_verification_ref,
        )
        val_res = validate_dse_change(proposal)
        return DseCandidateBundle(
            proposal=proposal,
            program=cand,
            rules_applied=canon.rules_applied,
            validation_result=val_res,
            is_promotion_candidate=is_promotion_candidate,
        )

    def propose_portfolio(self, *, round_id: str = "r1") -> list[DseCandidateBundle]:
        """Emit a diverse portfolio of real, typed AlgIR optimizers (all canonicalized & validated)."""
        # Redundant double-negation wrapper exercises real Type-2 canonical compression.
        redundant_mom = AlgIRProgram(
            name="momentum_0.80_compressed",
            m_expr=op_node("lerp", var_node("g"), var_node("m"), const_node(0.8)),
            v_expr=var_node("v"),
            delta_expr=op_node("neg", op_node("neg", var_node("m"))),
        )
        clipped_mom = AlgIRProgram(
            name="clipped_momentum_0.85",
            m_expr=op_node("lerp", var_node("g"), var_node("m"), const_node(0.85)),
            v_expr=var_node("v"),
            delta_expr=op_node("clip_unit", var_node("m")),
        )
        rms_mom = AlgIRProgram(
            name="rms_scaled_momentum_0.85",
            m_expr=op_node("lerp", var_node("g"), var_node("m"), const_node(0.85)),
            v_expr=op_node("lerp", op_node("square", var_node("g")), var_node("v"), const_node(0.95)),
            delta_expr=op_node("mul", var_node("m"), op_node("rsqrt_safe", var_node("v"))),
        )
        return [
            self._wrap_and_validate(
                proposal_id=f"{round_id}:sgd",
                raw_program=make_sgd_program(),
                change_type=DseChangeType.TYPE_1_MACRO,
                description="Baseline typed SGD macro",
            ),
            self._wrap_and_validate(
                proposal_id=f"{round_id}:momentum_0.80",
                raw_program=redundant_mom,
                change_type=DseChangeType.TYPE_2_COMPRESSIVE_ABSTRACTION,
                description="Canonicalize double-neg momentum expression",
            ),
            self._wrap_and_validate(
                proposal_id=f"{round_id}:momentum_0.90",
                raw_program=make_momentum_program(beta=0.9),
                change_type=DseChangeType.TYPE_1_MACRO,
                description="Classical heavy-ball momentum macro (beta=0.90)",
            ),
            self._wrap_and_validate(
                proposal_id=f"{round_id}:adam_like",
                raw_program=make_adam_like_program(beta1=0.9, beta2=0.999),
                change_type=DseChangeType.TYPE_1_MACRO,
                description="Adaptive second-moment Adam-like macro",
                is_promotion_candidate=True,
            ),
            self._wrap_and_validate(
                proposal_id=f"{round_id}:sign_momentum",
                raw_program=make_sign_momentum_program(beta=0.9),
                change_type=DseChangeType.TYPE_1_MACRO,
                description="Sign-momentum macro (Lion-style direction)",
            ),
            self._wrap_and_validate(
                proposal_id=f"{round_id}:clipped_momentum",
                raw_program=clipped_mom,
                change_type=DseChangeType.TYPE_1_MACRO,
                description="Unit-clipped momentum macro",
            ),
            self._wrap_and_validate(
                proposal_id=f"{round_id}:rms_scaled_momentum",
                raw_program=rms_mom,
                change_type=DseChangeType.TYPE_1_MACRO,
                description="RMS-scaled momentum macro using rsqrt_safe",
            ),
        ]

    def validate_expressive_extension(
        self,
        *,
        proposal_id: str,
        raw_program: AlgIRProgram,
        change_type: DseChangeType,
        description: str,
        claims_new_expressive_power: bool,
        certificate: CapabilityGapCertificate | None = None,
        independent_verification_ref: EvidencePointer | None = None,
    ) -> DseCandidateBundle:
        """Strictly validate a DSE proposal claiming (or not claiming) new expressive power."""
        return self._wrap_and_validate(
            proposal_id=proposal_id,
            raw_program=raw_program,
            change_type=change_type,
            description=description,
            claims_new_expressive_power=claims_new_expressive_power,
            vcfe_certificate_id=None if certificate is None else certificate.certificate_id,
            independent_verification_ref=independent_verification_ref,
        )


# ---------------------------------------------------------------------------
# 5. Unified AIM ULTRA Discovery Engine (Canonical Single Orchestrator)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateOutcome:
    proposal_id: str
    program_name: str
    candidate_hash: str
    task_id: str
    split_role: str
    ranking_decision: str
    forced_eval_reason: str | None
    executed: bool
    cache_status: str
    worker_ok: bool
    final_loss: float | None
    improvement_score: float | None
    verification_decision: str | None
    knowledge_status: str | None
    failure_id: str | None
    evidence_pointer: EvidencePointer | None
    wall_seconds: float


class UnifiedDiscoveryEngine:
    """Single canonical closed-loop discovery engine wiring M0–M1.1 foundations."""

    def __init__(
        self,
        work_dir: str | Path,
        *,
        resource_profile: ResourceProfile | None = None,
        budget: ResourceBudget | None = None,
        verification_policy: VerificationPolicy | None = None,
        strategic_reasoner: StrategicReasonerContract | None = None,
        world_model: EmpiricalDiscoveryWorldModel | None = None,
        challenger: ValidatedChallengerEnv | None = None,
        dse: TypedDseEngine | None = None,
        initial_config: Mapping[str, Any] | None = None,
        hypothesis_registry: HypothesisRegistry | None = None,
    ) -> None:
        self.root = Path(work_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.resource_profile = resource_profile or profile_dev_workstation()
        self.budget = budget or ResourceBudget(
            max_logical_threads=min(4, self.resource_profile.max_logical_threads),
            worker_threads=1,
            max_wall_seconds=30.0,
        )
        # ONE canonical resource-control authority across orchestrator, worker & verifier.
        self.resource_controller = ResourceControllerV2(
            self.resource_profile,
            budget=self.budget,
            disk_root=self.root,
        )
        self.resource_v2 = self.resource_controller  # Back-compat alias (same object, zero duplicate state).
        # ONE canonical WAL ledger for verifier, failure atlas, continual memory & orchestrator.
        self.ledger = WalEventLedger(self.root / "ledger" / "aim_ultra_events.sqlite")
        self.artifact_store = ArtifactStore(self.root / "artifacts")
        self.cas_cache = ContentAddressedCache(self.root / "cas_cache")
        self.failure_atlas = FailureAtlas(self.root / "failure_atlas" / "failures.sqlite", ledger=self.ledger)
        self.knowledge_store = ContinualKnowledgeStore(ledger=self.ledger, artifact_store=self.artifact_store)
        self.policy = verification_policy or VerificationPolicy(
            property_test_trials=10,
            property_test_seed=42,
            require_formal_bounds=False,
        )
        self.verifier = IndependentVerificationAuthority(
            self.policy,
            resource_controller=self.resource_controller,
            artifact_store=self.artifact_store,
            ledger=self.ledger,
        )
        self.strategic_reasoner: StrategicReasonerContract = strategic_reasoner or NoOpStrategicAdapter()
        self.world_model = world_model or EmpiricalDiscoveryWorldModel()
        self.challenger = challenger or ValidatedChallengerEnv()
        self.dse = dse or TypedDseEngine()
        for hf in self.challenger.holdout_families:
            self.world_model.register_holdout_family(hf)

        self.hypothesis_registry = hypothesis_registry or HypothesisRegistry(self.root / "hypotheses" / "registry.sqlite")
        self.evolution = ControlledSelfEvolutionController(
            initial_config or {"default_lr": 0.05, "default_steps": 12, "world_model_enabled": True},
            hypothesis_registry=self.hypothesis_registry,
            require_registered_hypothesis=True,
        )
        self._deps_sha = sha256_canonical({"ir_version": IR_VERSION, "op_contract": OPERATOR_CONTRACT_VERSION})
        self._runtime_sha = sha256_canonical({"protocol": _PROTOCOL_VERSION, "schema": SCHEMA_VERSION})

    def close(self) -> None:
        self.ledger.close()

    def __enter__(self) -> UnifiedDiscoveryEngine:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _build_cache_key(
        self,
        program: AlgIRProgram,
        task: OptimizationTaskSpec,
        *,
        steps: int,
        lr: float,
        requested_backend: str,
    ) -> CacheKey:
        cfg_sha = sha256_canonical(
            {
                "steps": steps,
                "lr": lr,
                "backend": requested_backend,
                "engine_cfg": self.evolution.current_config_hash,
            }
        )
        return CacheKey(
            namespace="algir_eval_quad",
            dataset_materialized_sha256=task.probe_fingerprint.materialized_sha256,
            schema_split_id=f"{task.generator_family}:{task.split_role.value}",
            candidate_canonical_sha256=program.structural_hash(),
            model_checkpoint_sha256=sha256_bytes(b"no_llm_checkpoint"),
            dependencies_sha256=self._deps_sha,
            compiler_runtime_sha256=self._runtime_sha,
            seed=task.seed,
            protocol_version=_PROTOCOL_VERSION,
            config_sha256=cfg_sha,
            hw_profile=self.resource_profile.profile_id,
        )

    def _record_failure(
        self,
        *,
        failure_id: str,
        category: FailureCategory,
        component: str,
        error_type: str,
        summary: str,
        task_family: str,
        evidence_pointer: EvidencePointer | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        rec = FailureRecord(
            failure_id=failure_id,
            category=category,
            component=component,
            error_type=error_type,
            summary=summary[:2000],
            task_family=task_family,
            evidence_pointer=evidence_pointer,
            metadata=dict(metadata or {}),
        )
        self.failure_atlas.record(rec, actor_role=AuthorityRole.VERIFIER)
        return rec.failure_id

    def _execute_and_verify_one(
        self,
        *,
        round_id: str,
        proposal_id: str,
        program: AlgIRProgram,
        task: OptimizationTaskSpec,
        steps: int,
        lr: float,
        requested_backend: str,
        mode: ExecutionMode,
        ranking_decision: str,
        forced_eval_reason: str | None,
        baseline_final_loss: float | None = None,
    ) -> CandidateOutcome:
        cand_hash = program.structural_hash()
        dim = int(task.x0.size)
        rng = np.random.default_rng(task.seed)
        weights = np.geomspace(1.0, float(task.params["cond"]), dim)
        target = rng.normal(0.0, float(task.params.get("shift_scale", 0.5)), size=dim)
        x0 = task.x0
        init_loss = float(task.loss_fn(x0))
        cache_key = self._build_cache_key(program, task, steps=steps, lr=lr, requested_backend=requested_backend)

        with bind_execution_mode(mode):
            lookup = self.cas_cache.get_json(cache_key)
            cache_status = lookup.status.value
            worker_ok = False
            worker_error: str | None = None
            final_loss: float | None = None
            wall_s = 0.0

            if lookup.status == CacheStatus.CACHE_HIT and isinstance(lookup.value, Mapping):
                # Cache hit NEVER bypasses IndependentVerificationAuthority!
                worker_ok = bool(lookup.value.get("worker_ok", False))
                final_loss = lookup.value.get("final_loss")
                wall_s = float(lookup.value.get("wall_seconds", 0.0))
            else:
                with self.resource_controller.reserve("unified_worker", threads=1, processes=1):
                    wres = run_isolated_candidate_worker(
                        {
                            "action": "eval_quad",
                            "program": program.to_dict(include_metadata=False),
                            "backend": requested_backend,
                            "weights": weights.tolist(),
                            "target": target.tolist(),
                            "x0": x0.tolist(),
                            "steps": steps,
                            "lr": lr,
                        },
                        budget=self.budget,
                        resource_controller=self.resource_controller,
                    )
                wall_s = float(wres.resource_snapshot.wall_seconds)
                worker_ok = bool(wres.ok and wres.response is not None)
                worker_error = wres.error
                if worker_ok and wres.response is not None:
                    raw_fl = wres.response.get("final_loss")
                    if isinstance(raw_fl, (int, float)) and not isinstance(raw_fl, bool) and math.isfinite(float(raw_fl)):
                        final_loss = float(raw_fl)
                    # BLIND_HOLDOUT writes are automatically refused inside cas_cache.put_json().
                    self.cas_cache.put_json(
                        cache_key,
                        {
                            "worker_ok": worker_ok,
                            "final_loss": final_loss,
                            "wall_seconds": wall_s,
                            "candidate_hash": cand_hash,
                            "task_id": task.task_id,
                        },
                    )

            # Independent Verification Authority ALWAYS runs (even on CAS cache hit!).
            v_report = self.verifier.verify_candidate(
                program,
                requested_backend=requested_backend,
                test_task_weights=weights.tolist(),
                test_task_target=target.tolist(),
                test_x0=x0.tolist(),
                steps=steps,
                lr=lr,
                baseline_final_loss=baseline_final_loss,
                use_isolated_worker=True,
            )
            ev_ptr = v_report.evidence_pointers[0] if v_report.evidence_pointers else None
            improvement_score: float | None = None
            if worker_ok and final_loss is not None and init_loss > 0.0:
                improvement_score = round((init_loss - final_loss) / init_loss, 6)

            failure_id: str | None = None
            knowledge_status: str | None = None
            if (not worker_ok) or v_report.decision != VerificationDecision.PASS:
                cat = FailureCategory.DIVERGED if (worker_error and "diverg" in worker_error.lower()) else FailureCategory.FAILED
                failure_id = self._record_failure(
                    failure_id=f"{round_id}:{proposal_id}:{task.task_id}".replace(" ", "_"),
                    category=cat,
                    component="unified_discovery_engine",
                    error_type="VERIFICATION_OR_EXECUTION_FAILED",
                    summary=f"worker_error={worker_error}; verifier_failures={list(v_report.failures)}",
                    task_family=task.generator_family,
                    evidence_pointer=ev_ptr,
                    metadata={
                        "candidate_hash": cand_hash,
                        "task_id": task.task_id,
                        "split_role": task.split_role.value,
                        "cache_status": cache_status,
                    },
                )
                # Quarantine failed trajectory — NEVER ingest as verified!
                k_res = self.knowledge_store.ingest(
                    KnowledgeEntry(
                        entry_id=f"fail:{round_id}:{proposal_id}:{task.task_id}",
                        kind="trajectory_failure",
                        key=f"{task.generator_family}:{cand_hash[:16]}",
                        value={
                            "proposal_id": proposal_id,
                            "worker_ok": worker_ok,
                            "failures": list(v_report.failures),
                            "final_loss": final_loss,
                        },
                        source_role=AuthorityRole.VERIFIER,
                        split_role=task.split_role,
                        generator_family=task.generator_family,
                        verified=False,
                        dataset_materialized_sha256=task.probe_fingerprint.materialized_sha256,
                        evidence_pointer=ev_ptr,
                    )
                )
                knowledge_status = k_res["status"]
            else:
                k_res = self.knowledge_store.ingest(
                    KnowledgeEntry(
                        entry_id=f"ok:{round_id}:{proposal_id}:{task.task_id}",
                        kind="trajectory_success",
                        key=f"{task.generator_family}:{cand_hash[:16]}",
                        value={
                            "proposal_id": proposal_id,
                            "program_name": program.name,
                            "final_loss": final_loss,
                            "improvement_score": improvement_score,
                            "backend": v_report.backend.backend_id,
                        },
                        source_role=AuthorityRole.VERIFIER,
                        split_role=task.split_role,
                        generator_family=task.generator_family,
                        verified=True,
                        dataset_materialized_sha256=task.probe_fingerprint.materialized_sha256,
                        evidence_pointer=ev_ptr,
                    )
                )
                knowledge_status = k_res["status"]

            return CandidateOutcome(
                proposal_id=proposal_id,
                program_name=program.name,
                candidate_hash=cand_hash,
                task_id=task.task_id,
                split_role=task.split_role.value,
                ranking_decision=ranking_decision,
                forced_eval_reason=forced_eval_reason,
                executed=True,
                cache_status=cache_status,
                worker_ok=worker_ok,
                final_loss=final_loss,
                improvement_score=improvement_score,
                verification_decision=v_report.decision.value,
                knowledge_status=knowledge_status,
                failure_id=failure_id,
                evidence_pointer=ev_ptr,
                wall_seconds=round(wall_s, 6),
            )

    def run_cycle(
        self,
        *,
        round_id: str = "r1",
        seed: int = 42,
        steps: int = 12,
        lr: float = 0.05,
        requested_backend: str = "compiled_numpy",
        top_k_prioritize: int = 2,
        extra_candidates: Sequence[DseCandidateBundle] | None = None,
        task_override: OptimizationTaskSpec | None = None,
        use_world_model: bool = True,
        update_world_model: bool = True,
        mode: ExecutionMode = ExecutionMode.RESEARCH,
    ) -> dict[str, Any]:
        """Run one complete closed-loop discovery cycle with real verification & persistence."""
        if mode == ExecutionMode.BLIND_HOLDOUT:
            raise ValueError("Use evaluate_blind_holdout() for ExecutionMode.BLIND_HOLDOUT")
        mem_report = self.resource_v2.verify_enforcement()
        advice = self.strategic_reasoner.propose(
            {"round_id": round_id, "seed": seed, "space_sha256": self.dse.current_space_sha256},
            allowed_roles=("PROPOSER",),
            max_tokens=0,
        )
        if task_override is not None:
            chal_spec = ChallengerTaskSpec(
                task_id=task_override.task_id,
                generator_family=task_override.generator_family,
                solvable_by_reference=self.challenger.verify_solvable_by_reference(
                    task_override, steps=max(steps, 12), lr=min(lr, 0.5 / max(1.0, float(task_override.params.get("cond", 1.0))))
                ),
                diversity_score=1.0,
            )
            task = task_override
        else:
            chal_spec, task = self.challenger.emit_task(
                {"round_id": round_id}, seed=seed, split_role=SplitRole.TRAIN
            )

        bundles = list(extra_candidates) if extra_candidates is not None else self.dse.propose_portfolio(round_id=round_id)
        if use_world_model:
            ranked = self.world_model.rank_candidates(
                [(b.proposal.proposal_id, b.program, b.is_promotion_candidate) for b in bundles],
                task,
                top_k_prioritize=top_k_prioritize,
                seed=seed,
            )
        else:
            ranked = [
                RankedCandidate(
                    proposal_id=b.proposal.proposal_id,
                    candidate_hash=b.program.structural_hash(),
                    program_name=b.program.name,
                    prediction=WorldModelPrediction(0.0, 0.05, 1.0, 0.0, "disabled"),
                    acquisition_score=0.0,
                    decision="PRIORITIZE",
                    forced_eval_reason="world_model_disabled",
                )
                for b in bundles
            ]
        bundle_map = {b.proposal.proposal_id: b for b in bundles}
        outcomes: list[CandidateOutcome] = []
        best_prioritized_score = -math.inf

        for rc in ranked:
            bundle = bundle_map[rc.proposal_id]
            if rc.decision == "DEFER_ADVISORY":
                # Record deferred candidate honestly in FailureAtlas (never silently discarded!).
                fid = self._record_failure(
                    failure_id=f"{round_id}:{rc.proposal_id}:{task.task_id}:deferred".replace(" ", "_"),
                    category=FailureCategory.SKIPPED_BY_WORLD_MODEL,
                    component="world_model_advisory",
                    error_type="DEFERRED_ADVISORY",
                    summary=f"Advisory deferral by {self.world_model.model_version} (pred_score={rc.prediction.predicted_score:.4f}, std={rc.prediction.uncertainty_std:.4f})",
                    task_family=task.generator_family,
                    metadata={"candidate_hash": rc.candidate_hash, "task_id": task.task_id},
                )
                outcomes.append(
                    CandidateOutcome(
                        proposal_id=rc.proposal_id,
                        program_name=rc.program_name,
                        candidate_hash=rc.candidate_hash,
                        task_id=task.task_id,
                        split_role=task.split_role.value,
                        ranking_decision=rc.decision,
                        forced_eval_reason=None,
                        executed=False,
                        cache_status="NOT_ACCESSED",
                        worker_ok=False,
                        final_loss=None,
                        improvement_score=None,
                        verification_decision=None,
                        knowledge_status="DEFERRED",
                        failure_id=fid,
                        evidence_pointer=None,
                        wall_seconds=0.0,
                    )
                )
                continue

            outcome = self._execute_and_verify_one(
                round_id=round_id,
                proposal_id=rc.proposal_id,
                program=bundle.program,
                task=task,
                steps=steps,
                lr=lr,
                requested_backend=requested_backend,
                mode=mode,
                ranking_decision=rc.decision,
                forced_eval_reason=rc.forced_eval_reason,
            )
            outcomes.append(outcome)
            if outcome.improvement_score is not None and outcome.verification_decision == VerificationDecision.PASS.value:
                if rc.decision in ("PRIORITIZE", "EVALUATE_FORCED_PROMOTION", "EVALUATE_FORCED_UNCERTAINTY"):
                    best_prioritized_score = max(best_prioritized_score, outcome.improvement_score)
                elif rc.decision == "EVALUATE_AUDIT_SAMPLE" and math.isfinite(best_prioritized_score):
                    self.world_model.record_audit_outcome(
                        audited_score=outcome.improvement_score,
                        best_prioritized_score=best_prioritized_score,
                    )
                if update_world_model and task.split_role not in _FORBIDDEN_WORLD_MODEL_SPLITS:
                    self.world_model.observe(
                        program=bundle.program,
                        task=task,
                        score=outcome.improvement_score,
                        cost_s=outcome.wall_seconds,
                    )

        cycle_summary = {
            "round_id": round_id,
            "task": chal_spec.to_dict(),
            "split_role": task.split_role.value,
            "strategic_mode": advice.get("mode", "unknown"),
            "consensus_is_proof": False,
            "candidates_total": len(bundles),
            "candidates_executed": sum(1 for o in outcomes if o.executed),
            "candidates_verified_pass": sum(
                1 for o in outcomes if o.verification_decision == VerificationDecision.PASS.value
            ),
            "candidates_failed_or_quarantined": sum(1 for o in outcomes if o.failure_id is not None),
            "best_verified_score": None if not math.isfinite(best_prioritized_score) else round(best_prioritized_score, 6),
            "memory_enforcement_level": mem_report.enforcement_level,
            "cache_audit": self.cas_cache.audit_counts(),
            "outcomes": [o.__dict__ | {"evidence_pointer": None if o.evidence_pointer is None else o.evidence_pointer.to_dict()} for o in outcomes],
        }
        self.ledger.append(
            "UNIFIED_DISCOVERY_CYCLE_COMPLETE",
            {
                "round_id": round_id,
                "task_id": task.task_id,
                "generator_family": task.generator_family,
                "split_role": task.split_role.value,
                "executed": cycle_summary["candidates_executed"],
                "verified_pass": cycle_summary["candidates_verified_pass"],
                "best_verified_score": cycle_summary["best_verified_score"],
            },
            actor_role=AuthorityRole.VERIFIER,
            event_id=f"unified_cycle:{round_id}:{task.task_id}",
        )
        return cycle_summary

    def evaluate_blind_holdout(
        self,
        *,
        round_id: str,
        candidates: Sequence[DseCandidateBundle],
        seed: int = 9001,
        steps: int = 12,
        lr: float = 0.02,
        requested_backend: str = "compiled_numpy",
    ) -> dict[str, Any]:
        """Evaluate candidates under enforced `ExecutionMode.BLIND_HOLDOUT` (0 CAS reads/writes)."""
        chal_spec, task = self.challenger.emit_task(
            {"round_id": round_id}, seed=seed, split_role=SplitRole.OOD_GENERATOR_HOLDOUT
        )
        before_audit = self.cas_cache.audit_counts()
        outcomes: list[CandidateOutcome] = []
        for bundle in candidates:
            outcomes.append(
                self._execute_and_verify_one(
                    round_id=round_id,
                    proposal_id=bundle.proposal.proposal_id,
                    program=bundle.program,
                    task=task,
                    steps=steps,
                    lr=lr,
                    requested_backend=requested_backend,
                    mode=ExecutionMode.BLIND_HOLDOUT,
                    ranking_decision="BLIND_HOLDOUT_DIRECT_EVAL",
                    forced_eval_reason="blind_holdout_disallows_surrogate_pruning",
                )
            )
        after_audit = self.cas_cache.audit_counts()
        return {
            "round_id": round_id,
            "task": chal_spec.to_dict(),
            "split_role": task.split_role.value,
            "cas_hits_delta": after_audit["hits"] - before_audit["hits"],
            "cas_misses_delta": after_audit["misses"] - before_audit["misses"],
            "blind_holdout_reads_blocked_delta": (
                after_audit["blind_holdout_reads_blocked"] - before_audit["blind_holdout_reads_blocked"]
            ),
            "blind_holdout_writes_blocked_delta": (
                after_audit["blind_holdout_writes_blocked"] - before_audit["blind_holdout_writes_blocked"]
            ),
            "outcomes": [
                o.__dict__ | {"evidence_pointer": None if o.evidence_pointer is None else o.evidence_pointer.to_dict()}
                for o in outcomes
            ],
        }

    def propose_config_evolution(
        self,
        proposal: SelfEvolutionProposal,
        *,
        role: AuthorityRole = AuthorityRole.PROMOTION_GATE,
    ) -> SelfEvolutionDecision:
        dec = self.evolution.evaluate_proposal(proposal, role=role)
        dec_hash = sha256_canonical(dec.to_dict())[:12]
        self.ledger.append(
            "SELF_EVOLUTION_DECISION",
            {**dec.to_dict(), "requested_role": role.value},
            actor_role=role if role in (AuthorityRole.PROMOTION_GATE, AuthorityRole.VERIFIER) else AuthorityRole.VERIFIER,
            event_id=f"self_evo:{proposal.proposal_id}:{role.value}:{dec_hash}",
        )
        return dec

    def rollback_config_evolution(
        self,
        *,
        expected_snapshot_id: str | None = None,
        role: AuthorityRole = AuthorityRole.PROMOTION_GATE,
    ) -> dict[str, Any]:
        restored = self.evolution.rollback(role=role, expected_snapshot_id=expected_snapshot_id)
        self.ledger.append(
            "SELF_EVOLUTION_ROLLBACK",
            {"restored_config_sha256": self.evolution.current_config_hash, "expected_snapshot_id": expected_snapshot_id},
            actor_role=role,
        )
        return restored

    def verify_and_export(self, export_jsonl_path: str | Path) -> dict[str, Any]:
        """Run full O(N) WAL chain verification + deterministic JSONL export + replay parity check."""
        wal_audit = self.ledger.verify_chain(require_anchor=False)
        exp = self.ledger.export_jsonl(export_jsonl_path)
        replay = AppendOnlyEventLedger(export_jsonl_path).verify_chain(require_anchor=True)
        parity = (
            wal_audit["valid"]
            and replay["valid"]
            and wal_audit["count"] == replay["count"] == exp["count"]
            and wal_audit["head_sha256"] == replay["head_sha256"] == exp["head_sha256"]
        )
        return {
            "wal_audit": wal_audit,
            "export": exp,
            "jsonl_replay": replay,
            "parity_verified": parity,
        }

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "protocol_version": _PROTOCOL_VERSION,
            "ledger_head": self.ledger.fast_head(),
            "cache_audit": self.cas_cache.audit_counts(),
            "failure_atlas": self.failure_atlas.summary(),
            "knowledge_verified_count": len(self.knowledge_store.verified_entries()),
            "knowledge_quarantined_count": len(self.knowledge_store.quarantine_items()),
            "world_model": self.world_model.telemetry(),
            "resource_v2": self.resource_v2.snapshot(),
            "memory_report": self.resource_v2.verify_enforcement().to_dict(),
            "active_config_sha256": self.evolution.current_config_hash,
            "dse_space_sha256": self.dse.current_space_sha256,
        }
