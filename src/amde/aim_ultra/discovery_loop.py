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

from collections import deque
from dataclasses import dataclass, field
import hashlib
import logging
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from amde.research.hypotheses import HypothesisRegistry

from .alg_portfolio import MultiDomainAlgorithmPortfolio
from .cas_cache import (
    CacheKey,
    CacheStatus,
    ContentAddressedCache,
    ExecutionMode,
    bind_execution_mode,
)
from .challenger import (
    DiverseChallengerEnv,
    DiverseTaskSpec,
    LANDSCAPE_FAMILIES,
    SUPPORTED_LANDSCAPE_KINDS,
    reconstruct_diverse_landscape,
)
from .contracts import (
    AuthorityRole,
    CanonicalRecord,
    DataLeakageError,
    DseChangeType,
    EvidencePointer,
    HoldoutAccessError,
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
from .dse_engine import (
    CompositionalDseEngine,
    CompositionalMotifLibrary,
    DseCandidateBundle,
    SemanticRole,
    TypedMotif,
    classify_subtree_role,
    verify_state_dependency,
)
from .artifacts import ArtifactStore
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
from .portfolio_tracks import (
    CeOceArchiveTrack,
    MetaSearchEvolutionTrack,
    SgNnePortfolioTrack,
    TestTimeAdaptationTrack,
    WsCpsTrack,
)
from .providers.kaggle import KaggleProviderAdapter
from .resource_v2 import ResourceControllerV2, ResourceProfile, profile_dev_workstation
from .scheduler import UnifiedJobScheduler
from .strategic import MultiRoleStrategicReasoner, VALID_STRATEGIC_ROLES
from .verification import IndependentVerificationAuthority
from .world_model import (
    CalibratedDiscoveryWorldModel,
    CalibratedPrediction,
    DiscoveryPolicyValueModel,
    EmpiricalDiscoveryWorldModel,
    RankedCandidate,
    extract_discovery_features,
)

_FORBIDDEN_WORLD_MODEL_SPLITS: frozenset[SplitRole] = frozenset(
    {SplitRole.SEALED_HOLDOUT, SplitRole.OOD_GENERATOR_HOLDOUT, SplitRole.VALIDATION}
)
_PROTOCOL_VERSION = "unified_slice_v2"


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
    """DEPRECATED legacy quadratic-only challenger facade (C3); use canonical `DiverseChallengerEnv`."""

    DEPRECATED: bool = True
    CANONICAL_REPLACEMENT: str = "amde.aim_ultra.challenger.DiverseChallengerEnv"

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


class TypedDseEngine:
    """DEPRECATED legacy 7-candidate classical DSE baseline facade (C3); use canonical `CompositionalDseEngine`."""

    DEPRECATED: bool = True
    CANONICAL_REPLACEMENT: str = "amde.aim_ultra.dse_engine.CompositionalDseEngine"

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
    replay_receipt: dict[str, Any] | None = None


class UnifiedDiscoveryEngine:
    """Single canonical closed-loop discovery engine wiring M0–M3 foundations."""

    def __init__(
        self,
        work_dir: str | Path,
        *,
        resource_profile: ResourceProfile | None = None,
        budget: ResourceBudget | None = None,
        verification_policy: VerificationPolicy | None = None,
        strategic_reasoner: StrategicReasonerContract | None = None,
        world_model: CalibratedDiscoveryWorldModel | None = None,
        policy_value_model: DiscoveryPolicyValueModel | None = None,
        challenger: DiverseChallengerEnv | ValidatedChallengerEnv | None = None,
        dse: CompositionalDseEngine | TypedDseEngine | None = None,
        portfolio_tracks: Mapping[str, Any] | None = None,
        algorithm_portfolio: MultiDomainAlgorithmPortfolio | None = None,
        scheduler: UnifiedJobScheduler | None = None,
        kaggle_adapter: KaggleProviderAdapter | None = None,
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
        self.world_model = world_model or CalibratedDiscoveryWorldModel()
        self.policy_value_model = policy_value_model or DiscoveryPolicyValueModel(self.world_model)
        self.challenger: DiverseChallengerEnv | ValidatedChallengerEnv = challenger or DiverseChallengerEnv()
        self.dse: CompositionalDseEngine | TypedDseEngine = dse or CompositionalDseEngine()
        for hf in self.challenger.holdout_families:
            self.world_model.register_holdout_family(hf)

        if portfolio_tracks is not None:
            self.portfolio_tracks: dict[str, Any] = dict(portfolio_tracks)
        else:
            self.portfolio_tracks = {
                "SG-NNE": SgNnePortfolioTrack(),
                "CE-OCE": CeOceArchiveTrack(),
                "WS-CPS": WsCpsTrack(),
                "META-SEARCH": MetaSearchEvolutionTrack(),
                "TTA": TestTimeAdaptationTrack(),
            }
        self.algorithm_portfolio = algorithm_portfolio or MultiDomainAlgorithmPortfolio()
        for track in self.portfolio_tracks.values():
            if hasattr(track, "track_contract"):
                self.algorithm_portfolio.register_track(track, domain="optimizer_ir")

        self._recent_winners: deque[tuple[AlgIRProgram, float]] = deque(maxlen=48)
        self._verified_trajectories: deque[dict[str, Any]] = deque(maxlen=48)
        self._experience_records: deque[dict[str, Any]] = deque(maxlen=64)
        self._covered_families: set[str] = set()

        self.hypothesis_registry = hypothesis_registry or HypothesisRegistry(self.root / "hypotheses" / "registry.sqlite")
        self.kaggle_adapter = kaggle_adapter
        self.scheduler = scheduler or UnifiedJobScheduler(
            self.resource_controller,
            kaggle_adapter=kaggle_adapter,
            ledger=self.ledger,
            failure_atlas=self.failure_atlas,
            state_path=self.root / "scheduler" / "state.json",
        )
        self.evolution = ControlledSelfEvolutionController(
            initial_config or {"default_lr": 0.05, "default_steps": 12, "world_model_enabled": True},
            hypothesis_registry=self.hypothesis_registry,
            require_registered_hypothesis=True,
            ledger=self.ledger,
            controller_id="unified_engine",
        )
        self._deps_sha = sha256_canonical({"ir_version": IR_VERSION, "op_contract": OPERATOR_CONTRACT_VERSION})
        self._runtime_sha = sha256_canonical({"protocol": _PROTOCOL_VERSION, "schema": SCHEMA_VERSION})

    def close(self) -> None:
        self.failure_atlas.close()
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
        x0 = task.x0
        init_loss = float(task.loss_fn(x0))
        is_diverse = isinstance(task, DiverseTaskSpec) or ("landscape_kind" in task.params)
        rng = np.random.default_rng(task.seed)
        weights = np.geomspace(1.0, float(task.params.get("cond", 4.0)), dim)
        target = rng.normal(0.0, float(task.params.get("shift_scale", 0.5)), size=dim)
        cache_key = self._build_cache_key(program, task, steps=steps, lr=lr, requested_backend=requested_backend)

        with bind_execution_mode(mode):
            lookup = self.cas_cache.get_json(cache_key)
            cache_status = lookup.status.value
            worker_ok = False
            worker_error: str | None = None
            final_loss: float | None = None
            wall_s = 0.0

            if lookup.status == CacheStatus.CACHE_HIT and isinstance(lookup.value, Mapping):
                # Cache hit NEVER bypasses IndependentVerificationAuthority and must hold a valid finite final_loss!
                raw_cached_ok = bool(lookup.value.get("worker_ok", False))
                raw_cached_fl = lookup.value.get("final_loss")
                if raw_cached_ok and isinstance(raw_cached_fl, (int, float)) and not isinstance(raw_cached_fl, bool) and math.isfinite(float(raw_cached_fl)):
                    worker_ok = True
                    final_loss = float(raw_cached_fl)
                else:
                    worker_ok = False
                    final_loss = None
                    worker_error = "invalid_or_missing_cached_final_loss"
                wall_s = float(lookup.value.get("wall_seconds", 0.0))
            elif is_diverse:
                t0 = time.perf_counter()
                with self.resource_controller.reserve("unified_worker", threads=1, processes=1):
                    try:
                        _, fn = negotiate_backend(requested_backend, program=program, resource_controller=self.resource_controller)
                        ro = rollout_program(
                            program,
                            x0,
                            task.grad_fn,
                            task.loss_fn,
                            steps=steps,
                            lr=lr,
                            backend_fn=fn,
                        )
                        raw_fl = ro.get("final_loss")
                        if isinstance(raw_fl, (int, float)) and not isinstance(raw_fl, bool) and math.isfinite(float(raw_fl)):
                            final_loss = float(raw_fl)
                            worker_ok = True
                        else:
                            worker_error = "non_finite_final_loss"
                    except Exception as exc:
                        worker_error = f"{type(exc).__name__}:{exc}"
                        worker_ok = False
                wall_s = max(0.0, time.perf_counter() - t0)
                if worker_ok:
                    self.cas_cache.put_json(
                        cache_key,
                        {
                            "worker_ok": worker_ok,
                            "final_loss": final_loss,
                            "wall_seconds": wall_s,
                            "candidate_hash": cand_hash,
                            "task_id": task.task_id,
                            "landscape_kind": task.params.get("landscape_kind", "diverse"),
                        },
                    )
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
            # Never substitute a dummy isotropic quadratic for DiverseTaskSpec!
            diverse_kind = str(task.params.get("landscape_kind", "")) if is_diverse else ""
            reconstructible = (not is_diverse) or (diverse_kind in SUPPORTED_LANDSCAPE_KINDS)
            v_report = None
            eval_replay_mismatch: str | None = None
            unverified_reason: str | None = None
            ev_ptr: EvidencePointer | None = None
            replay_receipt: dict[str, Any] | None = None
            if not reconstructible:
                unverified_reason = f"non_reconstructible_diverse_landscape:{diverse_kind!r}"
            else:
                task_spec_arg: dict[str, Any] | None = None
                if is_diverse:
                    try:
                        rebuilt = reconstruct_diverse_landscape(
                            diverse_kind,
                            dim=dim,
                            seed=int(task.seed),
                            params=task.params,
                        )
                        rebuilt_init = float(rebuilt["loss_fn"](x0))
                        rebuilt_g0 = np.asarray(rebuilt["grad_fn"](x0), dtype=np.float64)
                        task_g0 = np.asarray(task.grad_fn(x0), dtype=np.float64)
                        x_probe = x0 + 0.1
                        rebuilt_lp = float(rebuilt["loss_fn"](x_probe))
                        task_lp = float(task.loss_fn(x_probe))
                        rebuilt_gp = np.asarray(rebuilt["grad_fn"](x_probe), dtype=np.float64)
                        task_gp = np.asarray(task.grad_fn(x_probe), dtype=np.float64)
                        if not math.isfinite(rebuilt_init) or abs(rebuilt_init - init_loss) > 1e-9 * max(1.0, abs(init_loss)):
                            eval_replay_mismatch = f"task_init_loss_mismatch:{init_loss!r}_vs_{rebuilt_init!r}"
                        elif not math.isfinite(rebuilt_lp) or abs(rebuilt_lp - task_lp) > 1e-9 * max(1.0, abs(task_lp)):
                            eval_replay_mismatch = f"task_probe_loss_mismatch:{task_lp!r}_vs_{rebuilt_lp!r}"
                        elif not (np.all(np.isfinite(task_g0)) and np.allclose(rebuilt_g0, task_g0, rtol=1e-9, atol=1e-9)):
                            eval_replay_mismatch = "task_grad_fn_mismatch_at_x0"
                        elif not (np.all(np.isfinite(task_gp)) and np.allclose(rebuilt_gp, task_gp, rtol=1e-9, atol=1e-9)):
                            eval_replay_mismatch = "task_grad_fn_mismatch_at_probe"
                    except Exception as exc:
                        eval_replay_mismatch = f"task_reconstruct_failed:{type(exc).__name__}:{exc}"
                    task_spec_arg = {
                        "landscape_kind": diverse_kind,
                        "task_seed": int(task.seed),
                        "params": dict(task.params),
                        "task_id": task.task_id,
                        "input_digest_sha256": task.probe_fingerprint.materialized_sha256,
                    }
                else:
                    # Non-diverse eval_quad must still match the caller task's objective & gradient!
                    try:
                        q_init = float(0.5 * np.sum(weights * (x0 - target) * (x0 - target)))
                        q_g0 = weights * (x0 - target)
                        t_g0 = np.asarray(task.grad_fn(x0), dtype=np.float64)
                        if not math.isfinite(init_loss) or abs(q_init - init_loss) > 1e-9 * max(1.0, abs(init_loss)):
                            eval_replay_mismatch = f"eval_quad_init_loss_mismatch:{init_loss!r}_vs_{q_init!r}"
                        elif not (np.all(np.isfinite(t_g0)) and np.allclose(q_g0, t_g0, rtol=1e-9, atol=1e-9)):
                            eval_replay_mismatch = "eval_quad_grad_fn_mismatch_at_x0"
                    except Exception as exc:
                        eval_replay_mismatch = f"eval_quad_task_check_failed:{type(exc).__name__}:{exc}"
                v_report = self.verifier.verify_candidate(
                    program,
                    requested_backend=requested_backend,
                    test_task_weights=None if is_diverse else weights.tolist(),
                    test_task_target=None if is_diverse else target.tolist(),
                    test_x0=x0.tolist(),
                    steps=steps,
                    lr=lr,
                    baseline_final_loss=baseline_final_loss,
                    use_isolated_worker=True,
                    task_spec=task_spec_arg,
                )
                ev_ptr = v_report.evidence_pointers[0] if v_report.evidence_pointers else None
                replay_receipt = v_report.test_scope.get("replay_receipt")
                replayed_fl = v_report.test_scope.get("worker_final_loss")
                if (
                    eval_replay_mismatch is None
                    and worker_ok
                    and final_loss is not None
                    and replayed_fl is not None
                ):
                    fl_tol = self.verifier.policy.abs_tol + self.verifier.policy.rel_tol * max(1.0, abs(final_loss), abs(float(replayed_fl)))
                    if abs(float(replayed_fl) - final_loss) > fl_tol:
                        eval_replay_mismatch = f"eval_vs_verifier_replay_mismatch:{final_loss!r}_vs_{replayed_fl!r}"

            improvement_score: float | None = None
            if worker_ok and final_loss is not None and init_loss > 0.0:
                improvement_score = round((init_loss - final_loss) / init_loss, 6)

            failure_id: str | None = None
            knowledge_status: str | None = None
            if unverified_reason is not None:
                effective_decision = "EVALUATED_UNVERIFIED"
                k_res = self.knowledge_store.ingest(
                    KnowledgeEntry(
                        entry_id=f"unver:{round_id}:{proposal_id}:{task.task_id}",
                        kind="trajectory_unverified",
                        key=f"{task.generator_family}:{cand_hash[:16]}",
                        value={
                            "proposal_id": proposal_id,
                            "worker_ok": worker_ok,
                            "reason": unverified_reason,
                            "final_loss": final_loss,
                        },
                        source_role=AuthorityRole.VERIFIER,
                        split_role=task.split_role,
                        generator_family=task.generator_family,
                        verified=False,
                        dataset_materialized_sha256=task.probe_fingerprint.materialized_sha256,
                        evidence_pointer=None,
                    )
                )
                knowledge_status = k_res["status"]
            elif (not worker_ok) or eval_replay_mismatch is not None or v_report is None or v_report.decision != VerificationDecision.PASS:
                effective_decision = VerificationDecision.FAIL.value
                v_fails = list(v_report.failures) if v_report is not None else []
                if eval_replay_mismatch is not None:
                    v_fails.append(eval_replay_mismatch)
                if replay_receipt is not None and replay_receipt.get("verdict") == "VERIFIED":
                    import hashlib as _hashlib
                    import json as _json

                    r_uns = {k: v for k, v in replay_receipt.items() if k != "receipt_sha256"}
                    r_uns["verdict"] = "REJECTED"
                    r_uns["within_tolerance"] = False
                    r_uns["reason"] = "; ".join(v_fails)[:400] or "eval_replay_mismatch"
                    r_uns["checks"] = list(r_uns.get("checks", ())) + [{"check": "eval_vs_verifier_consistency", "ok": False}]
                    r_sha = _hashlib.sha256(
                        _json.dumps(r_uns, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True).encode("utf-8")
                    ).hexdigest()
                    replay_receipt = {**r_uns, "receipt_sha256": r_sha}
                cat = FailureCategory.DIVERGED if (worker_error and "diverg" in worker_error.lower()) else FailureCategory.FAILED
                failure_id = self._record_failure(
                    failure_id=f"{round_id}:{proposal_id}:{task.task_id}".replace(" ", "_"),
                    category=cat,
                    component="unified_discovery_engine",
                    error_type="VERIFICATION_OR_EXECUTION_FAILED",
                    summary=f"worker_error={worker_error}; verifier_failures={v_fails}",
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
                            "failures": v_fails,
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
                effective_decision = v_report.decision.value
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
                            "receipt_sha256": None if replay_receipt is None else replay_receipt.get("receipt_sha256"),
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
                verification_decision=effective_decision,
                knowledge_status=knowledge_status,
                failure_id=failure_id,
                evidence_pointer=ev_ptr,
                wall_seconds=round(wall_s, 6),
                replay_receipt=replay_receipt,
            )

    def _collect_track_bundles(
        self,
        *,
        round_id: str,
        task: OptimizationTaskSpec,
        seed: int,
        seen_hashes: set[str],
        max_per_track: int = 2,
    ) -> list[DseCandidateBundle]:
        extra: list[DseCandidateBundle] = []

        def _add_prog(track_tag: str, idx: int, prog: AlgIRProgram, desc: str) -> None:
            ph = prog.structural_hash()
            if ph in seen_hashes:
                return
            try:
                bundle = self.dse._wrap_and_validate(
                    proposal_id=f"{round_id}:{track_tag}:{idx}",
                    raw_program=prog,
                    change_type=DseChangeType.TYPE_1_MACRO,
                    description=desc,
                )
                if bundle.program.structural_hash() not in seen_hashes:
                    seen_hashes.add(bundle.program.structural_hash())
                    seen_hashes.add(ph)
                    extra.append(bundle)
            except Exception:
                return

        sgnne = self.portfolio_tracks.get("SG-NNE")
        if sgnne is not None and hasattr(sgnne, "propose_programs"):
            for i, prog in enumerate(sgnne.propose_programs({"n_proposals": max_per_track}, seed=seed)[:max_per_track]):
                _add_prog("sgnne", i, prog, f"SG-NNE neuroevolution proposal {i}")

        ceoce = self.portfolio_tracks.get("CE-OCE")
        if ceoce is not None and hasattr(ceoce, "propose_programs"):
            ce_items = [r for r in self.failure_atlas.query() if r.get("task_family") == task.generator_family][-4:]
            summary = {"n_proposals": max_per_track, "counterexamples": ce_items}
            for i, prog in enumerate(ceoce.propose_programs(summary, seed=seed)[:max_per_track]):
                _add_prog("ceoce", i, prog, f"CE-OCE stepping-stone QD proposal {i}")

        wscps = self.portfolio_tracks.get("WS-CPS")
        if wscps is not None and hasattr(wscps, "wake_sleep_cycle"):
            mem_summary = {
                "task_family": task.generator_family,
                "n_proposals": max_per_track,
                "verified_entries": list(self._verified_trajectories)[-12:],
            }
            ws_res = wscps.wake_sleep_cycle(
                task.task_fingerprint_sha256(),
                mem_summary,
                list(self._verified_trajectories)[-12:],
                seed=seed,
            )
            for i, cand in enumerate(ws_res.get("warm_start_candidates", ())[:max_per_track]):
                try:
                    prog = AlgIRProgram.from_dict(cand["program_dict"])
                    _add_prog("wscps", i, prog, f"WS-CPS wake-sleep compositional proposal {i}")
                except Exception as exc:
                    logging.getLogger(__name__).debug("Skipping invalid WS-CPS candidate %d: %s", i, exc)
                    continue
        return extra

    def run_cycle(
        self,
        *,
        round_id: str = "r1",
        seed: int = 42,
        steps: int | None = None,
        lr: float | None = None,
        requested_backend: str = "compiled_numpy",
        top_k_prioritize: int = 2,
        extra_candidates: Sequence[DseCandidateBundle] | None = None,
        task_override: OptimizationTaskSpec | None = None,
        use_world_model: bool = True,
        update_world_model: bool = True,
        use_portfolio_tracks: bool = True,
        max_evals: int | None = None,
        strategic_max_tokens: int | None = None,
        mode: ExecutionMode = ExecutionMode.RESEARCH,
    ) -> dict[str, Any]:
        """Run one complete closed-loop discovery cycle with real verification & persistence."""
        if mode == ExecutionMode.BLIND_HOLDOUT:
            raise ValueError("Use evaluate_blind_holdout() for ExecutionMode.BLIND_HOLDOUT")
        if task_override is not None:
            if task_override.split_role in (SplitRole.SEALED_HOLDOUT, SplitRole.OOD_GENERATOR_HOLDOUT):
                raise HoldoutAccessError(
                    f"run_cycle refuses holdout split {task_override.split_role.value}; use evaluate_blind_holdout()"
                )
            if task_override.split_role == SplitRole.VALIDATION:
                raise DataLeakageError(
                    "run_cycle refuses SplitRole.VALIDATION task_override to prevent leakage into TRAIN memory/world_model"
                )
        mem_report = self.resource_v2.verify_enforcement()
        strategic_ctx = {
            "round_id": round_id,
            "seed": seed,
            "space_sha256": self.dse.current_space_sha256,
            "covered_families": sorted(self._covered_families),
        }
        if strategic_max_tokens is not None:
            s_max_tokens = require_int_not_bool(strategic_max_tokens, "strategic_max_tokens", min_value=0)
            s_roles: tuple[str, ...] = (
                ("PLANNER", "PROPOSER", "CRITIC")
                if isinstance(self.strategic_reasoner, MultiRoleStrategicReasoner)
                else ("PROPOSER",)
            )
        elif isinstance(self.strategic_reasoner, MultiRoleStrategicReasoner):
            s_max_tokens = 256
            s_roles = ("PLANNER", "PROPOSER", "CRITIC")
        else:
            s_max_tokens = 0
            s_roles = ("PROPOSER",)
        advice = self.strategic_reasoner.propose(
            strategic_ctx,
            allowed_roles=s_roles,
            max_tokens=s_max_tokens,
        )
        if task_override is not None:
            eff_steps = int(steps if steps is not None else getattr(task_override, "steps", 12))
            eff_lr = float(
                lr
                if lr is not None
                else getattr(
                    task_override,
                    "lr",
                    min(0.05, 0.5 / max(1.0, float(task_override.params.get("cond", 1.0)))),
                )
            )
            chal_spec = ChallengerTaskSpec(
                task_id=task_override.task_id,
                generator_family=task_override.generator_family,
                solvable_by_reference=self.challenger.verify_solvable_by_reference(
                    task_override,
                    steps=max(eff_steps, 12),
                    lr=eff_lr,
                ),
                diversity_score=1.0,
            )
            task = task_override
        else:
            frontier_summary = {
                "round_id": round_id,
                "covered_families": sorted(self._covered_families),
            }
            if extra_candidates is not None:
                chal_spec, task = self.challenger.emit_task(
                    frontier_summary,
                    seed=seed,
                    split_role=SplitRole.TRAIN,
                    family_index=abs(int(seed)),
                )
            else:
                chal_spec, task = self.challenger.emit_task(
                    frontier_summary, seed=seed, split_role=SplitRole.TRAIN
                )
            eff_steps = int(steps if steps is not None else getattr(task, "steps", 12))
            eff_lr = float(lr if lr is not None else getattr(task, "lr", 0.05))

        if extra_candidates is not None:
            bundles = list(extra_candidates)
        else:
            if isinstance(self.dse, CompositionalDseEngine):
                winner_progs = [p for p, _ in self._recent_winners]
                bundles = self.dse.propose_portfolio(
                    round_id=round_id,
                    seed=seed,
                    n_compositional=4,
                    winners=winner_progs,
                )
            else:
                bundles = self.dse.propose_portfolio(round_id=round_id)
            if use_portfolio_tracks:
                seen_hashes = {b.program.structural_hash() for b in bundles}
                bundles.extend(
                    self._collect_track_bundles(
                        round_id=round_id,
                        task=task,
                        seed=seed,
                        seen_hashes=seen_hashes,
                        max_per_track=2,
                    )
                )

        # Advisory policy/value check (strictly non-certifying).
        pv_estimates = self.policy_value_model.evaluate(
            {
                "task_fingerprint": task.task_fingerprint_sha256(),
                "remaining_budget_s": self.budget.max_wall_seconds,
                "candidate_features": {
                    b.program.structural_hash(): extract_discovery_features(b.program, task)
                    for b in bundles
                },
            },
            [b.program.structural_hash() for b in bundles],
        )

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
        executed_so_far = 0

        for rc in ranked:
            bundle = bundle_map[rc.proposal_id]
            budget_capped = max_evals is not None and executed_so_far >= max_evals
            if rc.decision == "DEFER_ADVISORY" or budget_capped:
                if budget_capped and rc.decision != "DEFER_ADVISORY" and use_world_model and hasattr(self.world_model, "record_budget_skip"):
                    self.world_model.record_budget_skip()
                # Record deferred/capped candidate honestly in FailureAtlas (never silently discarded!).
                fid = self._record_failure(
                    failure_id=f"{round_id}:{rc.proposal_id}:{task.task_id}:deferred".replace(" ", "_"),
                    category=FailureCategory.SKIPPED if (budget_capped and rc.decision != "DEFER_ADVISORY") else FailureCategory.SKIPPED_BY_WORLD_MODEL,
                    component="budget_cap" if (budget_capped and rc.decision != "DEFER_ADVISORY") else "world_model_advisory",
                    error_type="DEFERRED_BUDGET_CAP" if (budget_capped and rc.decision != "DEFER_ADVISORY") else "DEFERRED_ADVISORY",
                    summary=f"Advisory deferral by {self.world_model.model_version} (pred_score={rc.prediction.predicted_score:.4f}, std={rc.prediction.uncertainty_std:.4f}, budget_capped={budget_capped})",
                    task_family=task.generator_family,
                    metadata={"candidate_hash": rc.candidate_hash, "task_id": task.task_id, "budget_capped": budget_capped},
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
                steps=eff_steps,
                lr=eff_lr,
                requested_backend=requested_backend,
                mode=mode,
                ranking_decision=rc.decision,
                forced_eval_reason=rc.forced_eval_reason,
            )
            executed_so_far += 1
            outcomes.append(outcome)
            if outcome.improvement_score is not None and outcome.verification_decision == VerificationDecision.PASS.value:
                if rc.decision in ("PRIORITIZE", "EVALUATE_FORCED_PROMOTION", "EVALUATE_FORCED_UNCERTAINTY"):
                    best_prioritized_score = max(best_prioritized_score, outcome.improvement_score)
                elif rc.decision == "EVALUATE_AUDIT_SAMPLE" and math.isfinite(best_prioritized_score):
                    self.world_model.record_audit_outcome(
                        audited_score=outcome.improvement_score,
                        best_prioritized_score=best_prioritized_score,
                    )
                if task.split_role not in _FORBIDDEN_WORLD_MODEL_SPLITS:
                    if update_world_model:
                        self.world_model.observe(
                            program=bundle.program,
                            task=task,
                            score=outcome.improvement_score,
                            cost_s=outcome.wall_seconds,
                        )
                    self.policy_value_model.observe_outcome(rc.candidate_hash, outcome.improvement_score)
                    self._covered_families.add(task.generator_family)
                    self._recent_winners.append((bundle.program, outcome.improvement_score))
                    self._verified_trajectories.append(
                        {
                            "program_dict": bundle.program.to_dict(include_metadata=False),
                            "generator_family": task.generator_family,
                            "split_role": task.split_role.value,
                            "score": outcome.improvement_score,
                            "improvement_score": outcome.improvement_score,
                            "verified": True,
                        }
                    )
                    ceoce = self.portfolio_tracks.get("CE-OCE")
                    if ceoce is not None and hasattr(ceoce, "observe_elite"):
                        ceoce.observe_elite(bundle.program, outcome.improvement_score, operator=bundle.proposal.change_type.value)
                    self._experience_records.append(
                        {
                            "operator": "motif_inject" if "wscps" in rc.proposal_id else "egraph_rewrite",
                            "reward": outcome.improvement_score,
                            "validation_fitness": outcome.improvement_score,
                        }
                    )

        abstraction_summary: dict[str, Any] | None = None
        if extra_candidates is None and isinstance(self.dse, CompositionalDseEngine) and len(self._recent_winners) >= 2:
            abstraction_summary = self.dse.abstract_motifs_from_winners(
                list(self._recent_winners)[-12:],
                min_occurrences=2,
                round_id=round_id,
                seed=seed,
            )

        meta_track = self.portfolio_tracks.get("META-SEARCH")
        meta_policy_state = (
            meta_track.evolve_policy(list(self._experience_records))
            if meta_track is not None and hasattr(meta_track, "evolve_policy")
            else None
        )
        tta_track = self.portfolio_tracks.get("TTA")
        tta_obs = [
            {
                "loss_before": float(task.loss_fn(task.x0)),
                "loss_after": float(o.final_loss),
            }
            for o in outcomes
            if o.executed and o.final_loss is not None
        ]
        tta_state = (
            tta_track.adapt(tta_obs, max_steps=min(3, max(1, len(tta_obs))))
            if tta_track is not None and hasattr(tta_track, "adapt") and tta_obs
            else None
        )

        cycle_summary = {
            "round_id": round_id,
            "task": chal_spec.to_dict(),
            "split_role": task.split_role.value,
            "strategic_mode": advice.get("mode", "unknown"),
            "strategic_tokens_used": int(advice.get("tokens_used", 0)),
            "strategic_op_hints": list(advice.get("op_hints", ())),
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
            "policy_value_advisory_count": len(pv_estimates),
            "meta_search_policy": meta_policy_state,
            "tta_summary": tta_state,
            "dse_abstraction": None if abstraction_summary is None else {
                "motifs_discovered": len(abstraction_summary.get("motifs_discovered", ())),
                "motif_library_size": abstraction_summary.get("motif_library_size", 0),
            },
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
        steps: int | None = None,
        lr: float | None = None,
        requested_backend: str = "compiled_numpy",
    ) -> dict[str, Any]:
        """Evaluate candidates under enforced `ExecutionMode.BLIND_HOLDOUT` (0 CAS reads/writes)."""
        chal_spec, task = self.challenger.emit_task(
            {"round_id": round_id}, seed=seed, split_role=SplitRole.OOD_GENERATOR_HOLDOUT
        )
        eff_steps = int(steps if steps is not None else getattr(task, "steps", 12))
        eff_lr = float(lr if lr is not None else getattr(task, "lr", 0.02))
        before_audit = self.cas_cache.audit_counts()
        outcomes: list[CandidateOutcome] = []
        for bundle in candidates:
            outcomes.append(
                self._execute_and_verify_one(
                    round_id=round_id,
                    proposal_id=bundle.proposal.proposal_id,
                    program=bundle.program,
                    task=task,
                    steps=eff_steps,
                    lr=eff_lr,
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
        return self.evolution.evaluate_proposal(proposal, role=role)

    def rollback_config_evolution(
        self,
        *,
        expected_snapshot_id: str | None = None,
        role: AuthorityRole = AuthorityRole.PROMOTION_GATE,
    ) -> dict[str, Any]:
        return self.evolution.rollback(role=role, expected_snapshot_id=expected_snapshot_id)

    def verify_and_export(self, export_jsonl_path: str | Path) -> dict[str, Any]:
        """Run full O(N) WAL chain verification + deterministic JSONL export + replay parity check."""
        from .evidence import AppendOnlyEventLedger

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
            "policy_value_advisory_only": self.policy_value_model.advisory_only,
            "portfolio_tracks": {
                tid: (tr.ablation_state() if hasattr(tr, "ablation_state") else {"track_id": tid})
                for tid, tr in self.portfolio_tracks.items()
            },
            "algorithm_portfolio_arms": len(self.algorithm_portfolio.list_arms()),
            "challenger_train_families": sorted(self.challenger.train_families),
            "challenger_holdout_families": sorted(self.challenger.holdout_families),
            "resource_v2": self.resource_v2.snapshot(),
            "memory_report": self.resource_v2.verify_enforcement().to_dict(),
            "scheduler": self.scheduler.metrics(),
            "strategic": (
                self.strategic_reasoner.budget_status()
                if hasattr(self.strategic_reasoner, "budget_status")
                else {"mode": type(self.strategic_reasoner).__name__}
            ),
            "active_config_sha256": self.evolution.current_config_hash,
            "dse_space_sha256": self.dse.current_space_sha256,
        }
