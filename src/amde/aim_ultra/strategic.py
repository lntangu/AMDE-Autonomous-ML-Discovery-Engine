"""STR-001: Multi-role Strategic Reasoner runtime (strictly bounded, zero verifier/promotion authority).

Implements `StrategicReasonerContract` across all 6 bounded strategic roles:
  PLANNER, LITERATURE, PROPOSER, DESIGNER, IMPLEMENTER, CRITIC

Hard invariants:
- NEVER holds verification, certification, or promotion authority
  (`consensus_is_proof=False`, `can_certify=False`, `can_promote=False`).
- Strictly enforces `allowed_roles`, `max_tokens`, and `max_cost_usd` budgets.
- Runs cleanly offline via deterministic structured heuristics (zero network/secrets)
  OR optionally routes through an AMF `ModelPortfolio` + bounded local/mock predictor.
- Emits structured candidate proposals (`op_hints`, `hypothesis`, `critique`,
  `tokens_used`, `cost_usd`, `role_outputs`) validated against `OPERATOR_REGISTRY`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import inspect
import time
from typing import Any, Callable, Mapping, Sequence

from .amf.benchmark import BenchmarkTask, ModelOutput
from .amf.portfolio import ModelPortfolio, RoutingConstraints
from .contracts import (
    CanonicalRecord,
    ContractValidationError,
    DseChangeType,
    SCHEMA_VERSION,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
    safe_json_loads,
    scan_forbidden_keys,
    sha256_canonical,
    strict_canonical_json,
    utc_now_iso,
)
from .ir import OPERATOR_REGISTRY


class StrategicRole(str, Enum):
    PLANNER = "PLANNER"
    LITERATURE = "LITERATURE"
    PROPOSER = "PROPOSER"
    DESIGNER = "DESIGNER"
    IMPLEMENTER = "IMPLEMENTER"
    CRITIC = "CRITIC"


VALID_STRATEGIC_ROLES: tuple[str, ...] = tuple(r.value for r in StrategicRole)

_ROLE_TO_TASK_CATEGORY: dict[StrategicRole, str] = {
    StrategicRole.PLANNER: "experiment_planning",
    StrategicRole.LITERATURE: "long_context_analysis",
    StrategicRole.PROPOSER: "typed_algir_proposal",
    StrategicRole.DESIGNER: "algorithm_reasoning",
    StrategicRole.IMPLEMENTER: "structured_output_validity",
    StrategicRole.CRITIC: "failure_diagnosis",
}

_DEFAULT_ROLE_TOKENS: dict[StrategicRole, int] = {
    StrategicRole.PLANNER: 24,
    StrategicRole.LITERATURE: 24,
    StrategicRole.PROPOSER: 32,
    StrategicRole.DESIGNER: 24,
    StrategicRole.IMPLEMENTER: 24,
    StrategicRole.CRITIC: 24,
}


@dataclass(frozen=True)
class StrategicProposal(CanonicalRecord):
    """Advisory candidate proposal emitted by a strategic role (NEVER certified)."""

    proposal_id: str
    role: str
    op_hints: tuple[str, ...]
    hypothesis: str
    critique: str = ""
    dse_change_type: str = DseChangeType.TYPE_1_MACRO.value
    suggested_params: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.5
    requires_independent_verification: bool = True
    can_certify: bool = False
    can_promote: bool = False
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.proposal_id, "proposal_id", max_len=128)
        if self.role not in VALID_STRATEGIC_ROLES:
            raise ContractValidationError(f"Unknown strategic role: {self.role!r}")
        for op in self.op_hints:
            if op not in OPERATOR_REGISTRY:
                raise ContractValidationError(f"Invalid AlgIR op_hint {op!r}: not in OPERATOR_REGISTRY")
        require_non_empty_str(self.hypothesis, "hypothesis", max_len=2048)
        require_finite_float(self.confidence, "confidence", min_value=0.0, max_value=1.0)
        if self.can_certify or self.can_promote or not self.requires_independent_verification:
            raise ContractValidationError(
                "StrategicProposal cannot claim certification, promotion, or verification bypass authority"
            )
        object.__setattr__(self, "suggested_params", dict(self.suggested_params))
        scan_forbidden_keys(self.suggested_params)


@dataclass(frozen=True)
class RoleExecutionOutput(CanonicalRecord):
    """Bounded per-role output record."""

    role: str
    mode: str
    model_id: str | None
    summary: str
    op_hints: tuple[str, ...]
    hypothesis: str
    critique: str
    tokens_used: int
    cost_usd: float
    latency_ms: float
    can_certify: bool = False
    can_promote: bool = False
    recorded_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION


def _filter_valid_ops(raw_ops: Any) -> tuple[str, ...]:
    if raw_ops is None:
        return ()
    if isinstance(raw_ops, (str, bytes)) or not isinstance(raw_ops, Sequence):
        raise ContractValidationError(f"op_hints must be a sequence of operator names, got {type(raw_ops).__name__}")
    seen: set[str] = set()
    valid: list[str] = []
    for item in raw_ops:
        if isinstance(item, str) and item in OPERATOR_REGISTRY and item not in seen:
            seen.add(item)
            valid.append(item)
    return tuple(valid)


def _normalize_roles(allowed_roles: Sequence[str]) -> tuple[StrategicRole, ...]:
    if not isinstance(allowed_roles, Sequence) or isinstance(allowed_roles, (str, bytes)) or not allowed_roles:
        raise ContractValidationError("allowed_roles must be a non-empty sequence of strategic role names")
    out: list[StrategicRole] = []
    seen: set[StrategicRole] = set()
    for raw in allowed_roles:
        if not isinstance(raw, str):
            raise ContractValidationError(f"Strategic role must be str, got {type(raw).__name__}")
        norm = raw.strip().upper()
        try:
            role = StrategicRole(norm)
        except ValueError as exc:
            raise ContractValidationError(
                f"Unsupported strategic role {raw!r}; allowed={VALID_STRATEGIC_ROLES}"
            ) from exc
        if role not in seen:
            seen.add(role)
            out.append(role)
    return tuple(out)


class MultiRoleStrategicReasoner:
    """Bounded multi-role `StrategicReasonerContract` implementation (STR-001).

    Can operate:
    1. Purely offline via deterministic structured heuristics (zero network/secrets).
    2. Optionally backed by an AMF `ModelPortfolio` + local/injected `predictor`
       callable, strictly bounded by `max_tokens` and `max_cost_usd`.
    """

    can_certify: bool = False
    can_promote: bool = False
    consensus_is_proof: bool = False
    advisory_only: bool = True

    def __init__(
        self,
        *,
        portfolio: ModelPortfolio | None = None,
        predictor: Callable[..., Any] | None = None,
        max_cost_usd: float = 0.0,
        cumulative_max_tokens: int | None = None,
        routing_constraints: RoutingConstraints | None = None,
        seed: int = 42,
    ) -> None:
        self.portfolio = portfolio
        self.predictor = predictor
        self.max_cost_usd = require_finite_float(max_cost_usd, "max_cost_usd", min_value=0.0)
        if cumulative_max_tokens is not None:
            require_int_not_bool(cumulative_max_tokens, "cumulative_max_tokens", min_value=0)
        self.cumulative_max_tokens = cumulative_max_tokens
        self.routing_constraints = routing_constraints or RoutingConstraints(
            max_cost_per_1k_tokens_usd=self.max_cost_usd,
        )
        self.seed = require_int_not_bool(seed, "seed")
        self._total_tokens_used = 0
        self._total_cost_usd = 0.0
        self._call_count = 0

    @property
    def total_tokens_used(self) -> int:
        return self._total_tokens_used

    @property
    def total_cost_usd(self) -> float:
        return round(self._total_cost_usd, 8)

    @property
    def call_count(self) -> int:
        return self._call_count

    def budget_status(self) -> dict[str, Any]:
        return {
            "total_tokens_used": self._total_tokens_used,
            "cumulative_max_tokens": self.cumulative_max_tokens,
            "total_cost_usd": round(self._total_cost_usd, 8),
            "max_cost_usd": self.max_cost_usd,
            "call_count": self._call_count,
            "can_certify": False,
            "can_promote": False,
            "consensus_is_proof": False,
        }

    def _invoke_predictor(
        self,
        role: StrategicRole,
        context: Mapping[str, Any],
        *,
        model_id: str | None,
        remaining_tokens: int,
    ) -> dict[str, Any]:
        assert self.predictor is not None
        cat = _ROLE_TO_TASK_CATEGORY[role]
        prompt = (
            f"role={role.value} round={context.get('round_id', 'r1')} "
            f"family={context.get('task_family', 'unknown')} "
            f"space={str(context.get('space_sha256', ''))[:12]}"
        )
        sig = inspect.signature(self.predictor)
        params = list(sig.parameters.values())
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        param_names = {p.name for p in params}
        if accepts_kwargs or {"role", "context", "max_tokens"}.issubset(param_names):
            raw = self.predictor(
                role=role.value,
                context=dict(context),
                model_id=model_id,
                max_tokens=remaining_tokens,
            )
        elif len(params) == 1:
            # Compatible with AMFBenchmarkSuite `predict_fn(BenchmarkTask)` signature.
            p_ann = str(params[0].annotation)
            if "BenchmarkTask" in p_ann or params[0].name == "task":
                task = BenchmarkTask(
                    task_id=f"str_{role.value.lower()}_{self._call_count}",
                    category=cat,
                    prompt=prompt,
                    expected={"answer": "advisory"},
                    context_tokens_est=min(64, remaining_tokens),
                )
                raw = self.predictor(task)
            else:
                raw = self.predictor(
                    {
                        "role": role.value,
                        "task_category": cat,
                        "context": dict(context),
                        "model_id": model_id,
                        "max_tokens": remaining_tokens,
                    }
                )
        else:
            raw = self.predictor(role.value, dict(context))

        if isinstance(raw, ModelOutput):
            tokens_in = require_int_not_bool(raw.tokens_in, "ModelOutput.tokens_in", min_value=0)
            tokens_out = require_int_not_bool(raw.tokens_out, "ModelOutput.tokens_out", min_value=0)
            tokens = tokens_in + tokens_out
            cost = require_finite_float(raw.cost_usd, "ModelOutput.cost_usd", min_value=0.0)
            confidence = (
                0.5
                if raw.confidence is None
                else require_finite_float(raw.confidence, "ModelOutput.confidence", min_value=0.0, max_value=1.0)
            )
            if not isinstance(raw.text, str):
                raise ContractValidationError(f"ModelOutput.text must be str, got {type(raw.text).__name__}")
            if len(raw.text.encode("utf-8")) > 4 * 1024 * 1024:
                raise ContractValidationError("ModelOutput.text exceeds 4 MiB payload limit")
            parsed: dict[str, Any] = {}
            loaded: Any = None
            is_json = False
            try:
                loaded = safe_json_loads(raw.text)
                is_json = True
            except ValueError:
                parsed = {"summary": raw.text[:400]}
            if is_json:
                scan_forbidden_keys(loaded)
                if isinstance(loaded, Mapping):
                    parsed = dict(loaded)
                else:
                    parsed = {"summary": str(loaded)[:400]}
            raw_sparams = parsed.get("suggested_params", {})
            if raw_sparams is None:
                sparams: dict[str, Any] = {}
            elif isinstance(raw_sparams, Mapping):
                sparams = dict(raw_sparams)
                strict_canonical_json(sparams)
            else:
                raise ContractValidationError("suggested_params must be a mapping")
            return {
                "summary": str(parsed.get("summary") or raw.text[:300] or f"{role.value} model output"),
                "op_hints": _filter_valid_ops(parsed.get("op_hints", ())),
                "hypothesis": str(parsed.get("hypothesis") or f"{role.value} advisory proposal from {model_id or 'predictor'}"),
                "critique": str(parsed.get("critique") or ""),
                "suggested_params": sparams,
                "confidence": confidence,
                "tokens_used": max(1, tokens) if tokens > 0 else min(remaining_tokens, _DEFAULT_ROLE_TOKENS[role]),
                "cost_usd": cost,
            }

        if isinstance(raw, Mapping):
            scan_forbidden_keys(raw)
            tokens_raw = raw.get("tokens_used", _DEFAULT_ROLE_TOKENS[role])
            tokens_used = require_int_not_bool(tokens_raw, "tokens_used", min_value=0)
            cost_raw = raw.get("cost_usd", 0.0)
            cost_usd = require_finite_float(cost_raw, "cost_usd", min_value=0.0)
            conf_raw = raw.get("confidence", 0.6)
            confidence = require_finite_float(conf_raw, "confidence", min_value=0.0, max_value=1.0)
            raw_sparams = raw.get("suggested_params", {})
            if raw_sparams is None:
                sparams = {}
            elif isinstance(raw_sparams, Mapping):
                sparams = dict(raw_sparams)
                strict_canonical_json(sparams)
            else:
                raise ContractValidationError("suggested_params must be a mapping")
            return {
                "summary": str(raw.get("summary") or f"{role.value} output"),
                "op_hints": _filter_valid_ops(raw.get("op_hints", ())),
                "hypothesis": str(raw.get("hypothesis") or f"{role.value} advisory hypothesis"),
                "critique": str(raw.get("critique") or ""),
                "suggested_params": sparams,
                "confidence": confidence,
                "tokens_used": tokens_used,
                "cost_usd": cost_usd,
            }

        if isinstance(raw, str):
            if len(raw.encode("utf-8")) > 4 * 1024 * 1024:
                raise ContractValidationError("Predictor string output exceeds 4 MiB payload limit")
            loaded = None
            is_json = False
            try:
                loaded = safe_json_loads(raw)
                is_json = True
            except ValueError:
                pass
            if is_json:
                scan_forbidden_keys(loaded)
                if isinstance(loaded, Mapping):
                    tokens_used = require_int_not_bool(
                        loaded.get("tokens_used", min(remaining_tokens, _DEFAULT_ROLE_TOKENS[role])),
                        "tokens_used",
                        min_value=0,
                    )
                    cost_usd = require_finite_float(loaded.get("cost_usd", 0.0), "cost_usd", min_value=0.0)
                    confidence = require_finite_float(loaded.get("confidence", 0.5), "confidence", min_value=0.0, max_value=1.0)
                    raw_sparams = loaded.get("suggested_params", {})
                    if raw_sparams is None:
                        sparams = {}
                    elif isinstance(raw_sparams, Mapping):
                        sparams = dict(raw_sparams)
                        strict_canonical_json(sparams)
                    else:
                        raise ContractValidationError("suggested_params must be a mapping")
                    return {
                        "summary": str(loaded.get("summary") or raw[:300] or f"{role.value} output"),
                        "op_hints": _filter_valid_ops(loaded.get("op_hints", ())),
                        "hypothesis": str(loaded.get("hypothesis") or f"{role.value} advisory hypothesis"),
                        "critique": str(loaded.get("critique") or ""),
                        "suggested_params": sparams,
                        "confidence": confidence,
                        "tokens_used": tokens_used,
                        "cost_usd": cost_usd,
                    }
            return {
                "summary": raw[:400],
                "op_hints": (),
                "hypothesis": f"{role.value}: {raw[:240]}",
                "critique": "",
                "suggested_params": {},
                "confidence": 0.5,
                "tokens_used": min(remaining_tokens, _DEFAULT_ROLE_TOKENS[role]),
                "cost_usd": 0.0,
            }

        raise ContractValidationError(f"Unsupported predictor output type: {type(raw).__name__}")

    def _heuristic_role_output(
        self,
        role: StrategicRole,
        context: Mapping[str, Any],
        *,
        prior_proposals: Sequence[StrategicProposal],
    ) -> dict[str, Any]:
        family = str(context.get("task_family") or context.get("generator_family") or "generic")
        round_id = str(context.get("round_id") or "r1")
        failures = context.get("failures") or context.get("failure_summary") or ()
        raw_covered = context.get("covered_families")
        if raw_covered is None:
            covered_count = 0
        elif isinstance(raw_covered, (str, bytes)):
            covered_count = 1 if raw_covered.strip() else 0
        elif isinstance(raw_covered, (Sequence, set, frozenset, Mapping)):
            covered_count = len(raw_covered)
        else:
            covered_count = 0
        seed_val = int(context.get("seed", self.seed)) if not isinstance(context.get("seed"), bool) else self.seed

        is_ill_cond = any(tok in family.lower() for tok in ("ill", "rosenbrock", "anisotropic", "coupled"))
        is_noisy = any(tok in family.lower() for tok in ("noisy", "stochastic", "l1", "huber", "nonsmooth"))
        is_seq_failures = isinstance(failures, Sequence) and not isinstance(failures, (str, bytes))
        has_divergence = bool(failures) and any(
            "diverg" in str(item).lower() or "nan" in str(item).lower()
            for item in (failures if is_seq_failures else [failures])
        )

        if role == StrategicRole.PLANNER:
            ops = ("lerp", "rsqrt_safe", "clip_unit") if is_ill_cond else ("lerp", "sign", "tanh")
            hyp = (
                f"[{round_id}] Prioritize curvature-normalized momentum ({', '.join(ops)}) "
                f"for family={family!r}; covered={covered_count}."
            )
            return {
                "summary": f"Planned search allocation focusing on {family} with {ops}",
                "op_hints": ops,
                "hypothesis": hyp,
                "critique": "",
                "suggested_params": {"beta1": 0.9, "beta2": 0.99 if is_ill_cond else 0.95, "top_k": 3},
                "confidence": 0.72,
                "tokens_used": _DEFAULT_ROLE_TOKENS[role],
                "cost_usd": 0.0,
            }

        if role == StrategicRole.LITERATURE:
            ops = ("lerp", "square", "rsqrt_safe", "div_pos")
            return {
                "summary": "Retrieved deterministic AlgIR literature priors: RMS-preconditioned momentum & sign-descent",
                "op_hints": ops,
                "hypothesis": (
                    f"[{round_id}] Adaptive second-moment scaling via square+rsqrt_safe improves "
                    f"ill-conditioned trajectory stability without leaving Type-1 macro space."
                ),
                "critique": "",
                "suggested_params": {"beta1": 0.85, "beta2": 0.98, "eps": 1e-8},
                "confidence": 0.7,
                "tokens_used": _DEFAULT_ROLE_TOKENS[role],
                "cost_usd": 0.0,
            }

        if role == StrategicRole.PROPOSER:
            if has_divergence or is_noisy:
                ops = ("lerp", "softsign", "clip_sym")
                params = {"beta1": 0.85, "clip_bound": 1.0, "variant": "bounded_softsign_momentum"}
                hyp = (
                    f"[{round_id}] Propose bounded softsign+clip_sym update to damp gradient spikes on {family}."
                )
            elif is_ill_cond:
                ops = ("lerp", "square", "rsqrt_safe", "mul")
                params = {"beta1": 0.9, "beta2": 0.995, "variant": "preconditioned_rms_momentum"}
                hyp = (
                    f"[{round_id}] Propose RMS-preconditioned momentum for anisotropic/ill-conditioned {family}."
                )
            else:
                ops = ("lerp", "sign", "clip_unit") if (seed_val % 2 == 0) else ("lerp", "tanh", "rms_norm")
                params = {"beta1": 0.9, "variant": "sign_or_tanh_momentum"}
                hyp = f"[{round_id}] Propose normalized directional momentum ({', '.join(ops)}) on {family}."
            return {
                "summary": f"Proposed candidate family {params['variant']} using ops={ops}",
                "op_hints": ops,
                "hypothesis": hyp,
                "critique": "",
                "suggested_params": params,
                "confidence": 0.68,
                "tokens_used": _DEFAULT_ROLE_TOKENS[role],
                "cost_usd": 0.0,
            }

        if role == StrategicRole.DESIGNER:
            ops = ("lerp", "div_pos", "sqrt_abs", "clip_sym")
            return {
                "summary": "Structured m->v->delta DAG composition preserving live register flow and AST bounds",
                "op_hints": ops,
                "hypothesis": (
                    f"[{round_id}] Route gradient energy through v_expr (square+lerp) into delta_expr "
                    "via div_pos(..., sqrt_abs(v)) bounded by clip_sym."
                ),
                "critique": "",
                "suggested_params": {"max_depth": 5, "enforce_state_dependency": True},
                "confidence": 0.74,
                "tokens_used": _DEFAULT_ROLE_TOKENS[role],
                "cost_usd": 0.0,
            }

        if role == StrategicRole.IMPLEMENTER:
            ops = ("lerp", "mul", "rsqrt_safe", "neg")
            return {
                "summary": "Emitted canonical AlgIR v2 lowering hints (Type-1 macro, zero new expressive power claimed)",
                "op_hints": ops,
                "hypothesis": (
                    f"[{round_id}] Lower preconditioned momentum into canonical AlgIR v2 nodes "
                    "subject to IndependentVerificationAuthority."
                ),
                "critique": "",
                "suggested_params": {"dse_change_type": DseChangeType.TYPE_1_MACRO.value, "canonicalize": True},
                "confidence": 0.75,
                "tokens_used": _DEFAULT_ROLE_TOKENS[role],
                "cost_usd": 0.0,
            }

        # StrategicRole.CRITIC
        ops = ("clip_unit", "clip_sym", "rsqrt_safe")
        n_props = len(prior_proposals)
        critique = (
            f"[{round_id}] Critic audit across {n_props} prior proposal(s): enforce clip_unit/clip_sym bounds, "
            "reject unscaled square divisions, and require IndependentVerificationAuthority + blind holdout isolation; "
            "strategic consensus is NOT proof."
        )
        return {
            "summary": critique,
            "op_hints": ops,
            "hypothesis": f"[{round_id}] Bound step magnitude with clip_sym/clip_unit to prevent divergence.",
            "critique": critique,
            "suggested_params": {"require_clip": True, "consensus_is_proof": False},
            "confidence": 0.8,
            "tokens_used": _DEFAULT_ROLE_TOKENS[role],
            "cost_usd": 0.0,
        }

    def propose(
        self,
        context: Mapping[str, Any],
        *,
        allowed_roles: Sequence[str],
        max_tokens: int = 512,
        max_cost_usd: float | None = None,
    ) -> dict[str, Any]:
        """Run bounded multi-role strategic reasoning within strict role/token/cost caps."""
        if not isinstance(context, Mapping):
            raise ContractValidationError("context must be a mapping")
        scan_forbidden_keys(context)
        roles = _normalize_roles(allowed_roles)
        budget_tokens = require_int_not_bool(max_tokens, "max_tokens", min_value=0, max_value=1_000_000)
        cum_cost_rem = max(0.0, self.max_cost_usd - self._total_cost_usd)
        eff_max_cost = (
            cum_cost_rem
            if max_cost_usd is None
            else min(cum_cost_rem, require_finite_float(max_cost_usd, "max_cost_usd", min_value=0.0))
        )
        remaining_cost = max(0.0, eff_max_cost)
        if self.cumulative_max_tokens is not None:
            cum_rem = max(0, self.cumulative_max_tokens - self._total_tokens_used)
            budget_tokens = min(budget_tokens, cum_rem)
        remaining_tokens = budget_tokens
        self._call_count += 1

        if remaining_tokens == 0:
            return {
                "mode": "budget_exhausted",
                "roles_executed": [],
                "role_outputs": {},
                "proposals": [],
                "op_hints": [],
                "hypothesis": "",
                "critique": "",
                "tokens_used": 0,
                "cost_usd": 0.0,
                "budget_remaining": {"tokens": 0, "cost_usd": round(remaining_cost, 8)},
                "selected_model_id": None,
                "consensus_is_proof": False,
                "can_certify": False,
                "can_promote": False,
            }

        role_outputs: dict[str, dict[str, Any]] = {}
        proposals: list[StrategicProposal] = []
        roles_executed: list[str] = []
        all_op_hints: list[str] = []
        seen_ops: set[str] = set()
        hypotheses: list[str] = []
        critiques: list[str] = []
        used_tokens = 0
        used_cost = 0.0
        selected_models: list[str] = []
        mode_used = "offline_heuristic"

        for role in roles:
            min_needed = _DEFAULT_ROLE_TOKENS[role]
            if remaining_tokens < min_needed and self.predictor is None:
                # Strict token budget enforcement: do not exceed max_tokens.
                break
            if remaining_tokens <= 0:
                break

            t0 = time.perf_counter()
            chosen_model_id: str | None = None
            role_mode = "offline_heuristic"

            if self.portfolio is not None:
                cat = _ROLE_TO_TASK_CATEGORY[role]
                max_per_1k = min(
                    self.routing_constraints.max_cost_per_1k_tokens_usd,
                    (remaining_cost * 1000.0 / max(1, remaining_tokens)) if remaining_cost > 0 else 0.0,
                )
                r_constraints = RoutingConstraints(
                    max_latency_ms=self.routing_constraints.max_latency_ms,
                    max_cost_per_1k_tokens_usd=max(0.0, max_per_1k),
                    max_ram_mib=self.routing_constraints.max_ram_mib,
                    max_uncertainty=self.routing_constraints.max_uncertainty,
                    require_hardware=self.routing_constraints.require_hardware,
                )
                decision = self.portfolio.route(cat, constraints=r_constraints)
                chosen_model_id = decision.selected_model_id

            if self.predictor is not None and (self.portfolio is None or chosen_model_id is not None):
                res = self._invoke_predictor(
                    role,
                    context,
                    model_id=chosen_model_id,
                    remaining_tokens=remaining_tokens,
                )
                role_mode = "amf_routed" if chosen_model_id is not None else "predictor_local"
                mode_used = role_mode
            else:
                res = self._heuristic_role_output(role, context, prior_proposals=proposals)

            tok = int(res["tokens_used"])
            cost = float(res["cost_usd"])
            if tok > remaining_tokens or cost > remaining_cost + 1e-12:
                # Fail closed on budget overrun: clip/reject role execution cleanly without claiming selected model.
                break
            if chosen_model_id is not None:
                selected_models.append(chosen_model_id)

            remaining_tokens -= tok
            remaining_cost = max(0.0, remaining_cost - cost)
            used_tokens += tok
            used_cost += cost
            lat_ms = round(max(0.0, (time.perf_counter() - t0) * 1000.0), 4)

            op_hints = tuple(res["op_hints"])
            for op in op_hints:
                if op not in seen_ops:
                    seen_ops.add(op)
                    all_op_hints.append(op)

            hyp = str(res["hypothesis"]).strip() or f"{role.value} advisory note"
            crit = str(res["critique"]).strip()
            if hyp:
                hypotheses.append(hyp)
            if crit:
                critiques.append(crit)

            roles_executed.append(role.value)
            rec_out = RoleExecutionOutput(
                role=role.value,
                mode=role_mode,
                model_id=chosen_model_id,
                summary=str(res["summary"])[:1024],
                op_hints=op_hints,
                hypothesis=hyp[:2048],
                critique=crit[:2048],
                tokens_used=tok,
                cost_usd=round(cost, 8),
                latency_ms=lat_ms,
            )
            role_outputs[role.value] = rec_out.to_dict()

            pid = f"str_{self._call_count}_{role.value.lower()}_{sha256_canonical({'r': role.value, 'ops': op_hints, 'h': hyp})[:8]}"
            prop = StrategicProposal(
                proposal_id=pid,
                role=role.value,
                op_hints=op_hints,
                hypothesis=hyp[:2048],
                critique=crit[:2048],
                dse_change_type=str(
                    res["suggested_params"].get("dse_change_type", DseChangeType.TYPE_1_MACRO.value)
                )
                if res["suggested_params"].get("dse_change_type")
                in (DseChangeType.TYPE_1_MACRO.value, DseChangeType.TYPE_2_COMPRESSIVE_ABSTRACTION.value)
                else DseChangeType.TYPE_1_MACRO.value,
                suggested_params=dict(res["suggested_params"]),
                confidence=float(res["confidence"]),
            )
            proposals.append(prop)

        self._total_tokens_used += used_tokens
        self._total_cost_usd += used_cost

        return {
            "mode": mode_used if roles_executed else "budget_exhausted",
            "roles_executed": roles_executed,
            "role_outputs": role_outputs,
            "proposals": [p.to_dict() for p in proposals],
            "op_hints": all_op_hints,
            "hypothesis": " | ".join(hypotheses),
            "critique": " | ".join(critiques),
            "tokens_used": used_tokens,
            "cost_usd": round(used_cost, 8),
            "budget_remaining": {
                "tokens": remaining_tokens,
                "cost_usd": round(remaining_cost, 8),
            },
            "selected_model_id": selected_models[0] if selected_models else None,
            "consensus_is_proof": False,
            "can_certify": False,
            "can_promote": False,
        }


__all__ = [
    "MultiRoleStrategicReasoner",
    "RoleExecutionOutput",
    "StrategicProposal",
    "StrategicRole",
    "VALID_STRATEGIC_ROLES",
]
