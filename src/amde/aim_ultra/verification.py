"""Independent Verification Authority for AIM ULTRA.

Critical trust boundary:
- Contains an independently implemented pure-Python scalar AST evaluator that NEVER imports or
  calls ir.py's NumPy evaluator or CompiledNumpyAlgIR.
- Determinism self-check is explicitly separated from independent semantic verification.
- Proposers, LLMs, trainers, and candidate runners cannot modify verifier policy or thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from .contracts import (
    AuthorityRole,
    BackendKind,
    BackendRecord,
    CanonicalRecord,
    EvidencePointer,
    ResourceBudget,
    ResourceSnapshot,
    SCHEMA_VERSION,
    VerificationDecision,
    VerificationPolicy,
    assert_authority,
)
from .artifacts import ArtifactStore
from .ir import (
    AlgIRProgram,
    OptimizerState,
    canonicalize_program,
    negotiate_backend,
    step_program_reference,
    validate_program,
)
from .isolation import run_isolated_candidate_worker
from .resource_v2 import ResourceControllerV2

if TYPE_CHECKING:
    from .evidence import AppendOnlyEventLedger
    from .ledger_wal import WalEventLedger
    from .resources import CentralResourceController

_IND_EPS = 1e-8
_IND_MAX_ABS = 1e12


# ---------------------------------------------------------------------------
# Independent pure-Python scalar reference semantics (ZERO reuse of ir.py eval)
# ---------------------------------------------------------------------------


def _ind_eval_vec(
    node: Mapping[str, Any],
    vec_env: Mapping[str, list[float]],
    dim: int,
    memo: dict[tuple[int, str], Any],
) -> list[float]:
    key = (id(node), "vec")
    if key in memo:
        return memo[key]
    op = node["op"]
    if op == "var":
        name = str(node["name"])
        if name in vec_env:
            res = list(vec_env[name])
            memo[key] = res
            return res
    res = [_ind_eval_scalar(node, i, vec_env, dim, memo) for i in range(dim)]
    memo[key] = res
    return res


def _ind_eval_scalar(
    node: Mapping[str, Any],
    idx: int,
    vec_env: Mapping[str, list[float]],
    dim: int,
    memo: dict[tuple[int, str], Any] | None = None,
) -> float:
    if memo is None:
        memo = {}
    op = node["op"]
    if op == "const":
        return float(node["value"])
    if op == "var":
        name = str(node["name"])
        if name in vec_env:
            val = vec_env[name]
            return float(val[idx]) if isinstance(val, list) else float(val)
        raise ValueError(f"Independent evaluator unknown var: {name!r}")

    args = node["args"]
    if op == "neg":
        return -_ind_eval_scalar(args[0], idx, vec_env, dim, memo)
    if op == "abs":
        return abs(_ind_eval_scalar(args[0], idx, vec_env, dim, memo))
    if op == "sign":
        v = _ind_eval_scalar(args[0], idx, vec_env, dim, memo)
        if math.isnan(v):
            return math.nan
        return 1.0 if v > 0.0 else (-1.0 if v < 0.0 else 0.0)
    if op == "sqrt_abs":
        return math.sqrt(abs(_ind_eval_scalar(args[0], idx, vec_env, dim, memo)))
    if op == "rsqrt_safe":
        return 1.0 / math.sqrt(abs(_ind_eval_scalar(args[0], idx, vec_env, dim, memo)) + _IND_EPS)
    if op == "square":
        v = _ind_eval_scalar(args[0], idx, vec_env, dim, memo)
        if math.isnan(v):
            return math.nan
        if v > 1e6:
            v = 1e6
        elif v < -1e6:
            v = -1e6
        return v * v
    if op == "tanh":
        return math.tanh(_ind_eval_scalar(args[0], idx, vec_env, dim, memo))
    if op == "softsign":
        v = _ind_eval_scalar(args[0], idx, vec_env, dim, memo)
        return v / (1.0 + abs(v))
    if op == "log1p_abs":
        return math.log1p(abs(_ind_eval_scalar(args[0], idx, vec_env, dim, memo)))
    if op == "clip_unit":
        v = _ind_eval_scalar(args[0], idx, vec_env, dim, memo)
        if math.isnan(v):
            return math.nan
        return -1.0 if v < -1.0 else (1.0 if v > 1.0 else v)
    if op == "exp_neg":
        v = abs(_ind_eval_scalar(args[0], idx, vec_env, dim, memo))
        if math.isnan(v):
            return math.nan
        return math.exp(-(80.0 if v > 80.0 else v))

    if op in ("rms_norm", "mean_abs", "max_abs", "mean_dot"):
        rkey = (id(node), "red")
        if rkey in memo:
            return memo[rkey]
        if op == "rms_norm":
            xs = _ind_eval_vec(args[0], vec_env, dim, memo)
            s = 0.0
            for item in xs:
                s += item * item
            rval = math.sqrt(s / float(dim) + _IND_EPS)
        elif op == "mean_abs":
            xs = _ind_eval_vec(args[0], vec_env, dim, memo)
            rval = sum(abs(item) for item in xs) / float(dim)
        elif op == "max_abs":
            xs = _ind_eval_vec(args[0], vec_env, dim, memo)
            if any(math.isnan(item) for item in xs):
                rval = math.nan
            else:
                rval = max(abs(item) for item in xs)
        else:
            a_xs = _ind_eval_vec(args[0], vec_env, dim, memo)
            b_xs = _ind_eval_vec(args[1], vec_env, dim, memo)
            rval = sum(a * b for a, b in zip(a_xs, b_xs)) / float(dim)
        memo[rkey] = rval
        return rval

    if op == "add":
        return _ind_eval_scalar(args[0], idx, vec_env, dim, memo) + _ind_eval_scalar(args[1], idx, vec_env, dim, memo)
    if op == "sub":
        return _ind_eval_scalar(args[0], idx, vec_env, dim, memo) - _ind_eval_scalar(args[1], idx, vec_env, dim, memo)
    if op == "mul":
        return _ind_eval_scalar(args[0], idx, vec_env, dim, memo) * _ind_eval_scalar(args[1], idx, vec_env, dim, memo)
    if op == "div_pos":
        a = _ind_eval_scalar(args[0], idx, vec_env, dim, memo)
        b = _ind_eval_scalar(args[1], idx, vec_env, dim, memo)
        return a / (abs(b) + _IND_EPS)
    if op == "max":
        a = _ind_eval_scalar(args[0], idx, vec_env, dim, memo)
        b = _ind_eval_scalar(args[1], idx, vec_env, dim, memo)
        if math.isnan(a) or math.isnan(b):
            return math.nan
        return a if a >= b else b
    if op == "min":
        a = _ind_eval_scalar(args[0], idx, vec_env, dim, memo)
        b = _ind_eval_scalar(args[1], idx, vec_env, dim, memo)
        if math.isnan(a) or math.isnan(b):
            return math.nan
        return a if a <= b else b
    if op == "clip_sym":
        a = _ind_eval_scalar(args[0], idx, vec_env, dim, memo)
        b = abs(_ind_eval_scalar(args[1], idx, vec_env, dim, memo))
        if math.isnan(a) or math.isnan(b):
            return math.nan
        bound = b + _IND_EPS
        return -bound if a < -bound else (bound if a > bound else a)
    if op == "lerp":
        a = _ind_eval_scalar(args[0], idx, vec_env, dim, memo)
        b = _ind_eval_scalar(args[1], idx, vec_env, dim, memo)
        w = _ind_eval_scalar(args[2], idx, vec_env, dim, memo)
        if math.isnan(a) or math.isnan(b) or math.isnan(w):
            return math.nan
        w = 0.0 if w < 0.0 else (1.0 if w > 1.0 else w)
        return (1.0 - w) * a + w * b

    raise ValueError(f"Independent evaluator unsupported op: {op!r}")


def independent_scalar_step(
    program_dict: Mapping[str, Any],
    *,
    x: Sequence[float],
    m: Sequence[float],
    v: Sequence[float],
    prev_g: Sequence[float],
    prev_x: Sequence[float],
    grad: Sequence[float],
    t: int,
    lr: float,
    max_abs_bound: float = _IND_MAX_ABS,
) -> dict[str, Any]:
    """Pure-Python scalar reference step computed directly from AST dict with memoized reductions."""
    dim = len(x)
    x_l = [float(val) for val in x]
    m_l = [float(val) for val in m]
    v_l = [float(val) for val in v]
    pg_l = [float(val) for val in prev_g]
    px_l = [float(val) for val in prev_x]
    g_l = [float(val) for val in grad]

    gn = math.sqrt(sum(val * val for val in g_l) / float(dim) + _IND_EPS)
    xn = math.sqrt(sum(val * val for val in x_l) / float(dim) + _IND_EPS)
    env: dict[str, Any] = {
        "g": g_l,
        "x": x_l,
        "m": m_l,
        "v": v_l,
        "prev_g": pg_l,
        "prev_x": px_l,
        "t": float(t + 1),
        "lr": float(lr),
        "gn": gn,
        "xn": xn,
    }
    m_memo: dict[tuple[int, str], Any] = {}
    v_memo: dict[tuple[int, str], Any] = {}
    new_m = [_ind_eval_scalar(program_dict["m_expr"], i, env, dim, m_memo) for i in range(dim)]
    new_v = [_ind_eval_scalar(program_dict["v_expr"], i, env, dim, v_memo) for i in range(dim)]
    for label, arr in (("new_m", new_m), ("new_v", new_v)):
        if any((not math.isfinite(val)) or abs(val) > max_abs_bound for val in arr):
            raise RuntimeError(f"Independent evaluator divergence in {label}")
    d_env = dict(env)
    d_env["m"] = new_m
    d_env["v"] = new_v
    d_memo: dict[tuple[int, str], Any] = {}
    delta = [_ind_eval_scalar(program_dict["delta_expr"], i, d_env, dim, d_memo) for i in range(dim)]
    if any((not math.isfinite(val)) or abs(val) > max_abs_bound for val in delta):
        raise RuntimeError("Independent evaluator divergence in delta")
    new_x = [x_l[i] - float(lr) * delta[i] for i in range(dim)]
    if any((not math.isfinite(val)) or abs(val) > max_abs_bound for val in new_x):
        raise RuntimeError("Independent evaluator divergence in new_x")
    return {"x": new_x, "m": new_m, "v": new_v, "t": t + 1}


def _max_state_diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    worst = 0.0
    for key in ("x", "m", "v"):
        seq_a = a[key]
        seq_b = b[key]
        if len(seq_a) != len(seq_b):
            return math.inf
        for va, vb in zip(seq_a, seq_b, strict=True):
            fa = float(va)
            fb = float(vb)
            if not (math.isfinite(fa) and math.isfinite(fb)):
                return math.inf
            d = abs(fa - fb)
            if not math.isfinite(d):
                return math.inf
            if d > worst:
                worst = d
    return worst


def _within_state_tol(
    cand: Mapping[str, Any],
    ref: Mapping[str, Any],
    *,
    abs_tol: float,
    rel_tol: float,
) -> tuple[bool, float]:
    """Check elementwise `|cand - ref| <= abs_tol + rel_tol * max(|cand|, |ref|)`.

    Returns `(passed, max_abs_diff)`. Non-finite values or mismatched lengths fail closed.
    """
    worst_abs = 0.0
    passed = True
    a_tol = float(abs_tol)
    r_tol = float(rel_tol)
    for key in ("x", "m", "v"):
        seq_c = cand[key]
        seq_r = ref[key]
        if len(seq_c) != len(seq_r):
            return False, math.inf
        for vc, vr in zip(seq_c, seq_r, strict=True):
            fc = float(vc)
            fr = float(vr)
            if not (math.isfinite(fc) and math.isfinite(fr)):
                return False, math.inf
            d = abs(fc - fr)
            if not math.isfinite(d):
                return False, math.inf
            if d > worst_abs:
                worst_abs = d
            if d > a_tol + r_tol * max(abs(fc), abs(fr)):
                passed = False
    return passed, worst_abs


def _formal_interval_bound(expr_dict: Mapping[str, Any]) -> tuple[float, float] | None:
    """Conservative formal range proof for bounded-output AlgIR expressions (None = unbounded)."""
    op = expr_dict["op"]
    if op == "const":
        val = float(expr_dict["value"])
        return (val, val)
    if op == "var":
        return None
    args = expr_dict["args"]
    if op in ("sign", "clip_unit", "tanh", "softsign"):
        return (-1.0, 1.0)
    if op == "exp_neg":
        return (0.0, 1.0)
    if op == "abs":
        sub = _formal_interval_bound(args[0])
        if sub is None:
            return (0.0, float("inf"))
        lo, hi = sub
        if lo >= 0.0:
            return (lo, hi)
        if hi <= 0.0:
            return (-hi, -lo)
        return (0.0, max(-lo, hi))
    if op == "neg":
        sub = _formal_interval_bound(args[0])
        return None if sub is None else (-sub[1], -sub[0])
    if op == "lerp":
        ba = _formal_interval_bound(args[0])
        bb = _formal_interval_bound(args[1])
        if ba is not None and bb is not None:
            return (min(ba[0], bb[0]), max(ba[1], bb[1]))
    if op == "add":
        ba = _formal_interval_bound(args[0])
        bb = _formal_interval_bound(args[1])
        if ba is not None and bb is not None and all(math.isfinite(x) for x in ba + bb):
            return (ba[0] + bb[0], ba[1] + bb[1])
    if op == "mul":
        ba = _formal_interval_bound(args[0])
        bb = _formal_interval_bound(args[1])
        if ba is not None and bb is not None and all(math.isfinite(x) for x in ba + bb):
            prods = (ba[0] * bb[0], ba[0] * bb[1], ba[1] * bb[0], ba[1] * bb[1])
            return (min(prods), max(prods))
    return None


def verify_native_differential(
    program: AlgIRProgram,
    *,
    backends: Sequence[str] = ("rust_native", "native_c"),
    x0: Sequence[float] | None = None,
    weights: Sequence[float] | None = None,
    target: Sequence[float] | None = None,
    steps: int = 6,
    lr: float = 0.05,
    abs_tol: float = 1e-12,
    rel_tol: float = 1e-10,
    max_value_bound: float = _IND_MAX_ABS,
    resource_controller: ResourceControllerV2 | CentralResourceController | None = None,
) -> dict[str, Any]:
    """Cross-check pure-Python `independent_scalar_step` against optional native backends.

    Native backends can corroborate or detect numerical drift, but NEVER weaken or replace
    pure-Python scalar verification authority. Unavailable or v2-incompatible programs fall
    back cleanly with explicit `fallback_from` / `fallback_reason` status.
    """
    prog_dict = program.to_dict(include_metadata=False)
    x_arr = np.asarray(x0 if x0 is not None else np.linspace(-1.0, 1.2, 6), dtype=np.float64)
    dim = int(x_arr.size)
    w_arr = np.asarray(weights if weights is not None else np.geomspace(1.0, 8.0, dim), dtype=np.float64)
    t_arr = np.asarray(target if target is not None else np.zeros(dim), dtype=np.float64)

    results: list[dict[str, Any]] = []
    any_native = False
    all_passed = True
    overall_worst = 0.0

    for req in backends:
        entry: dict[str, Any] = {
            "requested_backend": req,
            "backend_id": None,
            "backend_kind": None,
            "native_executed": False,
            "fallback_from": None,
            "fallback_reason": None,
            "max_abs_err": None,
            "passed": False,
            "error": None,
        }
        try:
            rec, runner = negotiate_backend(
                req,
                require_conformance=True,
                probe_optional_native=True,
                program=program,
                resource_controller=resource_controller,
            )
            native_exec = rec.backend_kind in (BackendKind.RUST_NATIVE, BackendKind.NATIVE_C)
            entry["backend_id"] = rec.backend_id
            entry["backend_kind"] = rec.backend_kind.value
            entry["native_executed"] = native_exec
            entry["fallback_from"] = rec.fallback_from
            entry["fallback_reason"] = rec.fallback_reason

            st_nat = OptimizerState.zeros_like(x_arr)
            st_ind: dict[str, Any] = {
                "x": x_arr.tolist(),
                "m": [0.0] * dim,
                "v": [0.0] * dim,
                "prev_g": [0.0] * dim,
                "prev_x": x_arr.tolist(),
                "t": 0,
            }
            worst = 0.0
            tol_ok = True
            runtime_fb_reason: str | None = None
            fb_getter = getattr(runner, "last_fallback_reason", None)
            for _ in range(max(1, int(steps))):
                g_np = w_arr * (st_nat.x - t_arr)
                g_ind = [float(w_arr[i]) * (st_ind["x"][i] - float(t_arr[i])) for i in range(dim)]
                nxt_nat = runner(program, st_nat, g_np, lr)
                if callable(fb_getter):
                    rt_reason = fb_getter()
                    if rt_reason:
                        runtime_fb_reason = str(rt_reason)
                nxt_ind = independent_scalar_step(
                    prog_dict,
                    x=st_ind["x"],
                    m=st_ind["m"],
                    v=st_ind["v"],
                    prev_g=st_ind["prev_g"],
                    prev_x=st_ind["prev_x"],
                    grad=g_ind,
                    t=st_ind["t"],
                    lr=lr,
                    max_abs_bound=max_value_bound,
                )
                step_ok, step_diff = _within_state_tol(
                    {"x": nxt_nat.x.tolist(), "m": nxt_nat.m.tolist(), "v": nxt_nat.v.tolist()},
                    nxt_ind,
                    abs_tol=abs_tol,
                    rel_tol=rel_tol,
                )
                if not math.isfinite(step_diff):
                    worst = math.inf
                    tol_ok = False
                    break
                worst = max(worst, step_diff)
                if not step_ok:
                    tol_ok = False
                st_nat = nxt_nat
                st_ind = {
                    "x": nxt_ind["x"],
                    "m": nxt_ind["m"],
                    "v": nxt_ind["v"],
                    "prev_g": g_ind,
                    "prev_x": st_ind["x"],
                    "t": nxt_ind["t"],
                }

            if runtime_fb_reason is not None and entry["native_executed"]:
                entry["native_executed"] = False
                entry["fallback_from"] = req
                entry["fallback_reason"] = runtime_fb_reason
            if entry["native_executed"]:
                any_native = True

            passed = math.isfinite(worst) and tol_ok
            entry["max_abs_err"] = None if not math.isfinite(worst) else worst
            entry["passed"] = passed
            if math.isfinite(worst):
                overall_worst = max(overall_worst, worst)
            else:
                overall_worst = math.inf
            if not passed:
                all_passed = False
                entry["error"] = f"mismatch_exceeds_tol:max_abs_err={worst!r},abs_tol={abs_tol!r},rel_tol={rel_tol!r}"
        except Exception as exc:
            all_passed = False
            overall_worst = math.inf
            entry["passed"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        results.append(entry)

    return {
        "all_passed": all_passed,
        "any_native_executed": any_native,
        "max_abs_err": None if not math.isfinite(overall_worst) else overall_worst,
        "checked_backends": results,
    }


@dataclass(frozen=True)
class VerificationReport(CanonicalRecord):
    decision: VerificationDecision
    candidate_hash: str
    policy_hash: str
    backend: BackendRecord
    schema_and_cost_passed: bool
    isolation_passed: bool | None
    resource_compliant: bool | None
    determinism_check_passed: bool
    independent_reference_passed: bool
    differential_check_passed: bool
    property_tests_passed: bool
    metamorphic_tests_passed: bool
    formal_bounds_summary: dict[str, Any]
    empirical_passed: bool | None
    max_ind_diff: float | None
    max_diff_backend_diff: float | None
    failures: tuple[str, ...]
    test_scope: dict[str, Any]
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]
    resource_snapshot: ResourceSnapshot | None
    evidence_pointers: tuple[EvidencePointer, ...] = ()
    schema_version: str = SCHEMA_VERSION


class IndependentVerificationAuthority:
    """Authority-separated verifier enforcing independent semantics, isolation, and policy immutability."""

    def __init__(
        self,
        policy: VerificationPolicy | None = None,
        *,
        resource_controller: ResourceControllerV2 | CentralResourceController | None = None,
        artifact_store: ArtifactStore | None = None,
        ledger: AppendOnlyEventLedger | WalEventLedger | None = None,
    ) -> None:
        self._policy = policy or VerificationPolicy()
        self._policy_hash = self._policy.content_hash()
        self.resource_controller: ResourceControllerV2 | CentralResourceController = (
            resource_controller if resource_controller is not None else ResourceControllerV2.from_budget()
        )
        self.artifact_store = artifact_store
        self.ledger = ledger

    @property
    def policy(self) -> VerificationPolicy:
        return self._policy

    @property
    def policy_hash(self) -> str:
        return self._policy_hash

    def update_policy(self, new_policy: VerificationPolicy, *, role: AuthorityRole) -> str:
        """Only VERIFIER or PROMOTION_GATE may change policy; untrusted roles are blocked."""
        assert_authority(role, (AuthorityRole.VERIFIER, AuthorityRole.PROMOTION_GATE), "update_verifier_policy")
        self._policy = new_policy
        self._policy_hash = new_policy.content_hash()
        return self._policy_hash

    def verify_candidate(
        self,
        program: AlgIRProgram,
        *,
        requested_backend: str = "compiled_numpy",
        test_task_weights: Sequence[float] | None = None,
        test_task_target: Sequence[float] | None = None,
        test_x0: Sequence[float] | None = None,
        steps: int = 12,
        lr: float = 0.05,
        baseline_final_loss: float | None = None,
        use_isolated_worker: bool = True,
        cross_check_v6: bool = False,
        cross_check_native: bool = True,
        task_spec: Mapping[str, Any] | None = None,
    ) -> VerificationReport:
        import hashlib
        import json as _json
        import platform as _platform
        import sys as _sys

        failures: list[str] = []
        policy = self._policy
        cand_hash = program.structural_hash()
        backend_rec, runner = negotiate_backend(
            requested_backend,
            probe_optional_native=True,
            program=program,
            resource_controller=self.resource_controller,
        )

        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1 or steps > 2000:
            failures.append(f"invalid_steps:{steps!r} (must be int 1..2000)")
        if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(float(lr)) or float(lr) < 0.0:
            failures.append(f"invalid_lr:{lr!r}")

        schema_ok = True
        try:
            cost_report = validate_program(program)
        except Exception as exc:
            schema_ok = False
            cost_report = None
            failures.append(f"schema_or_cost:{exc}")

        dim = len(test_x0) if test_x0 is not None else 6
        weights = np.asarray(test_task_weights if test_task_weights is not None else np.geomspace(1.0, 8.0, dim), dtype=np.float64)
        target = np.asarray(test_task_target if test_task_target is not None else np.zeros(dim), dtype=np.float64)
        x0 = np.asarray(test_x0 if test_x0 is not None else np.linspace(-1.0, 1.2, dim), dtype=np.float64)
        if weights.ndim != 1 or target.shape != weights.shape or x0.shape != weights.shape:
            schema_ok = False
            failures.append("invalid_task_vector_shapes")
        elif not (np.all(np.isfinite(weights)) and np.all(np.isfinite(target)) and np.all(np.isfinite(x0))):
            schema_ok = False
            failures.append("non_finite_task_vectors")

        landscape_kind: str | None = None
        landscape_loss_fn: Any = None
        landscape_grad_fn: Any = None
        landscape_task_seed: int | None = None
        landscape_params: dict[str, Any] | None = None
        if task_spec is not None:
            from .challenger import SUPPORTED_LANDSCAPE_KINDS, reconstruct_diverse_landscape

            if not isinstance(task_spec, Mapping):
                schema_ok = False
                failures.append("invalid_task_spec:not_a_mapping")
            else:
                lk = task_spec.get("landscape_kind")
                ts = task_spec.get("task_seed")
                tp = task_spec.get("params")
                if not isinstance(lk, str) or lk not in SUPPORTED_LANDSCAPE_KINDS:
                    schema_ok = False
                    failures.append(f"unsupported_landscape_kind:{lk!r}")
                elif isinstance(ts, bool) or not isinstance(ts, int):
                    schema_ok = False
                    failures.append(f"invalid_task_seed:{ts!r}")
                elif not isinstance(tp, Mapping):
                    schema_ok = False
                    failures.append("invalid_task_params:not_a_mapping")
                elif schema_ok:
                    try:
                        landscape_params = dict(tp)
                        built = reconstruct_diverse_landscape(lk, dim=dim, seed=ts, params=landscape_params)
                        landscape_kind = lk
                        landscape_task_seed = int(ts)
                        landscape_loss_fn = built["loss_fn"]
                        landscape_grad_fn = built["grad_fn"]
                    except Exception as exc:
                        schema_ok = False
                        failures.append(f"landscape_reconstruct_error:{type(exc).__name__}:{exc}")

        prog_dict = program.to_dict(include_metadata=False)
        ind_ok = False
        diff_ok = False
        det_ok = False
        prop_ok = False
        meta_ok = False
        replay_ok = False
        iso_ok: bool | None = None
        res_ok: bool | None = None
        emp_ok: bool | None = None
        max_ind_diff: float | None = None
        max_diff_diff: float | None = None
        worker_snap: ResourceSnapshot | None = None
        worker_final_loss: float | None = None
        worker_final_x: list[float] | None = None
        local_final_loss: float | None = None
        loss_abs_diff: float | None = None
        optional_v6_checked = False
        native_diff_summary: dict[str, Any] | None = None

        def _eval_loss_fn(xv: np.ndarray) -> float:
            if landscape_loss_fn is not None:
                return float(landscape_loss_fn(xv))
            d_loc = xv - target
            return float(0.5 * np.sum(weights * d_loc * d_loc))

        def _eval_grad_fn(xv: np.ndarray) -> np.ndarray:
            if landscape_grad_fn is not None:
                return np.asarray(landscape_grad_fn(xv), dtype=np.float64)
            return weights * (xv - target)

        if schema_ok and not failures:
            ind_ok = True
            diff_ok = True
            det_ok = True
            prop_ok = True
            meta_ok = True
            replay_ok = False

            # 1. Isolated subprocess execution + resource lease + compliance
            if use_isolated_worker:
                if landscape_kind is not None:
                    worker_req = {
                        "action": "eval_landscape",
                        "program": prog_dict,
                        "backend": requested_backend,
                        "landscape_kind": landscape_kind,
                        "task_seed": landscape_task_seed,
                        "params": landscape_params,
                        "x0": x0.tolist(),
                        "steps": steps,
                        "lr": lr,
                    }
                else:
                    worker_req = {
                        "action": "eval_quad",
                        "program": prog_dict,
                        "backend": requested_backend,
                        "weights": weights.tolist(),
                        "target": target.tolist(),
                        "x0": x0.tolist(),
                        "steps": steps,
                        "lr": lr,
                    }
                with self.resource_controller.reserve("verifier_worker", threads=1, processes=1):
                    wres = run_isolated_candidate_worker(
                        worker_req,
                        budget=self.resource_controller.budget,
                        resource_controller=self.resource_controller,
                    )
                worker_snap = wres.resource_snapshot
                iso_ok = wres.ok and (len(wres.orphan_pids_after_exit) == 0) and wres.temp_dir_cleaned
                if not iso_ok:
                    failures.append(f"isolation_exec:{wres.error}")
                else:
                    worker_final_loss = float(wres.response["final_loss"])  # type: ignore[index]
                    worker_final_x = [float(v) for v in wres.response["final_x"]]  # type: ignore[index]
                res_ok, r_viols = self.resource_controller.check_compliance(
                    wres.resource_snapshot,
                    require_job_object_on_windows=policy.require_job_object_on_windows,
                )
                if not res_ok:
                    failures.append(f"resource:{'; '.join(r_viols)}")

            # 2. Determinism check (EXPLICITLY separate from independent semantic check!)
            try:
                st_a = OptimizerState.zeros_like(x0)
                st_b = OptimizerState.zeros_like(x0)
                for _ in range(steps):
                    ga = _eval_grad_fn(st_a.x)
                    gb = _eval_grad_fn(st_b.x)
                    st_a = runner(program, st_a, ga, lr)
                    st_b = runner(program, st_b, gb, lr)
                if not (np.array_equal(st_a.x, st_b.x) and np.array_equal(st_a.m, st_b.m) and np.array_equal(st_a.v, st_b.v)):
                    det_ok = False
                    failures.append("determinism:two identical candidate runs differed")
            except Exception as exc:
                det_ok = False
                failures.append(f"determinism_error:{exc}")

            # 3. Independent pure-Python scalar reference semantics + differential backend check
            worst_ind = 0.0
            worst_diff = 0.0
            ind_tol_ok = True
            diff_tol_ok = True
            try:
                st_cand = OptimizerState.zeros_like(x0)
                st_ref_np = OptimizerState.zeros_like(x0)
                st_ind = {
                    "x": x0.tolist(),
                    "m": [0.0] * dim,
                    "v": [0.0] * dim,
                    "prev_g": [0.0] * dim,
                    "prev_x": x0.tolist(),
                    "t": 0,
                }
                for _ in range(steps):
                    g_np = _eval_grad_fn(st_cand.x)
                    g_ind = [float(v) for v in _eval_grad_fn(np.asarray(st_ind["x"], dtype=np.float64))]
                    nxt_cand = runner(program, st_cand, g_np, lr)
                    nxt_ref_np = step_program_reference(program, st_ref_np, g_np, lr)
                    nxt_ind = independent_scalar_step(
                        prog_dict,
                        x=st_ind["x"],
                        m=st_ind["m"],
                        v=st_ind["v"],
                        prev_g=st_ind["prev_g"],
                        prev_x=st_ind["prev_x"],
                        grad=g_ind,
                        t=st_ind["t"],
                        lr=lr,
                        max_abs_bound=policy.max_value_bound,
                    )
                    cand_d = {"x": nxt_cand.x.tolist(), "m": nxt_cand.m.tolist(), "v": nxt_cand.v.tolist()}
                    ref_np_d = {"x": nxt_ref_np.x.tolist(), "m": nxt_ref_np.m.tolist(), "v": nxt_ref_np.v.tolist()}
                    step_ind_ok, step_ind_d = _within_state_tol(
                        cand_d, nxt_ind, abs_tol=policy.abs_tol, rel_tol=policy.rel_tol
                    )
                    step_dif_ok, step_dif_d = _within_state_tol(
                        cand_d, ref_np_d, abs_tol=policy.abs_tol, rel_tol=policy.rel_tol
                    )
                    if not math.isfinite(step_ind_d):
                        worst_ind = math.inf
                        ind_tol_ok = False
                        break
                    if not math.isfinite(step_dif_d):
                        worst_diff = math.inf
                        diff_tol_ok = False
                        break
                    worst_ind = max(worst_ind, step_ind_d)
                    worst_diff = max(worst_diff, step_dif_d)
                    if not step_ind_ok:
                        ind_tol_ok = False
                    if not step_dif_ok:
                        diff_tol_ok = False
                    st_ind = {
                        "x": nxt_ind["x"],
                        "m": nxt_ind["m"],
                        "v": nxt_ind["v"],
                        "prev_g": g_ind,
                        "prev_x": st_ind["x"],
                        "t": nxt_ind["t"],
                    }
                    st_cand = nxt_cand
                    st_ref_np = nxt_ref_np
                max_ind_diff = None if not math.isfinite(worst_ind) else worst_ind
                max_diff_diff = None if not math.isfinite(worst_diff) else worst_diff
                if (not math.isfinite(worst_ind)) or not ind_tol_ok:
                    ind_ok = False
                    failures.append(f"independent_reference_mismatch:{worst_ind!r}")
                if (not math.isfinite(worst_diff)) or not diff_tol_ok:
                    diff_ok = False
                    failures.append(f"differential_backend_mismatch:{worst_diff!r}")
                local_loss = _eval_loss_fn(st_cand.x)
                local_final_loss = local_loss if math.isfinite(local_loss) else None
                if not math.isfinite(local_loss):
                    ind_ok = False
                    replay_ok = False
                    failures.append(f"non_finite_local_loss:{local_loss!r}")
                elif worker_final_loss is not None and worker_final_x is not None:
                    loss_diff = abs(local_loss - worker_final_loss) if math.isfinite(worker_final_loss) else math.inf
                    loss_abs_diff = loss_diff if math.isfinite(loss_diff) else None
                    x_ok, x_diff = _within_state_tol(
                        {"x": st_cand.x.tolist(), "m": [0.0] * dim, "v": [0.0] * dim},
                        {"x": worker_final_x, "m": [0.0] * dim, "v": [0.0] * dim},
                        abs_tol=policy.abs_tol,
                        rel_tol=policy.rel_tol,
                    )
                    loss_tol = policy.abs_tol + policy.rel_tol * max(1.0, abs(local_loss))
                    if (not math.isfinite(loss_diff)) or loss_diff > loss_tol or (not math.isfinite(x_diff)) or not x_ok:
                        diff_ok = False
                        replay_ok = False
                        failures.append(f"worker_vs_local_replay_mismatch:loss_diff={loss_diff!r},x_diff={x_diff!r}")
                    else:
                        replay_ok = True
                elif policy.require_replay_check:
                    replay_ok = False
                    failures.append("replay_check_required:isolated worker replay was skipped (use_isolated_worker=False)")
                else:
                    replay_ok = True
                if baseline_final_loss is not None:
                    if (not math.isfinite(baseline_final_loss)) or (not math.isfinite(local_loss)):
                        emp_ok = False
                        failures.append("empirical_baseline_non_finite")
                    else:
                        emp_ok = local_loss <= baseline_final_loss - policy.min_improvement_over_baseline + policy.max_regression_tolerance
                        if not emp_ok:
                            failures.append(f"empirical_baseline_check_failed:{local_loss:.6f} vs {baseline_final_loss:.6f}")
            except Exception as exc:
                ind_ok = False
                diff_ok = False
                replay_ok = False
                failures.append(f"semantic_eval_error:{exc}")

            # 4. Deterministic seeded property-based tests
            rng = random.Random(policy.property_test_seed)
            try:
                for trial in range(policy.property_test_trials):
                    pdim = rng.choice((1, 4, 8))
                    scale = rng.choice((0.0, 1e-4, 1.0, 5.0))
                    rx = [rng.uniform(-scale, scale) for _ in range(pdim)]
                    rm = [rng.uniform(-scale, scale) for _ in range(pdim)]
                    rv = [rng.uniform(0.0, scale + 0.1) for _ in range(pdim)]
                    rpg = [rng.uniform(-scale, scale) for _ in range(pdim)]
                    rpx = [rng.uniform(-scale, scale) for _ in range(pdim)]
                    rg = [rng.uniform(-scale, scale) for _ in range(pdim)]
                    rlr = rng.choice((0.0, 1e-3, 0.05))
                    st_p = OptimizerState(
                        x=np.asarray(rx, dtype=np.float64),
                        m=np.asarray(rm, dtype=np.float64),
                        v=np.asarray(rv, dtype=np.float64),
                        prev_g=np.asarray(rpg, dtype=np.float64),
                        prev_x=np.asarray(rpx, dtype=np.float64),
                        t=trial,
                    )
                    out_c = runner(program, st_p, np.asarray(rg, dtype=np.float64), rlr)
                    out_i = independent_scalar_step(
                        prog_dict,
                        x=rx, m=rm, v=rv, prev_g=rpg, prev_x=rpx, grad=rg, t=trial, lr=rlr,
                        max_abs_bound=policy.max_value_bound,
                    )
                    d = _max_state_diff({"x": out_c.x.tolist(), "m": out_c.m.tolist(), "v": out_c.v.tolist()}, out_i)
                    if (not math.isfinite(d)) or d > max(policy.abs_tol, policy.rel_tol * (1.0 + scale)):
                        prop_ok = False
                        failures.append(f"property_trial_{trial}_mismatch:{d!r}")
                        break
            except Exception as exc:
                prop_ok = False
                failures.append(f"property_test_error:{exc}")

            # 5. Metamorphic tests: (a) canonical AST invariance, (b) coordinate permutation equivariance
            try:
                canon_res = canonicalize_program(program)
                st0 = OptimizerState.zeros_like(x0)
                g0 = _eval_grad_fn(st0.x)
                out_orig = runner(program, st0, g0, lr)
                out_canon = runner(canon_res.canonical_program, st0, g0, lr)
                canon_ok, canon_diff = _within_state_tol(
                    {"x": out_orig.x.tolist(), "m": out_orig.m.tolist(), "v": out_orig.v.tolist()},
                    {"x": out_canon.x.tolist(), "m": out_canon.m.tolist(), "v": out_canon.v.tolist()},
                    abs_tol=policy.abs_tol,
                    rel_tol=policy.rel_tol,
                )
                if (not math.isfinite(canon_diff)) or not canon_ok:
                    meta_ok = False
                    failures.append(f"metamorphic_canonical_invariance:{canon_diff!r}")

                perm = list(range(dim))
                perm.reverse()
                st_perm = OptimizerState(
                    x=st0.x[perm], m=st0.m[perm], v=st0.v[perm], prev_g=st0.prev_g[perm], prev_x=st0.prev_x[perm], t=0
                )
                out_perm = runner(program, st_perm, g0[perm], lr)
                perm_ok, perm_diff = _within_state_tol(
                    {"x": out_orig.x[perm].tolist(), "m": out_orig.m[perm].tolist(), "v": out_orig.v[perm].tolist()},
                    {"x": out_perm.x.tolist(), "m": out_perm.m.tolist(), "v": out_perm.v.tolist()},
                    abs_tol=policy.abs_tol,
                    rel_tol=policy.rel_tol,
                )
                if (not math.isfinite(perm_diff)) or not perm_ok:
                    meta_ok = False
                    failures.append(f"metamorphic_permutation_equivariance:{perm_diff!r}")
            except Exception as exc:
                meta_ok = False
                failures.append(f"metamorphic_error:{exc}")

            # 6. Optional V6 independent_scalar_step cross-check (lazy import; exact 5-arg V6 signature!)
            if cross_check_v6:
                try:
                    from amde.v6.ir import AlgIRProgram as V6Prog
                    from amde.v6.verifier import independent_scalar_step as v6_ind_step

                    v6p = V6Prog.from_dict(program.to_v6_dict())
                    v6_state = {
                        "m": [0.0] * dim,
                        "v": [0.0] * dim,
                        "prev_g": [0.0] * dim,
                        "prev_x": x0.tolist(),
                        "t": 1,
                    }
                    g0_list = (weights * (x0 - target)).tolist()
                    v6_new_x, _, _ = v6_ind_step(v6p, v6_state, g0_list, x0.tolist(), lr)
                    local_nxt = runner(program, OptimizerState.zeros_like(x0), weights * (x0 - target), lr)
                    v6_ok, v6_diff = _within_state_tol(
                        {"x": local_nxt.x.tolist(), "m": [0.0] * dim, "v": [0.0] * dim},
                        {"x": [float(v) for v in v6_new_x], "m": [0.0] * dim, "v": [0.0] * dim},
                        abs_tol=policy.abs_tol,
                        rel_tol=policy.rel_tol,
                    )
                    optional_v6_checked = True
                    if (not math.isfinite(v6_diff)) or not v6_ok:
                        diff_ok = False
                        failures.append(f"v6_cross_check_mismatch:{v6_diff!r}")
                except Exception as exc:
                    diff_ok = False
                    failures.append(f"v6_cross_check_error:{exc}")

            # 6b. Optional cross-language differential check against rust_native / native_c
            if cross_check_native:
                native_diff_summary = verify_native_differential(
                    program,
                    x0=x0.tolist(),
                    weights=weights.tolist(),
                    target=target.tolist(),
                    steps=min(steps, 6),
                    lr=lr,
                    abs_tol=policy.abs_tol,
                    rel_tol=policy.rel_tol,
                    max_value_bound=policy.max_value_bound,
                    resource_controller=self.resource_controller,
                )
                if not native_diff_summary["all_passed"]:
                    diff_ok = False
                    failures.append(
                        f"native_differential_mismatch:{native_diff_summary['max_abs_err']!r}"
                    )

        # 7. Formal interval bound analysis (enforced when policy.require_formal_bounds=True)
        formal_bounds = {
            "m_expr_bound": _formal_interval_bound(prog_dict["m_expr"]),
            "v_expr_bound": _formal_interval_bound(prog_dict["v_expr"]),
            "delta_expr_bound": _formal_interval_bound(prog_dict["delta_expr"]),
        }
        formal_summary = {
            k: ("UNBOUNDED_OR_UNKNOWN" if v is None else [None if not math.isfinite(x) else x for x in v])
            for k, v in formal_bounds.items()
        }
        formal_ok = True
        if policy.require_formal_bounds:
            db = formal_bounds["delta_expr_bound"]
            if db is None or not all(math.isfinite(val) for val in db):
                formal_ok = False
                failures.append("formal_bounds_required:delta_expr_bound is UNBOUNDED_OR_UNKNOWN")

        all_required = [
            schema_ok,
            iso_ok if use_isolated_worker else True,
            res_ok if use_isolated_worker else True,
            det_ok if policy.require_determinism_check else True,
            ind_ok if policy.require_independent_reference else True,
            diff_ok if policy.require_differential_check else True,
            replay_ok if policy.require_replay_check else True,
            prop_ok,
            meta_ok if policy.require_metamorphic_check else True,
            formal_ok,
            True if emp_ok is None else emp_ok,
        ]
        decision = VerificationDecision.PASS if (all(all_required) and not failures) else VerificationDecision.FAIL

        def _canon_sha(obj: Any) -> str:
            raw = _json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)
            return hashlib.sha256(raw.encode("utf-8")).hexdigest()

        safe_lr: float | None = None
        if not isinstance(lr, bool) and isinstance(lr, (int, float)) and math.isfinite(float(lr)) and float(lr) >= 0.0:
            safe_lr = float(lr)
        safe_steps = int(steps) if (not isinstance(steps, bool) and isinstance(steps, int) and 1 <= steps <= 2000) else 1
        eff_task_id = "eval_quad"
        if isinstance(task_spec, Mapping):
            raw_tid = task_spec.get("task_id", "eval_quad")
            if isinstance(raw_tid, str) and raw_tid.strip():
                eff_task_id = raw_tid
            else:
                schema_ok = False
                failures.append("invalid_task_id:must_be_non_empty_str")

        safe_landscape_params: dict[str, Any] | None = None
        if landscape_kind is not None and landscape_params is not None:
            try:
                _json.dumps(landscape_params, allow_nan=False)
                safe_landscape_params = landscape_params
            except (TypeError, ValueError):
                schema_ok = False
                failures.append("non_finite_or_invalid_landscape_params")

        hex64_chars = frozenset("0123456789abcdef")
        task_binding_obj = {
            "landscape_kind": landscape_kind or "eval_quad",
            "weights": None if landscape_kind is not None else (weights.tolist() if np.all(np.isfinite(weights)) else None),
            "target": None if landscape_kind is not None else (target.tolist() if np.all(np.isfinite(target)) else None),
            "params": safe_landscape_params,
            "task_seed": landscape_task_seed,
            "x0": x0.tolist() if np.all(np.isfinite(x0)) else None,
        }
        task_binding_sha = _canon_sha(task_binding_obj)
        eff_input_sha = task_binding_sha
        if isinstance(task_spec, Mapping) and "input_digest_sha256" in task_spec and task_spec["input_digest_sha256"] is not None:
            raw_in_sha = task_spec["input_digest_sha256"]
            if isinstance(raw_in_sha, str) and len(raw_in_sha) == 64 and all(ch in hex64_chars for ch in raw_in_sha):
                eff_input_sha = raw_in_sha
            else:
                schema_ok = False
                failures.append("invalid_input_digest_sha256")

        if policy.abs_tol == 0.0 and policy.rel_tol == 0.0:
            tol_mode = "exact"
            max_nondet = None
            tol_just = ""
        elif policy.abs_tol <= 1e-5 and policy.rel_tol <= 1e-5:
            tol_mode = "deterministic_fp"
            max_nondet = None
            tol_just = ""
        else:
            tol_mode = "nondeterministic_bounded"
            max_nondet = float(max(policy.abs_tol, policy.rel_tol))
            tol_just = "policy_tolerance"

        replay_spec_doc = {
            "schema_version": "amde.replay_spec/1.0",
            "orchestrator_id": "unified_discovery_engine",
            "task_id": eff_task_id,
            "objective": f"optimization:{landscape_kind or 'eval_quad'}",
            "adapter_id": "independent_verification_authority",
            "adapter_version": SCHEMA_VERSION,
            "input_digest_sha256": eff_input_sha,
            "preprocessing_spec": {"kind": "none"},
            "split_spec": {
                "kind": "deterministic_objective",
                "task_kind": landscape_kind or "eval_quad",
                "task_binding_sha256": task_binding_sha,
            },
            "seed": int(landscape_task_seed if landscape_task_seed is not None else policy.property_test_seed),
            "resource_budget": {"steps": safe_steps, "max_threads": 1},
            "search_space": {"backend": requested_backend},
            "constraints": {
                "lr": safe_lr,
                "use_isolated_worker": bool(use_isolated_worker),
                "x0_sha256": _canon_sha(task_binding_obj["x0"]),
                "params_sha256": _canon_sha(safe_landscape_params if landscape_kind is not None else {"w": task_binding_obj["weights"], "t": task_binding_obj["target"]}),
            },
            "environment_fingerprint": {
                "python_version": f"{_sys.version_info.major}.{_sys.version_info.minor}.{_sys.version_info.micro}",
                "platform": _platform.system(),
                "machine": _platform.machine(),
                "policy_hash": self._policy_hash,
            },
            "output_contract": {"metric_id": "final_loss", "direction": "minimize"},
            "tolerance_policy": {
                "mode": tol_mode,
                "abs_tol": float(policy.abs_tol),
                "rel_tol": float(policy.rel_tol),
                "max_nondet_tol": max_nondet,
                "justification": tol_just,
            },
        }
        receipt_checks = [
            {"check": "schema_and_cost", "ok": bool(schema_ok)},
            {"check": "resource_compliance", "ok": bool(res_ok) if use_isolated_worker else True},
            {"check": "determinism", "ok": bool(det_ok)},
            {"check": "independent_reference", "ok": bool(ind_ok)},
            {"check": "differential_backend", "ok": bool(diff_ok)},
            {"check": "isolated_replay", "ok": bool(replay_ok) if use_isolated_worker else True},
            {"check": "property_tests", "ok": bool(prop_ok)},
            {"check": "metamorphic_tests", "ok": bool(meta_ok)},
            {"check": "formal_bounds", "ok": bool(formal_ok)},
        ]
        if emp_ok is not None:
            receipt_checks.append({"check": "empirical_baseline", "ok": bool(emp_ok)})
        all_required_final = [*all_required, schema_ok and not failures]
        decision = VerificationDecision.PASS if (all(all_required_final) and not failures) else VerificationDecision.FAIL
        receipt_verdict = "VERIFIED" if decision == VerificationDecision.PASS else "REJECTED"
        rep_metric = worker_final_loss if worker_final_loss is not None else local_final_loss
        rpl_metric = local_final_loss
        if rep_metric is not None and not math.isfinite(rep_metric):
            rep_metric = None
        if rpl_metric is not None and not math.isfinite(rpl_metric):
            rpl_metric = None
        r_abs_diff = (
            abs(float(rpl_metric) - float(rep_metric))
            if (rep_metric is not None and rpl_metric is not None)
            else None
        )
        receipt_unsigned = {
            "schema_version": "amde.verification_receipt/1.0",
            "receipt_id": f"iva:{cand_hash[:12]}:{eff_task_id}",
            "spec_sha256": _canon_sha(replay_spec_doc),
            "candidate_id": program.name,
            "candidate_digest_sha256": cand_hash,
            "artifact_digest_sha256": None,
            "verifier_id": "independent-verification-authority",
            "verifier_version": SCHEMA_VERSION,
            "verdict": receipt_verdict,
            "reported_metric": rep_metric,
            "replayed_metric": rpl_metric,
            "abs_diff": r_abs_diff,
            "within_tolerance": bool(replay_ok and ind_ok and diff_ok and r_abs_diff is not None and decision == VerificationDecision.PASS),
            "tolerance_mode": tol_mode,
            "checks": receipt_checks,
            "reason": "verified" if decision == VerificationDecision.PASS else "; ".join(failures)[:400],
            "source_role": "VERIFIER",
            "isolated_replay": bool(use_isolated_worker and iso_ok is True),
        }
        replay_receipt = {**receipt_unsigned, "receipt_sha256": _canon_sha(receipt_unsigned)}

        evidence_ptrs: list[EvidencePointer] = []
        report_draft = VerificationReport(
            decision=decision,
            candidate_hash=cand_hash,
            policy_hash=self._policy_hash,
            backend=backend_rec,
            schema_and_cost_passed=schema_ok,
            isolation_passed=iso_ok,
            resource_compliant=res_ok,
            determinism_check_passed=det_ok,
            independent_reference_passed=ind_ok,
            differential_check_passed=diff_ok,
            property_tests_passed=prop_ok,
            metamorphic_tests_passed=meta_ok,
            formal_bounds_summary=formal_summary,
            empirical_passed=emp_ok,
            max_ind_diff=max_ind_diff,
            max_diff_backend_diff=max_diff_diff,
            failures=tuple(failures),
            test_scope={
                "steps": steps,
                "lr": lr,
                "dim": dim,
                "landscape_kind": landscape_kind or "eval_quad",
                "worker_final_loss": worker_final_loss,
                "local_final_loss": local_final_loss,
                "replay_spec": replay_spec_doc,
                "replay_receipt": replay_receipt,
                "property_trials": policy.property_test_trials,
                "property_seed": policy.property_test_seed,
                "use_isolated_worker": use_isolated_worker,
                "cross_check_v6": optional_v6_checked,
                "native_differential": native_diff_summary,
                "static_cost": None if cost_report is None else cost_report.to_dict(),
            },
            assumptions=(
                "Inputs and gradients are finite float64 vectors with dim <= MAX_VECTOR_DIM.",
                "Independent scalar reference evaluator implements AlgIR v2 operator contract 2.0.0.",
            ),
            limitations=(
                (
                    "Pure-Python scalar verifier cross-checked against compiled native backend; formal proof remains interval-subtree bounded."
                    if (
                        backend_rec.backend_kind in (BackendKind.RUST_NATIVE, BackendKind.NATIVE_C)
                        or (native_diff_summary is not None and native_diff_summary.get("any_native_executed"))
                    )
                    else "Independent scalar evaluator and active candidate backend are both implemented in Python (native Rust/C99 unavailable or fallback active)."
                ),
                "Formal interval analysis covers bounded-output subtrees only; general nonlinear stability is tested empirically, not proven.",
                "Windows Job Object caps virtual commit, not working-set RSS; bare Windows is not a hostile-native-code sandbox.",
            ),
            resource_snapshot=worker_snap,
            evidence_pointers=(),
        )
        if self.artifact_store is not None:
            art_sha = self.artifact_store.put_json(report_draft.to_dict(), kind="verification_report")
            lseq: int | None = None
            lsha: str | None = None
            if self.ledger is not None:
                ev = self.ledger.append(
                    "VERIFICATION_REPORT",
                    {
                        "candidate_hash": cand_hash,
                        "decision": decision.value,
                        "policy_hash": self._policy_hash,
                        "report_sha256": art_sha,
                        "backend_id": backend_rec.backend_id,
                    },
                    actor_role=AuthorityRole.VERIFIER,
                )
                lseq = int(ev["seq"])
                lsha = str(ev["event_sha256"])
            evidence_ptrs.append(
                EvidencePointer(
                    artifact_sha256=art_sha,
                    kind="verification_report",
                    label=f"verify:{program.name}",
                    ledger_seq=lseq,
                    ledger_event_sha256=lsha,
                )
            )
            return VerificationReport(**{**report_draft.__dict__, "evidence_pointers": tuple(evidence_ptrs)})
        return report_draft
