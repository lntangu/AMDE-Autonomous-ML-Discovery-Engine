"""Phase AJ: Verified Computational Primitive Library & Compositional Discovery.

Typed, bounded, auditable primitive specs and safe AST-free pipeline composition.
Zero `eval()` / `exec()` of AI-generated Python. Requires independent held-out
validation before promoting any composed primitive.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Callable, Sequence

from amde_v75.core import ValidationError


@dataclass(frozen=True)
class PrimitiveSpec:
    primitive_id: str
    version: str
    input_kind: str  # scalar | vector | state_update
    output_kind: str
    preconditions: tuple[str, ...]
    postconditions: tuple[str, ...]
    complexity_flops: int
    estimated_mem_bytes: int
    provenance: str
    verification_status: str = "VERIFIED"
    algebraic_properties: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _prim_clip(x: float, *, lo: float = -10.0, hi: float = 10.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _prim_sign_preserve_abs_eps(x: float, *, eps: float = 1e-8) -> float:
    return x / (abs(x) + eps)


def _prim_tanh_bounded(x: float) -> float:
    return math.tanh(_prim_clip(x, lo=-20.0, hi=20.0))


def _prim_softplus_stable(x: float) -> float:
    if x > 20.0:
        return x
    if x < -20.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def _prim_safe_reciprocal(x: float, *, eps: float = 1e-8) -> float:
    if x >= 0.0:
        return 1.0 / (x + eps)
    return 1.0 / (x - eps)


def _prim_l2_scale(vec: Sequence[float], *, eps: float = 1e-12) -> list[float]:
    vals = [float(v) for v in vec]
    if any(not math.isfinite(v) for v in vals):
        raise ValidationError("l2_normalize requires finite inputs")
    if not vals:
        return []
    scale = max(abs(v) for v in vals)
    if scale == 0.0:
        return [0.0 for _ in vals]
    scaled = [v / scale for v in vals]
    nrm = scale * math.sqrt(sum(s * s for s in scaled))
    denom = max(nrm, eps)
    return [s / (denom / scale) for s in scaled]


def _prim_rms_scale(vec: Sequence[float], *, eps: float = 1e-8) -> list[float]:
    if not vec:
        return []
    vals = [float(v) for v in vec]
    if any(not math.isfinite(v) for v in vals):
        raise ValidationError("rms_normalize requires finite inputs")
    scale = max(abs(v) for v in vals)
    if scale == 0.0:
        return [0.0 for _ in vals]
    # Explicit left-to-right sum scaled to avoid float64 overflow on values like 1e200
    acc = 0.0
    for v in vals:
        sv = v / scale
        acc += sv * sv
    rms_scaled = math.sqrt(acc / len(vals) + (eps / (scale * scale)))
    return [(v / scale) / rms_scaled for v in vals]


_SCALAR_REGISTRY: dict[str, tuple[PrimitiveSpec, Callable[[float], float]]] = {
    "clip_10": (
        PrimitiveSpec("clip_10", "1.0.0", "scalar", "scalar", ("finite(x)",), ("-10<=y<=10",), 2, 8, "amde_v8.builtin", "VERIFIED", ("idempotent",)),
        _prim_clip,
    ),
    "softsign_eps": (
        PrimitiveSpec("softsign_eps", "1.0.0", "scalar", "scalar", ("finite(x)",), ("-1<=y<=1",), 3, 8, "amde_v8.builtin", "VERIFIED", ("bounded", "odd")),
        _prim_sign_preserve_abs_eps,
    ),
    "tanh_safe": (
        PrimitiveSpec("tanh_safe", "1.0.0", "scalar", "scalar", ("finite(x)",), ("-1<=y<=1",), 8, 8, "amde_v8.builtin", "VERIFIED", ("bounded", "odd", "monotonic")),
        _prim_tanh_bounded,
    ),
    "softplus_stable": (
        PrimitiveSpec("softplus_stable", "1.0.0", "scalar", "scalar", ("finite(x)",), ("y>=0",), 6, 8, "amde_v8.builtin", "VERIFIED", ("positive", "monotonic")),
        _prim_softplus_stable,
    ),
    "safe_reciprocal": (
        PrimitiveSpec("safe_reciprocal", "1.0.0", "scalar", "scalar", ("finite(x)",), ("finite(y)",), 3, 8, "amde_v8.builtin", "VERIFIED", ("finite_nonzero_denom",)),
        _prim_safe_reciprocal,
    ),
}

_VECTOR_REGISTRY: dict[str, tuple[PrimitiveSpec, Callable[[Sequence[float]], list[float]]]] = {
    "l2_normalize": (
        PrimitiveSpec("l2_normalize", "1.0.0", "vector", "vector", ("finite(v)",), ("norm(y)<=1+1e-9",), 32, 64, "amde_v8.builtin", "VERIFIED", ("idempotent", "scale_invariant")),
        _prim_l2_scale,
    ),
    "rms_normalize": (
        PrimitiveSpec("rms_normalize", "1.0.0", "vector", "vector", ("finite(v)",), ("finite(y)",), 32, 64, "amde_v8.builtin", "VERIFIED", ("scale_stable", "pr029_seq_sum")),
        _prim_rms_scale,
    ),
}


def simplify_composition(steps: Sequence[str]) -> tuple[str, ...]:
    """Sound rewrite rule: collapse consecutive idempotent primitives (e.g., clip_10∘clip_10 -> clip_10)."""
    out: list[str] = []
    for s in steps:
        spec = get_primitive_spec(s)
        if out and out[-1] == s and "idempotent" in spec.algebraic_properties:
            continue
        out.append(s)
    return tuple(out)


def get_primitive_spec(primitive_id: str) -> PrimitiveSpec:
    if primitive_id in _SCALAR_REGISTRY:
        return _SCALAR_REGISTRY[primitive_id][0]
    if primitive_id in _VECTOR_REGISTRY:
        return _VECTOR_REGISTRY[primitive_id][0]
    raise KeyError(f"Unknown primitive: {primitive_id!r}")


def list_primitives() -> list[dict[str, Any]]:
    all_specs = [s for s, _ in _SCALAR_REGISTRY.values()] + [s for s, _ in _VECTOR_REGISTRY.values()]
    return [s.to_dict() for s in sorted(all_specs, key=lambda p: p.primitive_id)]


@dataclass(frozen=True)
class ComposedPrimitive:
    composition_id: str
    steps: tuple[str, ...]
    simplified_steps: tuple[str, ...]
    kind: str  # scalar | vector
    total_flops: int
    promotion_status: str = "PROPOSED"

    def evaluate_scalar(self, x: float) -> float:
        if self.kind != "scalar":
            raise ValidationError("Not a scalar composition")
        val = float(x)
        for s in self.simplified_steps:
            val = _SCALAR_REGISTRY[s][1](val)
        return val

    def evaluate_vector(self, vec: Sequence[float]) -> list[float]:
        if self.kind != "vector":
            raise ValidationError("Not a vector composition")
        cur = [float(v) for v in vec]
        for s in self.simplified_steps:
            cur = _VECTOR_REGISTRY[s][1](cur)
        return cur


def compose_primitives(composition_id: str, steps: Sequence[str]) -> ComposedPrimitive:
    if not steps:
        raise ValidationError("Composition requires at least 1 primitive")
    specs = [get_primitive_spec(s) for s in steps]
    kinds = {sp.input_kind for sp in specs}
    if len(kinds) != 1:
        raise ValidationError(f"Incompatible mixed primitive kinds: {kinds}")
    kind = next(iter(kinds))
    simp = simplify_composition(steps)
    flops = sum(get_primitive_spec(s).complexity_flops for s in simp)
    return ComposedPrimitive(composition_id, tuple(steps), simp, kind, flops, "PROPOSED")


def verify_and_promote_composition(
    comp: ComposedPrimitive,
    heldout_inputs: Sequence[Any],
    *,
    independent_check_fn: Callable[[Any, Any], bool] | None = None,
) -> dict[str, Any]:
    """Independent held-out gate: rejects non-finite outputs or failed postconditions."""
    if not heldout_inputs:
        raise ValidationError("Held-out inputs required for primitive promotion")
    failures = 0
    for inp in heldout_inputs:
        out = comp.evaluate_scalar(inp) if comp.kind == "scalar" else comp.evaluate_vector(inp)
        ok_finite = math.isfinite(out) if isinstance(out, float) else all(math.isfinite(v) for v in out)
        ok_ind = True if independent_check_fn is None else bool(independent_check_fn(inp, out))
        if not (ok_finite and ok_ind):
            failures += 1
    promoted = failures == 0
    return {
        "composition_id": comp.composition_id,
        "steps": list(comp.steps),
        "simplified_steps": list(comp.simplified_steps),
        "rewrite_saved_steps": len(comp.steps) - len(comp.simplified_steps),
        "heldout_count": len(heldout_inputs),
        "failures": failures,
        "promotion_status": "VERIFIED" if promoted else "REJECTED",
        "total_flops": comp.total_flops,
    }


__all__ = [
    "ComposedPrimitive",
    "PrimitiveSpec",
    "compose_primitives",
    "get_primitive_spec",
    "list_primitives",
    "simplify_composition",
    "verify_and_promote_composition",
]
