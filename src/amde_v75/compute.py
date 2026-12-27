"""N-D Computing Foundation, TensorView, fail-closed native loader (`PR-021`), and differential verifier."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import warnings
import weakref
from typing import Any

from amde_v75 import NUMERIC_CONTRACT_VERSION
from amde_v75.core import DivergenceError, ValidationError
from amde_v75.ir import ALL_OPS, CompiledIRProgram, IRProgram, canonicalize_program_ref, compile_program_ref, step_program_ref


@dataclass(frozen=True)
class TensorView:
    """Explicit N-D tensor metadata descriptor (prevents silent tensor flattening)."""

    shape: tuple[int, ...]
    dtype: str
    strides: tuple[int, ...]
    layout: str = "C"

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            if d < 0:
                raise ValidationError("negative tensor dimension")
            n *= d
        return n

    def validate(self) -> None:
        if len(self.shape) != len(self.strides):
            raise ValidationError("shape and strides rank mismatch")
        if self.dtype not in ("float64", "float32", "int64"):
            raise ValidationError(f"unsupported dtype: {self.dtype!r}")
        if self.layout not in ("C", "F", "strided"):
            raise ValidationError(f"unsupported layout: {self.layout!r}")


_NATIVE_CHECK_CACHE: weakref.WeakKeyDictionary[Any, bool] = weakref.WeakKeyDictionary()
_CACHED_NATIVE_MOD: Any = None
_CACHED_NATIVE_RESOLVED = False


def reset_native_core_cache() -> None:
    """Clear cached native module reference & contract-check entries (for reload/replacement tests)."""
    global _CACHED_NATIVE_MOD, _CACHED_NATIVE_RESOLVED
    _CACHED_NATIVE_MOD = None
    _CACHED_NATIVE_RESOLVED = False
    _NATIVE_CHECK_CACHE.clear()


def load_verified_native_core() -> Any | None:
    """Load `_amde_v75_core` only if its semantic contract matches `NUMERIC_CONTRACT_VERSION`."""
    global _CACHED_NATIVE_MOD, _CACHED_NATIVE_RESOLVED
    if _CACHED_NATIVE_RESOLVED:
        return _CACHED_NATIVE_MOD
    try:
        import _amde_v75_core as mod  # type: ignore[import-not-found]
    except ImportError:
        _CACHED_NATIVE_MOD = None
        _CACHED_NATIVE_RESOLVED = True
        return None
    _CACHED_NATIVE_MOD = mod if is_native_core_compatible(mod) else None
    _CACHED_NATIVE_RESOLVED = True
    return _CACHED_NATIVE_MOD


def is_native_core_compatible(mod: Any) -> bool:
    try:
        cached = _NATIVE_CHECK_CACHE.get(mod)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    ok = False
    fn = getattr(mod, "egraph_contract_version", None)
    if callable(fn):
        try:
            ok = str(fn()) == NUMERIC_CONTRACT_VERSION
        except Exception:
            ok = False
    if not ok:
        warnings.warn(
            f"Loaded native core failed contract check (expected {NUMERIC_CONTRACT_VERSION!r}); falling back to Python reference.",
            RuntimeWarning,
            stacklevel=2,
        )
    try:
        _NATIVE_CHECK_CACHE[mod] = ok
    except TypeError:
        pass
    return ok


def _classify_native_error(exc: ValueError) -> Exception:
    msg = str(exc).lower()
    if any(tok in msg for tok in ("non-finite", "overflow", "diverg")):
        return DivergenceError(str(exc))
    return ValidationError(str(exc))


def canonicalize_program(prog: IRProgram, *, prefer_native: bool = True) -> tuple[IRProgram, str, str]:
    """Return `(canonical_program, structural_hash, backend_used)`."""
    if prefer_native:
        mod = load_verified_native_core()
        if mod is not None:
            try:
                canon_json, digest = mod.canonicalize_program_json(json.dumps(prog.to_dict()), 4, 512)
            except ValueError as exc:
                raise _classify_native_error(exc) from exc
            return IRProgram.from_dict(json.loads(canon_json)), str(digest), "rust_native"
    canon, digest = canonicalize_program_ref(prog)
    return canon, digest, "python_reference"


def compile_program(prog: IRProgram) -> CompiledIRProgram:
    """Validate once and compile `prog` for repeated Python-reference rollouts."""
    return compile_program_ref(prog)


def step_program(
    prog: IRProgram,
    g: list[float],
    x: list[float],
    m: list[float],
    v: list[float],
    prev_g: list[float],
    prev_x: list[float],
    t: float,
    lr: float,
    *,
    prefer_native: bool = True,
    compiled: CompiledIRProgram | None = None,
) -> tuple[list[float], list[float], list[float], list[float], str]:
    if prefer_native:
        mod = load_verified_native_core()
        if mod is not None:
            try:
                nx, nm, nv, nd = mod.step_ir_f64(json.dumps(prog.to_dict()), g, x, m, v, prev_g, prev_x, t, lr)
            except ValueError as exc:
                raise _classify_native_error(exc) from exc
            return list(nx), list(nm), list(nv), list(nd), "rust_native"
    if compiled is not None:
        nx, nm, nv, nd = compiled.step(g, x, m, v, prev_g, prev_x, t, lr)
    else:
        nx, nm, nv, nd = step_program_ref(prog, g, x, m, v, prev_g, prev_x, t, lr)
    return nx, nm, nv, nd, "python_reference"


def registered_operators() -> frozenset[str]:
    return ALL_OPS


def assert_bitwise_f64_equal(a: list[float], b: list[float], *, label: str) -> None:
    if len(a) != len(b):
        raise AssertionError(f"{label}: length mismatch {len(a)} vs {len(b)}")
    for i, (av, bv) in enumerate(zip(a, b, strict=True)):
        if math.isnan(av) or math.isnan(bv):
            if not (math.isnan(av) and math.isnan(bv)):
                raise AssertionError(f"{label}[{i}]: NaN mismatch {av!r} vs {bv!r}")
            continue
        if av == 0.0 and bv == 0.0:
            if math.copysign(1.0, av) != math.copysign(1.0, bv):
                raise AssertionError(f"{label}[{i}]: signed-zero mismatch {av!r} vs {bv!r}")
            continue
        if av != bv:
            raise AssertionError(f"{label}[{i}]: value mismatch {av!r} vs {bv!r}")
