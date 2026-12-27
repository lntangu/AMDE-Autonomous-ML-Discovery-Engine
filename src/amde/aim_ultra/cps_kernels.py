"""V8-CPS-GENERAL: Safe AST-allowlisted algorithmic kernel synthesis & verification.

Extends compositional synthesis beyond AlgIR v2's 23 numerical ops to small, pure,
typed Python numerical/algorithmic kernels (`float`/`int`/`list[float]` functions),
with strict static AST allowlisting and isolated execution via `ContainedSubprocess`:
- Rejects ALL imports, `eval`/`exec`/`compile`/`open`/`getattr`/`setattr`/`delattr`,
  dunder names/attributes, `while` loops (bounded `for ... in range(...)` only),
  lambdas, classes, decorators, async/yield, comprehensions over arbitrary iterables,
  and non-allowlisted function calls.
- Supports deterministic `kernel_sha256` canonical AST identity, reusable helper
  library registration (`KernelLibrary`), and differential oracle verification inside
  a scrubbed OS subprocess (`SEPARATE_OS_PROCESS`, NOT a VM/seccomp sandbox).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from typing import Any, Mapping, Sequence

from .contracts import (
    CanonicalRecord,
    ContractValidationError,
    SCHEMA_VERSION,
    TamperDetectedError,
    require_int_not_bool,
    require_non_empty_str,
    sha256_text,
    strict_canonical_json,
    strict_json_loads,
)
from .isolation import ContainedSubprocess, start_bounded_drain_thread
from .resource_v2 import scrub_environment

_ALLOWED_BIN_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_ALLOWED_UNARY_OPS = (ast.UAdd, ast.USub, ast.Not)
_ALLOWED_BOOL_OPS = (ast.And, ast.Or)
_ALLOWED_CMP_OPS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)
_ALLOWED_BUILTINS: frozenset[str] = frozenset(
    {"abs", "min", "max", "sum", "len", "range", "float", "int", "round", "enumerate"}
)
_ALLOWED_MATH_ATTRS: frozenset[str] = frozenset(
    {"sqrt", "exp", "log", "log1p", "tanh", "sin", "cos", "fabs", "isfinite", "copysign"}
)
_ALLOWED_NODES = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.If,
    ast.IfExp,
    ast.For,
    ast.Expr,
    ast.Pass,
    ast.Break,
    ast.Continue,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Subscript,
    ast.Slice,
    ast.Attribute,
    *_ALLOWED_BIN_OPS,
    *_ALLOWED_UNARY_OPS,
    *_ALLOWED_BOOL_OPS,
    *_ALLOWED_CMP_OPS,
)


def validate_safe_kernel_source(
    source: str,
    *,
    entry_fn: str,
    allowed_helpers: Sequence[str] = (),
    max_nodes: int = 400,
) -> dict[str, Any]:
    """Statically validate pure typed algorithmic kernel source against strict AST allowlist."""
    require_non_empty_str(source, "source", max_len=16_384)
    require_non_empty_str(entry_fn, "entry_fn", max_len=64)
    if entry_fn.startswith("_"):
        raise ContractValidationError(f"entry_fn must not start with '_': {entry_fn!r}")
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise ContractValidationError(f"Kernel syntax error: {exc}") from exc

    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        raise ContractValidationError(f"Kernel AST node count {len(nodes)} exceeds max_nodes={max_nodes}")

    defined_fns: list[str] = []
    top_level_fn_ids = {id(stmt) for stmt in tree.body if isinstance(stmt, ast.FunctionDef)}
    for stmt in tree.body:
        if not isinstance(stmt, ast.FunctionDef):
            raise ContractValidationError(f"Only top-level def allowed in kernel, got {type(stmt).__name__}")
        if stmt.name.startswith("_"):
            raise ContractValidationError(f"Private/dunder function name rejected: {stmt.name!r}")
        if stmt.decorator_list:
            raise ContractValidationError(f"Decorators rejected on function {stmt.name!r}")
        defined_fns.append(stmt.name)
    if entry_fn not in defined_fns:
        raise ContractValidationError(f"entry_fn {entry_fn!r} not defined in kernel source")

    clean_helpers: list[str] = []
    for h in allowed_helpers:
        require_non_empty_str(h, "allowed_helper", max_len=64)
        if h.startswith("_"):
            raise ContractValidationError(f"Private/dunder helper name rejected: {h!r}")
        if h in _ALLOWED_BUILTINS or h in defined_fns:
            raise ContractValidationError(f"Helper name {h!r} collides with builtin or defined function")
        clean_helpers.append(h)
    helper_set = set(clean_helpers)
    callable_names = _ALLOWED_BUILTINS | set(defined_fns) | helper_set
    referenced_helpers: set[str] = set()

    for node in nodes:
        if not isinstance(node, _ALLOWED_NODES):
            raise ContractValidationError(f"Disallowed AST node: {type(node).__name__}")
        if isinstance(node, ast.FunctionDef) and id(node) not in top_level_fn_ids:
            raise ContractValidationError(f"Nested function definitions rejected: {node.name!r}")
        if isinstance(node, ast.arg) and node.arg.startswith("_"):
            raise ContractValidationError(f"Private/dunder argument name rejected: {node.arg!r}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ContractValidationError(f"Private/dunder name rejected: {node.id!r}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float, bool, type(None))):
            raise ContractValidationError(f"Disallowed literal type: {type(node.value).__name__}")
        if isinstance(node, ast.Attribute):
            if not (
                isinstance(node.ctx, ast.Load)
                and isinstance(node.value, ast.Name)
                and node.value.id == "math"
                and node.attr in _ALLOWED_MATH_ATTRS
            ):
                raise ContractValidationError(f"Disallowed attribute access: {ast.dump(node)}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in callable_names:
                    raise ContractValidationError(f"Disallowed call target: {node.func.id!r}")
                if node.func.id in helper_set:
                    referenced_helpers.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                if not (isinstance(node.func.value, ast.Name) and node.func.value.id == "math" and node.func.attr in _ALLOWED_MATH_ATTRS):
                    raise ContractValidationError(f"Disallowed method call: {ast.dump(node.func)}")
            else:
                raise ContractValidationError(f"Indirect call rejected: {ast.dump(node.func)}")
            if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
                raise ContractValidationError("Star-args/kwargs expansion rejected in kernel calls")
        if isinstance(node, ast.For):
            if not (
                isinstance(node.iter, ast.Call)
                and isinstance(node.iter.func, ast.Name)
                and node.iter.func.id in ("range", "enumerate")
            ):
                raise ContractValidationError("for-loops restricted to bounded range(...) or enumerate(...)")

    canonical_ast = ast.dump(tree, annotate_fields=True, include_attributes=False)
    return {
        "entry_fn": entry_fn,
        "defined_functions": sorted(defined_fns),
        "referenced_helpers": sorted(referenced_helpers),
        "ast_node_count": len(nodes),
        "kernel_sha256": sha256_text(canonical_ast),
    }


@dataclass(frozen=True)
class TypedKernelProgram(CanonicalRecord):
    """Validated, canonical-hashed compositional algorithmic kernel."""

    kernel_id: str
    entry_fn: str
    source: str
    kernel_sha256: str
    signature_hint: str
    dependencies: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION

    @classmethod
    def from_source(
        cls,
        kernel_id: str,
        entry_fn: str,
        source: str,
        *,
        signature_hint: str = "kernel(x)",
        allowed_helpers: Sequence[str] = (),
    ) -> "TypedKernelProgram":
        require_non_empty_str(kernel_id, "kernel_id", max_len=128)
        meta = validate_safe_kernel_source(source, entry_fn=entry_fn, allowed_helpers=allowed_helpers)
        return cls(
            kernel_id=kernel_id,
            entry_fn=entry_fn,
            source=source,
            kernel_sha256=meta["kernel_sha256"],
            signature_hint=require_non_empty_str(signature_hint, "signature_hint", max_len=128),
            dependencies=tuple(meta["referenced_helpers"]),
        )


class KernelLibrary:
    """Validated library of reusable algorithmic kernel primitives."""

    def __init__(self) -> None:
        self._kernels: dict[str, TypedKernelProgram] = {}

    def register(self, kernel: TypedKernelProgram) -> None:
        # Re-validate source on registration to block forged dataclasses.
        meta = validate_safe_kernel_source(
            kernel.source,
            entry_fn=kernel.entry_fn,
            allowed_helpers=kernel.dependencies,
        )
        if meta["kernel_sha256"] != kernel.kernel_sha256:
            raise TamperDetectedError(f"Kernel {kernel.kernel_id!r} SHA-256 mismatch")
        existing = self._kernels.get(kernel.entry_fn)
        if existing is not None and existing.kernel_sha256 != kernel.kernel_sha256:
            dependents = sorted(k.entry_fn for k in self._kernels.values() if kernel.entry_fn in k.dependencies)
            if dependents:
                raise ContractValidationError(
                    f"Refusing to overwrite helper {kernel.entry_fn!r} referenced by {dependents}"
                )
        self._kernels[kernel.entry_fn] = kernel

    def get(self, entry_fn: str) -> TypedKernelProgram | None:
        return self._kernels.get(entry_fn)

    def helper_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._kernels))

    def compose_source(self, target: TypedKernelProgram) -> str:
        order: list[str] = []
        visiting: set[str] = set()
        visited: set[str] = set()

        def _visit(dep_name: str) -> None:
            if dep_name in visited:
                return
            if dep_name in visiting:
                raise ContractValidationError(f"Cyclic kernel dependency detected at {dep_name!r}")
            dep = self._kernels.get(dep_name)
            if dep is None:
                raise ContractValidationError(f"Missing kernel dependency {dep_name!r} for {target.entry_fn!r}")
            visiting.add(dep_name)
            for sub in dep.dependencies:
                _visit(sub)
            visiting.remove(dep_name)
            visited.add(dep_name)
            order.append(dep_name)

        for dep_name in target.dependencies:
            _visit(dep_name)
        parts = [self._kernels[name].source for name in order]
        parts.append(target.source)
        return "\n\n".join(parts)


_KERNEL_RUNNER_CODE = r"""
import json, math, sys
req = json.loads(sys.stdin.read())
allowed_builtins = {
    "abs": abs, "min": min, "max": max, "sum": sum, "len": len,
    "range": range, "float": float, "int": int, "round": round, "enumerate": enumerate,
    "True": True, "False": False, "None": None,
}
ns = {"__builtins__": allowed_builtins, "math": math}
exec(compile(req["source"], "<cps_kernel>", "exec"), ns, ns)
fn = ns[req["entry_fn"]]
results = []
for args in req["cases"]:
    out = fn(*args)
    results.append(out)
sys.stdout.write(json.dumps({"ok": True, "results": results}, allow_nan=False) + "\n")
"""


def _outputs_match(act: Any, exp: Any, abs_tol: float) -> tuple[bool, float]:
    """Recursively compare scalars or list/tuple sequences of scalars with `abs_tol`."""
    if isinstance(exp, (int, float)) and not isinstance(exp, bool):
        if isinstance(act, bool) or not isinstance(act, (int, float)) or not math.isfinite(float(act)):
            return False, float("inf")
        err = abs(float(act) - float(exp))
        return err <= abs_tol, err
    if isinstance(exp, (list, tuple)):
        if not isinstance(act, (list, tuple)) or len(act) != len(exp):
            return False, float("inf")
        max_e = 0.0
        for a_item, e_item in zip(act, exp):
            ok, e_val = _outputs_match(a_item, e_item, abs_tol)
            max_e = max(max_e, e_val)
            if not ok:
                return False, max_e
        return True, max_e
    return act == exp, 0.0


def verify_kernel_in_subprocess(
    kernel: TypedKernelProgram,
    cases: Sequence[Sequence[Any]],
    expected_outputs: Sequence[Any],
    *,
    library: KernelLibrary | None = None,
    abs_tol: float = 1e-6,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Execute validated kernel inside `ContainedSubprocess` and compare against oracle outputs."""
    if len(cases) != len(expected_outputs) or not cases:
        raise ContractValidationError("cases and expected_outputs must be non-empty and equal length")
    meta = validate_safe_kernel_source(
        kernel.source,
        entry_fn=kernel.entry_fn,
        allowed_helpers=kernel.dependencies,
    )
    if meta["kernel_sha256"] != kernel.kernel_sha256:
        raise TamperDetectedError("Kernel digest mismatch before subprocess execution")
    combined_source = library.compose_source(kernel) if library is not None else kernel.source
    if library is not None:
        validate_safe_kernel_source(
            combined_source,
            entry_fn=kernel.entry_fn,
            max_nodes=min(2000, 400 * (1 + len(kernel.dependencies))),
        )
    payload = strict_canonical_json(
        {"source": combined_source, "entry_fn": kernel.entry_fn, "cases": list(cases)}
    ).encode("utf-8")

    max_out = 256 * 1024
    proc_err: str | None = None
    with tempfile.TemporaryDirectory(prefix="amde_cps_kernel_") as tmp_dir:
        env = scrub_environment(os.environ, worker_threads=1, allow_gpu=False, allow_network=False, temp_dir=tmp_dir, strict_allowlist=True)
        stdout_buf = bytearray()
        stderr_buf = bytearray()
        with ContainedSubprocess(
            [sys.executable, "-P", "-c", _KERNEL_RUNNER_CODE],
            cwd=tmp_dir,
            env=env,
            stdin_pipe=True,
            commit_limit_bytes=512 * 1024 * 1024,
            max_processes=2,
            fail_closed_job_object=True,
        ) as guard:
            assert guard.proc is not None and guard.proc.stdin is not None
            t_out = start_bounded_drain_thread(guard.proc.stdout, max_out, stdout_buf)
            t_err = start_bounded_drain_thread(guard.proc.stderr, 64 * 1024, stderr_buf)
            timed_out_evt = threading.Event()

            def _kill() -> None:
                timed_out_evt.set()
                guard.terminate()

            timer = threading.Timer(timeout_s, _kill)
            timer.daemon = True
            timer.start()
            try:
                guard.proc.stdin.write(payload)
                guard.proc.stdin.flush()
                guard.proc.stdin.close()
                rc = guard.proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out_evt.set()
                guard.terminate()
                rc = guard.proc.returncode
            except OSError as exc:
                proc_err = f"stdin_or_process_error:{type(exc).__name__}"
                guard.terminate()
                rc = guard.proc.returncode
            finally:
                timer.cancel()
                guard.close()
                t_out.join(timeout=1.5)
                t_err.join(timeout=1.5)
                for pipe, alive in (
                    (guard.proc.stdin, False),
                    (guard.proc.stdout, t_out.is_alive()),
                    (guard.proc.stderr, t_err.is_alive()),
                ):
                    if not alive:
                        try:
                            if pipe and not pipe.closed:
                                pipe.close()
                        except Exception:
                            pass

    if timed_out_evt.is_set():
        return {"passed": False, "reason": "timeout", "kernel_sha256": kernel.kernel_sha256, "isolation_mode": "SEPARATE_OS_PROCESS"}
    if proc_err is not None:
        return {"passed": False, "reason": proc_err, "kernel_sha256": kernel.kernel_sha256, "isolation_mode": "SEPARATE_OS_PROCESS"}
    if rc != 0:
        return {
            "passed": False,
            "reason": f"nonzero_exit:{rc}",
            "stderr_excerpt": bytes(stderr_buf).decode("utf-8", errors="replace")[:300],
            "kernel_sha256": kernel.kernel_sha256,
            "isolation_mode": "SEPARATE_OS_PROCESS",
        }
    if len(stdout_buf) > max_out:
        return {"passed": False, "reason": "output_too_large", "kernel_sha256": kernel.kernel_sha256, "isolation_mode": "SEPARATE_OS_PROCESS"}
    try:
        parsed = strict_json_loads(bytes(stdout_buf).decode("utf-8"), max_bytes=max_out)
    except (ContractValidationError, UnicodeDecodeError, ValueError) as exc:
        return {"passed": False, "reason": f"invalid_output_json:{type(exc).__name__}", "kernel_sha256": kernel.kernel_sha256, "isolation_mode": "SEPARATE_OS_PROCESS"}
    actual_list = parsed.get("results", [])
    if not isinstance(actual_list, list) or len(actual_list) != len(expected_outputs):
        return {"passed": False, "reason": "output_length_mismatch", "kernel_sha256": kernel.kernel_sha256}

    max_err = 0.0
    for idx, (act, exp) in enumerate(zip(actual_list, expected_outputs)):
        ok, err = _outputs_match(act, exp, abs_tol)
        if math.isfinite(err):
            max_err = max(max_err, err)
        if not ok:
            return {"passed": False, "reason": f"mismatch_at_{idx}", "max_abs_err": err if math.isfinite(err) else None, "kernel_sha256": kernel.kernel_sha256}

    return {
        "passed": True,
        "cases_verified": require_int_not_bool(len(expected_outputs), "cases_verified", min_value=1),
        "max_abs_err": max_err,
        "kernel_sha256": kernel.kernel_sha256,
        "isolation_mode": "SEPARATE_OS_PROCESS",
    }


__all__ = [
    "KernelLibrary",
    "TypedKernelProgram",
    "validate_safe_kernel_source",
    "verify_kernel_in_subprocess",
]
