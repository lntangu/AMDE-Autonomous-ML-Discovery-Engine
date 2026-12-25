"""Tests for V8-CPS-GENERAL AST-allowlisted compositional kernels."""

from __future__ import annotations

import pytest

from amde.aim_ultra.contracts import ContractValidationError, TamperDetectedError
from amde.aim_ultra.cps_kernels import (
    KernelLibrary,
    TypedKernelProgram,
    validate_safe_kernel_source,
    verify_kernel_in_subprocess,
)


def test_cps_kernel_rejects_unsafe_ast_constructs() -> None:
    for bad_src in (
        "import os\ndef f(x):\n    return 1\n",
        "def f(x):\n    return eval('1')\n",
        "def f(x):\n    return x.__class__\n",
        "def f(x):\n    while x > 0:\n        x -= 1\n    return x\n",
        "def _priv(x):\n    return x\n",
        "def f(x):\n    return open('a')\n",
        "def f(x):\n    @f\n    def _evil():\n        return 1\n    return 1\n",
        "def f(x):\n    def inner():\n        return 1\n    return inner()\n",
        "def f(x):\n    math.sqrt = x\n    return x\n",
        "def f(_x):\n    return 1\n",
    ):
        with pytest.raises(ContractValidationError):
            validate_safe_kernel_source(bad_src, entry_fn="f" if "def f(" in bad_src else "_priv")
    with pytest.raises(ContractValidationError):
        validate_safe_kernel_source("def f(x):\n    return x\n", entry_fn="f", allowed_helpers=("sum",))


def test_cps_kernel_library_composition_and_subprocess_verification() -> None:
    lib = KernelLibrary()
    helper = TypedKernelProgram.from_source(
        "h_sq",
        "square_val",
        "def square_val(x):\n    return x * x\n",
        signature_hint="square_val(x: float) -> float",
    )
    lib.register(helper)
    kernel = TypedKernelProgram.from_source(
        "k_l2",
        "vec_norm",
        (
            "def vec_norm(xs):\n"
            "    total = 0.0\n"
            "    for i in range(len(xs)):\n"
            "        total += square_val(xs[i])\n"
            "    return math.sqrt(total)\n"
        ),
        signature_hint="vec_norm(xs: list[float]) -> float",
        allowed_helpers=lib.helper_names(),
    )
    assert kernel.dependencies == ("square_val",)
    rep = verify_kernel_in_subprocess(kernel, [([3.0, 4.0],), ([0.0, 0.0],)], [5.0, 0.0], library=lib)
    assert rep["passed"] is True
    assert rep["cases_verified"] == 2
    assert rep["max_abs_err"] < 1e-12
    assert rep["isolation_mode"] == "SEPARATE_OS_PROCESS"

    # m3: list[float] tolerance comparison works
    vec_k = TypedKernelProgram.from_source("k_scale", "scale_v", "def scale_v(xs):\n    return [xs[0] * 0.5, xs[1] * 0.5]\n")
    rep_v = verify_kernel_in_subprocess(vec_k, [([1.0, 3.0],)], [[0.5000001, 1.5]], abs_tol=1e-5)
    assert rep_v["passed"] is True

    # M3: Overwriting helper referenced by registered kernel must fail closed
    lib.register(kernel)
    helper_v2 = TypedKernelProgram.from_source("h_sq2", "square_val", "def square_val(x):\n    return x + x\n")
    with pytest.raises(ContractValidationError, match="referenced by"):
        lib.register(helper_v2)

    forged = TypedKernelProgram(
        kernel_id="forged",
        entry_fn="square_val",
        source="def square_val(x):\n    return x\n",
        kernel_sha256="0" * 64,
        signature_hint="square_val(x)",
    )
    with pytest.raises(TamperDetectedError):
        lib.register(forged)
