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
    ):
        with pytest.raises(ContractValidationError):
            validate_safe_kernel_source(bad_src, entry_fn="f" if "def f(" in bad_src else "_priv")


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
    rep = verify_kernel_in_subprocess(kernel, [([3.0, 4.0],), ([0.0, 0.0],)], [5.0, 0.0], library=lib)
    assert rep["passed"] is True
    assert rep["cases_verified"] == 2
    assert rep["max_abs_err"] < 1e-12
    assert rep["isolation_mode"] == "SEPARATE_OS_PROCESS"

    forged = TypedKernelProgram(
        kernel_id="forged",
        entry_fn="square_val",
        source="def square_val(x):\n    return x\n",
        kernel_sha256="0" * 64,
        signature_hint="square_val(x)",
    )
    with pytest.raises(TamperDetectedError):
        lib.register(forged)
