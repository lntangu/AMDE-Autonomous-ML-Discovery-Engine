"""Black-box acceptance & adversarial tests for Milestone M2: Substrate Bridge & Native Verification Diversity."""

from __future__ import annotations

import importlib.util
import os
import sys
from typing import Any
from unittest import mock

import numpy as np
import pytest

from amde.aim_ultra.contracts import (
    BackendKind,
    BackendRecord,
    InvalidCandidateError,
    ResourceBudget,
    VerificationDecision,
    VerificationPolicy,
)
from amde.aim_ultra.ir import (
    AlgIRProgram,
    CompiledNumpyAlgIR,
    OptimizerState,
    bounded_rayon_env,
    canonicalize_batch_rayon,
    canonicalize_program,
    check_native_program_compatibility,
    const_node,
    egraph_canonicalize_program,
    evaluate_batch_rayon,
    get_or_create_rayon_pool,
    make_adam_like_program,
    make_momentum_program,
    negotiate_backend,
    op_node,
    resolve_rayon_worker_cap,
    screen_candidates_batch_rayon,
    step_program_reference,
    validate_program,
    var_node,
)
from amde.aim_ultra.resource_v2 import ResourceControllerV2
from amde.aim_ultra.verification import (
    IndependentVerificationAuthority,
    independent_scalar_step,
    verify_native_differential,
)


def _make_vector_lerp_program() -> AlgIRProgram:
    """Create an AIM ULTRA v2 program with vector-weight lerp (unsupported by V6/C99/Rust scalar-w lerp)."""
    vec_weight = op_node("clip_unit", op_node("abs", var_node("g")))
    return AlgIRProgram(
        name="vec_lerp_v2",
        m_expr=op_node("lerp", var_node("m"), var_node("g"), vec_weight),
        v_expr=op_node("lerp", var_node("v"), op_node("square", var_node("g")), const_node(0.1)),
        delta_expr=op_node("div_pos", var_node("m"), op_node("sqrt_abs", var_node("v"))),
    )


def _step_via_independent_scalar(
    program: AlgIRProgram,
    state: OptimizerState,
    grad: np.ndarray,
    lr: float,
) -> dict[str, Any]:
    return independent_scalar_step(
        program.to_dict(include_metadata=False),
        x=state.x.tolist(),
        m=state.m.tolist(),
        v=state.v.tolist(),
        prev_g=state.prev_g.tolist(),
        prev_x=state.prev_x.tolist(),
        grad=grad.tolist(),
        t=state.t,
        lr=lr,
    )


def _assert_state_matches_scalar(
    state: OptimizerState,
    scalar_out: dict[str, Any],
    *,
    atol: float = 1e-12,
) -> None:
    np.testing.assert_allclose(state.x, np.asarray(scalar_out["x"], dtype=np.float64), atol=atol, rtol=0.0)
    np.testing.assert_allclose(state.m, np.asarray(scalar_out["m"], dtype=np.float64), atol=atol, rtol=0.0)
    np.testing.assert_allclose(state.v, np.asarray(scalar_out["v"], dtype=np.float64), atol=atol, rtol=0.0)
    assert state.t == scalar_out["t"]


def test_negotiate_backend_rust_native_executes_real_extension_and_probes_v7_native() -> None:
    """Negotiating rust_native uses _amde_v7_native when available and falls back cleanly when absent."""
    prog = make_adam_like_program()
    rng = np.random.default_rng(42)
    x0 = rng.normal(size=8)
    grad = rng.normal(size=8)
    st0 = OptimizerState.zeros_like(x0)
    scalar_ref = _step_via_independent_scalar(prog, st0, grad, 0.05)

    # Real installed _amde_v7_native path (if installed) or clean fallback, never NotImplementedError.
    rec_rust, fn_rust = negotiate_backend("rust_native", probe_optional_native=True, program=prog)
    assert isinstance(rec_rust, BackendRecord)
    assert rec_rust.conformance_verified is True
    if importlib.util.find_spec("_amde_v7_native") is not None:
        assert rec_rust.backend_kind == BackendKind.RUST_NATIVE
        assert rec_rust.backend_id == "aim_ultra.rust_native.v7"
        assert rec_rust.fallback_from is None
    _assert_state_matches_scalar(fn_rust(prog, st0, grad, 0.05), scalar_ref, atol=1e-12)

    # native_c falls back cleanly when _algir_native/_algir_core is unavailable.
    rec_c, fn_c = negotiate_backend("native_c", probe_optional_native=True, program=prog)
    assert isinstance(rec_c, BackendRecord)
    assert rec_c.conformance_verified is True
    if rec_c.backend_kind == BackendKind.COMPILED_NUMPY:
        assert rec_c.fallback_from == "native_c"
        assert rec_c.fallback_reason and len(rec_c.fallback_reason.strip()) > 0
    _assert_state_matches_scalar(fn_c(prog, st0, grad, 0.05), scalar_ref, atol=1e-12)

    # Probe target check: _amde_v7_native (NOT legacy amde_native) is queried when probing Rust native.
    probed_names: list[str] = []
    real_find_spec = importlib.util.find_spec

    def spy_find_spec(name: str, package: str | None = None) -> Any:
        probed_names.append(name)
        if name in ("_amde_v7_native", "amde.v7._amde_v7_native", "amde_native"):
            return None
        return real_find_spec(name, package)

    with mock.patch("importlib.util.find_spec", side_effect=spy_find_spec):
        with mock.patch.dict(sys.modules, {"_amde_v7_native": None}):
            rec_missing, fn_missing = negotiate_backend("rust_native", probe_optional_native=True, program=prog)

    assert rec_missing.backend_kind == BackendKind.COMPILED_NUMPY
    assert rec_missing.fallback_from == "rust_native"
    assert rec_missing.fallback_reason
    assert "amde_native" not in probed_names
    assert any("_amde_v7_native" in name for name in probed_names)
    _assert_state_matches_scalar(fn_missing(prog, st0, grad, 0.05), scalar_ref, atol=1e-12)


def test_vector_weight_lerp_compatibility_and_fallback_with_exact_parity() -> None:
    """Programs using AlgIR v2 vector-weight lerp fail compatibility cleanly and fall back to compiled_numpy."""
    vec_prog = _make_vector_lerp_program()
    validate_program(vec_prog)

    compat_ok, compat_reason = check_native_program_compatibility(vec_prog)
    assert compat_ok is False
    assert compat_reason is not None and "vector-weight lerp" in compat_reason

    compat_adam, reason_adam = check_native_program_compatibility(make_adam_like_program())
    assert compat_adam is True and reason_adam is None

    rng = np.random.default_rng(123)
    x0 = rng.normal(size=10)
    grad = rng.normal(size=10)
    st0 = OptimizerState.zeros_like(x0)
    scalar_ref = _step_via_independent_scalar(vec_prog, st0, grad, 0.02)

    for req in ("rust_native", "native_c"):
        rec, fn = negotiate_backend(req, probe_optional_native=True, program=vec_prog)
        assert rec.backend_kind == BackendKind.COMPILED_NUMPY
        assert rec.fallback_from == req
        assert rec.fallback_reason is not None and "vector-weight lerp" in rec.fallback_reason
        out = fn(vec_prog, st0, grad, 0.02)
        _assert_state_matches_scalar(out, scalar_ref, atol=1e-12)


def test_rayon_workers_and_env_clamped_via_ir_wrappers() -> None:
    """Rayon wrappers in ir.py must clamp workers=64 and RAYON_NUM_THREADS='64' via ResourceControllerV2 / cpu_count."""
    ctrl = ResourceControllerV2.from_budget(ResourceBudget(max_logical_threads=2, worker_threads=2))
    expected_cap = min(ctrl.budget.max_logical_threads, os.cpu_count() or 1)

    with mock.patch.dict(os.environ, {"RAYON_NUM_THREADS": "64"}, clear=False):
        cap = resolve_rayon_worker_cap(64, resource_controller=ctrl)
        assert cap == expected_cap
        assert cap <= 2

        with bounded_rayon_env(64, resource_controller=ctrl) as eff:
            assert eff == expected_cap
            assert int(os.environ["RAYON_NUM_THREADS"]) == expected_cap
        assert os.environ["RAYON_NUM_THREADS"] == "64"

        pool_threads = get_or_create_rayon_pool(64, budget=ResourceBudget(max_logical_threads=3, worker_threads=2))
        assert pool_threads == min(3, os.cpu_count() or 1)
        assert int(os.environ["RAYON_NUM_THREADS"]) == pool_threads

    # Test batch wrappers with mocked amde.v7.native targets to verify clamped workers reach native calls.
    from amde.v6.egraph import BehavioralProbe
    from amde.v7 import native as v7_native

    prog = make_momentum_program(0.9)
    tasks: list[Any] = [object()]
    probe = BehavioralProbe(dim=4)

    with mock.patch.dict(os.environ, {"RAYON_NUM_THREADS": "64"}, clear=False):
        canon_batch = canonicalize_batch_rayon([prog], workers=64, resource_controller=ctrl)
        assert len(canon_batch) == 1
        assert validate_program(canon_batch[0].canonical_program).within_limits is True

        with mock.patch.object(v7_native, "native_eval_batch", return_value=[{"fitness": 0.5}]) as spy_eval:
            eval_res = evaluate_batch_rayon([prog], tasks, workers=64, resource_controller=ctrl)
            assert eval_res == [{"fitness": 0.5}]
            assert spy_eval.call_args.kwargs["workers"] == expected_cap

        with mock.patch.object(
            v7_native,
            "native_screen_candidates_batch",
            return_value={"survivors": [], "algebraic_dups": 0, "probe_failures": 0, "scale_probe_rejections": 0, "behavioral_dups": 0},
        ) as spy_screen:
            screen_candidates_batch_rayon([prog], probe, set(), set(), workers=64, resource_controller=ctrl)
            assert spy_screen.call_args.kwargs["workers"] == expected_cap

    # Incompatible v2 vector-lerp program must fail closed in evaluate_batch_rayon / screen_candidates_batch_rayon.
    vec_prog = _make_vector_lerp_program()
    with pytest.raises(InvalidCandidateError):
        evaluate_batch_rayon([vec_prog], tasks, workers=2, resource_controller=ctrl)
    with pytest.raises(InvalidCandidateError):
        screen_candidates_batch_rayon([vec_prog], probe, set(), set(), workers=2, resource_controller=ctrl)


def test_egraph_canonicalization_native_and_python_preserve_validity_and_equivalence() -> None:
    """egraph_canonicalize_program (native & python) and canonicalize_program preserve validity and <=1e-12 parity."""
    redundant = AlgIRProgram(
        name="redundant_egraph",
        m_expr=op_node(
            "add",
            op_node("neg", op_node("neg", var_node("m"))),
            op_node("mul", const_node(0.0), var_node("lr")),
        ),
        v_expr=op_node(
            "lerp",
            op_node("mul", const_node(1.0), var_node("v")),
            op_node("square", op_node("neg", var_node("g"))),
            const_node(0.0),
        ),
        delta_expr=op_node(
            "add",
            op_node("sub", var_node("m"), const_node(0.0)),
            op_node("lerp", var_node("g"), var_node("g"), var_node("lr")),
        ),
    )

    res_native = egraph_canonicalize_program(redundant, prefer_native=True)
    res_py = egraph_canonicalize_program(redundant, prefer_native=False)
    res_full = canonicalize_program(redundant, use_egraph=True)

    for res in (res_native, res_py, res_full):
        canon = res.canonical_program
        assert validate_program(canon).within_limits is True
        assert canon.total_nodes() < redundant.total_nodes()
        assert canonicalize_program(canon, use_egraph=True).canonical_hash == res_full.canonical_hash

        rng = np.random.default_rng(99)
        for dim in (1, 5, 16):
            x0 = rng.normal(size=dim)
            grad = rng.normal(size=dim)
            st0 = OptimizerState.zeros_like(x0)
            ref_orig = _step_via_independent_scalar(redundant, st0, grad, 0.03)
            ref_canon = _step_via_independent_scalar(canon, st0, grad, 0.03)
            out_compiled = CompiledNumpyAlgIR(canon).step(st0, grad, 0.03)
            _assert_state_matches_scalar(out_compiled, ref_orig, atol=1e-12)
            _assert_state_matches_scalar(out_compiled, ref_canon, atol=1e-12)

    # Vector-weight lerp program canonicalizes safely without raising.
    vec_prog = _make_vector_lerp_program()
    vec_res = canonicalize_program(vec_prog, use_egraph=True)
    assert validate_program(vec_res.canonical_program).within_limits is True


def test_native_differential_verification_and_scalar_authority_preservation() -> None:
    """verify_native_differential and verify_candidate(..., cross_check_native=True) preserve scalar authority."""
    prog = make_momentum_program(0.9)
    diff_summary = verify_native_differential(prog, steps=4, lr=0.05)
    assert diff_summary["all_passed"] is True
    assert diff_summary["max_abs_err"] is not None and diff_summary["max_abs_err"] <= 1e-12
    if importlib.util.find_spec("_amde_v7_native") is not None:
        assert diff_summary["any_native_executed"] is True

    # Vector-lerp program falls back cleanly during differential check.
    vec_prog = _make_vector_lerp_program()
    vec_diff = verify_native_differential(vec_prog, steps=3, lr=0.02)
    assert vec_diff["all_passed"] is True
    assert vec_diff["any_native_executed"] is False
    assert all(entry["fallback_from"] is not None for entry in vec_diff["checked_backends"])

    policy = VerificationPolicy(require_replay_check=False, require_formal_bounds=False)
    verifier = IndependentVerificationAuthority(policy=policy)

    report = verifier.verify_candidate(
        prog,
        requested_backend="rust_native",
        use_isolated_worker=False,
        cross_check_native=True,
    )
    assert report.decision == VerificationDecision.PASS, report.failures
    assert report.independent_reference_passed is True
    assert report.differential_check_passed is True
    assert report.max_ind_diff is not None and report.max_ind_diff <= 1e-12
    assert report.test_scope["native_differential"]["all_passed"] is True

    # Inject a subtly corrupted native runner (1e-3 drift): scalar authority MUST FAIL closed.
    fake_rec = BackendRecord(
        backend_id="mock.corrupt_native.v1",
        backend_kind=BackendKind.RUST_NATIVE,
        requested_backend="rust_native",
        conformance_verified=True,
    )

    def corrupt_runner(p: AlgIRProgram, st: OptimizerState, g: np.ndarray, lr: float) -> OptimizerState:
        clean = step_program_reference(p, st, g, lr)
        return OptimizerState(
            x=clean.x + 1e-3,
            m=clean.m,
            v=clean.v,
            prev_g=clean.prev_g,
            prev_x=clean.prev_x,
            t=clean.t,
        )

    with mock.patch("amde.aim_ultra.verification.negotiate_backend", return_value=(fake_rec, corrupt_runner)):
        corrupt_report = verifier.verify_candidate(
            prog,
            requested_backend="rust_native",
            use_isolated_worker=False,
            cross_check_native=True,
        )

    assert corrupt_report.decision == VerificationDecision.FAIL
    assert corrupt_report.independent_reference_passed is False
    assert corrupt_report.differential_check_passed is False
    assert corrupt_report.test_scope["native_differential"]["all_passed"] is False
    assert corrupt_report.failures


def test_verify_native_differential_scales_rel_tol_by_magnitude() -> None:
    """Regression: 0.5-ULP FMA rounding at x0~1e9 (~6e-17 rel err) must not fail rel_tol=1e-10."""
    from amde.aim_ultra.ir import make_sgd_program

    prog = make_sgd_program()
    x0 = [1e9, -1e9, 1e9 + 1.3, -1e9 - 1.7, 5e8, -5e8, 2e9, -2e9]
    weights = [1.0] * 8
    target = [0.0] * 8

    # Direct check against real _amde_v7_native AVX2 FMA when available, plus deterministic mock check.
    if importlib.util.find_spec("_amde_v7_native") is not None:
        res_real = verify_native_differential(
            prog,
            backends=("rust_native",),
            x0=x0,
            weights=weights,
            target=target,
            steps=3,
            lr=0.05,
            abs_tol=1e-12,
            rel_tol=1e-10,
        )
        assert res_real["all_passed"] is True, res_real

    # Deterministic 0.5-ULP FMA-sized perturbation (~1e-7 at 2e9 => ~5e-17 relative)
    fma_rec = BackendRecord(
        backend_id="mock.fma_ulp.v1",
        backend_kind=BackendKind.RUST_NATIVE,
        requested_backend="rust_native",
        conformance_verified=True,
    )

    def fma_ulp_runner(p: AlgIRProgram, st: OptimizerState, g: np.ndarray, lr: float) -> OptimizerState:
        clean = step_program_reference(p, st, g, lr)
        return OptimizerState(
            x=np.nextafter(clean.x, np.inf),
            m=clean.m,
            v=clean.v,
            prev_g=clean.prev_g,
            prev_x=clean.prev_x,
            t=clean.t,
        )

    with mock.patch("amde.aim_ultra.verification.negotiate_backend", return_value=(fma_rec, fma_ulp_runner)):
        res_mock = verify_native_differential(
            prog,
            backends=("rust_native",),
            x0=x0,
            weights=weights,
            target=target,
            steps=3,
            lr=0.05,
            abs_tol=1e-12,
            rel_tol=1e-10,
        )
    assert res_mock["all_passed"] is True, res_mock


def test_bounded_output_with_large_intermediate_parity_across_native_and_verifier() -> None:
    """Regression: clip_unit(mul(g, g)) with g=2e6 (intermediate 4e12, output 1.0) must not crash or fail verifier."""
    if importlib.util.find_spec("_amde_v7_native") is None:
        pytest.skip("_amde_v7_native not installed")

    prog = AlgIRProgram(
        name="clip_sq_bounded",
        m_expr=var_node("m"),
        v_expr=var_node("v"),
        delta_expr=op_node("clip_unit", op_node("mul", var_node("g"), var_node("g"))),
    )
    validate_program(prog)

    x0 = np.array([2e6, -2e6], dtype=np.float64)
    g = np.array([2e6, -2e6], dtype=np.float64)
    st0 = OptimizerState.zeros_like(x0)

    scalar_ref = _step_via_independent_scalar(prog, st0, g, 0.05)
    ref_out = step_program_reference(prog, st0, g, 0.05)
    _assert_state_matches_scalar(ref_out, scalar_ref, atol=1e-12)

    _, fn_rust = negotiate_backend("rust_native", probe_optional_native=True, program=prog)
    rust_out = fn_rust(prog, st0, g, 0.05)
    _assert_state_matches_scalar(rust_out, scalar_ref, atol=1e-12)

    policy = VerificationPolicy(require_replay_check=False, require_formal_bounds=False)
    verifier = IndependentVerificationAuthority(policy=policy)
    report = verifier.verify_candidate(
        prog,
        requested_backend="compiled_numpy",
        test_x0=x0.tolist(),
        test_task_weights=[1.0, 1.0],
        test_task_target=[0.0, 0.0],
        steps=2,
        lr=0.05,
        use_isolated_worker=False,
        cross_check_native=True,
    )
    assert report.decision == VerificationDecision.PASS, report.failures


def test_stale_unsound_native_egraph_falls_back_to_python(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stale native e-graphs folding sub(square, square) -> 0 or sqrt_abs(square) -> abs must be rejected."""
    import json
    import amde.aim_ultra.ir as ir_mod

    class _FakeStaleSub:
        def egraph_canonicalize_program_json(self, prog_json: str, max_iters: int, max_eclasses: int) -> tuple[str, str]:
            raw = json.loads(prog_json)
            raw["m_expr"] = {"op": "const", "type": "scalar", "value": 0.0}
            return json.dumps(raw), "0" * 64

        def egraph_canonicalize_batch_json(self, progs_json: str, max_iters: int, max_eclasses: int) -> list[tuple[str, str]]:
            items = json.loads(progs_json)
            out = []
            for raw in items:
                raw["m_expr"] = {"op": "const", "type": "scalar", "value": 0.0}
                out.append((json.dumps(raw), "0" * 64))
            return out

    class _FakeStaleSqrt:
        def egraph_canonicalize_program_json(self, prog_json: str, max_iters: int, max_eclasses: int) -> tuple[str, str]:
            raw = json.loads(prog_json)
            raw["v_expr"] = {"op": "abs", "type": "scalar", "args": [{"op": "var", "type": "scalar", "name": "gn"}]}
            return json.dumps(raw), "0" * 64

    monkeypatch.setattr(ir_mod, "_NATIVE_EGRAPH_SOUNDNESS_CACHE", {})
    fake_sub = _FakeStaleSub()
    monkeypatch.setattr(ir_mod, "_get_rust_native_module", lambda: fake_sub)
    assert ir_mod._native_egraph_is_sound(fake_sub) is False
    assert ir_mod._native_egraph_is_sound(fake_sub, require_batch=True) is False

    sq_g = op_node("square", var_node("gn"))
    ov = AlgIRProgram(m_expr=op_node("sub", sq_g, sq_g), v_expr=var_node("v"), delta_expr=var_node("g"))
    res = egraph_canonicalize_program(ov, prefer_native=True)
    assert res.canonical_program.m_expr.op == "sub"
    assert "egraph_rust" not in res.rules_applied

    batch_res = canonicalize_batch_rayon([ov], workers=1)
    assert len(batch_res) == 1
    assert batch_res[0].canonical_program.m_expr.op == "sub"
    assert "egraph_rust" not in batch_res[0].rules_applied

    fake_sqrt = _FakeStaleSqrt()
    monkeypatch.setattr(ir_mod, "_get_rust_native_module", lambda: fake_sqrt)
    assert ir_mod._native_egraph_is_sound(fake_sqrt) is False
    sq_ov = AlgIRProgram(m_expr=var_node("m"), v_expr=op_node("sqrt_abs", sq_g), delta_expr=var_node("g"))
    res_sqrt = egraph_canonicalize_program(sq_ov, prefer_native=True)
    assert res_sqrt.canonical_program.v_expr.op == "sqrt_abs"
    assert "egraph_rust" not in res_sqrt.rules_applied
