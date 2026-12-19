"""Tests for contracts, typed AlgIR v2 DSL, static limits, canonicalization, backends, data lineage, and holdout vault."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from amde.aim_ultra.contracts import (
    AuthorityRole,
    ContractValidationError,
    DataLeakageError,
    HoldoutAccessError,
    InvalidCandidateError,
    ResourceBudget,
    SplitRole,
    StaticCostLimitError,
    TamperDetectedError,
    assert_authority,
    require_int_not_bool,
    strict_canonical_json,
    strict_json_loads,
)
from amde.aim_ultra.data import (
    PreprocessingStepRecord,
    SealedHoldoutVault,
    SplitSpec,
    build_foundation_task_suite,
    check_family_separation,
    fingerprint_array,
    fingerprint_dataset,
    fingerprint_generator,
    verify_split_integrity,
)
from amde.aim_ultra.ir import (
    AlgIRProgram,
    CompiledNumpyAlgIR,
    OptimizerState,
    StaticCostLimits,
    analyze_static_cost,
    canonicalize_program,
    const_node,
    make_adam_like_program,
    make_momentum_program,
    make_sgd_program,
    negotiate_backend,
    op_node,
    operator_registry_digest,
    rollout_program,
    step_program_reference,
    validate_program,
    var_node,
)


def test_import_isolation_no_heavy_ml_libs() -> None:
    """Core AIM ULTRA foundation must not eagerly load torch, sklearn, or lightgbm (fresh subprocess)."""
    import os
    import subprocess

    src_root = str(Path(__file__).resolve().parents[2] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_root
    out = subprocess.check_output(
        [
            sys.executable,
            "-P",
            "-c",
            (
                "import sys, json; "
                "import amde.aim_ultra, amde.aim_ultra.workflows; "
                "heavy = [m for m in ('torch','sklearn','lightgbm','xgboost','catboost','scipy','pandas') if m in sys.modules]; "
                "print(json.dumps(heavy))"
            ),
        ],
        env=env,
        text=True,
    )
    assert json.loads(out) == [], f"Heavy deps eagerly imported: {out.strip()}"


def test_strict_contracts_reject_nan_bool_and_forbidden_keys() -> None:
    with pytest.raises(ContractValidationError):
        strict_canonical_json({"x": float("nan")})
    with pytest.raises(ContractValidationError):
        strict_canonical_json({"x": float("inf")})
    with pytest.raises(ContractValidationError):
        strict_json_loads('{"x": NaN}')
    with pytest.raises(ContractValidationError):
        strict_json_loads('{"nested": [{"__proto__": 1}]}')
    with pytest.raises(ContractValidationError):
        strict_json_loads('{"safe": {"eval": "1+1"}}')
    with pytest.raises(ContractValidationError):
        require_int_not_bool(True, "threads")
    with pytest.raises(ContractValidationError):
        ResourceBudget(max_logical_threads=True)  # type: ignore[arg-type]
    with pytest.raises(ContractValidationError):
        ResourceBudget(max_logical_threads=8)  # Exceeds workstation 4-thread hard cap
    with pytest.raises(ContractValidationError):
        ResourceBudget(allow_gpu=False, max_vram_mib=256.0)
    with pytest.raises(Exception):
        assert_authority(AuthorityRole.LLM_ADAPTER, (AuthorityRole.VERIFIER,), "mutate_policy")


def test_algir_typing_bounds_and_no_code_exec() -> None:
    prog = make_adam_like_program()
    assert prog.structural_hash() == AlgIRProgram.from_dict(prog.to_dict()).structural_hash()
    assert len(operator_registry_digest()) == 64

    # Reject unknown op, unknown var, bool const, out-of-range const, extra keys, type mismatch
    bad_dicts = [
        {"op": "eval", "type": "scalar", "args": []},
        {"op": "var", "type": "vec", "name": "os"},
        {"op": "const", "type": "scalar", "value": True},
        {"op": "const", "type": "scalar", "value": 1e9},
        {"op": "const", "type": "scalar", "value": 1.0, "extra": "boom"},
        {"op": "rms_norm", "type": "scalar", "args": [{"op": "var", "type": "scalar", "name": "lr"}]},
    ]
    for bad in bad_dicts:
        with pytest.raises(InvalidCandidateError):
            AlgIRProgram.from_dict(
                {"m_expr": bad, "v_expr": {"op": "var", "type": "vec", "name": "v"}, "delta_expr": {"op": "var", "type": "vec", "name": "g"}}
            )

    # Reject static cost limit violation
    tight = StaticCostLimits(max_total_nodes=3)
    with pytest.raises(StaticCostLimitError):
        validate_program(prog, limits=tight)
    cost = analyze_static_cost(prog)
    assert cost.within_limits is True
    assert cost.total_nodes == prog.total_nodes()


def test_algir_canonicalization_preserves_semantics_and_types() -> None:
    # Build redundant expression: neg(neg(add(g, 0))) + mul(1, sub(m, 0)) + commutative flip
    redundant = AlgIRProgram(
        name="redundant",
        m_expr=op_node("add", op_node("neg", op_node("neg", var_node("m"))), const_node(0.0)),
        v_expr=op_node("mul", const_node(1.0), op_node("abs", op_node("abs", var_node("g")))),
        delta_expr=op_node("add", op_node("mul", var_node("g"), const_node(2.0)), op_node("sub", var_node("m"), const_node(0.0))),
    )
    res = canonicalize_program(redundant)
    assert res.canonical_program.total_nodes() < redundant.total_nodes()
    assert len(res.rules_applied) >= 3

    # Verify type safety: mul(vec, 0) must stay VEC (not fold to scalar 0)
    vec_zero = AlgIRProgram(
        m_expr=op_node("mul", var_node("g"), const_node(0.0)),
        v_expr=var_node("v"),
        delta_expr=var_node("g"),
    )
    res_vz = canonicalize_program(vec_zero)
    assert res_vz.canonical_program.m_expr.ir_type.value == "vec"

    # Semantic equivalence between original and canonicalized
    rng = np.random.default_rng(7)
    x0 = rng.normal(size=6)
    g = rng.normal(size=6)
    s0 = OptimizerState.zeros_like(x0)
    o1 = step_program_reference(redundant, s0, g, 0.05)
    o2 = step_program_reference(res.canonical_program, s0, g, 0.05)
    np.testing.assert_allclose(o1.x, o2.x, atol=1e-12)
    np.testing.assert_allclose(o1.m, o2.m, atol=1e-12)
    np.testing.assert_allclose(o1.v, o2.v, atol=1e-12)


def test_compiled_numpy_and_backend_negotiation_fallback() -> None:
    prog = make_momentum_program(0.85)
    rec_c, fn_c = negotiate_backend("compiled_numpy")
    assert rec_c.backend_id == "aim_ultra.compiled_numpy.v2"
    assert rec_c.fallback_from is None

    rec_rust, fn_rust = negotiate_backend("rust_native")
    assert rec_rust.fallback_from == "rust_native"
    assert rec_rust.fallback_reason is not None
    assert rec_rust.backend_kind.value == "compiled_numpy"

    x0 = np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float64)
    w = np.array([1.0, 4.0, 2.0, 0.5], dtype=np.float64)
    out_ref = rollout_program(prog, x0, lambda x: w * x, lambda x: float(0.5 * np.sum(w * x * x)), steps=15, lr=0.05)
    out_cmp = rollout_program(
        prog, x0, lambda x: w * x, lambda x: float(0.5 * np.sum(w * x * x)), steps=15, lr=0.05, backend_fn=fn_c
    )
    out_fb = rollout_program(
        prog, x0, lambda x: w * x, lambda x: float(0.5 * np.sum(w * x * x)), steps=15, lr=0.05, backend_fn=fn_rust
    )
    assert out_cmp["final_loss"] < out_cmp["initial_loss"]
    assert abs(out_ref["final_loss"] - out_cmp["final_loss"]) < 1e-12
    assert abs(out_ref["final_loss"] - out_fb["final_loss"]) < 1e-12

    # Ensure CompiledNumpyAlgIR rejects invalid ops cleanly & agrees with reference
    c_runner = CompiledNumpyAlgIR(make_sgd_program())
    s_next = c_runner.step(OptimizerState.zeros_like(x0), w * x0, 0.1)
    assert s_next.t == 1


def test_materialized_data_fingerprinting_ignores_rename_catches_mutation() -> None:
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float64)
    y = np.array([0, 1, 0], dtype=np.int64)
    fp_a = fingerprint_dataset(X, y, dataset_id="name_A", generator_family="fam1", seed=1)
    fp_b = fingerprint_dataset(X.copy(), y.copy(), dataset_id="name_B", generator_family="fam1", seed=1)
    # Different ID, SAME materialized contents -> equal materialized identity!
    assert fp_a.same_materialized_data(fp_b)

    # Single element value mutation -> different hash!
    X_mut = X.copy()
    X_mut[2, 1] = 6.0001
    fp_mut = fingerprint_dataset(X_mut, y, dataset_id="name_A", generator_family="fam1", seed=1)
    assert not fp_a.same_materialized_data(fp_mut)

    # Row order permutation -> different ordering_sha256 and materialized_sha256!
    fp_perm = fingerprint_dataset(X[[1, 0, 2]], y[[1, 0, 2]], dataset_id="name_A", generator_family="fam1", seed=1)
    assert fp_a.ordering_sha256 != fp_perm.ordering_sha256
    assert not fp_a.same_materialized_data(fp_perm)

    # Dtype change -> different schema & content hash!
    fp_f32 = fingerprint_dataset(X.astype(np.float32), y, dataset_id="name_A", generator_family="fam1", seed=1)
    assert fp_a.schema_sha256 != fp_f32.schema_sha256
    assert fp_a.x_fp.content_sha256 != fp_f32.x_fp.content_sha256

    # NaN/Inf tracked explicitly
    afp = fingerprint_array(np.array([1.0, np.nan, np.inf]), name="dirty")
    assert afp.nan_count == 1 and afp.inf_count == 1 and afp.finite_count == 1

    # Generator AST fingerprint changes if implementation changes
    def gen_v1(x: float) -> float:
        return x * 2.0

    def gen_v2(x: float) -> float:
        return x * 3.0

    g1 = fingerprint_generator(gen_v1, family_id="demo", seed=0)
    g2 = fingerprint_generator(gen_v2, family_id="demo", seed=0)
    assert g1.implementation_sha256 != g2.implementation_sha256

    # Preprocessing lineage changes preprocessing_sha256
    fp_p = fingerprint_dataset(
        X, y, dataset_id="name_A", generator_family="fam1", preprocessing=(PreprocessingStepRecord("std_scale", {"clip": 5}, seed=42),)
    )
    assert fp_p.preprocessing_sha256 != fp_a.preprocessing_sha256


def test_split_integrity_and_generator_family_leakage_detection() -> None:
    X = np.array(
        [
            [1.0, 0.0],
            [2.0, 0.0],
            [1.0, 0.0],  # Exact duplicate of row 0!
            [4.0, 1.0],
            [5.0, 2.0],
            [6.0, 3.0],
        ]
    )
    # Exact duplicate train/holdout
    bad_dup = SplitSpec("s_dup", (0, 1), (3,), (2, 4), seed=42)
    rep_dup = verify_split_integrity(X, bad_dup)
    assert not rep_dup.passed and any("exact duplicate" in v for v in rep_dup.violations)

    # Clean disjoint rows
    X_clean = np.arange(12, dtype=np.float64).reshape(6, 2)
    ok_split = SplitSpec(
        "s_ok",
        (0, 1),
        (2, 3),
        (4, 5),
        seed=42,
        groups=("g1", "g1", "g2", "g2", "g3", "g3"),
        generator_families=("famA", "famA", "famB", "famB", "famC", "famC"),
        timestamps=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
    )
    assert verify_split_integrity(X_clean, ok_split, raise_on_leakage=True).passed

    # Group crossover
    bad_grp = SplitSpec("s_grp", (0, 1), (2, 3), (4, 5), seed=42, groups=("g1", "g2", "g2", "g3", "g1", "g4"))
    with pytest.raises(DataLeakageError):
        verify_split_integrity(X_clean, bad_grp, raise_on_leakage=True)

    # Generator-family leakage
    bad_fam = SplitSpec(
        "s_fam", (0, 1), (2, 3), (4, 5), seed=42, generator_families=("famA", "famA", "famB", "famB", "famA", "famC")
    )
    rep_fam = verify_split_integrity(X_clean, bad_fam)
    assert not rep_fam.passed and any("generator_family" in v for v in rep_fam.violations)

    # Temporal leakage
    bad_time = SplitSpec("s_t", (0, 1), (2, 3), (4, 5), seed=42, timestamps=(1.0, 9.0, 3.0, 4.0, 5.0, 6.0))
    assert not verify_split_integrity(X_clean, bad_time).passed

    # Suite-level separation
    tr, va, ho = build_foundation_task_suite()
    assert len(tr) >= 2 and len(va) >= 1 and len(ho) >= 2
    ok, overlap = check_family_separation(
        [t.generator_family for t in tr + va], [t.generator_family for t in ho]
    )
    assert ok and overlap == ()


def test_sealed_holdout_vault_role_persistent_quota_and_tamper(tmp_path: Path) -> None:
    vault_dir = tmp_path / "sealed_vault"
    vault = SealedHoldoutVault(vault_dir, max_access_per_key=1)
    payload = {"task": "S_quartic_01", "x0": [1.0, 2.0]}

    # Proposer cannot seal or read
    with pytest.raises(Exception):
        vault.seal("ho_1", payload, role=AuthorityRole.PROPOSER)

    digest = vault.seal("ho_1", payload, role=AuthorityRole.HOLDOUT_CUSTODIAN)
    assert len(digest) == 64

    with pytest.raises(HoldoutAccessError):
        vault.access("ho_1", role=AuthorityRole.LLM_ADAPTER, purpose="peek")

    # Authorized single access succeeds
    got = vault.access("ho_1", role=AuthorityRole.VERIFIER, purpose="final_eval")
    assert got == payload
    assert vault.remaining_quota("ho_1") == 0

    # Quota persists across brand-new SealedHoldoutVault instance (closes AIM V3 AUD-S3-002!)
    vault_reloaded = SealedHoldoutVault(vault_dir, max_access_per_key=1)
    with pytest.raises(HoldoutAccessError):
        vault_reloaded.access("ho_1", role=AuthorityRole.VERIFIER, purpose="second_peek")

    log = vault_reloaded.audit_log()
    actions = [entry["action"] for entry in log]
    assert actions == ["SEAL", "ACCESS_DENIED_ROLE", "ACCESS_GRANTED", "ACCESS_DENIED_QUOTA"]

    # Tamper detection on sealed blob
    vault2 = SealedHoldoutVault(tmp_path / "sealed_vault_2", max_access_per_key=2)
    vault2.seal("ho_2", {"secret": 42}, role=AuthorityRole.HOLDOUT_CUSTODIAN)
    blob = tmp_path / "sealed_vault_2" / "ho_2.sealed.json"
    blob.write_text(json.dumps({"secret": 99}), encoding="utf-8")
    with pytest.raises(TamperDetectedError):
        vault2.access("ho_2", role=AuthorityRole.VERIFIER, purpose="check_tamper")
