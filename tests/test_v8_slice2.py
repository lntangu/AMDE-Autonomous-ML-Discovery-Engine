"""Comprehensive tests for AMDE V8 Slice 2 — Algorithm Discovery (IR + E-Graph dedup + Rust/Python parity + primitives)."""

from __future__ import annotations

from pathlib import Path

from amde_v8.algo_discovery import AlgorithmDiscoveryEngine
from amde_v8.knowledge_atlas import KnowledgeAtlas

AGKTI_PKG = Path(__file__).resolve().parents[1] / "vendor" / "agkti_eng_pkg_v1.1.0"


def test_v8_slice2_discovers_generalizing_algorithm_with_egraph_dedup_and_parity(tmp_path: Path) -> None:
    pkg = AGKTI_PKG if (AGKTI_PKG / "manifest.json").is_file() else None
    eng = AlgorithmDiscoveryEngine(tmp_path / "s2_ws", agkti_package_dir=pkg)
    rep = eng.discover(run_id="s2-test-01", max_candidates=18)

    assert rep.status == "VERIFIED"
    assert rep.raw_candidates == 18
    # Strictly sound IEEE-754 commutative duplicates (rms_comm_a/b, hybrid_blend_a/dup) eliminated;
    # x + 0.0 is rightfully NOT rewritten to x because (-0.0) + (+0.0) == (+0.0) under binary64!
    assert rep.egraph_dedup_eliminated == 2
    assert rep.unique_after_egraph_dedup == rep.raw_candidates - rep.egraph_dedup_eliminated
    # Diverging overflow trap must be rejected cleanly
    assert rep.candidates_diverged_or_rejected >= 1
    assert rep.winner_beats_sgd_heldout is True
    assert rep.winner_heldout_log10 is not None and rep.winner_heldout_log10 > rep.baseline_sgd_heldout_log10
    assert rep.parity_verified_candidates >= 3
    assert len(rep.extracted_primitives) >= 1

    # Verify extracted primitives were persisted in KnowledgeAtlas
    with KnowledgeAtlas(tmp_path / "s2_ws" / "knowledge_atlas.sqlite3") as atlas:
        prims = atlas.list_nodes(node_kind="primitive")
        assert len(prims) == len(rep.extracted_primitives)
        assert all(p["status"] == "VERIFIED" for p in prims)


def test_v8_slice2_deterministic_repeat(tmp_path: Path) -> None:
    eng1 = AlgorithmDiscoveryEngine(tmp_path / "r1")
    eng2 = AlgorithmDiscoveryEngine(tmp_path / "r2")
    a = eng1.discover(run_id="det-a", max_candidates=18)
    b = eng2.discover(run_id="det-b", max_candidates=18)
    assert a.winner_name == b.winner_name
    assert a.winner_structural_sha256 == b.winner_structural_sha256
    assert a.winner_heldout_log10 == b.winner_heldout_log10
    assert a.egraph_dedup_eliminated == b.egraph_dedup_eliminated


def test_def_v75_005_rms_norm_seq_sum_bitwise_parity() -> None:
    """Regression test for DEF-V75-005: CPython 3.12+ Neumaier sum() drifted 1 ULP from Rust in rms_norm."""
    from amde_v75.compute import assert_bitwise_f64_equal, load_verified_native_core, step_program
    from amde_v75.ir import IRNode, IRProgram

    if load_verified_native_core() is None:
        return
    prog = IRProgram(
        "rms_seq_regression",
        IRNode("lerp", "vec", (IRNode("var", "vec", name="m"), IRNode("var", "vec", name="g"), IRNode("const", "scalar", value=0.2))),
        IRNode("const", "scalar", value=0.0),
        IRNode("div_pos", "vec", (IRNode("var", "vec", name="m"), IRNode("add", "scalar", (IRNode("rms_norm", "scalar", (IRNode("var", "vec", name="m"),)), IRNode("const", "scalar", value=0.1))))),
    )
    g = [1e2, -1e2, 0.001, -0.001]
    x = [0.5, -0.5, 2.0, -2.0]
    m = [1.0, -1.0, 0.2, -0.2]
    z = [0.0] * 4
    py = step_program(prog, g, x, m, z, z, z, 10.0, 0.02, prefer_native=False)
    rs = step_program(prog, g, x, m, z, z, z, 10.0, 0.02, prefer_native=True)
    for i, lbl in enumerate(("nx", "nm", "nv", "nd")):
        assert_bitwise_f64_equal(py[i], rs[i], label=lbl)
