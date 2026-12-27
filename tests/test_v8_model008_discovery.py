"""WP-010 tests: MODEL-008 (SPEC-M5) PCFG/AST scorer, Atlas gap synthesizer & Level-A eval."""

from __future__ import annotations

import math
from pathlib import Path
import random
import statistics

from amde_v8.algo_discovery import AlgorithmDiscoveryEngine, _make_candidate_pool
from amde_v8.anmc.specialists.discovery_guided import (
    SubtreePCFG,
    rank_ir_candidates,
    score_ir_program,
    synthesize_gap_hypotheses,
)
from amde_v8.knowledge_atlas import VALID_EDGE_KINDS, KnowledgeAtlas
from amde_v8.symbolic_regression import SymExpr, discover_symbolic_equation


def test_knowledge_atlas_contradicted_by_edge_allowed(tmp_path: Path) -> None:
    assert "CONTRADICTED_BY" in VALID_EDGE_KINDS
    with KnowledgeAtlas(tmp_path / "atlas.db") as atlas:
        atlas.upsert_node("hyp:h1", "hypothesis", "test hyp", status="CONTRADICTED")
        atlas.upsert_node("ev:e1", "evidence", "test ev", status="CONTRADICTED")
        atlas.add_edge("hyp:h1", "CONTRADICTED_BY", "ev:e1", evidence={"verdict": "CONTRADICTED"})
        edges = atlas.list_edges(src_id="hyp:h1", edge_kind="CONTRADICTED_BY")
        assert len(edges) == 1


def test_pcfg_roundtrip_and_guided_vs_random_level_a() -> None:
    # Train PCFG strictly on separate train-family equations involving sin & sqrt_abs
    def _target(x: list[float]) -> float:
        return math.sin(x[0]) + math.sqrt(abs(x[1]))

    rng_data = random.Random(101)
    X_tr = [[rng_data.uniform(-2.0, 2.0), rng_data.uniform(-2.0, 2.0), rng_data.uniform(-2.0, 2.0)] for _ in range(40)]
    y_tr = [_target(r) for r in X_tr]
    X_te = [[rng_data.uniform(-2.0, 2.0), rng_data.uniform(-2.0, 2.0), rng_data.uniform(-2.0, 2.0)] for _ in range(25)]
    y_te = [_target(r) for r in X_te]

    pcfg = SubtreePCFG()
    # Synthetic positive elite examples (distinct formula structure, same operator family)
    elites = [
        (SymExpr("add", left=SymExpr("sin", left=SymExpr("var", 0)), right=SymExpr("sqrt_abs", left=SymExpr("var", 1))), 0.99),
        (SymExpr("add", left=SymExpr("sin", left=SymExpr("var", 1)), right=SymExpr("sqrt_abs", left=SymExpr("var", 0))), 0.95),
    ] * 4
    pcfg.fit_from_scored_exprs(elites, n_vars=3, top_quantile=1.0)
    reloaded = SubtreePCFG.from_dict(pcfg.to_dict())
    assert reloaded.advisory_only is True and reloaded.can_certify is False
    assert reloaded.bin_probs["add"] > reloaded.bin_probs["safe_div"]

    unguided_rmses = []
    guided_rmses = []
    for seed in (1, 2, 3, 4, 5):
        r_u = discover_symbolic_equation(X_tr, y_tr, X_te, y_te, candidates_n=80, max_depth=2, seed=seed)
        r_g = discover_symbolic_equation(
            X_tr, y_tr, X_te, y_te, candidates_n=80, max_depth=2, seed=seed, candidate_sampler=reloaded.sample
        )
        assert r_u["ast_free_no_eval"] is True and r_g["ast_free_no_eval"] is True
        unguided_rmses.append(r_u["best"]["heldout_rmse"])
        guided_rmses.append(r_g["best"]["heldout_rmse"])
    assert statistics.median(guided_rmses) <= statistics.median(unguided_rmses)


def test_ir_ranker_demotes_diverging_trap_and_runs_egraph(tmp_path: Path) -> None:
    pool = _make_candidate_pool()
    ranked = rank_ir_candidates(pool, atlas_refuted=["sign_momentum"])
    assert ranked[-1].name in ("diverging_overflow_trap", "sign_momentum")
    assert score_ir_program(next(p for p in pool if p.name == "diverging_overflow_trap")) < 0.0
    assert score_ir_program(next(p for p in pool if p.name == "norm_mom_rms")) > 0.0

    eng = AlgorithmDiscoveryEngine(tmp_path / "ad_ws")
    rep = eng.discover(run_id="m5-guided-smoke", max_candidates=6, guided_ranker=rank_ir_candidates)
    assert rep.candidates_diverged_or_rejected == 0
    assert rep.candidates_succeeded >= 1
    assert all(c["name"] != "diverging_overflow_trap" for c in rep.top_leaderboard)


def test_gap_hypothesis_synthesizer_skips_tested_and_refuted(tmp_path: Path) -> None:
    with KnowledgeAtlas(tmp_path / "atlas_gap.db") as atlas:
        atlas.upsert_node(
            "hyp:old1",
            "hypothesis",
            "tested",
            status="REFUTED",
            metadata={"proposed_experiments": [{"candidate_name": "sign_momentum"}]},
        )
        hyps = synthesize_gap_hypotheses(
            atlas,
            candidate_names=["sgd_base", "sign_momentum", "norm_mom_rms", "adaptive_tanh_rsqrt"],
            max_hypotheses=2,
            diagnosis_records=[{"signature_key": "opt:Overflow:default", "recurrence_count": 2}],
        )
        assert len(hyps) == 2
        cands = [h.proposed_experiments[0]["candidate_name"] for h in hyps]
        assert "sgd_base" not in cands and "sign_momentum" not in cands
        assert all(h.status == "PROPOSED" for h in hyps)
        assert any("recurring:opt:Overflow:default" in " ".join(h.assumptions) for h in hyps)
