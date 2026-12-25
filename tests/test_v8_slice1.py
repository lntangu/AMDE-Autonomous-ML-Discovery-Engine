"""Comprehensive tests for AMDE V8 Slice 1 — Discovery Pipeline, Knowledge Atlas & Independent Verification."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from amde_v75.classic import build_synthetic_classification_fixture
from amde_v75.data import ArtifactRegistry
from amde_v75.extensions import Challenger, DiscoveryStrategy, IndependentVerifier
from amde_v75.ledger import WalEventLedger
from amde_v8.knowledge_atlas import KnowledgeAtlas
from amde_v8.pipeline import DiscoveryPipeline, TabularDiscoveryStrategy
from amde_v8.verifier import BaselineMarginChallenger, ReplayIndependentVerifier


AGKTI_PKG = Path(__file__).resolve().parents[1] / "vendor" / "agkti_eng_pkg_v1.1.0"


def test_v8_zero_eager_heavy_ml_imports() -> None:
    res = subprocess.run(
        [sys.executable, "-c", "import sys, amde_v8; print(any(m in sys.modules for m in ('numpy','sklearn','torch','lightgbm')))"],
        capture_output=True, text=True, check=True, timeout=15,
    )
    assert res.stdout.strip() == "False"


def test_v8_slice1_implements_v75_protocols(tmp_path: Path) -> None:
    assert isinstance(TabularDiscoveryStrategy(), DiscoveryStrategy)
    assert isinstance(BaselineMarginChallenger(), Challenger)
    assert isinstance(ReplayIndependentVerifier(ArtifactRegistry(tmp_path / "cas")), IndependentVerifier)


def test_v8_slice1_end_to_end_verified_and_failure_isolated(tmp_path: Path) -> None:
    X, y, cols = build_synthetic_classification_fixture(n_samples=96, seed=7)
    pkg = AGKTI_PKG if (AGKTI_PKG / "manifest.json").is_file() else None
    pipe = DiscoveryPipeline(tmp_path / "ws", agkti_package_dir=pkg)
    rep = pipe.run(
        X,
        y,
        cols,
        run_id="s1-test-01",
        budget=6,
        extra_candidates=[
            {"candidate_id": "bad_family", "family": "does_not_exist", "params": {}},
            {"candidate_id": "refuted_opt", "family": "logistic_regression", "params": {"C": 0.5}, "agkti_claim_id": "MAT-0027"},
        ],
    )
    assert rep.status == "VERIFIED"
    assert rep.candidates_succeeded == 4
    assert rep.candidates_failed == 1  # bad_family isolated without aborting pipeline
    if pkg is not None:
        assert rep.knowledge_summary["agkti_loaded"] is True
        assert "MAT-0027" in rep.knowledge_summary["refuted_ids"]
        assert rep.candidates_planned == 5  # refuted_opt filtered out before execution!
    assert rep.verdict_verifier["verdict"] == "VERIFIED"
    assert rep.verdict_challenger["verdict"] == "PASSED"
    assert rep.verdict_challenger["margin_over_dummy"] > 0.05
    assert rep.best_cv_score is not None and rep.best_cv_score > 0.85
    assert rep.ledger_head_seq >= 4
    assert rep.atlas_summary["total_nodes"] >= 3

    # Verify independent WAL ledger chain & CAS object presence
    with WalEventLedger(tmp_path / "ws" / "ledger.sqlite3") as led:
        ok, cnt, msg = led.verify_chain_streaming()
        assert ok and cnt == rep.ledger_head_seq and msg == "OK"
    reg = ArtifactRegistry(tmp_path / "ws" / "cas")
    assert reg.verify_all()[0] is True

    # Verify second run on same dataset hits metric-bound cache
    rep2 = pipe.run(X, y, cols, run_id="s1-test-02", budget=4)
    assert rep2.cache_hits == 4
    assert rep2.best_cv_score == rep.best_cv_score


def test_v8_slice1_challenger_rejects_random_noise_target(tmp_path: Path) -> None:
    import random
    X, y, cols = build_synthetic_classification_fixture(n_samples=60, seed=11)
    # Genuinely uncorrelated shuffled labels so candidate cannot beat dummy baseline meaningfully
    y_noise = list(y)
    random.Random(2026).shuffle(y_noise)
    pipe = DiscoveryPipeline(tmp_path / "noise_ws")
    rep = pipe.run(X, y_noise, cols, run_id="s1-noise", budget=2, min_margin_over_dummy=0.15)
    assert rep.verdict_verifier["verdict"] == "VERIFIED"  # replay itself is reproducible
    assert rep.verdict_challenger["verdict"] == "CHALLENGED"  # fails baseline margin challenge!
    assert rep.status == "CHALLENGED"


def test_v8_knowledge_atlas_closed_guard(tmp_path: Path) -> None:
    atlas = KnowledgeAtlas(tmp_path / "atlas.sqlite3")
    atlas.upsert_node("alg:sgd", "algorithm", "SGD", status="VERIFIED")
    atlas.close()
    try:
        atlas.list_nodes()
        raise AssertionError("Expected RuntimeError after close")
    except RuntimeError:
        pass
