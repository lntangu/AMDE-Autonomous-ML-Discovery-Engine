"""Full-system end-to-end acceptance tests across CLASSIC, AIM, FULL, and all 9 CPU modalities."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split

from amde.aim_ultra.contracts import AuthorityRole
from amde.aim_ultra.failure_atlas import FailureAtlas, FailureCategory, FailureRecord
from amde.aim_ultra.ledger_wal import WalEventLedger as AimWalEventLedger
from amde_v75.ledger import WalEventLedger as V75WalEventLedger
from amde_v8.aim_integration import (
    CallableDomainAdapter,
    ClosedLoopDomainDiscoveryController,
    DiscoveryCandidate,
    DiscoveryEvalResult,
    make_replay_verified_receipt,
    project_aim_wal_to_v8,
    record_advisory_wm_observation,
    sync_failure_atlas_to_frontier,
)
from amde_v8.calibration import PlattCalibrator, brier_score, log_loss_binary
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine, verify_and_replay_bundle
from amde_v8.domain_packs import DomainPackRegistry
from amde_v8.failure_frontier import FailureFrontierStore
from amde_v8.nd_data import NDTensorContract
from amde_v8.pipeline import DiscoveryPipeline
from amde_v8.profiles import PROFILE_CLASSIC, inspect_profile
from amde_v8.replay_contract import TruthfulVerificationStatus, VerificationReceipt
from amde_v8.world_model import WorldModelEngine


def test_acceptance_classic_profile_lazy_imports_packs_and_pipeline(tmp_path: Path) -> None:
    prof = inspect_profile(PROFILE_CLASSIC)
    assert prof["all_core_modules_importable"] is True
    assert prof["isolation_check"]["classic_independent_of_aim_llm_gpu"] is True
    assert "pyproject.toml" in prof["spec"]["release_scope_note"]

    # CLI smoke & lazy-import check (no heavy optional libs imported on info/doctor).
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from amde_v8.cli import main; "
                "assert main(['info']) == 0; assert main(['doctor']) == 0; "
                "loaded = [m for m in ('torch','transformers','torchvision','lightgbm','xgboost','catboost','pandas','matplotlib') if m in sys.modules]; "
                "assert not loaded, f'eager heavy imports: {loaded}'; "
                "print('CLASSIC_CLI_OK')"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "CLASSIC_CLI_OK" in proc.stdout

    packs = DomainPackRegistry().list_packs()
    assert len(packs) == 6
    assert all(p.get("lifecycle_state") == "VALIDATED" for p in packs)

    X, y = load_iris(return_X_y=True)
    X0, X1 = X[y == 0][:22], X[y == 1][:22]
    X_rows = [list(map(float, r)) for pair in zip(X0, X1, strict=True) for r in pair]
    y_list = [v for _ in range(22) for v in (0, 1)]
    cols = [f"f{i}" for i in range(4)]
    rep = DiscoveryPipeline(tmp_path / "classic_pipe").run(X_rows, y_list, cols, run_id="acc-classic", cv_folds=3, seed=42, budget=2)
    assert rep.status == "VERIFIED"
    assert rep.verification_receipt is not None
    rec = VerificationReceipt.from_dict(rep.verification_receipt)
    assert rec.verify_integrity(expected_artifact_digest=rep.winner_artifact_sha256)[0] is True
    with V75WalEventLedger(tmp_path / "classic_pipe" / "ledger.sqlite3") as ledger:
        ok, seq, msg = ledger.verify_chain_streaming()
        assert ok and seq >= 3, msg


def test_acceptance_aim_unified_engine_isolated_replay(tmp_path: Path) -> None:
    pytest.importorskip("psutil")
    from amde.aim_ultra.cas_cache import ExecutionMode
    from amde.aim_ultra.challenger import DiverseChallengerEnv
    from amde.aim_ultra.contracts import SplitRole, VerificationDecision, VerificationPolicy
    from amde.aim_ultra.discovery_loop import UnifiedDiscoveryEngine
    from amde.aim_ultra.ir import make_momentum_program

    env = DiverseChallengerEnv()
    _, task = env.emit_task({}, seed=23, split_role=SplitRole.TRAIN, family="rosenbrock_nonconvex")
    prog = make_momentum_program(beta=0.6)
    policy = VerificationPolicy(property_test_trials=4, property_test_seed=7, require_formal_bounds=False)
    with UnifiedDiscoveryEngine(tmp_path / "aim_ude", verification_policy=policy) as eng:
        out = eng._execute_and_verify_one(
            round_id="r1",
            proposal_id="p1",
            program=prog,
            task=task,
            steps=10,
            lr=task.lr,
            requested_backend="compiled_numpy",
            mode=ExecutionMode.DEV,
            ranking_decision="PRIORITIZE",
            forced_eval_reason=None,
        )
        assert out.verification_decision == VerificationDecision.PASS.value
        assert out.replay_receipt is not None
        rec = VerificationReceipt.from_dict(out.replay_receipt)
        assert rec.verify_integrity(expected_candidate_digest=prog.structural_hash(), require_isolated=True)[0] is True


def test_acceptance_aim_end_to_end_closed_loop(tmp_path: Path) -> None:
    # Closed-loop controller: propose -> fail -> anti-cycling skip -> reconsider on new condition -> restart recovery
    ws = tmp_path / "aim_ctrl"

    def _eval(c: DiscoveryCandidate) -> DiscoveryEvalResult:
        if c.params.get("boom"):
            return DiscoveryEvalResult(c.candidate_id, False, None, 1.0, failure_reason="diverged", failure_state="FAILED_IMPLEMENTATION")
        return DiscoveryEvalResult(c.candidate_id, True, float(c.params["score"]), 1.0)

    with ClosedLoopDomainDiscoveryController(ws) as ctrl:
        ad1 = CallableDomainAdapter(
            "opt_dom",
            lambda _h: [
                DiscoveryCandidate("bad", "unclipped aggressive learning rate diverges", {"boom": True}),
                DiscoveryCandidate("good", "momentum schedule converges cleanly", {"score": 0.9}),
            ],
            _eval,
            conditions_tag="v1",
            verify_with_spec_fn=lambda c, r, s: make_replay_verified_receipt(c, r, _eval(c), s),
        )
        r1 = ctrl.run(ad1, run_id="aim-acc-1", max_evaluations=2)
        assert r1["failures_recorded"] == 1 and r1["best_score"] == 0.9
        assert ctrl.wm.get_entity("cand:opt_dom:good") is not None

        ad2 = CallableDomainAdapter(
            "opt_dom",
            lambda _h: [DiscoveryCandidate("bad", "unclipped aggressive learning rate diverges", {"boom": True})],
            _eval,
            conditions_tag="v1",
            verify_with_spec_fn=lambda c, r, s: make_replay_verified_receipt(c, r, _eval(c), s),
        )
        r2 = ctrl.run(ad2, run_id="aim-acc-2", max_evaluations=2)
        assert r2["redundant_experiments_skipped"] == 1

        ev_v2 = lambda c: DiscoveryEvalResult(c.candidate_id, True, 0.95, 1.0)
        ad3 = CallableDomainAdapter(
            "opt_dom",
            lambda _h: [DiscoveryCandidate("bad", "unclipped aggressive learning rate diverges", {"score": 0.95})],
            ev_v2,
            conditions_tag="v2_clipped",
            verify_with_spec_fn=lambda c, r, s: make_replay_verified_receipt(c, r, ev_v2(c), s),
        )
        r3 = ctrl.run(ad3, run_id="aim-acc-3", max_evaluations=2)
        assert r3["reconsidered_on_new_conditions"] == 1 and r3["best_score"] == 0.95

    with ClosedLoopDomainDiscoveryController(ws) as ctrl_r:
        calls: list[str] = []
        ad_r = CallableDomainAdapter(
            "opt_dom",
            lambda _h: [DiscoveryCandidate("good", "momentum schedule converges cleanly", {"score": 0.9})],
            lambda c: (calls.append(c.candidate_id), DiscoveryEvalResult(c.candidate_id, True, 0.9, 1.0))[1],
            conditions_tag="v1",
        )
        rr = ctrl_r.run(ad_r, run_id="aim-acc-1", max_evaluations=2, resume_from_ledger=True)
        assert calls == [] and rr["best_score"] == 0.9


def test_acceptance_full_unified_bridge_and_adaptive_engine(tmp_path: Path) -> None:
    t0 = time.perf_counter()
    # Bridge: AIM WAL -> V8 WAL, FailureAtlas -> Frontier, Advisory WM
    aim_db = tmp_path / "aim.sqlite3"
    v8_db = tmp_path / "v8.sqlite3"
    with AimWalEventLedger(aim_db) as al, V75WalEventLedger(v8_db) as vl:
        al.append("ACCEPT_EV", {"k": "v"}, actor_role=AuthorityRole.VERIFIER, event_id="acc-e1")
        proj = project_aim_wal_to_v8(al, vl, source_ledger_id="aim-acc")
        assert proj["projected_new"] == 1

    fa = FailureAtlas(tmp_path / "fa.sqlite3")
    fa.record(FailureRecord("fa-acc-1", FailureCategory.DIVERGED, "opt", "DivErr", "diverged step", "rosenbrock"))
    ff = FailureFrontierStore(tmp_path / "ff.json")
    sync = sync_failure_atlas_to_frontier(fa, ff, conditions_tag="cpu")
    assert sync["frontier_entries_added"] == 1

    with WorldModelEngine(tmp_path / "wm.sqlite3") as wm:
        adv = record_advisory_wm_observation(wm, entity_id="hyp:acc", predicted_improvement=0.04, uncertainty=0.01, ood_flag=False, evidence_ref="wal://acc/1")
        assert adv["validity_state"] == "PROPOSED" and adv["overrides_verifier"] is False

    # AdaptiveDiscoveryEngine tabular + multimodal
    Xb, yb = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(Xb, yb, test_size=0.25, stratify=yb, random_state=42)
    eng = AdaptiveDiscoveryEngine(tmp_path / "full_ade")
    trep = eng.discover_tabular(Xtr, ytr, X_test=Xte, y_test=yte, task="classification", run_id="acc-full-tab", seed=42)
    assert trep.status == "COMPLETED"
    assert trep.verification_status == TruthfulVerificationStatus.VERIFIED.value
    assert trep.test_metrics["accuracy"] >= 0.85
    assert verify_and_replay_bundle(tmp_path / "full_ade", trep.report_artifact_sha256)["verified"] is True

    rng = np.random.default_rng(5)
    y_m = [i % 2 for i in range(24)]
    c = np.eye(2, 4)
    img_tr = [(c[v] + rng.normal(0, 0.15, 4)).tolist() for v in y_m]
    txt_tr = [(c[v] + rng.normal(0, 0.15, 4)).tolist() for v in y_m]
    contracts = [
        NDTensorContract("image_2d", (24, 3, 8, 8), ("N", "C", "H", "W"), dtype="float32", metadata={"color_space": "RGB"}),
        NDTensorContract("text", (24, 6), ("N", "L"), dtype="int32", metadata={"encoding": "utf8"}),
    ]
    mrep = eng.discover_multimodal({"image_2d": img_tr, "text": txt_tr}, y_m, {"image_2d": img_tr[:8], "text": txt_tr[:8]}, y_m[:8], nd_contracts=contracts, run_id="acc-full-mm", seed=5)
    assert mrep.verification_status == TruthfulVerificationStatus.VERIFIED.value
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 30.0, f"FULL acceptance overhead too slow: {elapsed_s:.2f}s"


def test_acceptance_all_nine_cpu_modalities_and_lazy_neural() -> None:
    code = r"""
import math, sys
from amde_v8.modalities.text import classify_text
from amde_v8.modalities.image_2d import classify_images
from amde_v8.modalities.audio import classify_audio
from amde_v8.modalities.video import classify_videos
from amde_v8.modalities.graph import SimpleGraph
from amde_v8.modalities.spatial_3d import classify_point_clouds, extract_voxel_features
from amde_v8.modalities.spatiotemporal_4d import analyze_spatiotemporal_4d
from amde_v8.modalities.timeseries import evaluate_temporal_cv
from amde_v8.modalities.cross_modal import fuse_multimodal_classify

# 1. text
r_txt = classify_text(["cat meow", "cat purr", "dog bark", "dog howl"], ["cat", "cat", "dog", "dog"], ["cat purr", "dog bark"], ["cat", "dog"])
assert r_txt.metrics["accuracy"] == 1.0

# 2. image_2d (H, W, C)
img_a = [[[1.0, 0.0, 0.0] for _ in range(4)] for _ in range(4)]
img_b = [[[0.0, 0.0, 1.0] for _ in range(4)] for _ in range(4)]
r_img = classify_images([img_a, img_a, img_b, img_b], [0, 0, 1, 1], [img_a, img_b], [0, 1])
assert r_img.metrics["accuracy"] == 1.0

# 3. audio
sr = 128
s_lo = [math.sin(2 * math.pi * 4 * i / sr) for i in range(64)]
s_hi = [math.sin(2 * math.pi * 24 * i / sr) for i in range(64)]
r_aud = classify_audio([s_lo, s_lo, s_hi, s_hi], [0, 0, 1, 1], [s_lo, s_hi], sample_rate_hz=sr, test_labels=[0, 1])
assert r_aud.metrics["accuracy"] == 1.0

# 4. video
vid_a = [img_a, img_a, img_b]
vid_b = [img_b, img_b, img_a]
r_vid = classify_videos([vid_a, vid_a, vid_b, vid_b], [0, 0, 1, 1], [vid_a, vid_b], fps=10.0, test_labels=[0, 1])
assert r_vid.metrics["accuracy"] == 1.0

# 5. graph
g = SimpleGraph(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3)])
pr = g.pagerank()
assert len(pr) == 6 and abs(sum(pr) - 1.0) < 1e-6 and len(g.connected_components()) == 1

# 6. spatial_3d
pc_a = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
pc_b = [[0.0, 0.0, 0.0], [0.0, 0.0, 5.0], [0.0, 0.0, 10.0]]
r_3d = classify_point_clouds([pc_a, pc_a, pc_b, pc_b], [0, 0, 1, 1], [pc_a, pc_b], [0, 1])
vox = extract_voxel_features([[[1.0, 0.0], [0.0, 2.0]], [[0.0, 0.0], [0.0, 0.0]]])
assert r_3d.metrics["accuracy"] == 1.0 and len(vox) > 0

# 7. spatiotemporal_4d
v0 = [[[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]]
v1 = [[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]]
r_4d = analyze_spatiotemporal_4d([v0, v1, v0])
assert r_4d.modality == "spatiotemporal_4d"

# 8. timeseries
ts = [math.sin(i * 0.5) + 0.1 * i for i in range(32)]
r_ts = evaluate_temporal_cv(ts, horizon=4, min_train=16, season=7)
assert math.isfinite(r_ts.metrics["models"][r_ts.metrics["best_model"]]["rmse"])

# 9. cross_modal
r_cm = fuse_multimodal_classify(
    {"m1": [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]], "m2": [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]},
    [0, 0, 1, 1],
    {"m1": [[1.0, 0.0], [0.0, 1.0]], "m2": [[1.0, 0.0], [0.0, 1.0]]},
    [0, 1],
    fusion="hybrid",
)
assert r_cm.metrics["accuracy"] == 1.0

for heavy in ("torch", "transformers", "torchvision", "PIL"):
    assert heavy not in sys.modules, f"{heavy} unexpectedly imported"
print("ALL_9_MODALITIES_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "ALL_9_MODALITIES_OK" in proc.stdout


def test_acceptance_platt_newton_beats_legacy_gd() -> None:
    rng = np.random.default_rng(7)
    z = rng.normal(0.0, 1.0, 1000)
    ys = rng.binomial(1, 1.0 / (1.0 + np.exp(-z)))

    for scale, bias in ((20.0, 15.0), (0.05, -0.5)):
        sc = (z - bias) / scale
        gd = PlattCalibrator(lr=0.1, steps=300, method="gd").fit(sc[:500].tolist(), ys[:500].tolist())
        nw = PlattCalibrator(method="newton").fit(sc[:500].tolist(), ys[:500].tolist())
        p_gd = gd.predict_proba(sc[500:].tolist())
        p_nw = nw.predict_proba(sc[500:].tolist())
        assert log_loss_binary(p_nw, ys[500:].tolist()) < log_loss_binary(p_gd, ys[500:].tolist())
        assert brier_score(p_nw, ys[500:].tolist()) < brier_score(p_gd, ys[500:].tolist())

    # Degenerate constant scores & single-class outcomes stay finite without crashing.
    pc_const = PlattCalibrator(method="newton").fit([5.0] * 10, [0, 1] * 5)
    assert all(math.isfinite(p) for p in pc_const.predict_proba([5.0, 10.0]))
    pc_zero = PlattCalibrator(method="newton").fit([-1.0, 0.0, 1.0, 2.0], [0, 0, 0, 0])
    assert all(0.0 < p < 0.5 for p in pc_zero.predict_proba([-1.0, 0.0, 1.0, 2.0]))
