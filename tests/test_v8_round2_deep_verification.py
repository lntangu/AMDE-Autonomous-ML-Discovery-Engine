"""Round 2 deep verification suite: IR compiled parity, 6/6 receipt tamper matrix, 4D recovery, and G-16/G-24/G-27."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random

import numpy as np
import pytest
from tests._symlink_support import require_symlink

from amde_v75.classic import assert_zero_duplicate_leakage
from amde_v75.compute import assert_bitwise_f64_equal
from amde_v75.core import SecurityBoundaryError, ValidationError, strict_json_dumps
from amde_v75.data import ArtifactRegistry
from amde_v75.ir import BINARY_OPS, IRNode, IRProgram, REDUCTION_OPS, UNARY_OPS, compile_program_ref, step_program_ref
from amde_v8.algo_discovery import AlgorithmDiscoveryEngine
from amde_v8.cli import main as cli_main
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine, verify_and_replay_bundle
from amde_v8.modalities.spatiotemporal_4d import analyze_spatiotemporal_4d
from amde_v8.ranking import RankingDiscoveryWorkflow
from amde_v8.replay_contract import TaskReplaySpec, VerificationReceipt
from amde_v8.scientific import ScientificDiscoveryEngine
from amde_v8.survival import SurvivalDiscoveryWorkflow
from amde_v8.time_series_pack import TemporalTaskContract, TimeSeriesDiscoveryWorkflow, forecast_tree_lag_gbdt


def test_ir_compiled_differential_bitwise_parity() -> None:
    rng = random.Random(20261227)
    vars_vec = ("g", "x", "m", "v", "prev_g", "prev_x")
    vars_sca = ("t", "lr", "gn", "xn")
    u_ops = sorted(UNARY_OPS)
    b_ops = sorted(BINARY_OPS)
    r_ops = sorted(REDUCTION_OPS)

    def _expr(want: str, depth: int) -> IRNode:
        if depth <= 0 or rng.random() < 0.30:
            if want == "scalar":
                if rng.random() < 0.5:
                    return IRNode("const", "scalar", value=rng.choice([-0.0, 0.0, 0.1, -0.5, 1.5, 1e-6, 1e-310]))
                return IRNode("var", "scalar", name=rng.choice(vars_sca))
            return IRNode("var", "vec", name=rng.choice(vars_vec))
        c = rng.random()
        if want == "scalar" and c < 0.30:
            return IRNode(rng.choice(r_ops), "scalar", args=(_expr("vec", depth - 1),))
        if want == "scalar" and c < 0.45:
            return IRNode("mean_dot", "scalar", args=(_expr("vec", depth - 1), _expr("vec", depth - 1)))
        if c < 0.65:
            return IRNode(rng.choice(u_ops), want, args=(_expr(want, depth - 1),))
        if c < 0.85:
            t0 = want if rng.random() < 0.7 else "scalar"
            t1 = want if t0 == "scalar" else rng.choice(("scalar", want))
            return IRNode(rng.choice(b_ops), want, args=(_expr(t0, depth - 1), _expr(t1, depth - 1)))
        return IRNode("lerp", want, args=(_expr(want, depth - 1), _expr(want, depth - 1), _expr("scalar", depth - 1)))

    matched_exc = 0
    for i in range(120):
        prog = IRProgram(f"fuzz_{i}", _expr("vec", 3), _expr("vec", 3), _expr("vec", 3))
        cprog = compile_program_ref(prog)
        dim = rng.choice([0, 1, 4, 8])
        def _vec(n: int = dim) -> list[float]:
            return [
                rng.choice([-0.0, 0.0, 0.25, -1.7, 1e-310, 1e3, float("nan") if rng.random() < 0.03 else 0.5, float("inf") if rng.random() < 0.02 else -0.3])
                for _ in range(n)
            ]

        g, x, m, v, pg, px = _vec(), _vec(), _vec(), _vec(), _vec(), _vec()
        t = rng.choice([1.0, 0.0, -0.0, float("inf") if rng.random() < 0.02 else 2.0])
        lr = rng.choice([0.01, -0.0, 1e-6, float("nan") if rng.random() < 0.02 else 0.1])
        e_ref = e_cmp = None
        r_ref = r_cmp = None
        try:
            r_ref = step_program_ref(prog, g, x, m, v, pg, px, t, lr)
        except Exception as exc:
            e_ref = (type(exc), str(exc))
        try:
            r_cmp = cprog.step(g, x, m, v, pg, px, t, lr)
        except Exception as exc:
            e_cmp = (type(exc), str(exc))
        assert e_ref == e_cmp
        if e_ref is not None:
            matched_exc += 1
        else:
            for nm, a, b in zip(("new_x", "new_m", "new_v", "delta"), r_ref, r_cmp, strict=True):
                assert_bitwise_f64_equal(a, b, label=f"fuzz_{i}.{nm}")
    assert matched_exc > 0


def test_canonical_receipts_adversarial_matrix_three_packs(tmp_path: Path, capsys, monkeypatch) -> None:
    rng = np.random.default_rng(11)

    # Ranking: changed input, split, param, tampered CAS plan, tampered receipt, stale spec, verifier exception
    Xr = rng.normal(size=(80, 4))
    yr = [1.0 if r[0] > 0 else 0.0 for r in Xr]
    qr = [f"q{i // 8}" for i in range(80)]
    rk0 = RankingDiscoveryWorkflow(tmp_path / "rk0").run(Xr, yr, qr, k=4, n_splits=2, run_id="rk0", seed=11)
    Xr2 = Xr.copy()
    Xr2[0, 0] += 0.5
    rk_in = RankingDiscoveryWorkflow(tmp_path / "rk_in").run(Xr2, yr, qr, k=4, n_splits=2, run_id="rk0", seed=11)
    rk_sp = RankingDiscoveryWorkflow(tmp_path / "rk_sp").run(Xr, yr, qr, k=4, n_splits=4, run_id="rk0", seed=11)
    rk_pr = RankingDiscoveryWorkflow(tmp_path / "rk_pr").run(Xr, yr, qr, k=5, n_splits=2, run_id="rk0", seed=11)
    assert rk0.replay_spec["input_digest_sha256"] != rk_in.replay_spec["input_digest_sha256"]
    sp0 = TaskReplaySpec.from_dict(rk0.replay_spec).spec_sha256()
    assert sp0 != TaskReplaySpec.from_dict(rk_sp.replay_spec).spec_sha256()
    assert sp0 != TaskReplaySpec.from_dict(rk_pr.replay_spec).spec_sha256()
    # Stale receipt fails integrity check against different spec
    rec0 = VerificationReceipt.from_dict(rk0.verification_receipt)
    assert rec0.verify_integrity(TaskReplaySpec.from_dict(rk_sp.replay_spec))[0] is False
    # Tampered receipt metric inside CLI bundle fails closed
    reg = ArtifactRegistry(tmp_path / "rk0" / "cas")
    rep_doc = json.loads(reg.get_bytes(rk0.report_artifact_sha256).decode("utf-8"))
    rep_doc["verification_receipt"]["reported_metric"] = -999.0
    tamp_sha = reg.put_bytes(strict_json_dumps(rep_doc).encode("utf-8"))
    assert cli_main(["replay", "--ws", str(tmp_path / "rk0"), "--bundle", tamp_sha]) == 2
    assert json.loads(capsys.readouterr().out)["verified"] is False
    # Tampered CAS plan blob raises SecurityBoundaryError on bundle replay
    plan_sha = str(rep_doc["plan_artifact_sha256"])
    p_path = tmp_path / "rk0" / "cas" / plan_sha[:2] / plan_sha
    p_path.write_bytes(b'{"tampered":true}')
    with pytest.raises(SecurityBoundaryError):
        verify_and_replay_bundle(tmp_path / "rk0", rk0.report_artifact_sha256)

    # Survival: changed input, split, and verifier exception -> ERROR (never false VERIFIED)
    Xs = rng.normal(size=(80, 4))
    ts = rng.exponential(2.5, size=80) + 0.1
    ev = (rng.uniform(size=80) < 0.75).astype(np.int64)
    sv0 = SurvivalDiscoveryWorkflow(tmp_path / "sv0").run(Xs, ts, ev, n_splits=2, run_id="sv0", seed=11)
    sv_sp = SurvivalDiscoveryWorkflow(tmp_path / "sv_sp").run(Xs, ts, ev, n_splits=3, run_id="sv0", seed=11)
    assert TaskReplaySpec.from_dict(sv0.replay_spec).spec_sha256() != TaskReplaySpec.from_dict(sv_sp.replay_spec).spec_sha256()

    import amde_v8.survival as sv_mod
    orig_harrell = sv_mod.harrell_c_index
    calls = {"n": 0}

    def _boom_on_replay(*a, **kw):
        calls["n"] += 1
        if calls["n"] >= 5:
            raise RuntimeError("boom_in_verifier")
        return orig_harrell(*a, **kw)

    monkeypatch.setattr(sv_mod, "harrell_c_index", _boom_on_replay)
    sv_err = SurvivalDiscoveryWorkflow(tmp_path / "sv_err").run(Xs, ts, ev, n_splits=2, run_id="sv_e", seed=11)
    assert sv_err.verification_status == "ERROR"
    monkeypatch.setattr(sv_mod, "harrell_c_index", orig_harrell)

    # Time series: precomputed lag matrix matches standalone forecast_tree_lag_gbdt bit-for-bit;
    # changed gap/horizon changes spec_sha256; verifier exception -> ERROR.
    y_ts = [10.0 + 0.08 * i + 2.0 * math.sin(2.0 * math.pi * i / 7.0) for i in range(64)]
    yc = np.asarray(y_ts[:48], dtype=np.float64)
    lag_pre = (np.column_stack([yc[6 - j - 1 : len(yc) - j - 1] for j in range(6)]), yc[6:])
    p_std = forecast_tree_lag_gbdt(y_ts[:48], 5, lags=6)
    p_pre = forecast_tree_lag_gbdt(y_ts[:48], 5, lags=6, _precomputed=lag_pre)
    assert p_std is not None and p_pre is not None
    assert_bitwise_f64_equal(p_std, p_pre, label="ts_gbdt_precomputed")

    ts0 = TimeSeriesDiscoveryWorkflow(tmp_path / "ts0").run(
        y_ts, TemporalTaskContract("y", horizon=4, context_window=16, season=7, gap=1), enable_tree_lag=False, run_id="ts0",
    )
    ts_gap = TimeSeriesDiscoveryWorkflow(tmp_path / "ts_g").run(
        y_ts, TemporalTaskContract("y", horizon=4, context_window=16, season=7, gap=2), enable_tree_lag=False, run_id="ts0",
    )
    assert TaskReplaySpec.from_dict(ts0.replay_spec).spec_sha256() != TaskReplaySpec.from_dict(ts_gap.replay_spec).spec_sha256()
    import amde_v8.time_series_pack as ts_mod
    orig_conf = ts_mod.online_conformal_calibrate
    cc = {"n": 0}

    def _boom_conf(*a, **kw):
        cc["n"] += 1
        if cc["n"] >= 2:
            raise RuntimeError("boom_ts_verifier")
        return orig_conf(*a, **kw)

    monkeypatch.setattr(ts_mod, "online_conformal_calibrate", _boom_conf)
    ts_err = TimeSeriesDiscoveryWorkflow(tmp_path / "ts_err").run(
        y_ts, TemporalTaskContract("y", horizon=4, context_window=16, season=7, gap=1), enable_tree_lag=False, run_id="ts_e",
    )
    assert ts_err.verification_status == "ERROR"


def test_ndarray_leakage_fast_path_and_4d_corrupt_recovery(tmp_path: Path) -> None:
    T = np.array([[1.0, -0.0], [2.0, 3.0]], dtype=np.float64)
    V_ok = np.array([[4.0, 5.0]], dtype=np.float64)
    V_dup = np.array([[1.0, 0.0]], dtype=np.float64)
    V_empty = np.empty((0, 2), dtype=np.float64)
    assert_zero_duplicate_leakage(T, V_ok)
    assert_zero_duplicate_leakage(T, V_empty)
    with pytest.raises(ValidationError, match="Duplicate-row"):
        assert_zero_duplicate_leakage(T, V_dup)
    # NaN fallback works on ndarray without crashing
    assert_zero_duplicate_leakage(np.array([[float("nan"), 1.0]]), np.array([[2.0, 3.0]]))

    # 4D streaming checkpoint corrupt recovery rejects malformed JSON cleanly
    vol = [[[[1.0, 2.0], [3.0, 4.0]]], [[[2.0, 3.0], [4.0, 5.0]]]]
    ck = tmp_path / "ck4d.json"
    analyze_spatiotemporal_4d(vol, checkpoint_path=ck)
    ck.write_text("{corrupt", encoding="utf-8")
    with pytest.raises((ValidationError, ValueError)):
        analyze_spatiotemporal_4d(vol, checkpoint_path=ck)


def test_all_remaining_domain_packs_smoke_and_receipt_schema(tmp_path: Path) -> None:
    no_rep = AlgorithmDiscoveryEngine(tmp_path / "no").discover(run_id="no-r2")
    sc_rep = ScientificDiscoveryEngine(tmp_path / "sc").run_pipeline(run_id="sc-r2", n_seeds=2)
    assert no_rep.status == "VERIFIED" and no_rep.candidates_succeeded >= 1
    assert len(sc_rep["outcomes"]) >= 1
    from sklearn.datasets import load_breast_cancer
    X, y = load_breast_cancer(return_X_y=True)
    ade_rep = AdaptiveDiscoveryEngine(tmp_path / "ade").discover_tabular(
        X[:120, :6].tolist(), [int(v) for v in y[:120]], feature_columns=[f"f{i}" for i in range(6)], task="classification", run_id="ade-r2",
    )
    assert ade_rep.verification_status == "VERIFIED" and ade_rep.verification_receipt["schema_version"] == "amde.verification_receipt/1.0"


def test_g16_g24_g27_security_and_numerics(tmp_path: Path) -> None:
    pytest.importorskip("psutil")
    from amde.aim_ultra.amf.optimization import prune_weights_numpy, quantize_weights_numpy
    from amde.aim_ultra.amf.registry import LicensePolicy, ModelCard, ModelProvenanceKind, ModelRegistry, ProvenanceError
    from amde.aim_ultra.contracts import TamperDetectedError
    from amde.aim_ultra.providers.kaggle import KaggleProviderAdapter

    # G-24: missing or symlinked local_path rejected instead of recording acquired=True
    mreg = ModelRegistry(license_policy=LicensePolicy())
    card = ModelCard(
        model_id="m_w", family="test", architecture="test", version="1.0",
        source_provider="local", artifact_ref="local://m_w", license_id="mit",
        permitted_usage=("research", "evaluation"), provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
        weight_sha256="a" * 64,
    )
    mreg.discover(card)
    assert mreg.check_eligibility("m_w").eligible is True
    with pytest.raises(ProvenanceError, match="missing"):
        mreg.record_weight_acquisition("m_w", authorized=True, local_path=str(tmp_path / "nope.bin"), verified_weight_sha256="a" * 64)

    # G-16: push_kernel re-verifies bundle files before upload
    kp = KaggleProviderAdapter(state_path=tmp_path / "kg_state.json", command_runner=lambda *a, **k: (0, "ok", ""))
    src_script = tmp_path / "src_script.py"
    src_script.write_text("print('hi')\n", encoding="utf-8")
    bdir = tmp_path / "kb"
    bundle = kp.build_kernel_bundle(
        bdir,
        kernel_id="user/test-k",
        title="Test K",
        code_source_path=src_script,
        kernel_type="script",
    )
    (bdir / "src_script.py").write_text("print('tampered')\n", encoding="utf-8")
    with pytest.raises(TamperDetectedError, match="tampered"):
        kp.push_kernel(bundle, allow_mutation=True, run=False)

    # G-27: NaN/Inf rejected & exact tie pruning does NOT zero 100% of weights
    with pytest.raises(ValueError, match="non-finite"):
        quantize_weights_numpy(np.array([1.0, float("nan")], dtype=np.float32), "int8")
    with pytest.raises(ValueError, match="non-finite"):
        prune_weights_numpy(np.array([1.0, float("inf")], dtype=np.float32), 0.5, "unstructured")
    pruned, pmet = prune_weights_numpy(np.ones(10, dtype=np.float32), 0.5, "unstructured")
    assert int(np.sum(pruned == 0.0)) == 5 and abs(pmet.sparsity_fraction - 0.5) < 1e-6


def test_g24_model_registry_rejects_symlink_local_path(tmp_path: Path) -> None:
    pytest.importorskip("psutil")
    require_symlink("ModelRegistry G-24 symlink local_path rejection")
    from amde.aim_ultra.amf.registry import LicensePolicy, ModelCard, ModelProvenanceKind, ModelRegistry, ProvenanceError

    mreg = ModelRegistry(license_policy=LicensePolicy())
    card = ModelCard(
        model_id="m_w", family="test", architecture="test", version="1.0",
        source_provider="local", artifact_ref="local://m_w", license_id="mit",
        permitted_usage=("research", "evaluation"), provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
        weight_sha256="a" * 64,
    )
    mreg.discover(card)
    assert mreg.check_eligibility("m_w").eligible is True
    real_f = tmp_path / "real.bin"
    real_f.write_bytes(b"abc")
    sym_f = tmp_path / "sym.bin"
    sym_f.symlink_to(real_f)
    with pytest.raises(ProvenanceError, match="Symlink"):
        mreg.record_weight_acquisition("m_w", authorized=True, local_path=str(sym_f), verified_weight_sha256="a" * 64)
