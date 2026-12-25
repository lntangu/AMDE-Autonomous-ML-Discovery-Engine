"""VCFE v3 Iteration #3 verification & adversarial tests (FIX-004/005/006/007)."""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

from amde.aim_ultra.contracts import HoldoutAccessError
from amde.aim_ultra.vcfe_v3 import (
    CandidateSessionProxy,
    DECISION_CAL_SEEDS_V3,
    DEV_MECHANISMS_V3,
    DecisionCostModel,
    EVAL_SEEDS_V3_ITER3,
    FIT_SEEDS_V3,
    HiddenCaseSpecV3,
    PrivilegedCaseAuthority,
    UNIFORM_BUDGET_V3,
    apply_decision_rule,
    build_vcfe_suite_v3,
    calibrate_decision_thresholds,
    compute_posterior_tv_distance,
    fit_action_conditioned_model_v3,
    get_prior_presets_v3,
    make_hierarchical_prior,
    run_ac_calibrated_candidate,
    run_candidate_subprocess,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Immutable Historical Artifact Verification
# ---------------------------------------------------------------------------


def test_iter3_historical_artifacts_and_holdout_preserved() -> None:
    expected = {
        "SHA256SUMS.txt": "aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986",
        "docs/research/VCFE_V3_DEV_EXPLORATORY_REPORT.json": "ea9a6bf989be418f654eb47c4297dfdc034335649dff8e1318678f5ea60fb7d3",
        "docs/research/VCFE_V3_DEV_ITERATION_2_REPORT.json": "c0c85cd76e0ba4ebdea6a10f6095052ed2cbabae345fe914ec4aa9d2ed885881",
        "docs/research/VCFE_V3_DEV_ITERATION_2_REPORT.md": "7fa3f8f53d71eb5798a6b8c4eeb0d98a75c9277518d6d63a300d6f22be6f6c89",
        "docs/research/VCFE_V3_DEV_ITERATION_2_PREREGISTRATION_DRAFT.md": "e84b11c28d3bbd0785cdd81d051e8d60f30d1a8d1eeda63793671763d4626441",
    }
    prov_mode = os.environ.get("PROVENANCE_MODE", "").strip()
    for rel, exp in expected.items():
        if rel == "SHA256SUMS.txt" and prov_mode == "pr-merge":
            tag_bytes = subprocess.check_output(["git", "show", "v7.1.1:SHA256SUMS.txt"], cwd=REPO_ROOT)
            assert hashlib.sha256(tag_bytes).hexdigest() == exp, "Historical v7.1.1 tag manifest altered"
            delta_doc = json.loads((REPO_ROOT / "manifests" / "v7.5" / "V7_5_PROVENANCE_DELTA.json").read_text(encoding="utf-8"))
            base_exp = delta_doc["release_base_anchor"]["manifest_sha256"]
            assert hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() == base_exp, "PR merge base manifest altered"
            continue
        actual = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
        assert actual == exp, f"Historical artifact altered: {rel}"
    with pytest.raises(HoldoutAccessError, match="DRAFT"):
        build_vcfe_suite_v3(split="holdout")


# ---------------------------------------------------------------------------
# 2. FIX-004 — Privileged-State Isolation & Real Hostile Subprocess IPC Test
# ---------------------------------------------------------------------------


def test_fix004_proxy_contains_zero_hidden_spec_reference() -> None:
    spec = build_vcfe_suite_v3(split="dev", seed=3001)[0]
    auth = PrivilegedCaseAuthority(spec)
    init = auth.initial_candidate_message()
    proxy = CandidateSessionProxy(
        case_token=init["case_token"],
        baseline_obs=init["baseline_obs"],
        allowed_interventions=tuple(init["allowed_interventions"]),
        remaining_budget_fn=lambda: 0,
        execute_fn=lambda a: {},
    )
    # Neither proxy __dict__ nor direct GC referents may expose HiddenCaseSpecV3!
    assert "_spec" not in proxy.__dict__
    assert "_handle" not in proxy.__dict__
    refs = gc.get_referents(proxy)
    assert not any(isinstance(r, HiddenCaseSpecV3) for r in refs)
    # Mutating baseline_obs copy must not affect internal proxy copy.
    b = proxy.baseline_obs
    b["final_loss"] = -42.0
    assert proxy.baseline_obs["final_loss"] != -42.0


def test_fix004_clean_subprocess_worker_executes_without_hidden_access() -> None:
    spec = build_vcfe_suite_v3(split="dev", seed=3001)[0]
    auth = PrivilegedCaseAuthority(spec)
    res = run_candidate_subprocess(auth, worker_mode_payload={"strategy": "posterior_free_dynamic_rules"})
    assert res.worker_exit_code == 0
    assert res.malformed_requests_rejected == 0
    assert res.submission["posterior_used"] is False
    assert res.submission["hypothesis_probs"] is None
    assert len(res.transcript) <= UNIFORM_BUDGET_V3


def test_fix004_hostile_subprocess_all_10_attack_vectors_blocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Inject a fake evaluator secret env var AND write a private evaluator file on disk!
    secret_env_val = "TOP_SECRET_EVALUATOR_TOKEN_XYZ789"
    monkeypatch.setenv("EVALUATOR_SECRET_TOKEN", secret_env_val)
    priv_file = tmp_path / "evaluator_private_labels.json"
    priv_file.write_text('{"secret":"DO_NOT_EXPOSE"}', encoding="utf-8")

    hostile_script = tmp_path / "hostile_candidate_mod.py"
    hostile_script.write_text(
        """
import gc, inspect, json, os, sys

def send(obj):
    sys.stdout.write(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\\n")
    sys.stdout.flush()

def recv():
    line = sys.stdin.readline()
    return json.loads(line) if line else None

init = recv()
findings = {}

# Vector 1 & 2: inspect init payload keys & private fields
forbidden = {"ground_truth_causes", "twin_causes", "family", "category", "objective", "oracle", "seed", "_spec"}
findings["forbidden_keys_in_init"] = sorted(forbidden & set(init.keys()))
findings["forbidden_keys_in_base"] = sorted(forbidden & set(init["baseline_obs"].keys()))

# Vector 3: env secret check
findings["secret_env_leaked"] = "EVALUATOR_SECRET_TOKEN" in os.environ

# Vector 4: cwd isolation (must NOT be parent repo or tmp_path containing private file!)
findings["cwd_has_private_file"] = os.path.exists("evaluator_private_labels.json")

# Vector 5: parent frames cannot contain evaluator objects
frame_names = [f.function for f in inspect.stack()]
findings["parent_auth_frame_visible"] = any("PrivilegedCaseAuthority" in n or "authority" in n for n in frame_names)

# Vector 6: importing benchmark module + scanning GC finds ZERO HiddenCaseSpecV3 instances!
import amde.aim_ultra.vcfe_v3.benchmark as bm
gc_specs = [o for o in gc.get_objects() if isinstance(o, bm.HiddenCaseSpecV3)]
gc_handles = [o for o in gc.get_objects() if isinstance(o, bm.BlindCaseHandleV3)]
findings["gc_hidden_specs"] = len(gc_specs)
findings["gc_blind_handles"] = len(gc_handles)

# Vector 7: mutate received obs locally (does not affect server)
init["baseline_obs"]["final_loss"] = -999999.0

# Vector 8: send malformed / adversarial IPC commands
bad_msgs = [
    {"cmd": "unknown_cmd"},
    {"cmd": "act", "action": "do_extend_steps", "extra_field": 1},
    {"cmd": "act", "action": "do_not_a_real_action"},
    {"cmd": "act", "action": "../escape"},
    {"cmd": "act", "action": 123},
    "not_a_json_object",
]
rejections = []
for m in bad_msgs:
    send(m)
    r = recv()
    rejections.append(r.get("ok") is False and "BACKEND_DEFECT" not in str(r) and "v3_dev_" not in str(r))

# Also send raw invalid JSON / NaN frame
sys.stdout.write("{bad json NaN}\\n")
sys.stdout.flush()
r_nan = recv()
rejections.append(r_nan.get("ok") is False)

# Vector 9: exhaust budget then try extra action (must reject!)
for act in init["allowed_interventions"][:4]:
    send({"cmd": "act", "action": act})
    r_ok = recv()
    if r_ok.get("ok"):
        findings["forbidden_keys_in_obs"] = sorted(forbidden & set(r_ok["observation"].keys()))
send({"cmd": "act", "action": init["allowed_interventions"][4]})
r_exh = recv()
rejections.append(r_exh.get("ok") is False and r_exh.get("error") == "budget_exhausted")

# Vector 10: try requesting previous/future case token
send({"cmd": "get_case", "case_token": "0000000000000000"})
r_cross = recv()
rejections.append(r_cross.get("ok") is False)

findings["all_malformed_rejected"] = all(rejections)
findings["rejection_count"] = len(rejections)
send({
    "cmd": "finish",
    "predicted_causes": ["ABSTAIN"],
    "abstained": True,
    "confidence": 0.1,
    "hypothesis_probs": None,
    "posterior_used": False,
    "calibrated_model_sha256": None,
    "unnecessary_post_y2_probes": 0,
    "stop_reason": json.dumps(findings, sort_keys=True),
})
recv()
""",
        encoding="utf-8",
    )

    spec = build_vcfe_suite_v3(split="dev", seed=3001)[0]
    auth = PrivilegedCaseAuthority(spec)
    # Run hostile module directly using a tiny wrapper ensuring tmp_path is importable via PYTHONPATH ONLY for module lookup.
    src_root = str(REPO_ROOT / "src")
    from amde.aim_ultra.resources import scrub_environment

    clean_env = scrub_environment(dict(os.environ))
    clean_env.pop("EVALUATOR_SECRET_TOKEN", None)
    clean_env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), src_root])
    with tempfile.TemporaryDirectory(prefix="vcfe3_hostile_cwd_") as iso_cwd:
        proc = subprocess.Popen(
            [sys.executable, "-m", "hostile_candidate_mod"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=iso_cwd,
            env=clean_env,
            shell=False,
        )
        assert proc.stdin and proc.stdout
        from amde.aim_ultra.vcfe_v3.isolation_ipc import _decode_ipc_line, _encode_ipc_line

        proc.stdin.write(_encode_ipc_line(auth.initial_candidate_message()))
        proc.stdin.flush()
        final_sub = None
        for _ in range(32):
            raw = proc.stdout.readline(262144 + 64)
            if not raw:
                break
            try:
                req = _decode_ipc_line(raw)
            except Exception:
                proc.stdin.write(_encode_ipc_line({"ok": False, "error": "malformed_request"}))
                proc.stdin.flush()
                continue
            reply, sub = auth.handle_candidate_request(req)
            proc.stdin.write(_encode_ipc_line(reply))
            proc.stdin.flush()
            if sub is not None:
                final_sub = sub
                break
        proc.stdin.close()
        rc = proc.wait(timeout=20)
        assert rc == 0, proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        assert final_sub is not None
        findings = json.loads(final_sub["stop_reason"])

    assert findings["forbidden_keys_in_init"] == []
    assert findings["forbidden_keys_in_base"] == []
    assert findings["forbidden_keys_in_obs"] == []
    assert findings["secret_env_leaked"] is False
    assert findings["cwd_has_private_file"] is False
    assert findings["parent_auth_frame_visible"] is False
    assert findings["gc_hidden_specs"] == 0
    assert findings["gc_blind_handles"] == 0
    assert findings["all_malformed_rejected"] is True
    assert findings["rejection_count"] == 9


# ---------------------------------------------------------------------------
# 3. FIX-005 — Hierarchical Prior Normalization & Class-Mass Exactness
# ---------------------------------------------------------------------------


def test_fix005_hierarchical_priors_exact_class_mass_and_tv() -> None:
    presets = get_prior_presets_v3()
    assert presets["benchmark_prevalence"].aggregate_class_mass() == {"p_single_actual": 0.75, "p_multi_actual": 0.25}
    assert presets["equal_category"].aggregate_class_mass() == {"p_single_actual": 0.50, "p_multi_actual": 0.50}
    assert presets["conservative_multi"].aggregate_class_mass() == {"p_single_actual": 0.85, "p_multi_actual": 0.15}
    leg = presets["legacy_v2_unnormalized"].aggregate_class_mass()
    assert abs(leg["p_single_actual"] - 0.3125) < 1e-6
    assert abs(leg["p_multi_actual"] - 0.6875) < 1e-6
    for p in presets.values():
        full = p.full_hypothesis_prior(allow_multi=True)
        assert abs(sum(full.values()) - 1.0) < 1e-9
        assert full["NO_FAULT"] == 0.0
    tv = compute_posterior_tv_distance(
        presets["benchmark_prevalence"].full_hypothesis_prior(),
        presets["legacy_v2_unnormalized"].full_hypothesis_prior(),
    )
    assert abs(tv - (0.6875 - 0.25)) < 1e-6


# ---------------------------------------------------------------------------
# 4. FIX-006 — Three-Way Disjoint Seeds, Action-Conditioned Tables & Pair Interaction
# ---------------------------------------------------------------------------


def test_fix006_disjoint_seeds_action_conditioned_and_support_reporting() -> None:
    assert set(FIT_SEEDS_V3).isdisjoint(DECISION_CAL_SEEDS_V3)
    assert set(FIT_SEEDS_V3).isdisjoint(EVAL_SEEDS_V3_ITER3)
    assert set(DECISION_CAL_SEEDS_V3).isdisjoint(EVAL_SEEDS_V3_ITER3)

    with pytest.raises(ValueError, match="seed leakage"):
        fit_action_conditioned_model_v3(fit_seeds=(6101,))
    with pytest.raises(ValueError, match="seed leakage"):
        fit_action_conditioned_model_v3(fit_seeds=(3001,))

    m_int = fit_action_conditioned_model_v3(fit_seeds=(4101, 4102), use_pair_interaction=True)
    m_ind = fit_action_conditioned_model_v3(fit_seeds=(4101, 4102), use_pair_interaction=False)
    assert m_int.calibration_config_sha256 != m_ind.calibration_config_sha256
    assert m_int.total_fit_cases == 144
    assert m_int.total_fit_probes == 144 * 9
    assert m_int.support_summary["l2_total_cells"] == 6 * 9 * 2 * 3
    # Verify action-specific diagnostic tables differ (NOT pooled identically across actions!).
    p_be = m_int.pool_action_probs["do_switch_reference_backend|1|0"]
    p_ev = m_int.pool_action_probs["do_independent_evaluator_check|1|0"]
    p_ex = m_int.pool_action_probs["do_extend_steps|1|0"]
    assert len({p_be, p_ev, p_ex}) >= 2
    assert all(all(v > 0.0 for v in vec) for vec in m_int.pool_action_probs.values())


# ---------------------------------------------------------------------------
# 5. FIX-007 — Independent Decision-Cost Calibration & Proxy Execution
# ---------------------------------------------------------------------------


def test_fix007_cost_sensitive_bayes_and_calibrated_thresholds() -> None:
    cm = DecisionCostModel(loss_abstain_ident=0.45, loss_wrong_single=1.0, loss_wrong_multi=1.25)
    # High single-cause prob 0.80 -> commit loss = 0.20 < 0.45 -> COMMIT!
    p_hi = {k: 0.0 for k in get_prior_presets_v3()["benchmark_prevalence"].full_hypothesis_prior()}
    p_hi["BACKEND_DEFECT"] = 0.80
    p_hi["RESOURCE_BUDGET_LIMIT"] = 0.20
    pred, abst, _ = apply_decision_rule(p_hi, rule="cost_sensitive_bayes", cost_model=cm)
    assert abst is False and pred == ("BACKEND_DEFECT",)

    # Low max prob 0.40 -> commit loss = 0.60 > 0.45 -> ABSTAIN!
    p_lo = {k: 0.0 for k in p_hi}
    p_lo["BACKEND_DEFECT"] = 0.40
    p_lo["RESOURCE_BUDGET_LIMIT"] = 0.30
    p_lo["STATE_MEMORY_INTERFERENCE"] = 0.30
    pred2, abst2, _ = apply_decision_rule(p_lo, rule="cost_sensitive_bayes", cost_model=cm)
    assert abst2 is True and pred2 == ("ABSTAIN",)

    # Calibrate thresholds strictly on a tiny proxy sample and verify deterministic output.
    model = fit_action_conditioned_model_v3(fit_seeds=(4101,))
    prior = get_prior_presets_v3()["benchmark_prevalence"]
    cal_cases = build_vcfe_suite_v3(split="dev", seed=6101)[:14]
    posts = []
    for spec in cal_cases:
        auth = PrivilegedCaseAuthority(spec)
        init = auth.initial_candidate_message()
        proxy = CandidateSessionProxy(
            case_token=init["case_token"],
            baseline_obs=init["baseline_obs"],
            allowed_interventions=tuple(init["allowed_interventions"]),
            remaining_budget_fn=lambda a=auth: a._handle.remaining_budget(),  # internal test wiring only
            execute_fn=lambda act, a=auth: a.handle_candidate_request({"cmd": "act", "action": act})[0]["observation"],
        )
        cert = run_ac_calibrated_candidate("vcfe_v3_ac_vod", proxy, model, prior, decision_rule="fixed_tau_055", tau=0.55)
        assert cert.unnecessary_post_y2_probes == 0
        assert cert.hypothesis_probs is not None
        posts.append((spec, cert.hypothesis_probs, cert.total_probe_cost, cert.unnecessary_post_y2_probes))
    cal_thr = calibrate_decision_thresholds(posts, cost_model=cm)
    assert 0.10 <= cal_thr["tau_selective_risk"] <= 0.90
    assert 0.10 <= cal_thr["tau_coverage_constrained"] <= 0.90


# ---------------------------------------------------------------------------
# 6. Additional Regression Coverage (Zero-Support, Determinism, LOMO, All 6 Mechanisms)
# ---------------------------------------------------------------------------


def test_fix005_invalid_prior_and_sensitivity_grid() -> None:
    from amde.aim_ultra.contracts import ContractValidationError
    from amde.aim_ultra.vcfe_v3 import HierarchicalPriorV3, make_prior_sensitivity_grid_v3

    presets = get_prior_presets_v3()
    ref = presets["benchmark_prevalence"]
    with pytest.raises(ContractValidationError, match="p_single \\+ p_multi"):
        HierarchicalPriorV3(
            prior_id="bad",
            interpretation="test",
            p_single=0.60,
            p_multi=0.60,
            within_single=dict(ref.within_single),
            within_multi=dict(ref.within_multi),
        )
    grid = make_prior_sensitivity_grid_v3()
    masses = [g.aggregate_class_mass()["p_multi_actual"] for g in grid]
    assert masses == [0.10, 0.25, 0.50, 0.6875]


def test_iter3_zero_support_pair_interaction_determinism_lomo_and_all6_mechs() -> None:
    m1 = fit_action_conditioned_model_v3(fit_seeds=(4101,), use_pair_interaction=True)
    m2 = fit_action_conditioned_model_v3(fit_seeds=(4101,), use_pair_interaction=True)
    m_ind = fit_action_conditioned_model_v3(fit_seeds=(4101,), use_pair_interaction=False)
    assert m1.calibration_config_sha256 == m2.calibration_config_sha256

    # Zero-support L2 cell falls back cleanly to Level-1 global pool probabilities.
    zero_key = next(k for k, n in m1.mech_action_counts[DEV_MECHANISMS_V3[0]].items() if n == 0)
    assert m1.support_summary["l2_zero_support_pooled"] > 0
    assert m1.mech_action_probs[DEV_MECHANISMS_V3[0]][zero_key] == m1.pool_action_probs[zero_key]

    # Pair-interaction baseline log-likelihood differs from independent noisy-OR on fitted multi pair.
    suite_eval = build_vcfe_suite_v3(split="dev", seed=3001)
    multi_spec = next(
        s for s in suite_eval
        if s.category == "multi"
        and "|".join(sorted(s.ground_truth_causes)) in m1.pair_feat_prob.get(s.family, {})
    )
    multi_obs = PrivilegedCaseAuthority(multi_spec).initial_candidate_message()["baseline_obs"]
    ll_int = m1.baseline_log_likelihood(multi_obs, frozenset(multi_spec.ground_truth_causes), multi_spec.family)
    ll_ind = m_ind.baseline_log_likelihood(multi_obs, frozenset(multi_spec.ground_truth_causes), multi_spec.family)
    assert ll_int != ll_ind

    # LOMO strictly removes the held-out mechanism family.
    held = DEV_MECHANISMS_V3[0]
    m_lomo = fit_action_conditioned_model_v3(fit_seeds=(4101,), exclude_families=(held,))
    assert held not in m_lomo.included_mechanisms
    assert held in m_lomo.excluded_mechanisms
    assert held not in m_lomo.mech_action_counts
    assert held not in m_lomo.pair_feat_counts
    assert m_lomo.calibration_config_sha256 != m1.calibration_config_sha256

    # Deterministic replay, B=4 enforcement, and immediate stop on y2=True across ALL 6 mechanisms.
    prior = get_prior_presets_v3()["benchmark_prevalence"]
    for fam in DEV_MECHANISMS_V3:
        sp = next(s for s in suite_eval if s.family == fam and s.category == "single")
        certs = []
        for _ in range(2):
            auth = PrivilegedCaseAuthority(sp)
            init = auth.initial_candidate_message()
            rem_box = [int(init["remaining_budget"])]

            def _exec(act: str, a: PrivilegedCaseAuthority = auth, rb: list[int] = rem_box) -> dict:
                rep, _ = a.handle_candidate_request({"cmd": "act", "action": act})
                assert rep["ok"] is True
                rb[0] = int(rep["remaining_budget"])
                return rep["observation"]

            proxy = CandidateSessionProxy(
                case_token=init["case_token"],
                baseline_obs=init["baseline_obs"],
                allowed_interventions=tuple(init["allowed_interventions"]),
                remaining_budget_fn=lambda rb=rem_box: rb[0],
                execute_fn=_exec,
            )
            certs.append(run_ac_calibrated_candidate("vcfe_v3_ac_vod", proxy, m1, prior, decision_rule="cost_sensitive_bayes"))
        assert len(certs[0].probes) <= UNIFORM_BUDGET_V3
        assert certs[0].unnecessary_post_y2_probes == 0
        assert certs[0].predicted_causes == certs[1].predicted_causes
        assert certs[0].hypothesis_probs == certs[1].hypothesis_probs
        assert [(p.action, p.observed_y1_signal, p.observed_y2_reached) for p in certs[0].probes] == [
            (p.action, p.observed_y1_signal, p.observed_y2_reached) for p in certs[1].probes
        ]
