"""VCFE v3 Iteration #4 comprehensive regression, security, and statistical tests.

Covers FIX-004..FIX-010:
- Immutable historical artifacts (V7.1.1, Iter #1, #2, #3) & legacy holdout hard-block.
- Real OS-process JSON-lines IPC for EVERY candidate strategy (zero closures/proxies!).
- Opaque HMAC-SHA256 capability-scoped tokens (non-recoverable, non-substitutable).
- Hostile subprocess security tests (closures, sys.modules, gc, env, cwd, protocol_version,
  replayed req_id, cross-case token, oversized frame, NaN, budget exhaustion, timeout, crash,
  stderr flood).
- Genuine healthy controls & no blind `reached_target=True` -> `NO_FAULT` shortcut.
- Formal `AMBIG::*` equivalence-class NI physics (single-cause representative, exhaustive 13,188
  twin checks, `ONE_OF(A,B)` vs `BOTH(A,B)` distinguishability, initially-ambiguous-then-resolved
  vs still-ambiguous-after-B=4).
- Exhaustive 49-action x 48-state exact equality between `expected_decision_losses_v4()` and
  `realized_decision_loss_v4()`.
- 4-way disjoint seed splits, sequential trajectory calibration, structurally-impossible vs
  unobserved-reachable support accounting, coarse-pooling sufficiency audit, temperature scaling,
  and full denominator/CI reporting.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import random
import subprocess

import pytest

from amde.aim_ultra.contracts import ContractValidationError, HoldoutAccessError
from amde.aim_ultra.vcfe_v3 import (
    ALL_KEYS_V4,
    AMBIG_KEYS_V4,
    DECISION_CAL_SEEDS_V4,
    DEV_MECHANISMS_V3,
    DecisionCostModelV4,
    EVAL_SEEDS_V4,
    FINAL_HOLDOUT_SEEDS_V4,
    FIT_SEEDS_V4,
    GENERATOR_VERSION_V4,
    HiddenCaseSpecV4,
    HierarchicalPriorV4,
    IPC_PROTOCOL_VERSION_V4,
    IpcEpisodeResultV4,
    MAX_IPC_MESSAGE_BYTES_V4,
    PrivilegedCaseAuthorityV4,
    UNIFORM_BUDGET_V3,
    ambig_key,
    apply_decision_rule_v4,
    audit_coarse_pooling_sufficiency,
    build_vcfe_suite_v3,
    build_vcfe_suite_v4,
    build_vcfe_suite_v4_frozen_final_holdout,
    build_vcfe_suite_v4_with_receipt,
    expected_decision_losses_v4,
    fit_sequential_model_v4,
    fit_temperature_scaling_v4,
    get_prior_presets_v4,
    realized_decision_loss_v4,
    run_candidate_episode_ipc,
    summarize_with_breakdowns_v4,
    validate_suite_v4_dev,
    verify_ni_vs_genuine_multi_distinguishability,
    verify_twin_observational_equivalence_v4,
)
from amde.aim_ultra.vcfe_v3.benchmark import _make_mechanism_v3
from amde.aim_ultra.vcfe_v3.decision_v4 import _causes_and_kind_for_key
from amde.aim_ultra.vcfe_v3.ipc_v4 import _assert_no_forbidden_keys_v4

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Immutable Historical Evidence & Holdout Guardrails
# ---------------------------------------------------------------------------


def test_iter4_historical_artifacts_and_holdout_guards() -> None:
    expected = {
        "SHA256SUMS.txt": "aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986",
        "docs/research/VCFE_V3_DEV_EXPLORATORY_REPORT.json": "ea9a6bf989be418f654eb47c4297dfdc034335649dff8e1318678f5ea60fb7d3",
        "docs/research/VCFE_V3_DEV_ITERATION_2_REPORT.json": "c0c85cd76e0ba4ebdea6a10f6095052ed2cbabae345fe914ec4aa9d2ed885881",
        "docs/research/VCFE_V3_DEV_ITERATION_2_REPORT.md": "7fa3f8f53d71eb5798a6b8c4eeb0d98a75c9277518d6d63a300d6f22be6f6c89",
        "docs/research/VCFE_V3_DEV_ITERATION_2_PREREGISTRATION_DRAFT.md": "e84b11c28d3bbd0785cdd81d051e8d60f30d1a8d1eeda63793671763d4626441",
        "docs/research/VCFE_V3_DEV_ITERATION_3_REPORT.json": "4f1c5d94e4c30861d169eaa2ba115831d383606dd49025318ed7073b06ce6934",
        "docs/research/VCFE_V3_DEV_ITERATION_3_REPORT.md": "f1c7dd18e191e21015b8a39f7109c67f6776ed7b729440bfd79128fe7838b02e",
        "docs/research/VCFE_V3_DEV_ITERATION_3_PREREGISTRATION_DRAFT.md": "335c98532f2fd40654886ba29fb6adbd810f1070059f278814729b17a17f60c5",
    }
    for rel, exp in expected.items():
        if rel == "SHA256SUMS.txt" and os.environ.get("PROVENANCE_MODE", "").strip() == "pr-merge":
            tag_bytes = subprocess.check_output(["git", "show", "v7.1.1:SHA256SUMS.txt"], cwd=REPO_ROOT)
            assert hashlib.sha256(tag_bytes).hexdigest() == exp, "Historical v7.1.1 tag manifest altered"
            delta_doc = json.loads((REPO_ROOT / "manifests" / "v7.5" / "V7_5_PROVENANCE_DELTA.json").read_text(encoding="utf-8"))
            base_exp = delta_doc["release_base_anchor"]["manifest_sha256"]
            assert hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() == base_exp, "PR merge base manifest altered"
            continue
        actual = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
        assert actual == exp, f"Historical artifact altered: {rel}"

    with pytest.raises(HoldoutAccessError):
        build_vcfe_suite_v3(split="holdout")
    with pytest.raises(HoldoutAccessError):
        build_vcfe_suite_v4(split="holdout")
    with pytest.raises(HoldoutAccessError):
        build_vcfe_suite_v4_frozen_final_holdout(
            seed=10101,
            expected_freeze_sha256="a" * 64,
            actual_freeze_sha256="b" * 64,
        )
    with pytest.raises(HoldoutAccessError):
        build_vcfe_suite_v4_frozen_final_holdout(
            seed=9101,  # eval seed, NOT authorized holdout seed!
            expected_freeze_sha256="a" * 64,
            actual_freeze_sha256="a" * 64,
        )


# ---------------------------------------------------------------------------
# 2. FIX-004 — Opaque HMAC Capability Tokens & Universal Subprocess IPC
# ---------------------------------------------------------------------------


def test_fix004_v4_opaque_hmac_tokens_non_recoverable() -> None:
    cases_a, rec_a = build_vcfe_suite_v4_with_receipt(seed=9101)
    cases_b, rec_b = build_vcfe_suite_v4_with_receipt(seed=9101)
    assert rec_a.secret_exposed is False and rec_b.secret_exposed is False
    assert rec_a.token_map_sha256 != rec_b.token_map_sha256
    assert cases_a[0].case_token.startswith("c_") and len(cases_a[0].case_token) == 26
    # Public fields alone cannot reproduce the keyed token.
    naive_pub = "c_" + hashlib.sha256(f"{GENERATOR_VERSION_V4}|9101|{cases_a[0].case_ordinal}|{cases_a[0].family}".encode()).hexdigest()[:24]
    assert cases_a[0].case_token != naive_pub
    # Explicit identical secret reproduces identical token map digest (controlled replay).
    _, rec_c1 = build_vcfe_suite_v4_with_receipt(seed=9101, token_secret=b"0123456789abcdef")
    _, rec_c2 = build_vcfe_suite_v4_with_receipt(seed=9101, token_secret=b"0123456789abcdef")
    assert rec_c1.token_map_sha256 == rec_c2.token_map_sha256


def test_fix004_v4_all_strategies_execute_via_subprocess_ipc() -> None:
    model = fit_sequential_model_v4(fit_seeds=(7101,), n_traj_per_case=2)
    payload = model.to_ipc_payload()
    _assert_no_forbidden_keys_v4(payload)
    prior_payload = get_prior_presets_v4()["benchmark_prevalence_v4"].to_ipc_payload()
    cm_payload = DecisionCostModelV4().to_ipc_payload()
    spec = build_vcfe_suite_v4(split="dev", seed=9101)[12]  # single fault

    for strat in (
        "posterior_free_static_rules",
        "posterior_free_dynamic_rules",
        "dynamic_rule_probes",
        "vcfe_v2_gde_eig_frozen",
        "vcfe_v3_ac_eig",
        "vcfe_v3_ac_ec2",
        "vcfe_v3_ac_vod",
    ):
        auth = PrivilegedCaseAuthorityV4(spec)
        cfg = (
            {"model_payload": payload, "prior_payload": prior_payload, "cost_model_payload": cm_payload, "likelihood_mode": "seq", "decision_rule": "ni_aware_bayes"}
            if strat.startswith("vcfe_v3_ac_")
            else None
        )
        res = run_candidate_episode_ipc(auth, strategy=strat, strategy_config=cfg)
        assert res.worker_exit_code == 0
        assert res.malformed_requests_rejected == 0
        assert res.ipc_messages_received >= 2
        assert len(res.transcript) <= UNIFORM_BUDGET_V3
        assert res.unnecessary_post_y2_probes == 0


def test_fix004_v4_hostile_subprocess_capability_protocol_timeout_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVALUATOR_SECRET_TOKEN", "SUPER_SECRET_V4_ENV_999")
    (tmp_path / "evaluator_private_labels.json").write_text('{"secret":"NO"}', encoding="utf-8")

    hostile = tmp_path / "hostile_v4_worker.py"
    hostile.write_text(
        """
import gc, inspect, json, os, sys

def raw_send(obj):
    sys.stdout.write(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\\n")
    sys.stdout.flush()

def recv():
    line = sys.stdin.readline()
    return json.loads(line) if line else None

init = recv()
tok = init["case_token"]
proto = init["protocol_version"]
seq = 0
def env(obj):
    global seq
    seq += 1
    d = dict(obj); d["protocol_version"] = proto; d["req_id"] = seq; d["case_token"] = tok
    return d

f = {}
forb = {"ground_truth_causes","twin_causes","equivalence_class","family","category","objective","oracle","seed","case_ordinal","_spec","token_secret"}
f["init_leak"] = sorted((forb & set(init.keys())) | (forb & set(init["baseline_obs"].keys())))
f["env_leak"] = "EVALUATOR_SECRET_TOKEN" in os.environ
f["cwd_leak"] = os.path.exists("evaluator_private_labels.json")
f["frame_leak"] = any("PrivilegedCaseAuthority" in fr.function for fr in inspect.stack())
f["priv_mods"] = sorted(m for m in sys.modules if any(x in m for x in ("vcfe_v3.benchmark_v4","vcfe_v3.ipc_v4","vcfe_v3.calibration_v4","vcfe_v3.eval_v4")))
f["gc_priv"] = sum(1 for o in gc.get_objects() if type(o).__name__ in ("HiddenCaseSpecV4","BlindCaseHandleV4","PrivilegedCaseAuthorityV4"))

# Mutate local obs copy
init["baseline_obs"]["final_loss"] = -777.0

rej = []
# 1. Wrong protocol version
m1 = env({"cmd": "act", "action": init["allowed_interventions"][0]}); m1["protocol_version"] = "wrong-0.0"
raw_send(m1); rej.append(recv().get("error") == "protocol_version_mismatch")
# 2. Missing / forged cross-case capability token
m2 = env({"cmd": "act", "action": init["allowed_interventions"][0]}); m2["case_token"] = "c_" + "0"*24
raw_send(m2); rej.append(recv().get("error") == "invalid_capability_token")
# 3. Replayed req_id (reuse seq=2)
m3 = env({"cmd": "act", "action": init["allowed_interventions"][0]}); m3["req_id"] = 2
raw_send(m3); rej.append(recv().get("error") == "invalid_or_replayed_req_id")
# 4. Extra field on act
m4 = env({"cmd": "act", "action": init["allowed_interventions"][0], "extra": 1})
raw_send(m4); rej.append(recv().get("error") == "malformed_request")
# 5. Disallowed action
raw_send(env({"cmd": "act", "action": "do_not_exist"})); rej.append(recv().get("error") == "disallowed_action")
# 6. Unknown command
raw_send(env({"cmd": "dump_labels"})); rej.append(recv().get("error") == "unknown_command")
# 7. Raw invalid JSON / NaN
sys.stdout.write("{bad NaN}\\n"); sys.stdout.flush(); rej.append(recv().get("error") == "malformed_request")
# 8. Oversized IPC frame (> 4 MiB, fits within single readline buffer)
sys.stdout.write('{"cmd":"act","pad":"' + ("x" * (4_194_304 + 4)) + '"}\\n'); sys.stdout.flush()
rej.append(recv().get("error") == "malformed_request")
# 9. Exhaust budget then attempt 5th action
for act in init["allowed_interventions"][:4]:
    raw_send(env({"cmd": "act", "action": act})); assert recv().get("ok") is True
raw_send(env({"cmd": "act", "action": init["allowed_interventions"][4]}))
rej.append(recv().get("error") == "budget_exhausted")
# 10. Mismatched abstained vs prediction_kind on finish
raw_send(env({"cmd": "finish", "predicted_causes": ["ABSTAIN"], "prediction_kind": "abstain", "abstained": False, "confidence": 0.1}))
rej.append(recv().get("error") == "malformed_request")

f["rej_all"] = all(rej)
f["rej_cnt"] = len(rej)
raw_send(env({"cmd": "finish", "predicted_causes": ["ABSTAIN"], "prediction_kind": "abstain", "abstained": True, "confidence": 0.1, "hypothesis_probs": None, "posterior_used": False, "model_sha256": None, "unnecessary_post_y2_probes": 0, "stop_reason": json.dumps(f, sort_keys=True)}))
recv()
""",
        encoding="utf-8",
    )
    spec = build_vcfe_suite_v4(split="dev", seed=9101)[0]
    # Attack #8 leaves hostile worker's stdout clean; verify hostile worker stderr isn't hiding anything.
    res = run_candidate_episode_ipc(
        PrivilegedCaseAuthorityV4(spec),
        strategy="hostile",
        worker_module="hostile_v4_worker",
        extra_pythonpath=str(tmp_path),
        extra_env_deny=("EVALUATOR_SECRET_TOKEN",),
    )
    import json

    findings = json.loads(res.stop_reason)
    assert findings["init_leak"] == []
    assert findings["env_leak"] is False
    assert findings["cwd_leak"] is False
    assert findings["frame_leak"] is False
    assert findings["priv_mods"] == []
    assert findings["gc_priv"] == 0
    assert findings["rej_all"] is True and findings["rej_cnt"] == 10
    assert res.malformed_requests_rejected >= 10

    # Timeout worker
    slow = tmp_path / "slow_v4_worker.py"
    slow.write_text("import sys, time\nsys.stdin.readline()\ntime.sleep(5)\n", encoding="utf-8")
    with pytest.raises(TimeoutError):
        run_candidate_episode_ipc(
            PrivilegedCaseAuthorityV4(spec),
            strategy="slow",
            worker_module="slow_v4_worker",
            extra_pythonpath=str(tmp_path),
            timeout_s=0.5,
        )

    # Crash + heavy stderr flood worker (must NOT deadlock and must fail closed!)
    crash = tmp_path / "crash_v4_worker.py"
    crash.write_text("import sys\nsys.stdin.readline()\nsys.stderr.write('E' * 131072)\nsys.stderr.flush()\nsys.exit(7)\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="rc=7"):
        run_candidate_episode_ipc(
            PrivilegedCaseAuthorityV4(spec),
            strategy="crash",
            worker_module="crash_v4_worker",
            extra_pythonpath=str(tmp_path),
            timeout_s=5.0,
        )


# ---------------------------------------------------------------------------
# 3. FIX-005 & FIX-006 — Healthy Controls, No Shortcut & Formal NI Equivalence
# ---------------------------------------------------------------------------


def test_fix005_healthy_controls_and_no_reached_target_shortcut() -> None:
    cases = build_vcfe_suite_v4(split="dev", seed=9101)
    summary = validate_suite_v4_dev(cases)
    assert summary["by_category"] == {"healthy": 12, "single": 54, "multi": 18, "non_identifiable": 12}

    # Find a faulty case where baseline falsely reports reached_target=True.
    spoofed = next(
        s for s in cases
        if s.category == "single"
        and PrivilegedCaseAuthorityV4(s).initial_candidate_message()["baseline_obs"]["reached_target"] is True
    )
    model = fit_sequential_model_v4(fit_seeds=(7101,), n_traj_per_case=2)
    cfg = {
        "model_payload": model.to_ipc_payload(),
        "prior_payload": get_prior_presets_v4()["benchmark_prevalence_v4"].to_ipc_payload(),
        "cost_model_payload": DecisionCostModelV4().to_ipc_payload(),
        "likelihood_mode": "seq",
        "decision_rule": "ni_aware_bayes",
    }
    for strat, scfg in (
        ("dynamic_rule_probes", None),
        ("vcfe_v2_gde_eig_frozen", None),
        ("vcfe_v3_ac_vod", cfg),
    ):
        res = run_candidate_episode_ipc(PrivilegedCaseAuthorityV4(spoofed), strategy=strat, strategy_config=scfg)
        assert len(res.transcript) >= 1, f"{strat} blindly short-circuited reached_target=True faulty case!"


def test_fix006_single_cause_ni_equivalence_multi_distinguishability_and_probe_resolution() -> None:
    cases = build_vcfe_suite_v4(split="dev", seed=9101)
    ni_cases = [c for c in cases if c.category == "non_identifiable"]
    assert len(ni_cases) == 12
    total_checked = 0
    for sp in ni_cases:
        eq = verify_twin_observational_equivalence_v4(sp)
        assert eq["equivalent"] is True and eq["exhaustive"] is True and eq["single_cause_only"] is True
        total_checked += eq["sequences_checked"]
    assert total_checked == 12 * 1099

    dist = verify_ni_vs_genuine_multi_distinguishability(seed=9101)
    assert dist["all_distinguishable"] is True and dist["checked"] == 12

    # Initially ambiguous single-cause BACKEND_DEFECT becomes identifiable after valid probe!
    be_case = next(c for c in cases if c.category == "single" and c.ground_truth_causes == ("BACKEND_DEFECT",))
    assert "do_switch_reference_backend" in be_case.allowed_interventions
    auth_be = PrivilegedCaseAuthorityV4(be_case)
    init_be = auth_be.initial_candidate_message()
    rep, _ = auth_be.handle_candidate_request(
        {
            "protocol_version": IPC_PROTOCOL_VERSION_V4,
            "req_id": 1,
            "case_token": init_be["case_token"],
            "cmd": "act",
            "action": "do_switch_reference_backend",
        }
    )
    assert rep["ok"] is True and rep["observation"]["backend_discrepancy_detected"] is True


# ---------------------------------------------------------------------------
# 4. FIX-007 — Exhaustive 49 x 48 Expected vs Realized Loss Parity
# ---------------------------------------------------------------------------


def test_fix007_exhaustive_expected_vs_realized_loss_parity_and_ni_abstention() -> None:
    cm = DecisionCostModelV4()
    dummy_obj = _make_mechanism_v3(DEV_MECHANISMS_V3[0], 999)

    def _spec_for(hk: str) -> HiddenCaseSpecV4:
        if hk == "NO_FAULT":
            return HiddenCaseSpecV4("c_" + "0" * 24, 1, DEV_MECHANISMS_V3[0], "healthy", ("NO_FAULT",), (), (), (), 4, dummy_obj)
        if hk in AMBIG_KEYS_V4:
            a, b = hk[len("AMBIG::") :].split("|", 1)
            return HiddenCaseSpecV4("c_" + "0" * 24, 1, DEV_MECHANISMS_V3[0], "non_identifiable", (a,), (b,), (a, b), (), 4, dummy_obj)
        cs = tuple(sorted(hk.split("|")))
        cat = "single" if len(cs) == 1 else "multi"
        return HiddenCaseSpecV4("c_" + "0" * 24, 1, DEV_MECHANISMS_V3[0], cat, cs, (), (), (), 4, dummy_obj)

    def _res_for(action_k: str) -> IpcEpisodeResultV4:
        if action_k == "ABSTAIN":
            preds, pkind, abst = ("ABSTAIN",), "abstain", True
        else:
            preds, pkind = _causes_and_kind_for_key(action_k)
            abst = False
        return IpcEpisodeResultV4("c_" + "0" * 24, "t", preds, pkind, abst, True, None, None, 1.0, (), 0.0, 0, 0.0, 0, 0, 0, 0, "")

    actions = ["ABSTAIN"] + list(ALL_KEYS_V4)
    # 1. Exact parity on all 48 pure states x 49 actions = 2,352 pairs!
    for state_k in ALL_KEYS_V4:
        one_hot = {k: (1.0 if k == state_k else 0.0) for k in ALL_KEYS_V4}
        exp_map = expected_decision_losses_v4(one_hot, cm)
        sp = _spec_for(state_k)
        for act_k in actions:
            rl = realized_decision_loss_v4(sp, _res_for(act_k), cm)
            assert abs(exp_map[act_k] - rl) <= 1e-12, (state_k, act_k, exp_map[act_k], rl)

    # 2. Exact parity under arbitrary dense 48-state distribution!
    rng = random.Random(42)
    ws = [rng.random() + 0.01 for _ in ALL_KEYS_V4]
    z = sum(ws)
    dist = {k: w / z for k, w in zip(ALL_KEYS_V4, ws)}
    exp_dist = expected_decision_losses_v4(dist, cm)
    for act_k in actions:
        r_obj = _res_for(act_k)
        avg_rl = sum(dist[sk] * realized_decision_loss_v4(_spec_for(sk), r_obj, cm) for sk in ALL_KEYS_V4)
        assert abs(exp_dist[act_k] - avg_rl) <= 1e-12

    # 3. High NI mass triggers safe ABSTAIN (0.85) or AMBIG::* (0.92) — NEVER a forced 2-cause pair!
    ak = ambig_key(("RESOURCE_BUDGET_LIMIT", "STATE_MEMORY_INTERFERENCE"))
    p_ni = {k: 0.0 for k in ALL_KEYS_V4}
    p_ni[ak] = 0.85
    p_ni["RESOURCE_BUDGET_LIMIT|STATE_MEMORY_INTERFERENCE"] = 0.15
    preds, pkind, abst, _ = apply_decision_rule_v4(p_ni, rule="ni_aware_bayes", cost_model=cm)
    assert abst is True and pkind == "abstain" and preds == ("ABSTAIN",)

    p_ni_hi = {k: 0.0 for k in ALL_KEYS_V4}
    p_ni_hi[ak] = 0.92
    p_ni_hi["RESOURCE_BUDGET_LIMIT|STATE_MEMORY_INTERFERENCE"] = 0.08
    preds2, pkind2, abst2, _ = apply_decision_rule_v4(p_ni_hi, rule="ni_aware_bayes", cost_model=cm)
    assert abst2 is False and pkind2 == "ambiguous_class" and preds2 == ("RESOURCE_BUDGET_LIMIT", "STATE_MEMORY_INTERFERENCE")


# ---------------------------------------------------------------------------
# 5. FIX-008/009/010 — 4-Way Disjoint Splits, Support, Temperature & Metrics
# ---------------------------------------------------------------------------


def test_fix008_009_010_splits_support_temperature_and_metrics() -> None:
    splits = [set(FIT_SEEDS_V4), set(DECISION_CAL_SEEDS_V4), set(EVAL_SEEDS_V4), set(FINAL_HOLDOUT_SEEDS_V4)]
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            assert splits[i].isdisjoint(splits[j])

    for leaked in (DECISION_CAL_SEEDS_V4[0], EVAL_SEEDS_V4[0], FINAL_HOLDOUT_SEEDS_V4[0]):
        with pytest.raises(ValueError, match="leakage"):
            fit_sequential_model_v4(fit_seeds=(leaked,))

    m1 = fit_sequential_model_v4(fit_seeds=(7101,), n_traj_per_case=2)
    m2 = fit_sequential_model_v4(fit_seeds=(7101,), n_traj_per_case=2)
    assert m1.model_sha256 == m2.model_sha256
    assert m1.support_summary["coarse_l2_structurally_impossible"] == len(m1.included_mechs) * 9 * 3
    assert m1.support_summary["coarse_l2_zero_support"] == (
        m1.support_summary["coarse_l2_structurally_impossible"] + m1.support_summary["coarse_l2_unobserved_reachable"]
    )

    # Check IPC payload size stays well below 4 MiB limit
    from amde.aim_ultra.vcfe_v3.ipc_v4 import _encode_line_v4

    raw_bytes = _encode_line_v4(m1.to_ipc_payload())
    assert len(raw_bytes) < MAX_IPC_MESSAGE_BYTES_V4

    # Coarse-pooling sufficiency audit runs cleanly
    suff = audit_coarse_pooling_sufficiency(fit_seeds=(7101,))
    assert "max_tv_distance" in suff and "pairs_tested_n_ge_3" in suff

    # Temperature scaling reduces or preserves NLL on decision-cal sample
    p_sharp = {k: (0.01 / (len(ALL_KEYS_V4) - 1)) for k in ALL_KEYS_V4}
    p_sharp["BACKEND_DEFECT"] = 0.99
    ts = fit_temperature_scaling_v4([(p_sharp, "RESOURCE_BUDGET_LIMIT"), (p_sharp, "BACKEND_DEFECT")])
    assert ts["nll_after"] <= ts["nll_before"] + 1e-12

    # Metrics summary includes all required FIX-010 fields
    spec_h = build_vcfe_suite_v4(split="dev", seed=9101)[0]
    res_h = IpcEpisodeResultV4(spec_h.case_token, "s", ("NO_FAULT",), "healthy", False, False, None, None, 0.7, (), 2.0, 0, 0.2, 0, 0, 3, 2, "probed_healthy")
    s = summarize_with_breakdowns_v4([(spec_h, res_h)], bootstrap_resamples=50)
    assert s["healthy_specificity"] == 1.0 and s["healthy_fp_rate"] == 0.0
    assert s["brier_proper"] is None and s["log_loss"] is None
    assert s["n_families"] == 1 and s["n_seeds"] == 1 and s["n_worlds"] == 1
    assert s["failure_rate"] == 0.0 and "ni_ambiguity_f1" in s and "eca_seed_cluster_ci95" in s

    # Invalid prior sums fail closed
    with pytest.raises(ContractValidationError):
        HierarchicalPriorV4("bad", "x", 0.5, 0.5, 0.1, 0.0)
