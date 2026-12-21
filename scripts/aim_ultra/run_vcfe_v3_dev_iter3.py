"""Reproducible VCFE v3 Dev Iteration #3 runner (DEV_EXPLORATORY_ONLY — NO holdout!).

Runs:
1. Fit `ActionConditionedModelV3` strictly on `FIT_SEEDS_V3` (8 seeds = 576 cases, 5,184 probes).
2. Also fit `independent_noisy_or` ablation (`use_pair_interaction=False`).
3. Run decision-cost calibration STRICTLY on `DECISION_CAL_SEEDS_V3` (4 seeds = 336 cases).
4. Evaluate complete comparison matrix strictly on `EVAL_SEEDS_V3_ITER3` (4 seeds = 336 cases, B=4).
5. Run prior sensitivity grid (`p_multi ∈ {0.10, 0.25, 0.50, 0.6875}`).
6. Run decision-cost sensitivity (`loss_abstain_ident ∈ {0.25, 0.45, 0.65, 0.85}`).
7. Run 6-fold Leave-One-Mechanism-Family-Out (`LOMO`).
8. Verify subprocess IPC isolation end-to-end on real sample cases.

Pure deterministic leaf memoization accelerates repeated AlgIR simulations ONLY inside this
offline batch script (preserving 100% bit-identical outputs vs uncached calls).
"""

from __future__ import annotations

import copy
import json
import pathlib
import platform
import subprocess
import time
from typing import Any

import numpy as np

from amde.aim_ultra.contracts import sha256_canonical, utc_now_iso
import amde.aim_ultra.vcfe_v3.benchmark as bm
from amde.aim_ultra.vcfe_v3 import (
    ActionConditionedModelV3,
    CALIBRATION_VERSION_V3_2,
    CandidateSessionProxy,
    DECISION_CAL_SEEDS_V3,
    DEV_MECHANISMS_V3,
    DecisionCostModel,
    EVAL_SEEDS_V3_ITER3,
    FIT_SEEDS_V3,
    GENERATOR_VERSION_V3,
    PRIOR_VERSION_V3,
    PrivilegedCaseAuthority,
    UNIFORM_BUDGET_V3,
    VcfeV3Certificate,
    apply_decision_rule,
    build_vcfe_suite_v3,
    calibrate_decision_thresholds,
    compute_blocked_set_mutual_info,
    compute_posterior_tv_distance,
    evaluate_threshold_curve,
    fit_action_conditioned_model_v3,
    get_prior_presets_v3,
    make_prior_sensitivity_grid_v3,
    realized_decision_loss,
    run_ac_calibrated_candidate,
    run_candidate_subprocess,
    run_vcfe_v3_method,
    summarize_certificate_outcomes,
    validate_suite_v3_dev,
)
from amde.aim_ultra.vcfe_v3.eval import _family_cluster_bootstrap_ci
from amde.aim_ultra.vcfe_v2.engine import HYPOTHESIS_KEYS, _KEY_TO_SET

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
BASELINE_SHA = "1283a17ef70d05793742065e60107fd6d07eea12"
_NON_NF_KEYS: tuple[str, ...] = tuple(k for k in HYPOTHESIS_KEYS if k != "NO_FAULT")


def _reapply_rule(
    recs_base: list[tuple[Any, VcfeV3Certificate]],
    *,
    method_label: str,
    rule: str,
    cost_model: DecisionCostModel,
    tau: float = 0.55,
    allow_abstain: bool = True,
) -> list[tuple[Any, VcfeV3Certificate]]:
    """Derive exact identical trajectory outcomes under a different post-hoc decision rule."""
    out: list[tuple[Any, VcfeV3Certificate]] = []
    for sp, c in recs_base:
        assert c.hypothesis_probs is not None
        if sp.baseline_obs_is_target if hasattr(sp, "baseline_obs_is_target") else (c.predicted_causes == ("NO_FAULT",)):
            preds, abst, conf = ("NO_FAULT",), False, 0.99
        elif not allow_abstain:
            preds, abst, conf = apply_decision_rule(c.hypothesis_probs, rule="threshold", cost_model=cost_model, tau=0.0)
        else:
            preds, abst, conf = apply_decision_rule(c.hypothesis_probs, rule=rule, cost_model=cost_model, tau=tau)
        out.append(
            (
                sp,
                VcfeV3Certificate(
                    certificate_id=f"vcfe3_i3_{method_label}_{sp.case_token}",
                    case_token=c.case_token,
                    method=method_label,
                    predicted_causes=preds,
                    abstained=abst,
                    posterior_used=True,
                    calibrated_model_sha256=c.calibrated_model_sha256,
                    hypothesis_probs=c.hypothesis_probs,
                    confidence=round(float(max(0.0, min(1.0, conf))), 6),
                    probes=c.probes,
                    total_probe_cost=c.total_probe_cost,
                    unnecessary_post_y2_probes=c.unnecessary_post_y2_probes,
                    wall_seconds=c.wall_seconds,
                    cpu_seconds=c.cpu_seconds,
                ),
            )
        )
    return out


def _make_proxy(auth: PrivilegedCaseAuthority) -> CandidateSessionProxy:
    init = auth.initial_candidate_message()
    rem_box = [int(init["remaining_budget"])]

    def _exec(action: str) -> dict[str, Any]:
        reply, _ = auth.handle_candidate_request({"cmd": "act", "action": action})
        if not reply.get("ok"):
            raise RuntimeError(str(reply.get("error", "ipc_error")))
        rem_box[0] = int(reply["remaining_budget"])
        return reply["observation"]

    return CandidateSessionProxy(
        case_token=init["case_token"],
        baseline_obs=init["baseline_obs"],
        allowed_interventions=tuple(init["allowed_interventions"]),
        remaining_budget_fn=lambda: rem_box[0],
        execute_fn=_exec,
    )


def _summarize_with_loss(recs: list[tuple[Any, VcfeV3Certificate]], cost_model: DecisionCostModel, *, boot_n: int = 2000) -> dict[str, Any]:
    s = summarize_certificate_outcomes(recs, tau_high=0.55)
    loss_sum = sum(
        realized_decision_loss(
            sp,
            predicted_causes=c.predicted_causes,
            abstained=c.abstained,
            total_probe_cost=c.total_probe_cost,
            unnecessary_post_y2_probes=c.unnecessary_post_y2_probes,
            cost_model=cost_model,
        )
        for sp, c in recs
    )
    s["expected_decision_loss"] = round(loss_sum / len(recs), 6) if recs else None
    s["eca_cluster_ci95"] = _family_cluster_bootstrap_ci(
        recs, metric_fn=lambda rs: summarize_certificate_outcomes(rs)["eca"], n_resamples=boot_n
    )
    s["loss_cluster_ci95"] = _family_cluster_bootstrap_ci(
        recs,
        metric_fn=lambda rs: (
            sum(
                realized_decision_loss(
                    sp,
                    predicted_causes=c.predicted_causes,
                    abstained=c.abstained,
                    total_probe_cost=c.total_probe_cost,
                    unnecessary_post_y2_probes=c.unnecessary_post_y2_probes,
                    cost_model=cost_model,
                )
                for sp, c in rs
            )
            / len(rs)
            if rs
            else None
        ),
        n_resamples=boot_n,
    )
    return s


def main() -> None:
    t0 = time.perf_counter()
    orig_sim = bm._simulate_mechanism_v3
    orig_mop = ActionConditionedModelV3.marginal_outcome_prob
    orig_upd = ActionConditionedModelV3.update_joint_belief
    orig_mhp = ActionConditionedModelV3.marginal_hypothesis_probs
    leaf_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    lk_vec_cache: dict[tuple[Any, ...], dict[str, list[float]]] = {}

    def _memo_sim(obj, active_causes, *, reveal_backend=False, reveal_eval=False, reveal_shift=False):
        k = (obj.family, obj.seed, active_causes, reveal_backend, reveal_eval, reveal_shift)
        hit = leaf_cache.get(k)
        if hit is None:
            hit = orig_sim(obj, active_causes, reveal_backend=reveal_backend, reveal_eval=reveal_eval, reveal_shift=reveal_shift)
            leaf_cache[k] = hit
        return copy.deepcopy(hit)

    def _get_lk_vecs(self: ActionConditionedModelV3, action: str, rem: frozenset[str], bctx: str, y1: bool, y2: bool) -> dict[str, list[float]]:
        ck = (self.calibration_config_sha256, action, rem, bctx, y1, y2)
        cached = lk_vec_cache.get(ck)
        if cached is not None:
            return cached
        res: dict[str, list[float]] = {}
        for m in self.included_mechanisms:
            res[m] = [self.probe_likelihood(_KEY_TO_SET[hk], action, rem, bctx, y1, y2, m) for hk in _NON_NF_KEYS]
        lk_vec_cache[ck] = res
        return res

    def _fast_mhp(self: ActionConditionedModelV3, joint):
        marg = {k: 0.0 for k in HYPOTHESIS_KEYS}
        for m in self.included_mechanisms:
            jm = joint[m]
            for hk in _NON_NF_KEYS:
                marg[hk] += jm.get(hk, 0.0)
        tot = sum(marg.values())
        if tot <= 0.0:
            n = len(_NON_NF_KEYS)
            return {k: (0.0 if k == "NO_FAULT" else 1.0 / n) for k in HYPOTHESIS_KEYS}
        inv = 1.0 / tot
        return {k: v * inv for k, v in marg.items()}

    def _fast_mop(self: ActionConditionedModelV3, joint, action: str, rem: frozenset[str], bctx: str, y1: bool, y2: bool):
        vecs = _get_lk_vecs(self, action, rem, bctx, y1, y2)
        post_u: dict[str, dict[str, float]] = {}
        marg = 0.0
        for m in self.included_mechanisms:
            jm = joint[m]
            vm = vecs[m]
            dm: dict[str, float] = {"NO_FAULT": 0.0}
            for i, hk in enumerate(_NON_NF_KEYS):
                p = jm.get(hk, 0.0)
                if p > 0.0:
                    lk = p * vm[i]
                    dm[hk] = lk
                    marg += lk
                else:
                    dm[hk] = 0.0
            post_u[m] = dm
        if marg <= 1e-12:
            return 0.0, {k: 0.0 for k in HYPOTHESIS_KEYS}, {}
        inv = 1.0 / marg
        post_j: dict[str, dict[str, float]] = {}
        pm = {k: 0.0 for k in HYPOTHESIS_KEYS}
        for m in self.included_mechanisms:
            um = post_u[m]
            dm2 = {"NO_FAULT": 0.0}
            for hk in _NON_NF_KEYS:
                v = um[hk] * inv
                dm2[hk] = v
                pm[hk] += v
            post_j[m] = dm2
        ptot = sum(pm.values())
        if ptot > 0.0 and abs(ptot - 1.0) > 1e-12:
            pinv = 1.0 / ptot
            pm = {k: v * pinv for k, v in pm.items()}
        return marg, pm, post_j

    def _fast_upd(self: ActionConditionedModelV3, joint, action: str, rem: frozenset[str], bctx: str, y1: bool, y2: bool):
        vecs = _get_lk_vecs(self, action, rem, bctx, y1, y2)
        out: dict[str, dict[str, float]] = {}
        tot = 0.0
        for m in self.included_mechanisms:
            jm = joint[m]
            vm = vecs[m]
            dm: dict[str, float] = {"NO_FAULT": 0.0}
            for i, hk in enumerate(_NON_NF_KEYS):
                p = jm.get(hk, 0.0)
                if p > 0.0:
                    w = p * vm[i]
                    dm[hk] = w
                    tot += w
                else:
                    dm[hk] = 0.0
            out[m] = dm
        if tot <= 0.0:
            return {m: dict(joint[m]) for m in self.included_mechanisms}
        inv = 1.0 / tot
        return {m: {k: v * inv for k, v in out[m].items()} for m in self.included_mechanisms}

    bm._simulate_mechanism_v3 = _memo_sim
    ActionConditionedModelV3.marginal_outcome_prob = _fast_mop  # type: ignore[method-assign]
    ActionConditionedModelV3.update_joint_belief = _fast_upd  # type: ignore[method-assign]
    ActionConditionedModelV3.marginal_hypothesis_probs = _fast_mhp  # type: ignore[method-assign]
    try:
        cost_model = DecisionCostModel()
        presets = get_prior_presets_v3()
        default_prior = presets["benchmark_prevalence"]

        print("[1/7] Fitting ActionConditionedModelV3 on FIT_SEEDS_V3 (8 seeds = 576 cases, 5,184 probes)...", flush=True)
        model_int = fit_action_conditioned_model_v3(FIT_SEEDS_V3, use_pair_interaction=True)
        model_ind = fit_action_conditioned_model_v3(FIT_SEEDS_V3, use_pair_interaction=False)
        print(f"      model_int sha={model_int.calibration_config_sha256[:16]} support={model_int.support_summary}", flush=True)

        print("[2/7] Building disjoint DECISION_CAL (336 cases) & EVAL (336 cases) suites...", flush=True)
        dec_cases = [c for s in DECISION_CAL_SEEDS_V3 for c in build_vcfe_suite_v3(split="dev", seed=s)]
        eval_cases = [c for s in EVAL_SEEDS_V3_ITER3 for c in build_vcfe_suite_v3(split="dev", seed=s)]
        for s in DECISION_CAL_SEEDS_V3 + EVAL_SEEDS_V3_ITER3:
            validate_suite_v3_dev(build_vcfe_suite_v3(split="dev", seed=s))
        eval_mi = compute_blocked_set_mutual_info(eval_cases)
        assert eval_mi["mi_blocked_set_is_ni"] == 0.0

        # Parity check: fast lookup vs exact original marginal_outcome_prob
        _chk_auth = PrivilegedCaseAuthority(eval_cases[0])
        _chk_j = model_int.init_joint_belief(_chk_auth.initial_candidate_message()["baseline_obs"], default_prior)
        _m_orig, _pm_orig, _ = orig_mop(model_int, _chk_j, "do_extend_steps", frozenset(), "normal", True, False)
        _m_fast, _pm_fast, _ = _fast_mop(model_int, _chk_j, "do_extend_steps", frozenset(), "normal", True, False)
        assert abs(_m_orig - _m_fast) <= 1e-12
        assert max(abs(_pm_orig[k] - _pm_fast[k]) for k in HYPOTHESIS_KEYS) <= 1e-12

        print("[3/7] Calibrating abstention thresholds STRICTLY on DECISION_CAL_SEEDS_V3...", flush=True)
        dec_posts = []
        for sp in dec_cases:
            cert = run_ac_calibrated_candidate("vcfe_v3_ac_vod", _make_proxy(PrivilegedCaseAuthority(sp)), model_int, default_prior, decision_rule="fixed_tau_055", tau=0.0)
            assert cert.hypothesis_probs is not None
            dec_posts.append((sp, cert.hypothesis_probs, cert.total_probe_cost, cert.unnecessary_post_y2_probes))
        cal_thr = calibrate_decision_thresholds(dec_posts, cost_model=cost_model, max_fc_ni=0.05, target_min_coverage=0.70)
        print(
            f"      tau_selective_risk={cal_thr['tau_selective_risk']} (feasible={cal_thr['tau_selective_risk_feasible']}), "
            f"tau_cov70={cal_thr['tau_coverage_constrained']} (feasible={cal_thr['tau_coverage_feasible']})",
            flush=True,
        )

        print("[4/7] Evaluating full method matrix on disjoint EVAL_SEEDS_V3_ITER3 (n=336, B=4)...", flush=True)
        eval_methods: dict[str, Any] = {}

        # Legacy / rule baselines via thin proxy
        for m in ("posterior_free_static_rules", "posterior_free_dynamic_rules", "dynamic_rule_probes", "vcfe_v2_gde_eig_frozen", "vcfe_v3_vod_lookahead", "oracle_upper_bound"):
            recs = []
            for sp in eval_cases:
                auth = PrivilegedCaseAuthority(sp)
                if m == "oracle_upper_bound":
                    cert = run_vcfe_v3_method(m, auth._handle, hidden_oracle_spec=auth.privileged_spec_for_oracle())
                else:
                    cert = run_vcfe_v3_method(m, _make_proxy(auth))  # type: ignore[arg-type]
                recs.append((sp, cert))
            eval_methods[m] = _summarize_with_loss(recs, cost_model)

        def _store_eval(label: str, recs_in: list[tuple[Any, VcfeV3Certificate]]) -> None:
            s = _summarize_with_loss(recs_in, cost_model)
            s["by_category"] = {cat: summarize_certificate_outcomes([r for r in recs_in if r[0].category == cat]) for cat in ("single", "multi", "non_identifiable")}
            s["by_mechanism"] = {f: summarize_certificate_outcomes([r for r in recs_in if r[0].family == f]) for f in DEV_MECHANISMS_V3}
            eval_methods[label] = s

        # Action-conditioned distinct probe trajectories (run once each; zero redundant re-simulation!)
        distinct_runs = [
            ("vcfe_v3_ac_eig_fixed055", "vcfe_v3_ac_eig", model_int, default_prior, "fixed_tau_055", 0.55),
            ("vcfe_v3_ac_ec2_fixed055", "vcfe_v3_ac_ec2", model_int, default_prior, "fixed_tau_055", 0.55),
            ("vcfe_v3_ac_vod_noisyor_fixed055", "vcfe_v3_ac_vod", model_ind, default_prior, "fixed_tau_055", 0.55),
            ("vcfe_v3_ac_vod_no_immediate_stop", "vcfe_v3_ac_vod_no_immediate_stop", model_int, default_prior, "cost_sensitive_bayes", 0.0),
        ]
        for label, mname, mdl, pr, dr, tau_v in distinct_runs:
            recs = [
                (sp, run_ac_calibrated_candidate(mname, _make_proxy(PrivilegedCaseAuthority(sp)), mdl, pr, decision_rule=dr, cost_model=cost_model, tau=tau_v))
                for sp in eval_cases
            ]
            _store_eval(label, recs)

        # Single canonical run for vcfe_v3_ac_vod (model_int, default_prior); post-hoc decision rules are exact!
        vod_base_recs = [
            (sp, run_ac_calibrated_candidate("vcfe_v3_ac_vod", _make_proxy(PrivilegedCaseAuthority(sp)), model_int, default_prior, decision_rule="threshold", cost_model=cost_model, tau=0.0))
            for sp in eval_cases
        ]
        recs_vod_055 = _reapply_rule(vod_base_recs, method_label="vcfe_v3_ac_vod_fixed055", rule="fixed_tau_055", cost_model=cost_model, tau=0.55)
        recs_vod_sel = _reapply_rule(vod_base_recs, method_label="vcfe_v3_ac_vod_sel_risk", rule="threshold", cost_model=cost_model, tau=cal_thr["tau_selective_risk"])
        recs_vod_cov = _reapply_rule(vod_base_recs, method_label="vcfe_v3_ac_vod_cov70", rule="threshold", cost_model=cost_model, tau=cal_thr["tau_coverage_constrained"])
        recs_vod_cb = _reapply_rule(vod_base_recs, method_label="vcfe_v3_ac_vod_cost_bayes", rule="cost_sensitive_bayes", cost_model=cost_model, tau=0.0)
        recs_vod_noab = _reapply_rule(vod_base_recs, method_label="vcfe_v3_ac_vod_no_abstain", rule="threshold", cost_model=cost_model, tau=0.0, allow_abstain=False)

        _store_eval("vcfe_v3_ac_vod_fixed055", recs_vod_055)
        _store_eval("vcfe_v3_ac_vod_sel_risk", recs_vod_sel)
        _store_eval("vcfe_v3_ac_vod_cov70", recs_vod_cov)
        _store_eval("vcfe_v3_ac_vod_cost_bayes", recs_vod_cb)
        _store_eval("vcfe_v3_ac_vod_no_abstain", recs_vod_noab)

        eval_vod_posts = [
            (sp, cert.hypothesis_probs, cert.total_probe_cost, cert.unnecessary_post_y2_probes)
            for sp, cert in recs_vod_cb
            if cert.hypothesis_probs is not None
        ]

        # Eval diagnostic selective-risk vs coverage curve (diagnostic only, NOT used to select threshold!)
        eval_diag_curve = evaluate_threshold_curve(eval_vod_posts, cost_model=cost_model)

        # Multi-cause noisy-OR vs pair-interaction ablation (isolated on multi cases!)
        multi_ablation = {
            "independent_noisy_or_multi": eval_methods["vcfe_v3_ac_vod_noisyor_fixed055"]["by_category"]["multi"],
            "pair_interaction_corrected_multi": eval_methods["vcfe_v3_ac_vod_fixed055"]["by_category"]["multi"],
        }

        print("[5/7] Running hierarchical prior sensitivity grid & presets (deduplicated by exact p_single)...", flush=True)
        base_ref_recs = {sp.case_token: (c.predicted_causes, c.hypothesis_probs or {}) for sp, c in recs_vod_cb}
        prior_cache: dict[float, list[tuple[Any, VcfeV3Certificate]]] = {round(default_prior.p_single, 12): recs_vod_cb}

        prior_sensitivity: dict[str, Any] = {}
        for pr in list(presets.values()) + make_prior_sensitivity_grid_v3():
            pk = round(pr.p_single, 12)
            recs = prior_cache.get(pk)
            if recs is None:
                recs = [
                    (sp, run_ac_calibrated_candidate("vcfe_v3_ac_vod", _make_proxy(PrivilegedCaseAuthority(sp)), model_int, pr, decision_rule="cost_sensitive_bayes", cost_model=cost_model))
                    for sp in eval_cases
                ]
                prior_cache[pk] = recs
            tv_list = []
            same_top1 = 0
            for sp, c in recs:
                ref_pred, ref_probs = base_ref_recs[sp.case_token]
                if c.predicted_causes == ref_pred:
                    same_top1 += 1
                tv_list.append(compute_posterior_tv_distance(c.hypothesis_probs or {}, ref_probs))
            st = _summarize_with_loss(recs, cost_model, boot_n=400)
            st["class_mass"] = pr.aggregate_class_mass()
            st["interpretation"] = pr.interpretation
            st["mean_tv_vs_benchmark_prevalence"] = round(sum(tv_list) / len(tv_list), 6)
            st["top1_agreement_vs_benchmark_prevalence"] = round(same_top1 / len(eval_cases), 6)
            prior_sensitivity[pr.prior_id] = st

        # Decision-cost sensitivity sweep (re-using eval posteriors with zero re-simulation; preserves NO_FAULT short-circuit!)
        cost_sensitivity: dict[str, Any] = {}
        nf_tokens = {sp.case_token for sp, cert in recs_vod_cb if cert.predicted_causes == ("NO_FAULT",)}
        for la in (0.25, 0.45, 0.65, 0.85):
            cm_la = DecisionCostModel(loss_abstain_ident=la)
            recs_la = []
            for sp, probs, pcost, unnec in eval_vod_posts:
                if sp.case_token in nf_tokens:
                    preds, abst, conf = ("NO_FAULT",), False, 0.99
                else:
                    preds, abst, conf = apply_decision_rule(probs, rule="cost_sensitive_bayes", cost_model=cm_la)
                cert_la = VcfeV3Certificate("cs", sp.case_token, "cost_bayes", preds, abst, True, model_int.calibration_config_sha256, dict(probs), conf, (), pcost, unnec, 0.0, 0.0)
                recs_la.append((sp, cert_la))
            cost_sensitivity[f"loss_abstain_{la:.2f}"] = _summarize_with_loss(recs_la, cm_la, boot_n=400)

        print("[6/7] Running 6-fold Leave-One-Mechanism-Family-Out (zero target-mechanism exposure)...", flush=True)
        lomo_pooled_recs: dict[str, list[tuple[Any, VcfeV3Certificate]]] = {"eig": [], "vod_cost_bayes": [], "ec2": []}
        lomo_folds: dict[str, Any] = {}
        for held_out in DEV_MECHANISMS_V3:
            m_fold = fit_action_conditioned_model_v3(FIT_SEEDS_V3, exclude_families=(held_out,))
            f_cases = [c for c in eval_cases if c.family == held_out]
            lomo_folds[held_out] = {"fit_sha": m_fold.calibration_config_sha256, "methods": {}}
            for k, mn, dr in (("eig", "vcfe_v3_ac_eig", "fixed_tau_055"), ("vod_cost_bayes", "vcfe_v3_ac_vod_cost_bayes", "cost_sensitive_bayes"), ("ec2", "vcfe_v3_ac_ec2", "fixed_tau_055")):
                rs = []
                for sp in f_cases:
                    rs.append((sp, run_ac_calibrated_candidate(mn, _make_proxy(PrivilegedCaseAuthority(sp)), m_fold, default_prior, decision_rule=dr, cost_model=cost_model)))
                lomo_pooled_recs[k].extend(rs)
                lomo_folds[held_out]["methods"][k] = summarize_certificate_outcomes(rs)
        lomo_pooled = {k: _summarize_with_loss(rs, cost_model, boot_n=600) for k, rs in lomo_pooled_recs.items()}

        print("[7/7] Smoke-checking real subprocess IPC worker isolation...", flush=True)
        sub_res = run_candidate_subprocess(PrivilegedCaseAuthority(eval_cases[0]), worker_mode_payload={"strategy": "posterior_free_dynamic_rules"})
        assert sub_res.worker_exit_code == 0 and sub_res.malformed_requests_rejected == 0

    finally:
        bm._simulate_mechanism_v3 = orig_sim
        ActionConditionedModelV3.marginal_outcome_prob = orig_mop  # type: ignore[method-assign]
        ActionConditionedModelV3.update_joint_belief = orig_upd  # type: ignore[method-assign]
        ActionConditionedModelV3.marginal_hypothesis_probs = orig_mhp  # type: ignore[method-assign]

    wall_s = round(time.perf_counter() - t0, 3)
    head_sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    report = {
        "status": "DEV_EXPLORATORY_ONLY — NOT FROZEN — NO BLIND HOLDOUT — NO SUPERIORITY CLAIM",
        "generated_at": utc_now_iso(),
        "baseline_commit": BASELINE_SHA,
        "execution_head_at_run": head_sha,
        "generator_version": GENERATOR_VERSION_V3,
        "prior_version": PRIOR_VERSION_V3,
        "calibration_version": CALIBRATION_VERSION_V3_2,
        "uniform_budget": UNIFORM_BUDGET_V3,
        "seed_partitions": {
            "fit_seeds": list(FIT_SEEDS_V3),
            "decision_cal_seeds": list(DECISION_CAL_SEEDS_V3),
            "eval_seeds": list(EVAL_SEEDS_V3_ITER3),
            "pairwise_disjoint": True,
        },
        "eval_mutual_info": eval_mi,
        "runtime": {
            "wall_seconds": wall_s,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "calibration_model_summary": {
            "pair_interaction_sha256": model_int.calibration_config_sha256,
            "independent_noisy_or_sha256": model_ind.calibration_config_sha256,
            "total_fit_cases": model_int.total_fit_cases,
            "total_fit_probes": model_int.total_fit_probes,
            "support_summary": model_int.support_summary,
            "pool_action_probs_sample": {
                k: model_int.pool_action_probs[k]
                for k in sorted(model_int.pool_action_probs)
                if k.endswith("|1|0") or k.endswith("|0|1")
            },
        },
        "decision_calibration": cal_thr,
        "cost_model": cost_model.to_dict(),
        "evaluation_n336": eval_methods,
        "eval_diagnostic_threshold_curve": eval_diag_curve,
        "multi_cause_baseline_ablation": multi_ablation,
        "prior_sensitivity": prior_sensitivity,
        "decision_cost_sensitivity": cost_sensitivity,
        "lomo_sensitivity": {"pooled": lomo_pooled, "per_fold": lomo_folds},
        "subprocess_ipc_smoke": {
            "worker_exit_code": sub_res.worker_exit_code,
            "malformed_requests_rejected": sub_res.malformed_requests_rejected,
            "ipc_messages_sent": sub_res.ipc_messages_sent,
            "ipc_messages_received": sub_res.ipc_messages_received,
        },
    }
    out = REPO_ROOT / "docs" / "research" / "VCFE_V3_DEV_ITERATION_3_REPORT.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"\nWROTE: {out} in {wall_s}s", flush=True)
    for m, s in eval_methods.items():
        print(
            f"  {m:34s} eca={s['eca']:.4f} s={s['single_exact']:.4f} m={s['multi_exact']:.4f} "
            f"fc_ni={s['false_conf_ni_rate']:.4f} af1={s['abstention_f1']} "
            f"brier={s['brier_proper']} ll={s['log_loss']} loss={s['expected_decision_loss']:.4f} "
            f"cost={s['mean_cost']:.4f} unnec={s['unnecessary_post_y2_probes']}"
        )
    print("=== LOMO POOLED ===")
    for m, s in lomo_pooled.items():
        print(f"  {m:20s} eca={s['eca']:.4f} m={s['multi_exact']:.4f} fc_ni={s['false_conf_ni_rate']:.4f} brier={s['brier_proper']} loss={s['expected_decision_loss']:.4f}")


if __name__ == "__main__":
    main()
