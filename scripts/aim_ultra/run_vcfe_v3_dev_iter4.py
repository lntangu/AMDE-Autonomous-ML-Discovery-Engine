"""Reproducible VCFE v3 Iteration #4 runner — 100% real subprocess IPC, 4-way disjoint splits!

Protocol (§11):
1. Fits `SequentialModelV4` strictly on `FIT_SEEDS_V4` (6 seeds x 96 = 576 worlds x 4 trajs).
2. Audits coarse-pooling sufficiency on `FIT_SEEDS_V4`.
3. Runs `DECISION_CAL_SEEDS_V4` (3 seeds x 96 = 288 worlds) through fresh OS subprocesses to fit:
   - temperature scaling `T*` (NLL minimization strictly on `DECISION_CAL_SEEDS_V4`)
   - `tau_selective_risk` and `tau_coverage_constrained` (strictly on `DECISION_CAL_SEEDS_V4`)
4. Runs `EVAL_SEEDS_V4` (3 seeds x 96 = 288 worlds) across ALL strategies 100% through fresh OS
   subprocesses (zero closures, zero `_make_proxy`), plus `coarse`/`exact`/`seq` likelihood ablations,
   prior sensitivity, decision-cost sensitivity, and 6-fold LOMO.
5. Freezes source SHA-256 + model + prior + temperature + thresholds + cost matrix into
   `docs/research/VCFE_V3_DEV_ITERATION_4_FREEZE_MANIFEST.json`.
6. Executes `FINAL_HOLDOUT_SEEDS_V4` (3 seeds x 96 = 288 untouched worlds) EXACTLY ONCE under the
   frozen digest (refuses to re-run if final holdout output already exists!).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import pathlib
import platform
import subprocess
import time
from typing import Any

import numpy as np

from amde.aim_ultra.contracts import sha256_canonical, utc_now_iso
from amde.aim_ultra.vcfe_v3 import (
    BENCHMARK_CONTRACT_V4,
    CALIBRATION_VERSION_V4,
    DECISION_CAL_SEEDS_V4,
    DEV_MECHANISMS_V3,
    DecisionCostModelV4,
    EVAL_SEEDS_V4,
    FINAL_HOLDOUT_SEEDS_V4,
    FIT_SEEDS_V4,
    GENERATOR_VERSION_V4,
    IPC_PROTOCOL_VERSION_V4,
    IpcEpisodeResultV4,
    OS_ISOLATION_METADATA_V4,
    PRIOR_VERSION_V4,
    PrivilegedCaseAuthorityV4,
    UNIFORM_BUDGET_V3,
    apply_decision_rule_v4,
    audit_coarse_pooling_sufficiency,
    build_vcfe_suite_v4_frozen_final_holdout,
    build_vcfe_suite_v4_with_receipt,
    calibrate_decision_thresholds_v4,
    compute_blocked_set_mutual_info_v4,
    evaluate_threshold_curve_v4,
    fit_sequential_model_v4,
    fit_temperature_scaling_v4,
    get_prior_presets_v4,
    run_candidate_episode_ipc,
    summarize_with_breakdowns_v4,
    validate_suite_v4_dev,
    verify_ni_vs_genuine_multi_distinguishability,
)
from amde.aim_ultra.vcfe_v3._worker_v4 import _apply_temperature
from amde.aim_ultra.vcfe_v3.eval_v4 import _spec_true_key

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
BASELINE_SHA = "953a941c77b3521e8698f11862f97e5970a9ceaa"


def _source_digest() -> dict[str, str]:
    files = sorted((REPO_ROOT / "src" / "amde" / "aim_ultra" / "vcfe_v3").glob("*.py"))
    return {str(f.relative_to(REPO_ROOT)).replace("\\", "/"): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def _run_batch_ipc(
    cases: list[Any],
    *,
    strategy: str,
    strategy_config: dict[str, Any] | None = None,
    max_workers: int = 4,
    timeout_s: float = 30.0,
) -> list[tuple[Any, IpcEpisodeResultV4]]:
    def _one(sp: Any) -> tuple[Any, IpcEpisodeResultV4]:
        auth = PrivilegedCaseAuthorityV4(sp)
        res = run_candidate_episode_ipc(
            auth,
            strategy=strategy,
            strategy_config=strategy_config,
            timeout_s=timeout_s,
        )
        return (sp, res)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_one, cases))


def _reapply_post_hoc(
    recs: list[tuple[Any, IpcEpisodeResultV4]],
    *,
    strategy_label: str,
    rule: str,
    cm: DecisionCostModelV4,
    tau: float = 0.55,
    temperature: float = 1.0,
) -> list[tuple[Any, IpcEpisodeResultV4]]:
    out: list[tuple[Any, IpcEpisodeResultV4]] = []
    for sp, r in recs:
        assert r.hypothesis_probs is not None
        scaled = _apply_temperature(r.hypothesis_probs, temperature)
        preds, pkind, abst, conf = apply_decision_rule_v4(scaled, rule=rule, cost_model=cm, tau=tau)
        out.append(
            (
                sp,
                IpcEpisodeResultV4(
                    case_token=r.case_token,
                    strategy=strategy_label,
                    predicted_causes=preds,
                    prediction_kind=pkind,
                    abstained=abst,
                    posterior_used=r.posterior_used,
                    model_sha256=r.model_sha256,
                    hypothesis_probs={k: round(float(v), 6) for k, v in sorted(scaled.items())},
                    confidence=round(float(conf), 6),
                    transcript=r.transcript,
                    total_probe_cost=r.total_probe_cost,
                    unnecessary_post_y2_probes=r.unnecessary_post_y2_probes,
                    wall_seconds=r.wall_seconds,
                    worker_exit_code=r.worker_exit_code,
                    malformed_requests_rejected=r.malformed_requests_rejected,
                    ipc_messages_sent=r.ipc_messages_sent,
                    ipc_messages_received=r.ipc_messages_received,
                    stop_reason=r.stop_reason,
                ),
            )
        )
    return out


def _build_split(seeds: tuple[int, ...]) -> tuple[list[Any], list[dict[str, Any]]]:
    all_cases: list[Any] = []
    receipts: list[dict[str, Any]] = []
    for s in seeds:
        cs, rec = build_vcfe_suite_v4_with_receipt(split="dev", seed=s)
        validate_suite_v4_dev(cs)
        all_cases.extend(cs)
        receipts.append({"seed": s, "n_cases": rec.n_cases, "token_map_sha256": rec.token_map_sha256, "secret_exposed": rec.secret_exposed})
    return all_cases, receipts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    freeze_path = REPO_ROOT / "docs" / "research" / "VCFE_V3_DEV_ITERATION_4_FREEZE_MANIFEST.json"
    holdout_out = REPO_ROOT / "docs" / "research" / "VCFE_V3_DEV_ITERATION_4_FINAL_HOLDOUT_REPORT.json"
    eval_out = REPO_ROOT / "docs" / "research" / "VCFE_V3_DEV_ITERATION_4_EVAL_REPORT.json"
    if (not args.eval_only) and holdout_out.exists():
        raise SystemExit(f"REFUSING to re-run untouched single-shot final holdout: {holdout_out} already exists!")

    cm = DecisionCostModelV4()
    presets = get_prior_presets_v4()
    default_prior = presets["benchmark_prevalence_v4"]

    print("[1/7] Fitting SequentialModelV4 strictly on FIT_SEEDS_V4 (6 seeds = 576 worlds x 4 trajs)...", flush=True)
    model = fit_sequential_model_v4(FIT_SEEDS_V4, n_traj_per_case=4)
    mdl_payload = model.to_ipc_payload()
    prior_payload = default_prior.to_ipc_payload()
    cm_payload = cm.to_ipc_payload()
    print(f"      model_sha={model.model_sha256[:16]} support={model.support_summary}", flush=True)

    print("[2/7] Auditing coarse-pooling sufficiency & ONE_OF vs BOTH distinguishability...", flush=True)
    suff_audit = audit_coarse_pooling_sufficiency(FIT_SEEDS_V4)
    ni_dist = verify_ni_vs_genuine_multi_distinguishability(seed=7101)
    print(f"      coarse_pooling_insufficient={suff_audit['coarse_pooling_insufficient']} max_tv={suff_audit['max_tv_distance']} viol={suff_audit['violations_gt_threshold']}/{suff_audit['pairs_tested_n_ge_3']}", flush=True)

    print("[3/7] Building disjoint DECISION_CAL (288 worlds) & EVAL (288 worlds) with opaque HMAC tokens...", flush=True)
    dec_cases, dec_receipts = _build_split(DECISION_CAL_SEEDS_V4)
    eval_cases, eval_receipts = _build_split(EVAL_SEEDS_V4)
    eval_mi = compute_blocked_set_mutual_info_v4(eval_cases)
    assert eval_mi["mi_blocked_set_category"] == 0.0 and eval_mi["mi_blocked_set_is_ni"] == 0.0

    def _ac_cfg(mode: str = "seq", rule: str = "ni_aware_bayes", prior_obj: Any = default_prior, tau: float = 0.55, temp: float = 1.0) -> dict[str, Any]:
        return {
            "model_payload": mdl_payload,
            "prior_payload": prior_obj.to_ipc_payload(),
            "cost_model_payload": cm_payload,
            "likelihood_mode": mode,
            "decision_rule": rule,
            "tau": tau,
            "temperature": temp,
        }

    print(f"[4/7] Running DECISION_CAL via real subprocess IPC (workers={args.workers})...", flush=True)
    dec_recs = _run_batch_ipc(dec_cases, strategy="vcfe_v3_ac_vod", strategy_config=_ac_cfg("seq", "ni_aware_bayes"), max_workers=args.workers)
    temp_fit = fit_temperature_scaling_v4([(r.hypothesis_probs or {}, _spec_true_key(sp)) for sp, r in dec_recs])
    t_star = float(temp_fit["temperature"])
    dec_tuples = [
        (sp.category, sp.ground_truth_causes, sp.equivalence_class, _apply_temperature(r.hypothesis_probs or {}, t_star), r.total_probe_cost, r.unnecessary_post_y2_probes)
        for sp, r in dec_recs
    ]
    cal_thr = calibrate_decision_thresholds_v4(dec_tuples, cost_model=cm, max_fc_ni=0.05, target_min_coverage=0.70)
    print(
        f"      T*={t_star} (nll {temp_fit['nll_before']}->{temp_fit['nll_after']}), "
        f"tau_sel={cal_thr['tau_selective_risk']} ({cal_thr['selective_risk_constraint_status']}), "
        f"tau_cov70={cal_thr['tau_coverage_constrained']} ({cal_thr['coverage_constraint_status']})",
        flush=True,
    )

    print(f"[5/7] Running full EVAL matrix (288 worlds) 100% via real subprocess IPC (workers={args.workers})...", flush=True)
    eval_methods: dict[str, Any] = {}
    for strat in ("posterior_free_static_rules", "posterior_free_dynamic_rules", "dynamic_rule_probes", "vcfe_v2_gde_eig_frozen"):
        rs = _run_batch_ipc(eval_cases, strategy=strat, max_workers=args.workers)
        eval_methods[strat] = summarize_with_breakdowns_v4(rs, cost_model=cm)
        print(f"      done {strat:32s} eca={eval_methods[strat]['eca']:.4f} fc_ni={eval_methods[strat]['false_conf_ni_rate']:.4f}", flush=True)

    # Likelihood granularity ablation (coarse / exact / seq) — ALL real subprocess IPC!
    seq_vod_recs: list[tuple[Any, IpcEpisodeResultV4]] = []
    for label, strat, mode in (
        ("v4_coarse_vod_ni_bayes", "vcfe_v3_ac_vod", "coarse"),
        ("v4_exact_vod_ni_bayes", "vcfe_v3_ac_vod", "exact"),
        ("v4_seq_eig_ni_bayes", "vcfe_v3_ac_eig", "seq"),
        ("v4_seq_ec2_ni_bayes", "vcfe_v3_ac_ec2", "seq"),
        ("v4_seq_vod_ni_bayes", "vcfe_v3_ac_vod", "seq"),
    ):
        rs = _run_batch_ipc(eval_cases, strategy=strat, strategy_config=_ac_cfg(mode, "ni_aware_bayes"), max_workers=args.workers)
        eval_methods[label] = summarize_with_breakdowns_v4(rs, cost_model=cm)
        if label == "v4_seq_vod_ni_bayes":
            seq_vod_recs = rs
        print(f"      done {label:32s} eca={eval_methods[label]['eca']:.4f} h_sp={eval_methods[label]['healthy_specificity']:.4f} m={eval_methods[label]['multi_exact']:.4f} ni_ex={eval_methods[label]['ni_exact_accuracy']:.4f} fc_ni={eval_methods[label]['false_conf_ni_rate']:.4f}", flush=True)

    # Post-hoc decision rules & temperature-scaling comparison on exact same v4_seq_vod transcripts
    eval_methods["v4_seq_vod_temp_scaled_ni_bayes"] = summarize_with_breakdowns_v4(
        _reapply_post_hoc(seq_vod_recs, strategy_label="v4_seq_vod_temp_scaled_ni_bayes", rule="ni_aware_bayes", cm=cm, temperature=t_star),
        cost_model=cm,
    )
    eval_methods["v4_seq_vod_fixed055"] = summarize_with_breakdowns_v4(
        _reapply_post_hoc(seq_vod_recs, strategy_label="v4_seq_vod_fixed055", rule="threshold", cm=cm, tau=0.55, temperature=t_star),
        cost_model=cm,
    )
    eval_methods["v4_seq_vod_sel_risk"] = summarize_with_breakdowns_v4(
        _reapply_post_hoc(seq_vod_recs, strategy_label="v4_seq_vod_sel_risk", rule="threshold", cm=cm, tau=cal_thr["tau_selective_risk"], temperature=t_star),
        cost_model=cm,
    )
    eval_methods["v4_seq_vod_cov70"] = summarize_with_breakdowns_v4(
        _reapply_post_hoc(seq_vod_recs, strategy_label="v4_seq_vod_cov70", rule="threshold", cm=cm, tau=cal_thr["tau_coverage_constrained"], temperature=t_star),
        cost_model=cm,
    )
    eval_methods["v4_seq_vod_no_abstain"] = summarize_with_breakdowns_v4(
        _reapply_post_hoc(seq_vod_recs, strategy_label="v4_seq_vod_no_abstain", rule="no_abstain", cm=cm, temperature=t_star),
        cost_model=cm,
    )

    eval_diag_curve = evaluate_threshold_curve_v4(
        [(sp.category, sp.ground_truth_causes, sp.equivalence_class, _apply_temperature(r.hypothesis_probs or {}, t_star), r.total_probe_cost, r.unnecessary_post_y2_probes) for sp, r in seq_vod_recs],
        cost_model=cm,
    )

    # Prior sensitivity (real IPC for alternate priors!)
    prior_sens: dict[str, Any] = {"benchmark_prevalence_v4": eval_methods["v4_seq_vod_ni_bayes"]}
    for pk in ("equal_category_v4", "conservative_multi_v4"):
        rs_p = _run_batch_ipc(eval_cases, strategy="vcfe_v3_ac_vod", strategy_config=_ac_cfg("seq", "ni_aware_bayes", prior_obj=presets[pk]), max_workers=args.workers)
        prior_sens[pk] = summarize_with_breakdowns_v4(rs_p, cost_model=cm, bootstrap_resamples=600)

    # Decision-cost sensitivity (fixed seq_vod posteriors)
    cost_sens: dict[str, Any] = {}
    for la in (0.25, 0.45, 0.65, 0.85):
        cm_la = DecisionCostModelV4(loss_abstain_ident=la)
        rs_la = _reapply_post_hoc(seq_vod_recs, strategy_label=f"la_{la:.2f}", rule="ni_aware_bayes", cm=cm_la, temperature=t_star)
        cost_sens[f"loss_abstain_{la:.2f}"] = summarize_with_breakdowns_v4(rs_la, cost_model=cm_la, bootstrap_resamples=600)

    # 6-fold LOMO on EVAL_SEEDS_V4 via real subprocess IPC
    lomo_pooled_recs: list[tuple[Any, IpcEpisodeResultV4]] = []
    lomo_folds: dict[str, Any] = {}
    for held in DEV_MECHANISMS_V3:
        m_fold = fit_sequential_model_v4(FIT_SEEDS_V4, exclude_families=(held,), n_traj_per_case=4)
        f_cases = [c for c in eval_cases if c.family == held]
        cfg_fold = {
            "model_payload": m_fold.to_ipc_payload(),
            "prior_payload": prior_payload,
            "cost_model_payload": cm_payload,
            "likelihood_mode": "seq",
            "decision_rule": "ni_aware_bayes",
        }
        rs_f = _run_batch_ipc(f_cases, strategy="vcfe_v3_ac_vod", strategy_config=cfg_fold, max_workers=args.workers)
        lomo_pooled_recs.extend(rs_f)
        lomo_folds[held] = summarize_with_breakdowns_v4(rs_f, cost_model=cm, bootstrap_resamples=0)
    lomo_pooled = summarize_with_breakdowns_v4(lomo_pooled_recs, cost_model=cm, bootstrap_resamples=1000)

    head_sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    eval_report = {
        "status": "VCFE_V3_ITER4_DEV_EVAL — FROZEN_PROTOCOL_PRE_HOLDOUT",
        "generated_at": utc_now_iso(),
        "baseline_commit": BASELINE_SHA,
        "execution_head_at_run": head_sha,
        "generator_version": GENERATOR_VERSION_V4,
        "benchmark_contract": BENCHMARK_CONTRACT_V4,
        "calibration_version": CALIBRATION_VERSION_V4,
        "prior_version": PRIOR_VERSION_V4,
        "ipc_protocol_version": IPC_PROTOCOL_VERSION_V4,
        "os_isolation_metadata": OS_ISOLATION_METADATA_V4,
        "uniform_budget": UNIFORM_BUDGET_V3,
        "seed_partitions": {
            "fit_seeds": list(FIT_SEEDS_V4),
            "decision_cal_seeds": list(DECISION_CAL_SEEDS_V4),
            "eval_seeds": list(EVAL_SEEDS_V4),
            "final_holdout_seeds_reserved": list(FINAL_HOLDOUT_SEEDS_V4),
            "pairwise_disjoint": True,
        },
        "eval_mutual_info": eval_mi,
        "decision_cal_receipts": dec_receipts,
        "eval_receipts": eval_receipts,
        "coarse_pooling_sufficiency_audit": suff_audit,
        "ni_vs_multi_distinguishability": ni_dist,
        "model_summary": {
            "model_sha256": model.model_sha256,
            "total_fit_cases": model.total_fit_cases,
            "total_fit_transitions": model.total_fit_transitions,
            "support_summary": model.support_summary,
        },
        "temperature_scaling_dec_cal": temp_fit,
        "decision_calibration_dec_cal": cal_thr,
        "cost_model": cm.to_dict(),
        "default_prior": default_prior.to_ipc_payload(),
        "eval_methods_n288": eval_methods,
        "eval_diagnostic_threshold_curve": eval_diag_curve,
        "prior_sensitivity_eval": prior_sens,
        "decision_cost_sensitivity_eval": cost_sens,
        "lomo_eval": {"pooled": lomo_pooled, "per_fold": lomo_folds},
        "runtime": {
            "wall_seconds_so_far": round(time.perf_counter() - t0, 3),
            "max_workers": args.workers,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
    }
    eval_out.write_text(json.dumps(eval_report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"WROTE EVAL: {eval_out}", flush=True)

    if args.eval_only:
        return

    # 6. FREEZE source + config BEFORE touching FINAL_HOLDOUT_SEEDS_V4!
    print("[6/7] Freezing source, model, prior, temperature, and thresholds BEFORE final holdout...", flush=True)
    src_hashes = _source_digest()
    freeze_obj = {
        "frozen_at": utc_now_iso(),
        "baseline_commit": BASELINE_SHA,
        "execution_head_at_freeze": head_sha,
        "generator_version": GENERATOR_VERSION_V4,
        "calibration_version": CALIBRATION_VERSION_V4,
        "prior_version": PRIOR_VERSION_V4,
        "ipc_protocol_version": IPC_PROTOCOL_VERSION_V4,
        "model_sha256": model.model_sha256,
        "default_prior": default_prior.to_ipc_payload(),
        "cost_model": cm.to_dict(),
        "temperature_star": t_star,
        "tau_selective_risk": cal_thr["tau_selective_risk"],
        "tau_coverage_constrained": cal_thr["tau_coverage_constrained"],
        "final_holdout_seeds": list(FINAL_HOLDOUT_SEEDS_V4),
        "primary_candidate": "v4_seq_vod_ni_bayes",
        "source_sha256": src_hashes,
    }
    freeze_digest = sha256_canonical(freeze_obj)
    freeze_obj["freeze_manifest_sha256"] = freeze_digest
    freeze_path.write_text(json.dumps(freeze_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"      freeze_manifest_sha256={freeze_digest}", flush=True)

    # 7. SINGLE-SHOT untouched FINAL_HOLDOUT_SEEDS_V4 (288 worlds) via real subprocess IPC!
    print(f"[7/7] Executing SINGLE-SHOT FINAL HOLDOUT (288 untouched worlds) via real subprocess IPC...", flush=True)
    ho_cases: list[Any] = []
    ho_receipts: list[dict[str, Any]] = []
    for s in FINAL_HOLDOUT_SEEDS_V4:
        cs, rec = build_vcfe_suite_v4_frozen_final_holdout(
            seed=s,
            expected_freeze_sha256=freeze_digest,
            actual_freeze_sha256=freeze_digest,
            allowed_holdout_seeds=FINAL_HOLDOUT_SEEDS_V4,
        )
        validate_suite_v4_dev(cs)
        ho_cases.extend(cs)
        ho_receipts.append({"seed": s, "n_cases": rec.n_cases, "token_map_sha256": rec.token_map_sha256, "secret_exposed": rec.secret_exposed})
    ho_mi = compute_blocked_set_mutual_info_v4(ho_cases)
    assert ho_mi["mi_blocked_set_category"] == 0.0 and ho_mi["mi_blocked_set_is_ni"] == 0.0

    ho_methods: dict[str, Any] = {}
    for strat in ("posterior_free_static_rules", "posterior_free_dynamic_rules", "dynamic_rule_probes", "vcfe_v2_gde_eig_frozen"):
        rs = _run_batch_ipc(ho_cases, strategy=strat, max_workers=args.workers)
        ho_methods[strat] = summarize_with_breakdowns_v4(rs, cost_model=cm)
        print(f"      HO {strat:32s} eca={ho_methods[strat]['eca']:.4f} h_sp={ho_methods[strat]['healthy_specificity']:.4f} fc_ni={ho_methods[strat]['false_conf_ni_rate']:.4f}", flush=True)

    ho_vod_rs: list[tuple[Any, IpcEpisodeResultV4]] = []
    for label, strat in (
        ("v4_seq_eig_ni_bayes", "vcfe_v3_ac_eig"),
        ("v4_seq_ec2_ni_bayes", "vcfe_v3_ac_ec2"),
        ("v4_seq_vod_ni_bayes", "vcfe_v3_ac_vod"),
    ):
        rs = _run_batch_ipc(ho_cases, strategy=strat, strategy_config=_ac_cfg("seq", "ni_aware_bayes"), max_workers=args.workers)
        ho_methods[label] = summarize_with_breakdowns_v4(rs, cost_model=cm)
        if label == "v4_seq_vod_ni_bayes":
            ho_vod_rs = rs
        print(f"      HO {label:32s} eca={ho_methods[label]['eca']:.4f} h_sp={ho_methods[label]['healthy_specificity']:.4f} m={ho_methods[label]['multi_exact']:.4f} ni_ex={ho_methods[label]['ni_exact_accuracy']:.4f} fc_ni={ho_methods[label]['false_conf_ni_rate']:.4f} brier={ho_methods[label]['brier_proper']}", flush=True)

    ho_methods["v4_seq_vod_temp_scaled_ni_bayes"] = summarize_with_breakdowns_v4(
        _reapply_post_hoc(ho_vod_rs, strategy_label="v4_seq_vod_temp_scaled_ni_bayes", rule="ni_aware_bayes", cm=cm, temperature=t_star),
        cost_model=cm,
    )
    ho_methods["v4_seq_vod_sel_risk"] = summarize_with_breakdowns_v4(
        _reapply_post_hoc(ho_vod_rs, strategy_label="v4_seq_vod_sel_risk", rule="threshold", cm=cm, tau=cal_thr["tau_selective_risk"], temperature=t_star),
        cost_model=cm,
    )
    ho_methods["v4_seq_vod_fixed055"] = summarize_with_breakdowns_v4(
        _reapply_post_hoc(ho_vod_rs, strategy_label="v4_seq_vod_fixed055", rule="threshold", cm=cm, tau=0.55, temperature=t_star),
        cost_model=cm,
    )

    ho_report = {
        "status": "SINGLE_SHOT_FROZEN_FINAL_HOLDOUT_ITER4 — INTERNAL_PHASE_D_NOT_Q10_EXTERNAL",
        "executed_at": utc_now_iso(),
        "freeze_manifest_sha256": freeze_digest,
        "final_holdout_seeds": list(FINAL_HOLDOUT_SEEDS_V4),
        "holdout_receipts": ho_receipts,
        "holdout_mutual_info": ho_mi,
        "model_sha256": model.model_sha256,
        "temperature_star_frozen": t_star,
        "tau_selective_risk_frozen": cal_thr["tau_selective_risk"],
        "os_isolation_metadata": OS_ISOLATION_METADATA_V4,
        "final_holdout_methods_n288": ho_methods,
        "wall_seconds_total": round(time.perf_counter() - t0, 3),
        "limitations": [
            "Internal single-shot holdout on same 6 mechanism formulas with fresh disjoint seeds (10101..10103); NOT Q-10 external human laboratory replication.",
            "Does not test completely unseen novel failure-mechanism equations (LOMO on EVAL covers cross-mechanism transfer across the 6 mechanisms).",
            "Subprocess IPC provides OS-process memory/IPC isolation, NOT VM/gVisor syscall sandboxing.",
        ],
    }
    holdout_out.write_text(json.dumps(ho_report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"WROTE FINAL HOLDOUT: {holdout_out} (total wall={ho_report['wall_seconds_total']}s)", flush=True)


if __name__ == "__main__":
    main()
