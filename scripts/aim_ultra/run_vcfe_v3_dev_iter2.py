"""Reproducible VCFE v3 Dev Iteration #2 runner (DEV_EXPLORATORY_ONLY — NO holdout!)."""

from __future__ import annotations

import json
import pathlib
import platform
import subprocess
import sys
import time
from typing import Any

import numpy as np

from amde.aim_ultra.contracts import sha256_canonical, utc_now_iso
from amde.aim_ultra.vcfe_v3 import (
    CALIBRATION_SEEDS_V3,
    CALIBRATION_VERSION_V3,
    DEV_MECHANISMS_V3,
    EVALUATION_SEEDS_V3,
    GENERATOR_VERSION_V3,
    UNIFORM_BUDGET_V3,
    build_vcfe_suite_v3,
    compute_blocked_set_mutual_info,
    evaluate_vcfe_v3_dev,
    evaluate_vcfe_v3_lomo,
    fit_calibrated_model_v3,
    validate_suite_v3_dev,
    verify_twin_observational_equivalence,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
BASELINE_SHA = "eeda039140c222030b77bc8c1f5f169db0e443a2"

METHODS_TO_EVAL: tuple[str, ...] = (
    "posterior_free_static_rules",
    "posterior_free_dynamic_rules",
    "dynamic_rule_probes",
    "vcfe_v2_gde_eig_frozen",
    "vcfe_v3_vod_lookahead",
    "vcfe_v3_ec2",
    "vcfe_v3_eig_calibrated",
    "vcfe_v3_vod_calibrated",
    "vcfe_v3_ec2_calibrated",
    "vcfe_v3_vod_calibrated_no_abstain",
    "vcfe_v3_vod_calibrated_no_immediate_stop",
    "oracle_upper_bound",
)

LOMO_METHODS: tuple[str, ...] = (
    "vcfe_v3_eig_calibrated",
    "vcfe_v3_vod_calibrated",
    "vcfe_v3_ec2_calibrated",
)


def main() -> None:
    t0 = time.perf_counter()
    print("[1/5] Fitting frozen CalibratedModelV3 on CALIBRATION_SEEDS_V3...", flush=True)
    cal_model = fit_calibrated_model_v3(
        CALIBRATION_SEEDS_V3,
        laplace_alpha=1.0,
        pair_parsimony=0.55,
        disallowed_eval_seeds=EVALUATION_SEEDS_V3,
    )
    print(
        f"      frozen calibration_config_sha256={cal_model.calibration_config_sha256} "
        f"(base_n={cal_model.total_baseline_samples}, probe_n={cal_model.total_probe_samples})",
        flush=True,
    )

    print("[2/5] Building disjoint EVALUATION_SEEDS_V3 suite & checking MI=0...", flush=True)
    eval_cases = []
    suite_digests: dict[str, Any] = {}
    for s in EVALUATION_SEEDS_V3:
        cs = build_vcfe_suite_v3(split="dev", seed=s)
        meta = validate_suite_v3_dev(cs)
        suite_digests[str(s)] = {
            "digest": meta["digest"],
            "n_cases": meta["n_cases"],
            "by_category": meta["by_category"],
            "mutual_info": meta["mutual_info"],
        }
        eval_cases.extend(cs)
    pooled_mi = compute_blocked_set_mutual_info(eval_cases)
    assert pooled_mi["mi_blocked_set_is_ni"] == 0.0
    assert pooled_mi["mi_len_allowed_is_ni"] == 0.0

    print("[3/5] Checking exhaustive twin observational equivalence (seed=3001, all 12 NI cases)...", flush=True)
    ni_seed0 = [c for c in build_vcfe_suite_v3(split="dev", seed=EVALUATION_SEEDS_V3[0]) if c.category == "non_identifiable"]
    equiv_checks = [verify_twin_observational_equivalence(c, max_depth=UNIFORM_BUDGET_V3) for c in ni_seed0]
    assert all(r["equivalent"] and r["exhaustive"] for r in equiv_checks)

    print(f"[4/5] Evaluating {len(METHODS_TO_EVAL)} methods across {len(eval_cases)} eval cases (B={UNIFORM_BUDGET_V3})...", flush=True)
    eval_res = evaluate_vcfe_v3_dev(
        eval_cases,
        METHODS_TO_EVAL,
        calibrated_model=cal_model,
        bootstrap_resamples=2000,
        tau_high=0.55,
        include_breakdowns=True,
    )

    print("[5/5] Running Leave-One-Mechanism-Family-Out (6 folds)...", flush=True)
    lomo_res = evaluate_vcfe_v3_lomo(
        CALIBRATION_SEEDS_V3,
        eval_cases,
        LOMO_METHODS,
        laplace_alpha=1.0,
    )

    wall_s = round(time.perf_counter() - t0, 3)
    head_sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    report = {
        "status": "DEV_EXPLORATORY_ONLY",
        "warning": "NOT FROZEN, NOT BLIND HOLDOUT EVIDENCE, NO SUPERIORITY CLAIM PERMITTED",
        "generated_at": utc_now_iso(),
        "baseline_commit": BASELINE_SHA,
        "execution_head_at_run": head_sha,
        "generator_version": GENERATOR_VERSION_V3,
        "calibration_version": CALIBRATION_VERSION_V3,
        "uniform_budget": UNIFORM_BUDGET_V3,
        "calibration_seeds": list(CALIBRATION_SEEDS_V3),
        "evaluation_seeds": list(EVALUATION_SEEDS_V3),
        "config_digest": sha256_canonical(
            {
                "generator_version": GENERATOR_VERSION_V3,
                "calibration_version": CALIBRATION_VERSION_V3,
                "calibration_seeds": list(CALIBRATION_SEEDS_V3),
                "evaluation_seeds": list(EVALUATION_SEEDS_V3),
                "laplace_alpha": 1.0,
                "pair_parsimony": 0.55,
                "tau_abstain": 0.55,
                "lam_cost": 0.03,
                "methods": list(METHODS_TO_EVAL),
                "calibration_config_sha256": cal_model.calibration_config_sha256,
            }
        ),
        "runtime": {
            "wall_seconds": wall_s,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "processor": platform.processor(),
        },
        "suite_digests": suite_digests,
        "pooled_mutual_info": pooled_mi,
        "twin_equivalence_audit": {
            "seed": EVALUATION_SEEDS_V3[0],
            "ni_cases_checked": len(equiv_checks),
            "all_equivalent": all(r["equivalent"] for r in equiv_checks),
            "all_exhaustive": all(r["exhaustive"] for r in equiv_checks),
            "sequences_per_case": equiv_checks[0]["sequences_checked"],
            "total_sequences_checked": sum(r["sequences_checked"] for r in equiv_checks),
            "public_fields_checked": equiv_checks[0]["public_fields_checked"],
        },
        "calibration_summary": {
            "calibration_config_sha256": cal_model.calibration_config_sha256,
            "included_mechanisms": list(cal_model.included_mechanisms),
            "excluded_mechanisms": list(cal_model.excluded_mechanisms),
            "laplace_alpha": cal_model.laplace_alpha,
            "pair_parsimony": cal_model.pair_parsimony,
            "total_baseline_samples": cal_model.total_baseline_samples,
            "total_probe_samples": cal_model.total_probe_samples,
            "probe_likelihood_2bit": cal_model.probe_likelihood_2bit,
            "probe_counts": cal_model.probe_counts,
            "probe_std_errors": cal_model.probe_std_errors,
            "clean_feat_leak": cal_model.clean_feat_leak,
        },
        "evaluation": eval_res,
        "lomo_sensitivity": lomo_res,
    }

    out_path = REPO_ROOT / "docs" / "research" / "VCFE_V3_DEV_ITERATION_2_REPORT.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"\nWROTE: {out_path} in {wall_s}s", flush=True)
    print("\n=== MAIN DISJOINT EVALUATION SUMMARY (n=252, 6 mechanisms x 3 seeds) ===")
    for m, s in eval_res["methods"].items():
        print(
            f"  {m:39s} eca={s['eca']:.4f} single={s['single_exact']:.4f} multi={s['multi_exact']:.4f} "
            f"fc_ni={s['false_conf_ni_rate']:.4f} ({s['non_abstaining_ni_count']}/{s['non_identifiable_case_count']}) "
            f"fc_all={s['false_conf_overall_rate']:.4f} abst_f1={s['abstention_f1']} "
            f"brier={s['brier_proper']} ll={s['log_loss']} ece={s['ece_top1']} "
            f"cost={s['mean_cost']:.4f} unnec={s['unnecessary_post_y2_probes']}"
        )
    print("\n=== LOMO POOLED SUMMARY (6 folds, zero target-mechanism leakage) ===")
    for m, s in lomo_res["pooled_methods"].items():
        print(
            f"  {m:30s} eca={s['eca']:.4f} multi={s['multi_exact']:.4f} "
            f"fc_ni={s['false_conf_ni_rate']:.4f} abst_f1={s['abstention_f1']} "
            f"brier={s['brier_proper']} ll={s['log_loss']} cost={s['mean_cost']:.4f} unnec={s['unnecessary_post_y2_probes']}"
        )


if __name__ == "__main__":
    main()
