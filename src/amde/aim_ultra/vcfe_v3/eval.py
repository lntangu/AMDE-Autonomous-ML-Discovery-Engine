"""VCFE v3 Evaluation & Metric Accounting (FIX-002 — explicit denominators, null-safe, cluster CI).

False-confidence definition (explicit):
- `false_conf_count` counts ALL non-abstaining predictions on `non_identifiable` cases
  (regardless of confidence value).
- `false_conf_above_tau_count` separately counts non-abstaining NI predictions with
  `confidence >= tau_high` (default `0.55`).
- `false_conf_overall_rate = false_conf_count / n_cases` (or `None` if `n_cases == 0`).
- `false_conf_ni_rate = non_abstaining_ni_count / non_identifiable_case_count` (or `None`
  if `non_identifiable_case_count == 0` — NEVER `0.0`!).
- Undefined denominators return `None` (`null` in JSON), NEVER `0.0`.
- For posterior-free methods, proper probabilistic scores (`brier_proper`, `log_loss`, `ece_top1`)
  stay `None` (`brier_n = 0`, `log_loss_n = 0`).
"""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

from ..vcfe_v2.engine import hyp_key
from .benchmark import BlindCaseHandleV3, HiddenCaseSpecV3
from .calibration import CalibratedModelV3, fit_calibrated_model_v3
from .engine import VcfeV3Certificate, run_vcfe_v3_method


def _safe_div(num: int | float, den: int | float) -> float | None:
    if den == 0:
        return None
    return round(float(num) / float(den), 6)


def _compute_ece(pairs: Sequence[tuple[float, int]], *, n_bins: int = 10) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        bucket = [(c, y) for c, y in pairs if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if not bucket:
            continue
        mean_c = sum(c for c, _ in bucket) / len(bucket)
        mean_y = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(mean_c - mean_y)
    return round(ece, 6)


def summarize_certificate_outcomes(
    records: Sequence[tuple[HiddenCaseSpecV3, VcfeV3Certificate]],
    *,
    tau_high: float = 0.55,
) -> dict[str, Any]:
    """Compute exact denominator-explicit metrics from `(HiddenCaseSpecV3, VcfeV3Certificate)` pairs."""
    n = len(records)
    single_n = multi_n = ni_n = 0
    exact_ok = single_ok = multi_ok = 0
    abst_tp = abst_pred = non_abst_ni = fc_above_tau = 0
    unnec_total = probe_total = 0
    cost_total = 0.0
    brier_sum = 0.0
    brier_n = 0
    logloss_sum = 0.0
    logloss_n = 0
    cal_pairs: list[tuple[float, int]] = []

    for spec, cert in records:
        unnec_total += cert.unnecessary_post_y2_probes
        probe_total += len(cert.probes)
        cost_total += cert.total_probe_cost
        if cert.abstained:
            abst_pred += 1
        if spec.category == "non_identifiable":
            ni_n += 1
            if cert.abstained:
                exact_ok += 1
                abst_tp += 1
            else:
                non_abst_ni += 1
                if cert.confidence >= tau_high:
                    fc_above_tau += 1
        else:
            gt = tuple(sorted(spec.ground_truth_causes))
            is_correct = (not cert.abstained) and (cert.predicted_causes == gt)
            if is_correct:
                exact_ok += 1
            if spec.category == "single":
                single_n += 1
                if is_correct:
                    single_ok += 1
            elif spec.category == "multi":
                multi_n += 1
                if is_correct:
                    multi_ok += 1
            if cert.hypothesis_probs is not None:
                gt_key = hyp_key(gt)
                brier_sum += sum(
                    ((1.0 if k == gt_key else 0.0) - float(p)) ** 2
                    for k, p in cert.hypothesis_probs.items()
                )
                brier_n += 1
                p_gt = max(1e-6, min(1.0, float(cert.hypothesis_probs.get(gt_key, 0.0))))
                logloss_sum += -math.log(p_gt)
                logloss_n += 1
                cal_pairs.append((float(cert.confidence), 1 if is_correct else 0))

    prec = _safe_div(abst_tp, abst_pred)
    rec = _safe_div(abst_tp, ni_n)
    abst_f1: float | None
    if prec is None or rec is None:
        abst_f1 = None
    elif (prec + rec) == 0.0:
        abst_f1 = 0.0
    else:
        abst_f1 = round(2.0 * prec * rec / (prec + rec), 6)

    return {
        "n_cases": n,
        "single_case_count": single_n,
        "multi_case_count": multi_n,
        "non_identifiable_case_count": ni_n,
        "non_abstaining_ni_count": non_abst_ni,
        "false_conf_count": non_abst_ni,
        "false_conf_definition": "all_non_abstaining_predictions_on_non_identifiable_cases",
        "false_conf_above_tau_count": fc_above_tau,
        "false_conf_tau_high": tau_high,
        "false_conf_overall_rate": _safe_div(non_abst_ni, n),
        "false_conf_ni_rate": _safe_div(non_abst_ni, ni_n),
        "abstention_true_positive_count": abst_tp,
        "abstention_predicted_count": abst_pred,
        "abstention_precision": prec,
        "abstention_recall": rec,
        "abstention_f1": abst_f1,
        "eca": _safe_div(exact_ok, n),
        "single_exact": _safe_div(single_ok, single_n),
        "multi_exact": _safe_div(multi_ok, multi_n),
        "brier_proper": _safe_div(brier_sum, brier_n),
        "brier_n": brier_n,
        "brier_target_definition": (
            "one_hot_ground_truth_over_46_hypotheses_identifiable_cases_only" if brier_n > 0 else None
        ),
        "log_loss": _safe_div(logloss_sum, logloss_n),
        "log_loss_n": logloss_n,
        "ece_top1": _compute_ece(cal_pairs),
        "mean_probes": _safe_div(probe_total, n),
        "mean_cost": _safe_div(cost_total, n),
        "unnecessary_post_y2_probes": unnec_total,
    }


def _family_cluster_bootstrap_ci(
    records: Sequence[tuple[HiddenCaseSpecV3, VcfeV3Certificate]],
    *,
    metric_fn: Any,
    n_resamples: int = 2000,
    seed: int = 17,
) -> dict[str, Any]:
    by_fam: dict[str, list[tuple[HiddenCaseSpecV3, VcfeV3Certificate]]] = {}
    for pair in records:
        by_fam.setdefault(pair[0].family, []).append(pair)
    fams = sorted(by_fam.keys())
    if len(fams) < 2:
        return {"low": None, "high": None, "n_families": len(fams), "n_resamples": 0}
    rng = random.Random(seed)
    vals: list[float] = []
    for _ in range(n_resamples):
        sample: list[tuple[HiddenCaseSpecV3, VcfeV3Certificate]] = []
        for _ in range(len(fams)):
            f = rng.choice(fams)
            sample.extend(by_fam[f])
        v = metric_fn(sample)
        if v is not None:
            vals.append(float(v))
    if not vals:
        return {"low": None, "high": None, "n_families": len(fams), "n_resamples": 0}
    vals.sort()
    lo_idx = max(0, int(0.025 * len(vals)))
    hi_idx = min(len(vals) - 1, int(0.975 * len(vals)))
    return {
        "low": round(vals[lo_idx], 4),
        "high": round(vals[hi_idx], 4),
        "n_families": len(fams),
        "n_resamples": len(vals),
    }


def evaluate_vcfe_v3_dev(
    cases: Sequence[HiddenCaseSpecV3],
    methods: Sequence[str],
    *,
    calibrated_model: CalibratedModelV3 | None = None,
    bootstrap_resamples: int = 2000,
    tau_high: float = 0.55,
    include_breakdowns: bool = True,
) -> dict[str, Any]:
    """Evaluate methods on `DEV_EXPLORATORY_ONLY` cases with full denominators & subgroup breakdowns."""
    if not cases:
        raise ValueError("cases must be non-empty")
    summary: dict[str, dict[str, Any]] = {}
    for m in methods:
        recs: list[tuple[HiddenCaseSpecV3, VcfeV3Certificate]] = []
        for spec in cases:
            handle = BlindCaseHandleV3(spec)
            cert = run_vcfe_v3_method(
                m,
                handle,
                calibrated_model=calibrated_model,
                hidden_oracle_spec=(spec if m == "oracle_upper_bound" else None),
            )
            recs.append((spec, cert))

        overall = summarize_certificate_outcomes(recs, tau_high=tau_high)
        overall["split_tag"] = "DEV_EXPLORATORY_ONLY"
        overall["posterior_used"] = bool(any(c.posterior_used for _, c in recs))
        overall["calibrated_model_sha256"] = recs[0][1].calibrated_model_sha256 if recs else None
        overall["eca_cluster_ci95"] = _family_cluster_bootstrap_ci(
            recs, metric_fn=lambda rs: summarize_certificate_outcomes(rs, tau_high=tau_high)["eca"],
            n_resamples=bootstrap_resamples,
        )
        overall["false_conf_ni_cluster_ci95"] = _family_cluster_bootstrap_ci(
            recs, metric_fn=lambda rs: summarize_certificate_outcomes(rs, tau_high=tau_high)["false_conf_ni_rate"],
            n_resamples=bootstrap_resamples,
        )

        if include_breakdowns:
            overall["by_category"] = {
                cat: summarize_certificate_outcomes([r for r in recs if r[0].category == cat], tau_high=tau_high)
                for cat in ("single", "multi", "non_identifiable")
            }
            fams = sorted({r[0].family for r in recs})
            overall["by_mechanism"] = {
                f: summarize_certificate_outcomes([r for r in recs if r[0].family == f], tau_high=tau_high)
                for f in fams
            }
            twins = sorted(
                {
                    "|".join(sorted(set(r[0].ground_truth_causes) | set(r[0].twin_causes)))
                    for r in recs
                    if r[0].category == "non_identifiable"
                }
            )
            overall["by_twin_pair"] = {
                tp: summarize_certificate_outcomes(
                    [
                        r for r in recs
                        if r[0].category == "non_identifiable"
                        and "|".join(sorted(set(r[0].ground_truth_causes) | set(r[0].twin_causes))) == tp
                    ],
                    tau_high=tau_high,
                )
                for tp in twins
            }
        summary[m] = overall

    return {
        "split_tag": "DEV_EXPLORATORY_ONLY",
        "n_cases": len(cases),
        "n_families": len({c.family for c in cases}),
        "methods": summary,
    }


def evaluate_vcfe_v3_lomo(
    calibration_seeds: Sequence[int],
    eval_cases: Sequence[HiddenCaseSpecV3],
    methods: Sequence[str],
    *,
    laplace_alpha: float = 1.0,
) -> dict[str, Any]:
    """Leave-One-Mechanism-Family-Out sensitivity evaluation (strict zero-family-leakage!)."""
    fams = sorted({c.family for c in eval_cases})
    pooled_records: dict[str, list[tuple[HiddenCaseSpecV3, VcfeV3Certificate]]] = {m: [] for m in methods}
    per_fold: dict[str, dict[str, Any]] = {}
    for held_out in fams:
        model_fold = fit_calibrated_model_v3(
            calibration_seeds,
            exclude_families=(held_out,),
            laplace_alpha=laplace_alpha,
        )
        fold_cases = [c for c in eval_cases if c.family == held_out]
        per_fold[held_out] = {"calibration_config_sha256": model_fold.calibration_config_sha256, "methods": {}}
        for m in methods:
            recs: list[tuple[HiddenCaseSpecV3, VcfeV3Certificate]] = []
            for spec in fold_cases:
                cert = run_vcfe_v3_method(m, BlindCaseHandleV3(spec), calibrated_model=model_fold)
                recs.append((spec, cert))
                pooled_records[m].append((spec, cert))
            per_fold[held_out]["methods"][m] = summarize_certificate_outcomes(recs)

    pooled = {m: summarize_certificate_outcomes(pooled_records[m]) for m in methods}
    return {
        "protocol": "LEAVE_ONE_MECHANISM_FAMILY_OUT",
        "split_tag": "DEV_EXPLORATORY_ONLY",
        "calibration_seeds": list(calibration_seeds),
        "n_folds": len(fams),
        "pooled_methods": pooled,
        "per_fold": per_fold,
    }
