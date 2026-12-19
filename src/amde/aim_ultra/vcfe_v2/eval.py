"""VCFE v2 evaluator: fixed proper scoring rules, exact-set Macro-F1, m=8 Holm-Bonferroni, and LOO sensitivity."""

from __future__ import annotations

import math
import os
from typing import Any, Sequence

import numpy as np
import psutil

from amde.research.statistics import bootstrap_mean_ci, holm_bonferroni, paired_sign_flip

from ..vcfe.benchmark import CAUSE_TO_INTERVENTION
from .benchmark import BlindCaseHandleV2, HiddenCaseSpecV2
from .engine import ALL_METHODS_V2, HYPOTHESIS_KEYS, VcfeV2Certificate, hyp_key, run_vcfe_v2_method
from .oracle import validate_suite_v2


def _os_peak_rss_mib() -> tuple[float | None, str]:
    try:
        mi = psutil.Process(os.getpid()).memory_info()
        if os.name == "nt" and hasattr(mi, "peak_wset"):
            return round(mi.peak_wset / (1024.0**2), 3), "windows_peak_wset"
        return round(mi.rss / (1024.0**2), 3), "snapshot_rss"
    except (psutil.Error, OSError):
        return None, "UNAVAILABLE"


def _expected_set_tuple(spec: HiddenCaseSpecV2) -> tuple[str, ...]:
    if spec.category == "non_identifiable":
        return ("ABSTAIN",)
    return tuple(sorted(spec.ground_truth_causes))


def _oracle_min_probes(spec: HiddenCaseSpecV2) -> int:
    if spec.category == "healthy":
        return 0
    if spec.category == "single":
        return 1
    if spec.category == "multi":
        return 2
    return 0


def _ece_fixed(confs: Sequence[float], corrects: Sequence[float], bins: int = 10) -> float:
    if not confs:
        return 0.0
    n = len(confs)
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idxs = [i for i, c in enumerate(confs) if (lo <= c < hi or (b == bins - 1 and c == 1.0))]
        if not idxs:
            continue
        ece += (len(idxs) / n) * abs(
            sum(confs[i] for i in idxs) / len(idxs) - sum(corrects[i] for i in idxs) / len(idxs)
        )
    return round(ece, 6)


def _ece_adaptive(confs: Sequence[float], corrects: Sequence[float], bins: int = 10) -> float:
    if not confs:
        return 0.0
    pairs = sorted(zip(confs, corrects), key=lambda x: x[0])
    n = len(pairs)
    ece = 0.0
    for b in range(bins):
        lo = (b * n) // bins
        hi = ((b + 1) * n) // bins
        if hi <= lo:
            continue
        chunk = pairs[lo:hi]
        ece += (len(chunk) / n) * abs(
            sum(c for c, _ in chunk) / len(chunk) - sum(y for _, y in chunk) / len(chunk)
        )
    return round(ece, 6)


def _macro_f1_and_bal_acc(true_labels: Sequence[str], pred_labels: Sequence[str]) -> tuple[float, float]:
    labels = sorted(set(true_labels) | set(pred_labels))
    f1s: list[float] = []
    recalls: list[float] = []
    for lb in labels:
        tp = sum(1 for t, p in zip(true_labels, pred_labels) if t == lb and p == lb)
        fp = sum(1 for t, p in zip(true_labels, pred_labels) if t != lb and p == lb)
        fn = sum(1 for t, p in zip(true_labels, pred_labels) if t == lb and p != lb)
        if tp + fn > 0:
            rec = tp / (tp + fn)
            recalls.append(rec)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            f1s.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return round(sum(f1s) / max(1, len(f1s)), 6), round(sum(recalls) / max(1, len(recalls)), 6)


def _family_abst_f1(true_ni: Sequence[bool], pred_abst: Sequence[bool]) -> float:
    tp = sum(1 for t, p in zip(true_ni, pred_abst) if t and p)
    fp = sum(1 for t, p in zip(true_ni, pred_abst) if (not t) and p)
    fn = sum(1 for t, p in zip(true_ni, pred_abst) if t and (not p))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def evaluate_vcfe_v2_benchmark(
    specs: Sequence[HiddenCaseSpecV2],
    *,
    methods: Sequence[str] = ALL_METHODS_V2,
    primary_candidate: str = "vcfe_v2_gde_eig",
    seed: int = 20261220,
    boot_reps: int = 10000,
    sign_flip_reps: int = 100000,
) -> dict[str, Any]:
    valid_specs, oracle_results = validate_suite_v2(specs)
    excluded_count = len(specs) - len(valid_specs)
    families = sorted({s.family for s in valid_specs})
    # Check benchmark invalidation rule (>5% excluded OR any family loses >=4 cases).
    excl_by_fam: dict[str, int] = {}
    for r in oracle_results:
        if not r.valid:
            excl_by_fam[r.family] = excl_by_fam.get(r.family, 0) + 1
    underqualified = (len(specs) > 0 and excluded_count > 0.05 * len(specs)) or any(v >= 4 for v in excl_by_fam.values())

    per_method_certs: dict[str, list[VcfeV2Certificate]] = {}
    per_method_metrics: dict[str, dict[str, Any]] = {}
    per_family_scores: dict[str, dict[str, dict[str, float]]] = {}
    errors_count: dict[str, int] = {}

    for method in methods:
        certs: list[VcfeV2Certificate] = []
        exact_hits: list[float] = []
        multi_hits: list[float] = []
        brier_conf: list[float] = []
        brier_proper: list[float] = []
        log_losses: list[float] = []
        confs: list[float] = []
        false_conf = 0
        abst_tp = abst_fp = abst_fn = 0
        corr_exp_sel = n_single = 0
        unnec_probes = total_probes = 0
        regrets: list[int] = []
        ig_costs: list[float] = []
        true_lbls: list[str] = []
        pred_lbls: list[str] = []
        non_abst_pairs: list[tuple[float, float]] = []
        fam_buckets: dict[str, dict[str, list[Any]]] = {
            f: {"eca": [], "multi": [], "ni_true": [], "ni_pred": [], "fc": [], "brier_p": []}
            for f in families
        }
        err_cnt = 0

        for idx, spec in enumerate(valid_specs):
            exp_set = _expected_set_tuple(spec)
            exp_label = "ABSTAIN" if spec.category == "non_identifiable" else hyp_key(exp_set)
            try:
                handle = BlindCaseHandleV2(spec)
                cert = run_vcfe_v2_method(
                    method,
                    handle,
                    rng_seed=seed + idx,
                    hidden_oracle_spec=(spec if method == "oracle_upper_bound" else None),
                )
            except Exception as exc:
                # All-outcome accounting: crashes stay in denominator as 0.0!
                err_cnt += 1
                cert = VcfeV2Certificate(
                    certificate_id=f"err_{method}_{spec.case_token}",
                    case_token=spec.case_token,
                    method=method,
                    predicted_causes=("ERROR",),
                    abstained=False,
                    hypothesis_probs={k: 1.0 / len(HYPOTHESIS_KEYS) for k in HYPOTHESIS_KEYS},
                    confidence=0.0,
                    abstain_uncertainty=1.0,
                    probes=(),
                    total_probe_cost=0.0,
                    entropy_initial=0.0,
                    entropy_final=0.0,
                    info_gain_per_cost=0.0,
                    wall_seconds=0.0,
                    cpu_seconds=0.0,
                    status="ERROR",
                    error_detail=f"{type(exc).__name__}:{exc}",
                )
            certs.append(cert)

            exact_ok = 1.0 if (cert.status == "OK" and cert.predicted_causes == exp_set) else 0.0
            exact_hits.append(exact_ok)
            confs.append(cert.confidence)
            fc_hit = 1.0 if (cert.confidence >= 0.80 and exact_ok == 0.0) else 0.0
            false_conf += int(fc_hit)
            brier_conf.append((cert.confidence - exact_ok) ** 2)

            # Proper multiclass simplex Brier & log loss over true hypothesis (for NI, uniform over twin pair!)
            if spec.category == "non_identifiable":
                k1 = hyp_key(spec.ground_truth_causes)
                k2 = hyp_key(spec.twin_causes)
                target_dist = {k1: 0.5, k2: 0.5}
                p_true = min(1.0, cert.hypothesis_probs.get(k1, 0.0) + cert.hypothesis_probs.get(k2, 0.0))
                if cert.abstained:
                    abst_tp += 1
                else:
                    abst_fn += 1
            else:
                target_dist = {exp_label: 1.0}
                p_true = cert.hypothesis_probs.get(exp_label, 0.0)
                if cert.abstained:
                    abst_fp += 1
            bp = sum((float(cert.hypothesis_probs.get(k, 0.0)) - target_dist.get(k, 0.0)) ** 2 for k in HYPOTHESIS_KEYS)
            brier_proper.append(bp)
            log_losses.append(-math.log(max(1e-6, float(p_true))))

            true_lbls.append(exp_label)
            pred_lbls.append("ABSTAIN" if cert.abstained else ("ERROR" if cert.status != "OK" else hyp_key(cert.predicted_causes)))
            if not cert.abstained:
                non_abst_pairs.append((cert.confidence, exact_ok))

            fb = fam_buckets[spec.family]
            fb["eca"].append(exact_ok)
            fb["fc"].append(fc_hit)
            fb["brier_p"].append(bp)
            fb["ni_true"].append(spec.category == "non_identifiable")
            fb["ni_pred"].append(cert.abstained)
            if spec.category == "multi":
                multi_hits.append(exact_ok)
                fb["multi"].append(exact_ok)
            if spec.category == "single":
                n_single += 1
                needed = CAUSE_TO_INTERVENTION[spec.ground_truth_causes[0]]
                if any(pr.action == needed for pr in cert.probes):
                    corr_exp_sel += 1
            # Non-degenerate unnecessary probe metric: probes on healthy OR after max_prob_before >= 0.90
            for pr in cert.probes:
                if spec.category == "healthy" or pr.max_prob_before >= 0.90:
                    unnec_probes += 1
            total_probes += len(cert.probes)
            regrets.append(len(cert.probes) - _oracle_min_probes(spec))
            ig_costs.append(cert.info_gain_per_cost)

        errors_count[method] = err_cnt
        n = max(1, len(valid_specs))
        macro_f1, bal_acc = _macro_f1_and_bal_acc(true_lbls, pred_lbls)
        fam_scores: dict[str, dict[str, float]] = {}
        for f, fb in fam_buckets.items():
            fam_scores[f] = {
                "eca": round(sum(fb["eca"]) / max(1, len(fb["eca"])), 6),
                "multi_exact": round(sum(fb["multi"]) / max(1, len(fb["multi"])), 6) if fb["multi"] else 0.0,
                "abst_f1": round(_family_abst_f1(fb["ni_true"], fb["ni_pred"]), 6),
                "false_conf": round(sum(fb["fc"]) / max(1, len(fb["fc"])), 6),
                "brier_proper": round(sum(fb["brier_p"]) / max(1, len(fb["brier_p"])), 6),
            }
        per_family_scores[method] = fam_scores

        fam_ecas = [v["eca"] for v in fam_scores.values()]
        non_abst_pairs.sort(key=lambda pair: -pair[0])
        risk_cov: dict[str, float | None] = {}
        for q in (0.2, 0.4, 0.6, 0.8, 1.0):
            k = max(1, int(round(q * n)))
            risk_cov[f"cov_{q:.1f}"] = None if len(non_abst_pairs) < k else round(1.0 - sum(ok for _, ok in non_abst_pairs[:k]) / k, 6)
        max_cov_risk = round(1.0 - sum(ok for _, ok in non_abst_pairs) / len(non_abst_pairs), 6) if non_abst_pairs else None
        abst_p = abst_tp / (abst_tp + abst_fp) if (abst_tp + abst_fp) > 0 else 0.0
        abst_r = abst_tp / (abst_tp + abst_fn) if (abst_tp + abst_fn) > 0 else 0.0
        abst_f1 = (2.0 * abst_p * abst_r / (abst_p + abst_r)) if (abst_p + abst_r) > 0 else 0.0
        is_active = method not in ("random_prior", "majority_prior", "symptom_heuristic", "oracle_upper_bound")
        tot_wall = sum(c.wall_seconds for c in certs)
        tot_cpu = sum(c.cpu_seconds for c in certs)
        n_correct = sum(exact_hits)

        per_method_certs[method] = certs
        per_method_metrics[method] = {
            "role": "UPPER_BOUND_NOT_COMPETITOR" if method == "oracle_upper_bound" else "EVALUATED_METHOD",
            "n_cases": len(valid_specs),
            "n_errors": err_cnt,
            "n_families": len(fam_scores),
            "exact_cause_accuracy": round(sum(exact_hits) / n, 6),
            "family_mean_eca": round(sum(fam_ecas) / max(1, len(fam_ecas)), 6),
            "family_sd_eca": round(float(np.std(fam_ecas, ddof=1)) if len(fam_ecas) > 1 else 0.0, 6),
            "multi_cause_exact_set_accuracy": round(sum(multi_hits) / max(1, len(multi_hits)), 6),
            "macro_f1_exact_set": macro_f1,
            "balanced_acc_exact_set": bal_acc,
            "brier_subset_proper": round(sum(brier_proper) / n, 6),
            "log_loss_subset_proper": round(sum(log_losses) / n, 6),
            "brier_confidence_mse": round(sum(brier_conf) / n, 6),
            "ece_10bin": _ece_fixed(confs, exact_hits, bins=10),
            "ece_adaptive_10bin": _ece_adaptive(confs, exact_hits, bins=10),
            "false_confidence_rate": round(false_conf / n, 6),
            "abstention_precision": round(abst_p, 6),
            "abstention_recall": round(abst_r, 6),
            "abstention_f1": round(abst_f1, 6),
            "risk_coverage_curve": risk_cov,
            "risk_at_max_coverage": max_cov_risk,
            "max_achievable_coverage": round(len(non_abst_pairs) / n, 6),
            "correct_experiment_selection_rate": round(corr_exp_sel / max(1, n_single), 6),
            "mean_info_gain_per_cost": round(sum(ig_costs) / n, 6),
            "unnecessary_probe_rate": round(unnec_probes / max(1, total_probes), 6),
            "mean_probes_per_case": round(total_probes / n, 4),
            "mean_active_regret_vs_oracle": round(sum(regrets) / n, 4) if is_active else None,
            "wall_seconds_total": round(tot_wall, 6),
            "cpu_seconds_total": round(tot_cpu, 6),
            "wall_seconds_per_correct": round(tot_wall / n_correct, 6) if n_correct > 0 else None,
        }

    # Exact preregistered m=8 confirmatory hypothesis family (endpoint-aligned!).
    def _paired_test(m_a: str, m_b: str, metric_key: str, *, test_idx: int = 0) -> dict[str, Any]:
        diffs = [per_family_scores[m_a][f][metric_key] - per_family_scores[m_b][f][metric_key] for f in families]
        mean_d = sum(diffs) / max(1, len(diffs))
        if len(diffs) >= 2:
            t_seed = seed + test_idx * 1009
            ci_lo, ci_hi = bootstrap_mean_ci(diffs, repetitions=max(1000, boot_reps), seed=t_seed, confidence=0.95)
            sf = paired_sign_flip(diffs, alternative="two-sided", repetitions=sign_flip_reps, seed=t_seed)
            p_val = float(sf["p_value"])
            test_lbl = str(sf["method"])
        else:
            ci_lo, ci_hi, p_val, test_lbl = mean_d, mean_d, 1.0, "insufficient_families"
        return {
            "metric": metric_key,
            "comparator": m_b,
            "mean_family_delta": round(mean_d, 6),
            "ci_95_low": round(ci_lo, 6),
            "ci_95_high": round(ci_hi, 6),
            "raw_p_value": round(p_val, 8),
            "test_method": test_lbl,
            "n_families": len(diffs),
        }

    confirmatory: dict[str, Any] = {}
    secondary: dict[str, Any] = {}
    loo_min_delta: dict[str, float] = {}
    if primary_candidate in per_family_scores:
        hyp_specs = [
            ("H1a_vs_random_prior", "random_prior", "eca"),
            ("H1b_vs_majority_prior", "majority_prior", "eca"),
            ("H1c_vs_symptom_heuristic", "symptom_heuristic", "eca"),
            ("H1d_vs_static_rule_probes", "static_rule_probes", "eca"),
            ("H1e_vs_dynamic_rule_probes", "dynamic_rule_probes", "eca"),
            ("H2_vs_no_multi_on_multi_exact", "vcfe_v2_gde_no_multi", "multi_exact"),
            ("H3_vs_rand_acq_on_eca", "vcfe_v2_gde_rand", "eca"),
            ("H4_vs_no_abstain_on_abst_f1", "vcfe_v2_gde_no_abstain", "abst_f1"),
        ]
        raw_ps: dict[str, float] = {}
        dets: dict[str, dict[str, Any]] = {}
        for t_i, (hid, comp, key) in enumerate(hyp_specs):
            if comp in per_family_scores:
                d = _paired_test(primary_candidate, comp, key, test_idx=t_i + 1)
                dets[hid] = d
                raw_ps[hid] = d["raw_p_value"]
                # Leave-one-family-out minimum mean delta (sensitivity check).
                if len(families) >= 2:
                    all_d = [per_family_scores[primary_candidate][f][key] - per_family_scores[comp][f][key] for f in families]
                    tot_d = sum(all_d)
                    loo_min_delta[hid] = round(min((tot_d - x) / (len(all_d) - 1) for x in all_d), 6)
        holm = holm_bonferroni(raw_ps) if raw_ps else {}
        for hid, d in dets.items():
            adj = float(holm[hid]["p_adjusted"])
            confirmatory[hid] = {
                **d,
                "holm_adjusted_p": round(adj, 8),
                "reject_null_alpha_0_05": bool(adj <= 0.05 and d["ci_95_low"] > 0.0),
                "loo_min_mean_delta": loo_min_delta.get(hid),
            }
        # Secondary descriptive comparisons (clearly non-confirmatory!)
        for comp, key in (
            ("vcfe_v1_frozen", "eca"),
            ("vcfe_v1_frozen", "multi_exact"),
            ("vcfe_v1_frozen", "brier_proper"),
            ("vcfe_v1_frozen", "false_conf"),
            ("vcfe_v2_gde_no_abstain", "false_conf"),
            ("static_rule_probes", "brier_proper"),
            ("dynamic_rule_probes", "brier_proper"),
        ):
            if comp in per_family_scores:
                secondary[f"{primary_candidate}_vs_{comp}_on_{key}"] = _paired_test(primary_candidate, comp, key)

    peak_rss, peak_src = _os_peak_rss_mib()
    return {
        "n_total_generated": len(specs),
        "n_oracle_valid": len(valid_specs),
        "n_oracle_excluded": excluded_count,
        "exclusions_by_family": excl_by_fam,
        "benchmark_underqualified_pilot": underqualified,
        "oracle_invalid_reasons": [r.to_dict() for r in oracle_results if not r.valid],
        "families": families,
        "peak_rss_mib": peak_rss,
        "peak_rss_source": peak_src,
        "errors_by_method": errors_count,
        "metrics": per_method_metrics,
        "per_family_scores": per_family_scores,
        "confirmatory_family_m8": confirmatory,
        "secondary_comparisons": secondary,
        "certificates": per_method_certs,
    }
