"""VCFE benchmark evaluation, calibration, risk-coverage, family-level bootstrap CIs, and Holm-Bonferroni."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from amde.research.statistics import bootstrap_mean_ci, holm_bonferroni, paired_sign_flip

from ..resources import sample_process_memory_mib
from .benchmark import BlindCaseHandle, CANONICAL_CAUSES, CAUSE_TO_INTERVENTION, HiddenCaseSpec
from .engine import ALL_METHODS, VcfeDiagnosticCertificate, run_vcfe_method
from .oracle import validate_suite_independently


def _expected_label_set(spec: HiddenCaseSpec) -> tuple[str, ...]:
    if spec.category == "non_identifiable":
        return ("ABSTAIN",)
    return tuple(sorted(spec.ground_truth_causes))


def _oracle_min_probes(spec: HiddenCaseSpec) -> int:
    if spec.category == "healthy":
        return 0
    if spec.category == "single":
        return 1
    if spec.category == "multi":
        return 2
    return 0  # non-identifiable optimal abstention requires 0 wasted probes once allowed set inspected


def _compute_ece(confs: Sequence[float], corrects: Sequence[float], bins: int = 10) -> float:
    if not confs:
        return 0.0
    n = len(confs)
    ece = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        idxs = [i for i, c in enumerate(confs) if (lo <= c < hi or (b == bins - 1 and c == 1.0))]
        if not idxs:
            continue
        avg_c = sum(confs[i] for i in idxs) / len(idxs)
        avg_y = sum(corrects[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_c - avg_y)
    return round(ece, 6)


def _compute_macro_f1_and_bal_acc(true_primary: Sequence[str], pred_primary: Sequence[str]) -> tuple[float, float]:
    labels = sorted(set(true_primary) | set(pred_primary))
    f1s: list[float] = []
    recalls: list[float] = []
    for lb in labels:
        tp = sum(1 for t, p in zip(true_primary, pred_primary) if t == lb and p == lb)
        fp = sum(1 for t, p in zip(true_primary, pred_primary) if t != lb and p == lb)
        fn = sum(1 for t, p in zip(true_primary, pred_primary) if t == lb and p != lb)
        if tp + fn > 0:
            rec = tp / (tp + fn)
            recalls.append(rec)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return (
        round(sum(f1s) / max(1, len(f1s)), 6),
        round(sum(recalls) / max(1, len(recalls)), 6),
    )


def evaluate_vcfe_benchmark(
    specs: Sequence[HiddenCaseSpec],
    *,
    methods: Sequence[str] = ALL_METHODS,
    seed: int = 20261219,
    boot_reps: int = 10000,
) -> dict[str, Any]:
    """Run independent oracle validation, evaluate all methods at strict parity, and compute family-level stats."""
    valid_specs, oracle_results = validate_suite_independently(specs)
    excluded_count = len(specs) - len(valid_specs)
    families = sorted({s.family for s in valid_specs})

    per_method_certs: dict[str, list[VcfeDiagnosticCertificate]] = {}
    per_method_metrics: dict[str, dict[str, Any]] = {}
    family_eca_by_method: dict[str, dict[str, float]] = {}
    peak_rss_overall: float | None = None

    for method in methods:
        certs: list[VcfeDiagnosticCertificate] = []
        exact_hits: list[float] = []
        top1_id_hits: list[float] = []
        top3_id_hits: list[float] = []
        multi_exact_hits: list[float] = []
        briers: list[float] = []
        briers_multi: list[float] = []
        confs: list[float] = []
        false_conf = 0
        abst_tp = 0
        abst_fp = 0
        abst_fn = 0
        corr_exp_sel = 0
        n_single = 0
        unnec_probes = 0
        total_probes = 0
        regrets: list[int] = []
        ig_costs: list[float] = []
        true_prim: list[str] = []
        pred_prim: list[str] = []
        fam_hits: dict[str, list[float]] = {f: [] for f in families}
        non_abstained_pairs: list[tuple[float, float]] = []

        for idx, spec in enumerate(valid_specs):
            handle = BlindCaseHandle(spec)
            cert = run_vcfe_method(
                method,
                handle,
                rng_seed=seed + idx,
                hidden_oracle_spec=(spec if method == "oracle_upper_bound" else None),
            )
            certs.append(cert)
            rss, _, _ = sample_process_memory_mib()
            if rss is not None and (peak_rss_overall is None or rss > peak_rss_overall):
                peak_rss_overall = rss

            exp_set = _expected_label_set(spec)
            exact_ok = 1.0 if cert.predicted_causes == exp_set else 0.0
            exact_hits.append(exact_ok)
            fam_hits[spec.family].append(exact_ok)
            confs.append(cert.confidence)

            if cert.confidence >= 0.8 and exact_ok == 0.0:
                false_conf += 1

            if spec.category == "non_identifiable":
                if cert.abstained:
                    abst_tp += 1
                else:
                    abst_fn += 1
                true_prim.append("ABSTAIN")
            else:
                if cert.abstained:
                    abst_fp += 1
                true_prim.append(spec.ground_truth_causes[0])
                id_top1 = 1.0 if (cert.predicted_causes[0] in spec.ground_truth_causes) else 0.0
                top1_id_hits.append(id_top1)
                top3 = sorted(cert.probabilities.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
                top3_names = {k for k, _ in top3}
                top3_id_hits.append(1.0 if all(c in top3_names for c in spec.ground_truth_causes) else 0.0)
                if spec.category == "multi":
                    multi_exact_hits.append(exact_ok)

            pred_prim.append("ABSTAIN" if cert.abstained else cert.predicted_causes[0])
            if not cert.abstained:
                non_abstained_pairs.append((cert.confidence, exact_ok))

            # Calibration Brier MSE (confidence vs exact match) AND proper multi-class Brier score
            briers.append((cert.confidence - exact_ok) ** 2)
            target_set = set(exp_set)
            p_abstain = cert.confidence if cert.abstained else 0.0
            scale_non_ab = 0.0 if cert.abstained else 1.0
            bm = (p_abstain - (1.0 if "ABSTAIN" in target_set else 0.0)) ** 2
            for c_name in CANONICAL_CAUSES:
                p_c = scale_non_ab * float(cert.probabilities.get(c_name, 0.0))
                y_c = 1.0 if c_name in target_set else 0.0
                bm += (p_c - y_c) ** 2
            briers_multi.append(bm)

            if spec.category == "single":
                n_single += 1
                needed = CAUSE_TO_INTERVENTION[spec.ground_truth_causes[0]]
                if any(pr.action == needed for pr in cert.probes):
                    corr_exp_sel += 1
            if spec.category == "healthy":
                unnec_probes += len(cert.probes)
            total_probes += len(cert.probes)
            regrets.append(len(cert.probes) - _oracle_min_probes(spec))
            ig_costs.append(cert.info_gain_per_cost)

        n = len(valid_specs)
        macro_f1, bal_acc = _compute_macro_f1_and_bal_acc(true_prim, pred_prim)
        fam_means = {f: sum(v) / len(v) for f, v in fam_hits.items() if v}
        family_eca_by_method[method] = fam_means
        n_correct = sum(exact_hits)
        tot_wall = sum(c.wall_seconds for c in certs)
        tot_cpu = sum(c.cpu_seconds for c in certs)

        # Risk-vs-coverage curve over non-abstained predictions sorted by confidence desc.
        non_abstained_pairs.sort(key=lambda pair: -pair[0])
        risk_cov: dict[str, float | None] = {}
        for q in (0.2, 0.4, 0.6, 0.8, 1.0):
            k = max(1, int(round(q * n)))
            if len(non_abstained_pairs) < k:
                risk_cov[f"cov_{q:.1f}"] = None
            else:
                risk_cov[f"cov_{q:.1f}"] = round(1.0 - sum(ok for _, ok in non_abstained_pairs[:k]) / k, 6)

        abst_prec = abst_tp / (abst_tp + abst_fp) if (abst_tp + abst_fp) > 0 else 0.0
        abst_rec = abst_tp / (abst_tp + abst_fn) if (abst_tp + abst_fn) > 0 else 0.0
        abst_f1 = (2 * abst_prec * abst_rec / (abst_prec + abst_rec)) if (abst_prec + abst_rec) > 0 else 0.0

        per_method_certs[method] = certs
        per_method_metrics[method] = {
            "role": "UPPER_BOUND_NOT_COMPETITOR" if method == "oracle_upper_bound" else "EVALUATED_METHOD",
            "n_cases": n,
            "n_families": len(fam_means),
            "exact_cause_accuracy": round(sum(exact_hits) / n, 6),
            "family_mean_eca": round(sum(fam_means.values()) / len(fam_means), 6),
            "family_sd_eca": round(float(np.std(list(fam_means.values()), ddof=1)) if len(fam_means) > 1 else 0.0, 6),
            "top1_accuracy_identifiable": round(sum(top1_id_hits) / max(1, len(top1_id_hits)), 6),
            "top3_recall_identifiable": round(sum(top3_id_hits) / max(1, len(top3_id_hits)), 6),
            "multi_cause_exact_set_accuracy": round(sum(multi_exact_hits) / max(1, len(multi_exact_hits)), 6),
            "macro_f1": macro_f1,
            "balanced_accuracy": bal_acc,
            "brier_score": round(sum(briers) / n, 6),
            "brier_multiclass": round(sum(briers_multi) / n, 6),
            "ece_10bin": _compute_ece(confs, exact_hits, bins=10),
            "false_confidence_rate": round(false_conf / n, 6),
            "abstention_precision": round(abst_prec, 6),
            "abstention_recall": round(abst_rec, 6),
            "abstention_f1": round(abst_f1, 6),
            "risk_coverage_curve": risk_cov,
            "correct_experiment_selection_rate": round(corr_exp_sel / max(1, n_single), 6),
            "mean_info_gain_per_cost": round(sum(ig_costs) / n, 6),
            "unnecessary_probe_rate": round(unnec_probes / max(1, total_probes), 6),
            "mean_probes_per_case": round(total_probes / n, 4),
            "mean_intervention_regret_vs_oracle": round(sum(regrets) / n, 4),
            "wall_seconds_total": round(tot_wall, 6),
            "cpu_seconds_total": round(tot_cpu, 6),
            "wall_seconds_per_correct": round(tot_wall / n_correct, 6) if n_correct > 0 else None,
        }

    # Preregistered paired family-level comparisons against vcfe_mvi (Holm-Bonferroni corrected!)
    comparisons: dict[str, Any] = {}
    if "vcfe_mvi" in family_eca_by_method:
        primary_comps = [
            m for m in (
                "symptom_heuristic",
                "static_rule_probes",
                "vcfe_no_active_exp",
                "vcfe_no_causal_evidence",
                "vcfe_no_abstention",
                "vcfe_no_multicause_recheck",
            )
            if m in family_eca_by_method
        ]
        raw_ps: dict[str, float] = {}
        details: dict[str, dict[str, Any]] = {}
        for comp in primary_comps:
            diffs = [family_eca_by_method["vcfe_mvi"][f] - family_eca_by_method[comp][f] for f in families]
            mean_d = sum(diffs) / len(diffs)
            if len(diffs) >= 2:
                ci_lo, ci_hi = bootstrap_mean_ci(diffs, repetitions=max(1000, boot_reps), seed=seed, confidence=0.95)
                sf = paired_sign_flip(diffs, alternative="two-sided", repetitions=10000, seed=seed)
                p_val = float(sf["p_value"])
                method_lbl = str(sf["method"])
            else:
                ci_lo, ci_hi, p_val, method_lbl = mean_d, mean_d, 1.0, "insufficient_families"
            raw_ps[comp] = p_val
            details[comp] = {
                "mean_family_delta": round(mean_d, 6),
                "ci_95_low": round(ci_lo, 6),
                "ci_95_high": round(ci_hi, 6),
                "raw_p_value": round(p_val, 8),
                "test_method": method_lbl,
                "n_families": len(diffs),
            }
        holm = holm_bonferroni(raw_ps) if raw_ps else {}
        for comp, det in details.items():
            adj_p = float(holm[comp]["p_adjusted"])
            comparisons[f"vcfe_mvi_vs_{comp}"] = {
                **det,
                "holm_adjusted_p": round(adj_p, 8),
                "reject_null_alpha_0_05": bool(adj_p <= 0.05 and det["ci_95_low"] > 0.0),
            }

    return {
        "n_total_generated": len(specs),
        "n_oracle_valid": len(valid_specs),
        "n_oracle_excluded": excluded_count,
        "oracle_invalid_reasons": [r.to_dict() for r in oracle_results if not r.valid],
        "families": families,
        "peak_rss_mib": peak_rss_overall,
        "metrics": per_method_metrics,
        "paired_family_comparisons": comparisons,
        "certificates": per_method_certs,
    }
