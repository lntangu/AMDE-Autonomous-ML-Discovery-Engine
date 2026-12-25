"""VCFE v3 Iteration #4 parent-side scoring & evaluation (`FIX-010`, `FIX-011`, `FIX-013`).

Computes exact denominator-explicit metrics from `IpcEpisodeResultV4` records strictly inside
the trusted parent process:
- `eca` (exact healthy, exact single, exact multi, exact `ambiguous_class` OR safe `abstain` on NI)
- `single_exact`, `multi_exact`, `healthy_specificity`, `fault_sensitivity`
- `ni_exact_accuracy` (explicitly separate from `ni_safe_abstain_rate`!)
- `false_conf_ni_rate`, `false_conf_overall_rate`, `false_conf_count`, `false_conf_above_tau_count`
- `ambig_on_multi_error_count` (verifies `BOTH(A, B)` penalized if labeled `ONE_OF(A, B)`)
- `baseline_reached_target_faulty_count`
- 48-hypothesis `brier_proper` & `log_loss` (`None` for posterior-free baselines)
- `expected_decision_loss`, `eca_cluster_ci95`, `loss_cluster_ci95`
"""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

from ..vcfe_v2.engine import hyp_key
from .benchmark import DEV_MECHANISMS_V3
from .benchmark_v4 import HiddenCaseSpecV4, ambig_key
from .decision_v4 import ALL_KEYS_V4, DecisionCostModelV4
from .ipc_v4 import IpcEpisodeResultV4


def _sdiv(num: int | float, den: int | float) -> float | None:
    return None if den == 0 else round(float(num) / float(den), 6)


def _ece(pairs: Sequence[tuple[float, int]], *, n_bins: int = 10) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    e = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        bk = [(c, y) for c, y in pairs if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if bk:
            e += (len(bk) / n) * abs(sum(c for c, _ in bk) / len(bk) - sum(y for _, y in bk) / len(bk))
    return round(e, 6)


def _reliability_bins(pairs: Sequence[tuple[float, int]], *, n_bins: int = 10) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        bk = [(c, y) for c, y in pairs if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        rows.append(
            {
                "bin_lo": round(lo, 2),
                "bin_hi": round(hi, 2),
                "count": len(bk),
                "mean_confidence": round(sum(c for c, _ in bk) / len(bk), 6) if bk else None,
                "empirical_accuracy": round(sum(y for _, y in bk) / len(bk), 6) if bk else None,
            }
        )
    return rows


def _spec_true_key(spec: HiddenCaseSpecV4) -> str:
    if spec.category == "healthy":
        return "NO_FAULT"
    if spec.category == "non_identifiable":
        return ambig_key(spec.equivalence_class)
    return hyp_key(sorted(spec.ground_truth_causes))


def realized_decision_loss_v4(
    spec: HiddenCaseSpecV4,
    res: IpcEpisodeResultV4,
    cm: DecisionCostModelV4,
) -> float:
    if spec.category == "non_identifiable":
        if res.abstained:
            d_loss = cm.loss_abstain_ni
        elif res.prediction_kind == "ambiguous_class" and res.predicted_causes == tuple(sorted(spec.equivalence_class)):
            d_loss = cm.loss_correct_ni_class
        else:
            d_loss = cm.loss_wrong_ni_commit
    elif res.abstained:
        d_loss = cm.loss_abstain_ident
    elif spec.category == "healthy":
        ok = res.prediction_kind == "healthy" and res.predicted_causes == ("NO_FAULT",)
        d_loss = cm.loss_correct if ok else cm.loss_wrong_healthy
    elif spec.category == "single":
        ok = res.prediction_kind == "exact" and res.predicted_causes == tuple(sorted(spec.ground_truth_causes))
        d_loss = cm.loss_correct if ok else cm.loss_wrong_single
    else:  # multi
        ok = res.prediction_kind == "exact" and res.predicted_causes == tuple(sorted(spec.ground_truth_causes))
        if ok:
            d_loss = cm.loss_correct
        elif res.prediction_kind == "ambiguous_class":
            d_loss = cm.loss_wrong_ambig_on_multi
        else:
            d_loss = cm.loss_wrong_multi
    return d_loss + cm.weight_probe_cost * res.total_probe_cost + cm.loss_unnecessary_post_y2 * res.unnecessary_post_y2_probes


def summarize_ipc_outcomes_v4(
    records: Sequence[tuple[HiddenCaseSpecV4, IpcEpisodeResultV4]],
    *,
    cost_model: DecisionCostModelV4 | None = None,
    tau_high: float = 0.55,
) -> dict[str, Any]:
    cm = cost_model or DecisionCostModelV4()
    n = len(records)
    healthy_n = single_n = multi_n = ni_n = 0
    healthy_ok = single_ok = multi_ok = exact_ok = 0
    fault_n = fault_detected = 0
    ni_exact_ok = ni_safe_abst = ni_fc = fc_above_tau = ambig_on_multi = 0
    ni_pred_count = ni_tp_count = 0
    abst_pred = non_abst = 0
    unnec_tot = probes_tot = budget_tot = 0
    cost_tot = loss_tot = brier_sum = ll_sum = wall_tot = 0.0
    brier_n = ll_n = 0
    cal_pairs: list[tuple[float, int]] = []
    fams_seen: set[str] = set()
    seeds_seen: set[int] = set()
    n_failed = 0

    for spec, res in records:
        fams_seen.add(spec.family)
        seeds_seen.add(int(spec.objective.seed // 1000))
        budget_tot += int(spec.budget)
        wall_tot += float(res.wall_seconds)
        if res.worker_exit_code != 0:
            n_failed += 1
        unnec_tot += res.unnecessary_post_y2_probes
        probes_tot += len(res.transcript)
        cost_tot += res.total_probe_cost
        loss_tot += realized_decision_loss_v4(spec, res, cm)
        if res.abstained:
            abst_pred += 1
        else:
            non_abst += 1
        pred_is_ni = bool(res.abstained or res.prediction_kind == "ambiguous_class")
        if pred_is_ni:
            ni_pred_count += 1
            if spec.category == "non_identifiable":
                ni_tp_count += 1

        is_ok_for_ece = False
        if spec.category == "healthy":
            healthy_n += 1
            if (not res.abstained) and res.prediction_kind == "healthy" and res.predicted_causes == ("NO_FAULT",):
                healthy_ok += 1
                exact_ok += 1
                is_ok_for_ece = True
        elif spec.category == "non_identifiable":
            ni_n += 1
            fault_n += 1
            if res.abstained:
                ni_safe_abst += 1
                exact_ok += 1
                is_ok_for_ece = True
            elif res.prediction_kind == "ambiguous_class" and res.predicted_causes == tuple(sorted(spec.equivalence_class)):
                ni_exact_ok += 1
                fault_detected += 1
                exact_ok += 1
                is_ok_for_ece = True
            else:
                ni_fc += 1
                if res.prediction_kind != "healthy":
                    fault_detected += 1
                if res.confidence >= tau_high:
                    fc_above_tau += 1
        else:
            fault_n += 1
            if (not res.abstained) and res.prediction_kind != "healthy":
                fault_detected += 1
            gt = tuple(sorted(spec.ground_truth_causes))
            ok = (not res.abstained) and res.prediction_kind == "exact" and res.predicted_causes == gt
            if ok:
                exact_ok += 1
                is_ok_for_ece = True
            if spec.category == "single":
                single_n += 1
                if ok:
                    single_ok += 1
            elif spec.category == "multi":
                multi_n += 1
                if ok:
                    multi_ok += 1
                elif res.prediction_kind == "ambiguous_class":
                    ambig_on_multi += 1

        if res.hypothesis_probs is not None:
            tk = _spec_true_key(spec)
            brier_sum += sum(((1.0 if k == tk else 0.0) - float(res.hypothesis_probs.get(k, 0.0))) ** 2 for k in ALL_KEYS_V4)
            brier_n += 1
            pg = max(1e-6, min(1.0, float(res.hypothesis_probs.get(tk, 0.0))))
            ll_sum += -math.log(pg)
            ll_n += 1
            cal_pairs.append((float(res.confidence), 1 if is_ok_for_ece else 0))

    return {
        "n_cases": n,
        "n_worlds": n,
        "n_families": len(fams_seen),
        "n_seeds": len(seeds_seen),
        "n_failures_or_timeouts": n_failed,
        "failure_rate": _sdiv(n_failed, n),
        "healthy_case_count": healthy_n,
        "single_case_count": single_n,
        "multi_case_count": multi_n,
        "non_identifiable_case_count": ni_n,
        "coverage": _sdiv(non_abst, n),
        "abstain_count": abst_pred,
        "eca": _sdiv(exact_ok, n),
        "healthy_specificity": _sdiv(healthy_ok, healthy_n),
        "healthy_fp_rate": _sdiv(healthy_n - healthy_ok, healthy_n),
        "fault_sensitivity": _sdiv(fault_detected, fault_n),
        "fault_fn_rate": _sdiv(fault_n - fault_detected, fault_n),
        "single_exact": _sdiv(single_ok, single_n),
        "multi_exact": _sdiv(multi_ok, multi_n),
        "ni_exact_accuracy": _sdiv(ni_exact_ok, ni_n),
        "ni_safe_abstain_rate": _sdiv(ni_safe_abst, ni_n),
        "ni_ambiguity_precision": _sdiv(ni_tp_count, ni_pred_count),
        "ni_ambiguity_recall": _sdiv(ni_tp_count, ni_n),
        "ni_ambiguity_f1": (
            _sdiv(2 * ni_tp_count, ni_pred_count + ni_n)
            if (ni_pred_count + ni_n) > 0
            else None
        ),
        "false_conf_count": ni_fc,
        "false_conf_above_tau_count": fc_above_tau,
        "false_conf_overall_rate": _sdiv(ni_fc, n),
        "false_conf_ni_rate": _sdiv(ni_fc, ni_n),
        "ambig_on_multi_error_count": ambig_on_multi,
        "brier_proper": _sdiv(brier_sum, brier_n),
        "brier_n": brier_n,
        "brier_target_definition": (
            "one_hot_ground_truth_over_48_hypotheses_incl_NO_FAULT_and_2_AMBIG_classes" if brier_n > 0 else None
        ),
        "log_loss": _sdiv(ll_sum, ll_n),
        "log_loss_n": ll_n,
        "ece_top1": _ece(cal_pairs),
        "reliability_bins": _reliability_bins(cal_pairs) if cal_pairs else [],
        "expected_decision_loss": _sdiv(loss_tot, n),
        "mean_probes": _sdiv(probes_tot, n),
        "budget_utilization_mean": _sdiv(probes_tot, budget_tot),
        "mean_cost": _sdiv(cost_tot, n),
        "mean_wall_seconds": _sdiv(wall_tot, n),
        "unnecessary_post_y2_probes": unnec_tot,
    }


def family_cluster_bootstrap_ci_v4(
    records: Sequence[tuple[HiddenCaseSpecV4, IpcEpisodeResultV4]],
    *,
    metric_key: str,
    cost_model: DecisionCostModelV4 | None = None,
    n_resamples: int = 2000,
    seed: int = 29,
) -> dict[str, Any]:
    by_fam: dict[str, list[tuple[HiddenCaseSpecV4, IpcEpisodeResultV4]]] = {}
    for pair in records:
        by_fam.setdefault(pair[0].family, []).append(pair)
    fams = sorted(by_fam.keys())
    if len(fams) < 2:
        return {"low": None, "high": None, "n_families": len(fams), "n_resamples": 0}
    rng = random.Random(seed)
    vals: list[float] = []
    for _ in range(n_resamples):
        sample: list[tuple[HiddenCaseSpecV4, IpcEpisodeResultV4]] = []
        for _ in range(len(fams)):
            sample.extend(by_fam[rng.choice(fams)])
        v = summarize_ipc_outcomes_v4(sample, cost_model=cost_model).get(metric_key)
        if v is not None:
            vals.append(float(v))
    if not vals:
        return {"low": None, "high": None, "n_families": len(fams), "n_resamples": 0}
    vals.sort()
    return {
        "low": round(vals[max(0, int(0.025 * len(vals)))], 4),
        "high": round(vals[min(len(vals) - 1, int(0.975 * len(vals)))], 4),
        "n_families": len(fams),
        "n_resamples": len(vals),
    }


def seed_cluster_bootstrap_ci_v4(
    records: Sequence[tuple[HiddenCaseSpecV4, IpcEpisodeResultV4]],
    *,
    metric_key: str,
    cost_model: DecisionCostModelV4 | None = None,
    n_resamples: int = 2000,
    seed: int = 31,
) -> dict[str, Any]:
    by_seed: dict[int, list[tuple[HiddenCaseSpecV4, IpcEpisodeResultV4]]] = {}
    for pair in records:
        by_seed.setdefault(int(pair[0].objective.seed // 1000), []).append(pair)
    keys = sorted(by_seed.keys())
    if len(keys) < 2:
        return {"low": None, "high": None, "n_seeds": len(keys), "n_resamples": 0}
    rng = random.Random(seed)
    vals: list[float] = []
    for _ in range(n_resamples):
        sample: list[tuple[HiddenCaseSpecV4, IpcEpisodeResultV4]] = []
        for _ in range(len(keys)):
            sample.extend(by_seed[rng.choice(keys)])
        v = summarize_ipc_outcomes_v4(sample, cost_model=cost_model).get(metric_key)
        if v is not None:
            vals.append(float(v))
    if not vals:
        return {"low": None, "high": None, "n_seeds": len(keys), "n_resamples": 0}
    vals.sort()
    return {
        "low": round(vals[max(0, int(0.025 * len(vals)))], 4),
        "high": round(vals[min(len(vals) - 1, int(0.975 * len(vals)))], 4),
        "n_seeds": len(keys),
        "n_resamples": len(vals),
    }


def summarize_with_breakdowns_v4(
    records: Sequence[tuple[HiddenCaseSpecV4, IpcEpisodeResultV4]],
    *,
    cost_model: DecisionCostModelV4 | None = None,
    bootstrap_resamples: int = 2000,
) -> dict[str, Any]:
    out = summarize_ipc_outcomes_v4(records, cost_model=cost_model)
    out["eca_cluster_ci95"] = family_cluster_bootstrap_ci_v4(records, metric_key="eca", cost_model=cost_model, n_resamples=bootstrap_resamples)
    out["loss_cluster_ci95"] = family_cluster_bootstrap_ci_v4(records, metric_key="expected_decision_loss", cost_model=cost_model, n_resamples=bootstrap_resamples)
    out["eca_seed_cluster_ci95"] = seed_cluster_bootstrap_ci_v4(records, metric_key="eca", cost_model=cost_model, n_resamples=bootstrap_resamples)
    out["by_category"] = {
        cat: summarize_ipc_outcomes_v4([r for r in records if r[0].category == cat], cost_model=cost_model)
        for cat in ("healthy", "single", "multi", "non_identifiable")
    }
    out["by_mechanism"] = {
        f: summarize_ipc_outcomes_v4([r for r in records if r[0].family == f], cost_model=cost_model)
        for f in DEV_MECHANISMS_V3
        if any(r[0].family == f for r in records)
    }
    return out
