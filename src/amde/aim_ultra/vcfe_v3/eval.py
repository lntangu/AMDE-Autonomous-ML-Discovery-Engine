"""Dev-only exploratory evaluation helper for VCFE v3 (strictly non-confirmatory)."""

from __future__ import annotations

import math
from typing import Any, Sequence

from ..vcfe_v2.engine import hyp_key
from .benchmark import BlindCaseHandleV3, HiddenCaseSpecV3
from .engine import run_vcfe_v3_method


def evaluate_vcfe_v3_dev(
    cases: Sequence[HiddenCaseSpecV3],
    methods: Sequence[str],
) -> dict[str, Any]:
    """Evaluate methods on `DEV_EXPLORATORY_ONLY` cases (never blind holdout evidence!)."""
    if not cases:
        raise ValueError("cases must be non-empty")
    summary: dict[str, dict[str, Any]] = {}
    for m in methods:
        exact_ok = 0
        multi_n = 0
        multi_ok = 0
        ni_n = 0
        abst_tp = 0
        abst_pred = 0
        false_conf = 0
        unnec_total = 0
        probe_total = 0
        cost_total = 0.0
        brier_sum = 0.0
        brier_n = 0
        for spec in cases:
            handle = BlindCaseHandleV3(spec)
            cert = run_vcfe_v3_method(m, handle, hidden_oracle_spec=(spec if m == "oracle_upper_bound" else None))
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
                    false_conf += 1
            else:
                gt = tuple(sorted(spec.ground_truth_causes))
                if not cert.abstained and cert.predicted_causes == gt:
                    exact_ok += 1
                if spec.category == "multi":
                    multi_n += 1
                    if not cert.abstained and cert.predicted_causes == gt:
                        multi_ok += 1
                if cert.hypothesis_probs is not None:
                    gt_key = hyp_key(gt)
                    brier_sum += sum(((1.0 if k == gt_key else 0.0) - float(p)) ** 2 for k, p in cert.hypothesis_probs.items())
                    brier_n += 1
        n = len(cases)
        prec = (abst_tp / abst_pred) if abst_pred > 0 else 0.0
        rec = (abst_tp / ni_n) if ni_n > 0 else 0.0
        abst_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        summary[m] = {
            "n_cases": n,
            "eca": round(exact_ok / n, 4),
            "multi_exact": round(multi_ok / multi_n, 4) if multi_n > 0 else None,
            "abst_f1": round(abst_f1, 4),
            "false_conf": round(false_conf / n, 4),
            "brier_proper": round(brier_sum / brier_n, 4) if brier_n > 0 else None,
            "mean_probes": round(probe_total / n, 4),
            "mean_cost": round(cost_total / n, 4),
            "unnecessary_post_y2_probes": unnec_total,
            "split_tag": "DEV_EXPLORATORY_ONLY",
        }
    return {"split_tag": "DEV_EXPLORATORY_ONLY", "n_cases": len(cases), "methods": summary}
