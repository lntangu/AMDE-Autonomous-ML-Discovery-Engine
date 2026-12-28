#!/usr/bin/env python3
"""Clustered paired statistical analyzer for AMDE V8 Track-A benchmark.

Reads raw per-fold JSONL records (and strictly scoped standalone fold JSONs),
averages folds within each OpenML task before paired inference (never treating
folds as independent samples), runs paired Wilcoxon signed-rank + 10,000-resample
paired bootstrap CI95 + Holm-Bonferroni multiplicity correction, and writes:
  - BENCHMARK_FAILURES.csv
  - BENCHMARK_RESULTS_AGGREGATED.json
  - BENCHMARK_STATISTICAL_REPORT.md
  - plots/*.png (when matplotlib is installed)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def _median(vals: list[float]) -> float:
    return float(statistics.median(vals))


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = round(running, 6)
    return adj


def _paired_bootstrap_ci(diffs: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * (n_boot - 1))]
    hi = means[int(0.975 * (n_boot - 1))]
    return round(lo, 6), round(hi, 6)


def _verdict(n_common: int, p_holm: float, ci_lo: float, ci_hi: float) -> str:
    if n_common < 12:
        return "INCONCLUSIVE_UNDERPOWERED"
    if p_holm < 0.05 and ci_lo > 0:
        return "SUPERIOR"
    if p_holm < 0.05 and ci_hi < 0:
        return "INFERIOR"
    return "COMPETITIVE_PARITY" if (ci_lo <= 0 <= ci_hi) else "INCONCLUSIVE"


def _paired_table(
    ref_map: dict[int, float],
    oth_maps: dict[str, dict[int, float]],
    *,
    kind: str,
    metric: str,
    hib: bool,
    tol: float,
    reference: str,
    wilcoxon_fn: Any,
    require_power_12: bool = True,
    matched_folds_only: bool = False,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    raw_p: list[float] = []
    for fw in sorted(oth_maps.keys()):
        oth_map = oth_maps[fw]
        common = sorted(set(ref_map.keys()) & set(oth_map.keys()))
        if not common:
            continue
        diffs = [(ref_map[t] - oth_map[t]) if hib else (oth_map[t] - ref_map[t]) for t in common]
        mean_d = sum(diffs) / len(diffs)
        sd = math.sqrt(sum((x - mean_d) ** 2 for x in diffs) / max(1, len(diffs) - 1)) if len(diffs) > 1 else 0.0
        dz = (mean_d / sd) if sd > 0 else 0.0
        wins = sum(1 for d in diffs if d > tol)
        losses = sum(1 for d in diffs if d < -tol)
        ties = len(diffs) - wins - losses
        ci_lo, ci_hi = _paired_bootstrap_ci(diffs, n_boot=10000, seed=42)
        nz = [d for d in diffs if abs(d) > 0.0]
        p_val = float(wilcoxon_fn(nz).pvalue) if nz else 1.0
        rows.append(
            {
                "kind": kind,
                "metric": metric,
                "reference": reference,
                "contender": fw,
                "n_common_tasks": len(common),
                "ref_mean": round(sum(ref_map[t] for t in common) / len(common), 6),
                "contender_mean": round(sum(oth_map[t] for t in common) / len(common), 6),
                "mean_advantage_ref": round(mean_d, 6),
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
                "cohen_dz": round(dz, 4),
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "p_wilcoxon_raw": round(p_val, 6),
                "matched_folds_only": matched_folds_only,
            }
        )
        raw_p.append(p_val)
    if rows:
        for row, pa in zip(rows, _holm_bonferroni(raw_p)):
            row["p_holm"] = pa
            if require_power_12:
                row["verdict"] = _verdict(row["n_common_tasks"], pa, row["ci95_lo"], row["ci95_hi"])
            else:
                if pa < 0.05 and row["ci95_lo"] > 0:
                    row["verdict"] = "SIGNIFICANT_SENSITIVITY_REF_BETTER"
                elif pa < 0.05 and row["ci95_hi"] < 0:
                    row["verdict"] = "SIGNIFICANT_SENSITIVITY_CONTENDER_BETTER"
                else:
                    row["verdict"] = "NOT_SIGNIFICANT_SENSITIVITY"
    return rows


def main() -> int:
    from scipy.stats import wilcoxon

    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reference", default="amde_v8_automl")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--budget-s", type=float, default=60.0)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, int]] = set()
    for p in sorted(raw_dir.rglob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = (str(rec["framework"]), int(rec["task_id"]), int(rec["fold_idx"]))
            if key in seen_keys:
                raise ValueError(f"Duplicate raw record key {key} in {p}")
            seen_keys.add(key)
            records.append(rec)

    # Strictly ignore helper JSONs (e.g. tmp_one.json) and reject duplicate keys.
    for p in sorted(raw_dir.rglob("*.json")):
        if p.name == "tmp_one.json":
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and {"framework", "task_id", "fold_idx", "metrics"}.issubset(obj.keys()):
            key = (str(obj["framework"]), int(obj["task_id"]), int(obj["fold_idx"]))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            records.append(obj)

    failures: list[dict[str, Any]] = []
    scores: dict[str, dict[str, dict[int, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    fold_scores: dict[str, dict[str, dict[int, dict[int, float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )
    bacc_scores: dict[str, dict[str, dict[int, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    r2_scores: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    eff: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    attempted: dict[str, int] = defaultdict(int)
    completed: dict[str, int] = defaultdict(int)
    status_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    higher_is_better: dict[str, bool] = {}

    for r in records:
        fw = str(r["framework"])
        st = str(r.get("status", "UNKNOWN"))
        attempted[fw] += 1
        status_counts[fw][st] += 1
        if st != "OK":
            failures.append(
                {
                    "framework": fw,
                    "task_id": r.get("task_id"),
                    "fold_idx": r.get("fold_idx"),
                    "status": st,
                    "error_type": r.get("error_type", ""),
                    "error_msg": str(r.get("error_msg", ""))[:300].replace("\n", " "),
                }
            )
            continue
        m = r["metrics"]
        val = m.get("primary_value")
        if val is None or not math.isfinite(float(val)):
            failures.append(
                {
                    "framework": fw,
                    "task_id": r.get("task_id"),
                    "fold_idx": r.get("fold_idx"),
                    "status": "INVALID_METRIC",
                    "error_type": "NonFiniteMetric",
                    "error_msg": f"primary_value={val!r}",
                }
            )
            continue
        completed[fw] += 1
        kind = str(r["kind"])
        tid = int(r["task_id"])
        fidx = int(r["fold_idx"])
        higher_is_better[kind] = bool(m["primary_higher_better"])
        scores[fw][kind][tid].append(float(val))
        fold_scores[fw][kind][tid][fidx] = float(val)
        if kind in ("binary", "multiclass") and m.get("balanced_accuracy") is not None:
            bacc_scores[fw][kind][tid].append(float(m["balanced_accuracy"]))
        if kind == "regression" and m.get("r2") is not None and math.isfinite(float(m["r2"])):
            r2_scores[fw][tid].append(float(m["r2"]))
        ef = r.get("efficiency", {})
        for k in (
            "fit_time_s",
            "cpu_time_s",
            "predict_single_ms",
            "predict_batch_ms",
            "peak_rss_self_mib",
            "peak_rss_children_mib",
            "cgroup_memory_peak_mib",
            "model_size_kib",
        ):
            if ef.get(k) is not None:
                eff[fw][k].append(float(ef[k]))

    fail_csv = out_dir / "BENCHMARK_FAILURES.csv"
    with fail_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["framework", "task_id", "fold_idx", "status", "error_type", "error_msg"],
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(failures)

    def task_mean(store: dict[str, dict[str, dict[int, list[float]]]], fw: str, kind: str) -> dict[int, float]:
        return {tid: sum(vs) / len(vs) for tid, vs in store[fw][kind].items()}

    all_fws = sorted(attempted.keys())
    others = [fw for fw in all_fws if fw != args.reference]

    comparisons: list[dict[str, Any]] = []
    for kind, metric in (("binary", "roc_auc"), ("multiclass", "log_loss"), ("regression", "rmse")):
        ref_map = task_mean(scores, args.reference, kind)
        oth_maps = {fw: task_mean(scores, fw, kind) for fw in others}
        hib = higher_is_better.get(kind, True)
        comparisons.extend(
            _paired_table(
                ref_map,
                oth_maps,
                kind=kind,
                metric=metric,
                hib=hib,
                tol=args.tol,
                reference=args.reference,
                wilcoxon_fn=wilcoxon,
            )
        )

    # Scale-invariant secondary regression comparisons (log_rmse_ratio & R2).
    reg_secondary: list[dict[str, Any]] = []
    ref_rmse_map = task_mean(scores, args.reference, "regression")
    ref_r2_map = {t: sum(vs) / len(vs) for t, vs in r2_scores[args.reference].items()}
    sec_p_lr: list[float] = []
    sec_p_r2: list[float] = []
    sec_rows_lr: list[dict[str, Any]] = []
    sec_rows_r2: list[dict[str, Any]] = []
    for fw in others:
        oth_rmse = task_mean(scores, fw, "regression")
        common_rmse = sorted(set(ref_rmse_map.keys()) & set(oth_rmse.keys()))
        if common_rmse:
            lr_diffs = [math.log(max(oth_rmse[t], 1e-12) / max(ref_rmse_map[t], 1e-12)) for t in common_rmse]
            md = sum(lr_diffs) / len(lr_diffs)
            lo, hi = _paired_bootstrap_ci(lr_diffs, n_boot=10000, seed=42)
            nz = [d for d in lr_diffs if abs(d) > 0.0]
            pv = float(wilcoxon(nz).pvalue) if nz else 1.0
            sec_rows_lr.append(
                {
                    "kind": "regression",
                    "metric": "log_rmse_ratio_ref_better",
                    "contender": fw,
                    "n_common_tasks": len(common_rmse),
                    "mean_advantage_ref": round(md, 6),
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                    "p_wilcoxon_raw": round(pv, 6),
                }
            )
            sec_p_lr.append(pv)
        oth_r2 = {t: sum(vs) / len(vs) for t, vs in r2_scores[fw].items()}
        common_r2 = sorted(set(ref_r2_map.keys()) & set(oth_r2.keys()))
        if common_r2:
            d_r2 = [ref_r2_map[t] - oth_r2[t] for t in common_r2]
            md = sum(d_r2) / len(d_r2)
            lo, hi = _paired_bootstrap_ci(d_r2, n_boot=10000, seed=42)
            nz = [d for d in d_r2 if abs(d) > 0.0]
            pv = float(wilcoxon(nz).pvalue) if nz else 1.0
            sec_rows_r2.append(
                {
                    "kind": "regression",
                    "metric": "r2",
                    "contender": fw,
                    "n_common_tasks": len(common_r2),
                    "ref_mean": round(sum(ref_r2_map[t] for t in common_r2) / len(common_r2), 6),
                    "contender_mean": round(sum(oth_r2[t] for t in common_r2) / len(common_r2), 6),
                    "mean_advantage_ref": round(md, 6),
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                    "p_wilcoxon_raw": round(pv, 6),
                }
            )
            sec_p_r2.append(pv)
    for rows_s, p_s in ((sec_rows_lr, sec_p_lr), (sec_rows_r2, sec_p_r2)):
        if rows_s:
            for row, pa in zip(rows_s, _holm_bonferroni(p_s)):
                row["p_holm"] = pa
                row["verdict"] = _verdict(row["n_common_tasks"], pa, row["ci95_lo"], row["ci95_hi"])
            reg_secondary.extend(rows_s)

    # Sensitivity 1: Regression excluding Brazilian_houses (tid=359938), n=11 with Holm m=8.
    bh_tid = 359938
    ref_reg_ex = {t: v for t, v in ref_rmse_map.items() if t != bh_tid}
    oth_reg_ex = {fw: {t: v for t, v in task_mean(scores, fw, "regression").items() if t != bh_tid} for fw in others}
    reg_excl_bh = _paired_table(
        ref_reg_ex,
        oth_reg_ex,
        kind="regression_excl_brazilian_houses",
        metric="rmse",
        hib=False,
        tol=args.tol,
        reference=args.reference,
        wilcoxon_fn=wilcoxon,
        require_power_12=False,
    )

    # Sensitivity 2: balanced_accuracy (the objective AMDEClassifier optimizes), Holm m=8.
    bacc_binary = _paired_table(
        task_mean(bacc_scores, args.reference, "binary"),
        {fw: task_mean(bacc_scores, fw, "binary") for fw in others},
        kind="binary",
        metric="balanced_accuracy",
        hib=True,
        tol=args.tol,
        reference=args.reference,
        wilcoxon_fn=wilcoxon,
        require_power_12=True,
    )

    # Sensitivity 3: Fold-matched tpot check (survivorship bias check).
    tpot_matched: list[dict[str, Any]] = []
    if "tpot" in all_fws and "tpot" != args.reference:
        for kind, metric in (("binary", "roc_auc"), ("multiclass", "log_loss"), ("regression", "rmse")):
            rm: dict[int, float] = {}
            om: dict[int, float] = {}
            for tid, fdict in fold_scores["tpot"][kind].items():
                common_f = sorted(set(fdict.keys()) & set(fold_scores[args.reference][kind].get(tid, {}).keys()))
                if common_f:
                    rm[tid] = sum(fold_scores[args.reference][kind][tid][f] for f in common_f) / len(common_f)
                    om[tid] = sum(fdict[f] for f in common_f) / len(common_f)
            if rm:
                hib = higher_is_better.get(kind, True)
                tpot_matched.extend(
                    _paired_table(
                        rm,
                        {"tpot": om},
                        kind=kind,
                        metric=metric,
                        hib=hib,
                        tol=args.tol,
                        reference=args.reference,
                        wilcoxon_fn=wilcoxon,
                        require_power_12=False,
                        matched_folds_only=True,
                    )
                )

    efficiency_summary: dict[str, Any] = {}
    for fw in all_fws:
        cg_vals = eff[fw].get("cgroup_memory_peak_mib", [])
        cg_max = max(cg_vals) if cg_vals else None
        fit_vals = eff[fw].get("fit_time_s", [])
        ef_out: dict[str, Any] = {
            "attempted_folds": attempted[fw],
            "completed_folds": completed[fw],
            "completion_rate": round(completed[fw] / max(1, attempted[fw]), 4),
            "status_counts": dict(status_counts[fw]),
            "fit_over_budget_count": sum(1 for x in fit_vals if x > args.budget_s),
            "cgroup_memory_peak_unique_values": len(set(cg_vals)),
            "cgroup_memory_peak_at_max_count": sum(1 for x in cg_vals if x == cg_max) if cg_max is not None else 0,
            "cgroup_memory_peak_monotonic_nondec": all(cg_vals[i] <= cg_vals[i + 1] for i in range(len(cg_vals) - 1)),
        }
        for k, vals in eff[fw].items():
            ef_out[f"{k}_median"] = round(_median(vals), 3)
            ef_out[f"{k}_max"] = round(max(vals), 3)
        efficiency_summary[fw] = ef_out

    multiclass_n = max((c["n_common_tasks"] for c in comparisons if c["kind"] == "multiclass"), default=0)
    multiclass_m = sum(1 for c in comparisons if c["kind"] == "multiclass")
    min_p_raw_mc = (2.0 / (2 ** multiclass_n)) if multiclass_n > 0 else 1.0
    min_p_holm_mc = min(1.0, multiclass_m * min_p_raw_mc)

    agg = {
        "schema": "amde-track-a-aggregated/1.1.0",
        "reference": args.reference,
        "budget_s": args.budget_s,
        "total_records": len(records),
        "total_failures": len(failures),
        "multiclass_holm_floor": {
            "n_tasks": multiclass_n,
            "m_comparisons": multiclass_m,
            "min_exact_two_sided_wilcoxon_p_raw": round(min_p_raw_mc, 6),
            "min_p_holm": round(min_p_holm_mc, 6),
            "can_reject_at_alpha_0_05": min_p_holm_mc < 0.05,
        },
        "efficiency_summary": efficiency_summary,
        "paired_comparisons": comparisons,
        "regression_scale_invariant_secondary": reg_secondary,
        "sensitivity_regression_excl_brazilian_houses": reg_excl_bh,
        "sensitivity_binary_balanced_accuracy": bacc_binary,
        "sensitivity_tpot_fold_matched": tpot_matched,
    }
    (out_dir / "BENCHMARK_RESULTS_AGGREGATED.json").write_text(
        json.dumps(agg, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    lines = [
        "# AMDE V8 Track-A Independent AutoML Benchmark — Statistical Report",
        "",
        f"- **Reference system:** `{args.reference}` (pure-Python `amde_automl==8.0.0[v7-compat]`, `AMDEClassifier` `metric='balanced_accuracy'` / `AMDERegressor` `metric='neg_rmse'`)",
        f"- **Total fold-runs processed:** `{len(records)}` (failures/non-OK: `{len(failures)}`)",
        "- **Inference unit:** Clustered per-task mean across folds `0, 1, 2` (Holm-Bonferroni `alpha=0.05`, 10,000-resample paired percentile bootstrap CI95 — note small-sample `n=12` coverage caveat, W/T/L tol=`1e-4`).",
        f"- **Multiclass power floor:** At `n={multiclass_n}` and `m={multiclass_m}`, minimum exact two-sided Wilcoxon `p_raw = {min_p_raw_mc:.6f}` -> **`min p_holm = {min_p_holm_mc:.4f} > 0.05`** (mathematically unrejectable regardless of effect size).",
        "- **Orientation:** `mean_advantage_ref > 0` means `reference` outperformed the contender.",
        "",
        "## 1. Predictive Quality — Primary Paired Comparisons",
        "",
        "| Kind | Metric | Contender | n | Ref Mean | Contender Mean | Ref Adv (CI95) | W/T/L | p_raw | p_holm | Verdict |",
        "|---|---|---|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for c in comparisons:
        lines.append(
            f"| {c['kind']} | {c['metric']} | `{c['contender']}` | {c['n_common_tasks']} | "
            f"{c['ref_mean']:.4f} | {c['contender_mean']:.4f} | "
            f"{c['mean_advantage_ref']:+.4f} [{c['ci95_lo']:+.4f}, {c['ci95_hi']:+.4f}] | "
            f"{c['wins']}/{c['ties']}/{c['losses']} | {c['p_wilcoxon_raw']:.4f} | {c['p_holm']:.4f} | **{c['verdict']}** |"
        )
    if reg_secondary:
        lines.extend(
            [
                "",
                "## 1b. Regression Scale-Invariant Sensitivity (`log_rmse_ratio` & `R2`)",
                "",
                "> Raw RMSE differences weight high-magnitude targets more heavily; `ln(contender_rmse / ref_rmse)` and `R2` weight every regression task equally.",
                "",
                "| Metric | Contender | n | Ref Adv (CI95) | p_raw | p_holm | Verdict |",
                "|---|---|---:|---|---:|---:|---|",
            ]
        )
        for c in reg_secondary:
            lines.append(
                f"| `{c['metric']}` | `{c['contender']}` | {c['n_common_tasks']} | "
                f"{c['mean_advantage_ref']:+.4f} [{c['ci95_lo']:+.4f}, {c['ci95_hi']:+.4f}] | "
                f"{c['p_wilcoxon_raw']:.4f} | {c['p_holm']:.4f} | **{c['verdict']}** |"
            )
    if reg_excl_bh:
        lines.extend(
            [
                "",
                "## 1c. Regression Excluding `Brazilian_houses` (`tid=359938`, `n=11`, Holm `m=8`)",
                "",
                "| Contender | n | Ref Mean RMSE | Contender Mean RMSE | Ref Adv (CI95) | W/T/L | p_raw | p_holm | Sensitivity Status |",
                "|---|---:|---:|---:|---|---:|---:|---:|---|",
            ]
        )
        for c in reg_excl_bh:
            lines.append(
                f"| `{c['contender']}` | {c['n_common_tasks']} | {c['ref_mean']:.4f} | {c['contender_mean']:.4f} | "
                f"{c['mean_advantage_ref']:+.4f} [{c['ci95_lo']:+.4f}, {c['ci95_hi']:+.4f}] | "
                f"{c['wins']}/{c['ties']}/{c['losses']} | {c['p_wilcoxon_raw']:.4f} | {c['p_holm']:.4f} | `{c['verdict']}` |"
            )
    if bacc_binary:
        lines.extend(
            [
                "",
                "## 1d. Binary `balanced_accuracy` (Metric Optimized by `AMDEClassifier`, `n=12`, Holm `m=8`)",
                "",
                "| Contender | n | Ref Mean | Contender Mean | Ref Adv (CI95) | W/T/L | p_raw | p_holm | Verdict |",
                "|---|---:|---:|---:|---|---:|---:|---:|---|",
            ]
        )
        for c in bacc_binary:
            lines.append(
                f"| `{c['contender']}` | {c['n_common_tasks']} | {c['ref_mean']:.4f} | {c['contender_mean']:.4f} | "
                f"{c['mean_advantage_ref']:+.4f} [{c['ci95_lo']:+.4f}, {c['ci95_hi']:+.4f}] | "
                f"{c['wins']}/{c['ties']}/{c['losses']} | {c['p_wilcoxon_raw']:.4f} | {c['p_holm']:.4f} | **{c['verdict']}** |"
            )
    if tpot_matched:
        lines.extend(
            [
                "",
                "## 1e. Fold-Matched Sensitivity (`amde_v8_automl` vs `tpot` on Surviving Folds Only)",
                "",
                "| Kind | Metric | n | Ref Mean | TPOT Mean | Ref Adv (CI95) | W/T/L | p_raw |",
                "|---|---|---:|---:|---:|---|---:|---:|",
            ]
        )
        for c in tpot_matched:
            lines.append(
                f"| {c['kind']} | {c['metric']} | {c['n_common_tasks']} | {c['ref_mean']:.4f} | {c['contender_mean']:.4f} | "
                f"{c['mean_advantage_ref']:+.4f} [{c['ci95_lo']:+.4f}, {c['ci95_hi']:+.4f}] | "
                f"{c['wins']}/{c['ties']}/{c['losses']} | {c['p_wilcoxon_raw']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## 2. Efficiency, Budget Overruns & Container Memory Watermark (Reported Separately)",
            "",
            "> **Memory Warning (F-BENCH-01):** `cgroup memory.peak` is a **container-lifetime monotonically non-decreasing high-water mark** shared across all sequential folds in one container — it is **NOT** per-fold Peak RSS. Only its container max is reported below alongside `RUSAGE_SELF` (`ru_maxrss`, which omits un-waited child/forked process memory or shares CoW pages). `fit_time_s` includes framework imports and data sanitization.",
            "",
            "| System | Completed / Attempted | Completion | Median Fit (s) | Max Fit (s) | Over 60s | Median Batch Pred (ms) | `RUSAGE_SELF` Median / Max (MiB) | Container High-Water `memory.peak` Max (MiB) | Unique / At-Max | Status Counts |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for fw in all_fws:
        ef_f = efficiency_summary[fw]
        n_ok = ef_f["completed_folds"]
        lines.append(
            f"| `{fw}` | {n_ok}/{ef_f['attempted_folds']} | {ef_f['completion_rate']:.1%} | "
            f"{ef_f.get('fit_time_s_median', 'N/A')} | {ef_f.get('fit_time_s_max', 'N/A')} | "
            f"{ef_f['fit_over_budget_count']}/{n_ok} | {ef_f.get('predict_batch_ms_median', 'N/A')} | "
            f"{ef_f.get('peak_rss_self_mib_median', 'N/A')} / {ef_f.get('peak_rss_self_mib_max', 'N/A')} | "
            f"{ef_f.get('cgroup_memory_peak_mib_max', 'N/A')} | "
            f"{ef_f['cgroup_memory_peak_unique_values']} / {ef_f['cgroup_memory_peak_at_max_count']} | "
            f"`{ef_f['status_counts']}` |"
        )
    (out_dir / "BENCHMARK_STATISTICAL_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )

    if not args.no_plots:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError as exc:
            print(f"PLOT_SKIPPED matplotlib_unavailable={exc}")
        else:
            plots_dir = out_dir / "plots"
            plots_dir.mkdir(exist_ok=True)
            fig, ax = plt.subplots(figsize=(8, 4))
            rates = [efficiency_summary[fw]["completion_rate"] * 100 for fw in all_fws]
            ax.barh(all_fws, rates)
            ax.set_xlabel("Fold Completion Rate (%)")
            ax.set_xlim(0, 105)
            ax.set_title("Track-A Completion Coverage (2 vCPU / 2 GiB / 0 Swap)")
            fig.tight_layout()
            fig.savefig(plots_dir / "completion_coverage.png", dpi=140)
            plt.close(fig)

            if comparisons:
                kinds_present = [k for k in ("binary", "multiclass", "regression") if any(c["kind"] == k for c in comparisons)]
                fig, axes = plt.subplots(1, len(kinds_present), figsize=(5.2 * len(kinds_present), 4.2), squeeze=False)
                for ax_i, kind in enumerate(kinds_present):
                    ax = axes[0][ax_i]
                    rows_k = [c for c in comparisons if c["kind"] == kind]
                    labels = [c["contender"] for c in rows_k]
                    ws = [c["wins"] for c in rows_k]
                    ts = [c["ties"] for c in rows_k]
                    ls = [c["losses"] for c in rows_k]
                    ax.barh(labels, ws, label="Ref Win", color="#2e7d32")
                    ax.barh(labels, ts, left=ws, label="Tie", color="#9e9e9e")
                    ax.barh(labels, ls, left=[w + t for w, t in zip(ws, ts)], label="Ref Loss", color="#c62828")
                    ax.set_title(f"{kind} (n={rows_k[0]['n_common_tasks']})")
                    ax.set_xlabel("Tasks")
                handles, leg_labels = axes[0][0].get_legend_handles_labels()
                fig.legend(handles, leg_labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=9)
                fig.suptitle(f"Track-A W/T/L vs {args.reference} ([v7-compat], pure-Python)", fontsize=11)
                fig.tight_layout(rect=[0, 0.06, 1, 0.95])
                fig.savefig(plots_dir / "win_tie_loss.png", dpi=140, bbox_inches="tight")
                plt.close(fig)

            fig, ax = plt.subplots(figsize=(8.0, 4.8))
            for fw in all_fws:
                ef_f = efficiency_summary[fw]
                ft = ef_f.get("fit_time_s_median")
                rm = ef_f.get("cgroup_memory_peak_mib_max")
                if ft is None or rm is None:
                    continue
                color = "#1565c0" if fw == args.reference else ("#616161" if fw.startswith("sklearn_") else "#d84315")
                ax.scatter(ft, rm, s=90, color=color, zorder=3)
                ax.annotate(fw, (ft, rm), xytext=(6, 4), textcoords="offset points", fontsize=8)
            ax.axvline(args.budget_s, linestyle="--", color="#b71c1c", alpha=0.6, label=f"{args.budget_s:.0f}s budget")
            ax.set_xlabel("Median Fit Time (s, includes imports/sanitization) — lower faster")
            ax.set_ylabel("Container High-Water cgroup memory.peak Max (MiB, NOT per-fold RSS)")
            ax.set_title("Track-A Fit Time vs Container High-Water Memory (Separate from Quality)")
            ax.legend(loc="lower right", fontsize=8)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(plots_dir / "efficiency_memory_latency.png", dpi=140)
            plt.close(fig)

    print(f"ANALYZED records={len(records)} failures={len(failures)} comparisons={len(comparisons)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
