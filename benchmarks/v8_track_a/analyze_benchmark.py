#!/usr/bin/env python3
"""Clustered paired statistical analyzer for AMDE V8 Track-A benchmark.

Reads raw per-fold JSON/JSONL records, averages folds within each OpenML task
before paired inference (never treating folds as independent samples), runs
paired Wilcoxon signed-rank + 10,000-resample paired bootstrap CI95 +
Holm-Bonferroni multiplicity correction, and writes:
  - BENCHMARK_FAILURES.csv
  - BENCHMARK_RESULTS_AGGREGATED.json
  - BENCHMARK_STATISTICAL_REPORT.md
  - plots/win_tie_loss.png & plots/completion_coverage.png (if matplotlib installed)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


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


def main() -> int:
    from scipy.stats import wilcoxon

    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reference", default="amde_v8_automl")
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for p in sorted(raw_dir.rglob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
    for p in sorted(raw_dir.rglob("*.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "framework" in obj:
            records.append(obj)

    failures: list[dict[str, Any]] = []
    # framework -> kind -> task_id -> list[primary_value]
    scores: dict[str, dict[str, dict[int, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    r2_scores: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    eff: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    attempted: dict[str, int] = defaultdict(int)
    completed: dict[str, int] = defaultdict(int)
    status_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    higher_is_better: dict[str, bool] = {}

    for r in records:
        fw = r["framework"]
        st = r.get("status", "UNKNOWN")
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
        kind = r["kind"]
        higher_is_better[kind] = bool(m["primary_higher_better"])
        scores[fw][kind][int(r["task_id"])].append(float(val))
        if kind == "regression" and m.get("r2") is not None and math.isfinite(float(m["r2"])):
            r2_scores[fw][int(r["task_id"])].append(float(m["r2"]))
        ef = r.get("efficiency", {})
        for k in ("fit_time_s", "predict_single_ms", "predict_batch_ms", "peak_rss_mib", "model_size_kib"):
            if ef.get(k) is not None:
                eff[fw][k].append(float(ef[k]))

    fail_csv = out_dir / "BENCHMARK_FAILURES.csv"
    with fail_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["framework", "task_id", "fold_idx", "status", "error_type", "error_msg"])
        w.writeheader()
        w.writerows(failures)

    # Clustered task means (positive delta ALWAYS means reference AMDE V8 is better!)
    def task_mean(fw: str, kind: str) -> dict[int, float]:
        return {tid: sum(vs) / len(vs) for tid, vs in scores[fw][kind].items()}

    all_fws = sorted(attempted.keys())
    others = [fw for fw in all_fws if fw != args.reference]
    comparisons: list[dict[str, Any]] = []

    for kind in ("binary", "multiclass", "regression"):
        ref_map = task_mean(args.reference, kind)
        hib = higher_is_better.get(kind, True)
        kind_rows = []
        raw_p = []
        for fw in others:
            oth_map = task_mean(fw, kind)
            common = sorted(set(ref_map.keys()) & set(oth_map.keys()))
            if not common:
                continue
            # Oriented so delta > 0 means reference (AMDE V8) outperforms contender `fw`.
            diffs = [(ref_map[t] - oth_map[t]) if hib else (oth_map[t] - ref_map[t]) for t in common]
            mean_d = sum(diffs) / len(diffs)
            sd = math.sqrt(sum((x - mean_d) ** 2 for x in diffs) / max(1, len(diffs) - 1)) if len(diffs) > 1 else 0.0
            dz = (mean_d / sd) if sd > 0 else 0.0
            wins = sum(1 for d in diffs if d > args.tol)
            losses = sum(1 for d in diffs if d < -args.tol)
            ties = len(diffs) - wins - losses
            ci_lo, ci_hi = _paired_bootstrap_ci(diffs, n_boot=10000, seed=42)
            nz = [d for d in diffs if abs(d) > 0.0]
            p_val = float(wilcoxon(nz).pvalue) if len(nz) >= 1 else 1.0
            kind_rows.append(
                {
                    "kind": kind,
                    "metric": "roc_auc" if kind == "binary" else ("log_loss" if kind == "multiclass" else "rmse"),
                    "reference": args.reference,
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
                }
            )
            raw_p.append(p_val)
        if kind_rows:
            adjs = _holm_bonferroni(raw_p)
            for row, pa in zip(kind_rows, adjs):
                row["p_holm"] = pa
                if row["n_common_tasks"] < 12:
                    row["verdict"] = "INCONCLUSIVE_UNDERPOWERED"
                elif pa < 0.05 and row["ci95_lo"] > 0:
                    row["verdict"] = "SUPERIOR"
                elif pa < 0.05 and row["ci95_hi"] < 0:
                    row["verdict"] = "INFERIOR"
                else:
                    row["verdict"] = "COMPETITIVE_PARITY" if (row["ci95_lo"] <= 0 <= row["ci95_hi"]) else "INCONCLUSIVE"
            comparisons.extend(kind_rows)

    # Scale-invariant secondary regression comparisons (R2 and log RMSE ratio).
    reg_secondary: list[dict[str, Any]] = []
    ref_rmse_map = task_mean(args.reference, "regression")
    ref_r2_map = {t: sum(vs) / len(vs) for t, vs in r2_scores[args.reference].items()}
    sec_p_r2: list[float] = []
    sec_p_lr: list[float] = []
    sec_rows_r2: list[dict[str, Any]] = []
    sec_rows_lr: list[dict[str, Any]] = []
    for fw in others:
        oth_rmse = task_mean(fw, "regression")
        common_rmse = sorted(set(ref_rmse_map.keys()) & set(oth_rmse.keys()))
        if common_rmse:
            # ln(oth / ref) > 0 means ref has lower RMSE (scale-invariant).
            lr_diffs = [math.log(max(oth_rmse[t], 1e-12) / max(ref_rmse_map[t], 1e-12)) for t in common_rmse]
            md = sum(lr_diffs) / len(lr_diffs)
            lo, hi = _paired_bootstrap_ci(lr_diffs, n_boot=10000, seed=42)
            nz = [d for d in lr_diffs if abs(d) > 0.0]
            pv = float(wilcoxon(nz).pvalue) if nz else 1.0
            sec_rows_lr.append({
                "kind": "regression",
                "metric": "log_rmse_ratio_ref_better",
                "contender": fw,
                "n_common_tasks": len(common_rmse),
                "mean_advantage_ref": round(md, 6),
                "ci95_lo": lo,
                "ci95_hi": hi,
                "p_wilcoxon_raw": round(pv, 6),
            })
            sec_p_lr.append(pv)
        oth_r2 = {t: sum(vs) / len(vs) for t, vs in r2_scores[fw].items()}
        common_r2 = sorted(set(ref_r2_map.keys()) & set(oth_r2.keys()))
        if common_r2:
            d_r2 = [ref_r2_map[t] - oth_r2[t] for t in common_r2]
            md = sum(d_r2) / len(d_r2)
            lo, hi = _paired_bootstrap_ci(d_r2, n_boot=10000, seed=42)
            nz = [d for d in d_r2 if abs(d) > 0.0]
            pv = float(wilcoxon(nz).pvalue) if nz else 1.0
            sec_rows_r2.append({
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
            })
            sec_p_r2.append(pv)
    for rows_s, p_s in ((sec_rows_lr, sec_p_lr), (sec_rows_r2, sec_p_r2)):
        if rows_s:
            for row, pa in zip(rows_s, _holm_bonferroni(p_s)):
                row["p_holm"] = pa
                if row["n_common_tasks"] < 12:
                    row["verdict"] = "INCONCLUSIVE_UNDERPOWERED"
                elif pa < 0.05 and row["ci95_lo"] > 0:
                    row["verdict"] = "SUPERIOR"
                elif pa < 0.05 and row["ci95_hi"] < 0:
                    row["verdict"] = "INFERIOR"
                else:
                    row["verdict"] = "COMPETITIVE_PARITY" if (row["ci95_lo"] <= 0 <= row["ci95_hi"]) else "INCONCLUSIVE"
            reg_secondary.extend(rows_s)

    efficiency_summary = {}
    for fw in all_fws:
        ef_out: dict[str, Any] = {
            "attempted_folds": attempted[fw],
            "completed_folds": completed[fw],
            "completion_rate": round(completed[fw] / max(1, attempted[fw]), 4),
            "status_counts": dict(status_counts[fw]),
        }
        for k, vals in eff[fw].items():
            svals = sorted(vals)
            ef_out[f"{k}_median"] = round(svals[len(svals) // 2], 3)
            ef_out[f"{k}_max"] = round(svals[-1], 3)
        efficiency_summary[fw] = ef_out

    agg = {
        "reference": args.reference,
        "total_records": len(records),
        "total_failures": len(failures),
        "efficiency_summary": efficiency_summary,
        "paired_comparisons": comparisons,
        "regression_scale_invariant_secondary": reg_secondary,
    }
    (out_dir / "BENCHMARK_RESULTS_AGGREGATED.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# AMDE V8 Track-A Independent AutoML Benchmark — Statistical Report",
        "",
        f"- **Reference system:** `{args.reference}`",
        f"- **Total fold-runs processed:** `{len(records)}` (failures/non-OK: `{len(failures)}`)",
        "- **Inference unit:** Clustered per-task mean across folds `0, 1, 2` (Holm-Bonferroni `alpha=0.05`, 10,000-resample paired bootstrap CI95, W/T/L tol=`1e-4`).",
        "- **Orientation:** `mean_advantage_ref > 0` means `reference` outperformed the contender.",
        "",
        "## 1. Predictive Quality — Paired Comparisons",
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
                "## 1b. Regression Scale-Invariant Sensitivity Check (`log_rmse_ratio` & `R2`)",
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
    lines.extend(
        [
            "",
            "## 2. Efficiency & Reliability (Reported Separately)",
            "",
            "| System | Completed / Attempted | Completion | Median Fit (s) | Median Batch Pred (ms) | Median Peak RSS (MiB) | Status Counts |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for fw in all_fws:
        ef_f = efficiency_summary[fw]
        lines.append(
            f"| `{fw}` | {ef_f['completed_folds']}/{ef_f['attempted_folds']} | {ef_f['completion_rate']:.1%} | "
            f"{ef_f.get('fit_time_s_median', 'N/A')} | {ef_f.get('predict_batch_ms_median', 'N/A')} | "
            f"{ef_f.get('peak_rss_mib_median', 'N/A')} | `{ef_f['status_counts']}` |"
        )
    (out_dir / "BENCHMARK_STATISTICAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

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

        # Win / Tie / Loss stacked horizontal bars for reference vs each contender.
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
            fig.suptitle(f"Track-A W/T/L vs {args.reference}", fontsize=11)
            fig.tight_layout(rect=[0, 0.06, 1, 0.95])
            fig.savefig(plots_dir / "win_tie_loss.png", dpi=140, bbox_inches="tight")
            plt.close(fig)

        # Efficiency & memory Pareto scatter (strictly separate from predictive quality).
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        for fw in all_fws:
            ef_f = efficiency_summary[fw]
            ft = ef_f.get("fit_time_s_median")
            rm = ef_f.get("peak_rss_mib_median")
            if ft is None or rm is None:
                continue
            color = "#1565c0" if fw == args.reference else ("#616161" if fw.startswith("sklearn_") else "#d84315")
            ax.scatter(ft, rm, s=90, color=color, zorder=3)
            ax.annotate(fw, (ft, rm), xytext=(6, 4), textcoords="offset points", fontsize=8)
        ax.set_xlabel("Median Fit Time (s) — lower faster")
        ax.set_ylabel("Median Container cgroup memory.peak (MiB) — lower lighter")
        ax.set_title("Track-A Efficiency Profile (2 vCPU / 2 GiB / 0 Swap, Separate from Quality)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(plots_dir / "efficiency_memory_latency.png", dpi=140)
        plt.close(fig)
    except Exception:
        pass

    print(f"ANALYZED records={len(records)} failures={len(failures)} comparisons={len(comparisons)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
