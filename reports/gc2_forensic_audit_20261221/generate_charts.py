#!/usr/bin/env python3
"""Generate publication-grade, non-misleading charts directly from reproduced audit JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#F0E442"
C_GREY = "#7F7F7F"
C_DARK = "#222222"


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
    })


def _short(eid: str) -> str:
    return eid.replace("_automl", "").replace("_supervised", "").replace("_tabular", "").replace("_core", "").replace("_oss", "")


def fig01_ranks(res: dict, out_dir: Path) -> None:
    off = {r["entrant_id"]: r for r in res["stage_b_official"]["standings"]}
    diag = {r["entrant_id"]: r for r in res["stage_b_diagnostic"]["standings"]}
    order = [r["entrant_id"] for r in res["stage_b_diagnostic"]["standings"]]
    y = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for i, e in enumerate(order):
        r0, r1 = off[e]["mean_rank_ds"], diag[e]["mean_rank_ds"]
        color = C_GREEN if r1 < r0 - 0.1 else (C_VERM if e == "amde_v7_1_automl" else C_GREY)
        ax.plot([r0, r1], [i, i], color=color, lw=2.2, zorder=2)
        ax.scatter([r0], [i], color=C_GREY, s=75, marker="o", zorder=3, label="Official Recorded (Referee Bug)" if i == 0 else "")
        ax.scatter([r1], [i], color=C_BLUE if e != "amde_v7_1_automl" else C_VERM, s=85, marker="D", zorder=4, label="Diagnostic Rescore (Exact Same R2 Blobs)" if i == 0 else "")
        delta = r1 - r0
        x_txt = max(r0, r1) + 0.18
        ax.text(x_txt, i, f"{r0:.2f} → {r1:.2f} ({delta:+.2f})", va="center", fontsize=8.3, color=C_DARK)

    ax.set_yticks(y)
    ax.set_yticklabels([f"#{diag[e]['rank']}  {_short(e)}" for e in order])
    ax.invert_yaxis()
    ax.set_xlim(1.0, 10.6)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Mean Ordinal Rank across 30 Stage B Datasets (lower is better; full scale 1–10)")
    ax.set_title("GC2 Stage B Mean Rank: Official Recorded vs. Diagnostic Label-Normalized Rescore\n[NO-GO AUDIT — Sensitivity Only, No Retraining, Exact Same Frozen R2 Blobs]")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, fontsize=8.5)
    fig.savefig(out_dir / "01_primary_vs_diagnostic_ranks.png")
    plt.close(fig)


def fig02_skill_ci(res: dict, out_dir: Path) -> None:
    off = {r["entrant_id"]: r for r in res["stage_b_official"]["standings"]}
    diag = {r["entrant_id"]: r for r in res["stage_b_diagnostic"]["standings"]}
    order = [r["entrant_id"] for r in res["stage_b_diagnostic"]["standings"]]
    y = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    h = 0.34
    for i, e in enumerate(order):
        ro, rd = off[e], diag[e]
        ax.errorbar(ro["mean_skill_valid"], i - h / 2, xerr=[[ro["mean_skill_valid"] - ro["ci_low"]], [ro["ci_high"] - ro["mean_skill_valid"]]],
                    fmt="o", color=C_GREY, ecolor=C_GREY, elinewidth=1.8, capsize=3.5, markersize=5.5,
                    label=f"Official Recorded (valid runs only)" if i == 0 else "")
        c = C_VERM if e == "amde_v7_1_automl" else C_BLUE
        ax.errorbar(rd["mean_skill_valid"], i + h / 2, xerr=[[rd["mean_skill_valid"] - rd["ci_low"]], [rd["ci_high"] - rd["mean_skill_valid"]]],
                    fmt="D", color=c, ecolor=c, elinewidth=1.8, capsize=3.5, markersize=5.5,
                    label="Diagnostic Rescore (valid runs only; same R2 blobs)" if i == 0 else "")
        ax.text(max(ro["ci_high"], rd["ci_high"]) + 0.015, i,
                f"n={ro['valid_runs']}→{rd['valid_runs']}/60", va="center", fontsize=8.0, color=C_DARK)

    ax.axvline(0.0, color=C_DARK, lw=1.0, linestyle=":")
    ax.text(0.005, len(order) - 0.35, "0.0 = naive baseline", fontsize=7.5, color=C_GREY)
    ax.set_yticks(y)
    ax.set_yticklabels([_short(e) for e in order])
    ax.invert_yaxis()
    ax.set_xlim(0.0, 0.82)
    ax.set_xlabel("Mean Fixed-Baseline Skill Score with 95% Dataset-Cluster Bootstrap CI (2,000 reps)")
    ax.set_title("Stage B Predictive Quality Skill & 95% CI (Official vs. Diagnostic Rescore)\nNote: Overlapping CIs show substantial uncertainty; incomplete entrants suffer survivorship bias")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=8.2)
    fig.savefig(out_dir / "02_stage_b_skill_with_ci.png")
    plt.close(fig)


def fig03_outcomes(res: dict, out_dir: Path) -> None:
    out_map = res["outcomes_135_by_entrant"]
    order = [r["entrant_id"] for r in res["stage_b_official"]["standings"]]
    cats = [
        ("VALID", "Valid (Stage A+B)", C_GREEN),
        ("INVALID_ARTIFACT", "Invalid Artifact (Referee Bug)", C_ORANGE),
        ("TIMEOUT", "Timeout (Hard Wall Cap)", C_VERM),
        ("MODEL_FAILURE", "Model Failure / Exit 125", C_PURPLE),
        ("MISSING_PROBABILITIES", "Missing Probabilities", C_SKY),
        ("STAGE_CD_FALSE_LEAKAGE", "Stage C+D False Leakage", "#B0B0B0"),
    ]
    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    y = np.arange(len(order))
    left = np.zeros(len(order))
    for key, lbl, col in cats:
        vals = np.array([out_map[e].get(key, 0) for e in order], dtype=float)
        hatch = "//" if key == "STAGE_CD_FALSE_LEAKAGE" else None
        ax.barh(y, vals, left=left, color=col, edgecolor="white", linewidth=0.5, height=0.68, label=lbl, hatch=hatch)
        for i, v in enumerate(vals):
            if v >= 9:
                ax.text(left[i] + v / 2, i, f"{int(v)}", ha="center", va="center", fontsize=7.6, color="white" if col in (C_GREEN, C_VERM, C_PURPLE) else C_DARK, fontweight="bold")
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels([_short(e) for e in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 138)
    ax.set_xlabel("Scheduled Tasks per Entrant (Full Protocol Total = 135: 64 A + 60 B + 8 C + 3 D)")
    ax.set_title("Execution Outcome Reconciliation Across All 1,350 Scheduled Tasks\nExplains Why 100% Stage B Completion Equals 91.85% All-Stage Coverage (124 / 135)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=True, fontsize=8.3)
    fig.savefig(out_dir / "03_completion_vs_coverage.png")
    plt.close(fig)


def fig04_runtime(res: dict, out_dir: Path) -> None:
    rows = res["stage_b_official"]["standings"]
    order = sorted(rows, key=lambda r: r["mean_wall_time_all_s"])
    y = np.arange(len(order))
    h = 0.26
    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    fit = [r["mean_fit_time_valid_s"] for r in order]
    wall_v = [r["mean_wall_time_valid_s"] for r in order]
    wall_a = [r["mean_wall_time_all_s"] for r in order]
    ax.barh(y - h, fit, height=h, color=C_SKY, label="In-container fit+infer (valid runs)")
    ax.barh(y, wall_v, height=h, color=C_BLUE, label="Host wall time (valid runs, incl. startup)")
    ax.barh(y + h, wall_a, height=h, color=C_VERM, label="Host wall time (ALL 60 attempts, incl. timeouts)")
    ax.axvline(120.0, color=C_DARK, linestyle="--", lw=1.2, label="Stage B mean nominal budget (120.0s)")
    ax.set_yticks(y)
    ax.set_yticklabels([_short(r["entrant_id"]) for r in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 195)
    ax.set_xlabel("Mean Time per Stage B Run (seconds; full axis starting at 0)")
    ax.set_title("Stage B Runtime Decomposition: Fit Time vs. Container Overhead vs. All-Attempt Wall Time\nValid-only averages hide timeout cost for slow entrants (e.g., tpot2: 116.6s valid vs 140.3s all)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=8.0)
    fig.savefig(out_dir / "04_runtime_and_overhead.png")
    plt.close(fig)


def fig05_categories(res: dict, out_dir: Path) -> None:
    rows = res["stage_b_diagnostic"]["standings"]
    cats = ["iid_classification", "iid_regression", "temporal_generalization", "grouped_generalization", "distribution_shift"]
    cat_labels = ["IID Cls\n(10d)", "IID Reg\n(10d)", "Temporal\n(4d)", "Grouped\n(3d)", "Shift\n(3d)"]
    mat = np.full((len(rows), len(cats)), np.nan)
    ann = []
    for i, r in enumerate(rows):
        arow = []
        for j, c in enumerate(cats):
            ci = r["categories"][c]
            if ci["mean"] is not None:
                mat[i, j] = ci["mean"]
                arow.append(f"{ci['mean']:.2f}\n({ci['valid_ds']}/{ci['total_ds']})")
            else:
                arow.append(f"N/A\n(0/{ci['total_ds']})")
        ann.append(arow)

    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    cmap = plt.cm.RdYlBu.copy()
    cmap.set_bad("#E5E5E5")
    im = ax.imshow(mat, cmap=cmap, vmin=-0.1, vmax=0.95, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cats)):
            val = mat[i, j]
            tc = "white" if (not np.isnan(val) and (val < 0.08 or val > 0.78)) else C_DARK
            ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=8.0, color=tc, fontweight="bold" if rows[i]["entrant_id"] == "amde_v7_1_automl" else "normal")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cat_labels)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"#{r['rank']} {_short(r['entrant_id'])}" for r in rows])
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Mean Fixed-Baseline Skill Score")
    ax.set_title("Stage B Category Performance Heatmap (Diagnostic Label-Normalized Rescore)\nGrey cells = 0 valid datasets; valid/total dataset counts shown in parentheses")
    fig.savefig(out_dir / "05_category_heatmap.png")
    plt.close(fig)


def fig06_per_dataset(res: dict, out_dir: Path) -> None:
    ds_mat_d = res["stage_b_diagnostic"]["per_dataset_matrix"]
    entrants = [r["entrant_id"] for r in res["stage_b_diagnostic"]["standings"]]
    datasets = sorted(ds_mat_d.keys())
    mat = np.full((len(datasets), len(entrants)), np.nan)
    for di, d in enumerate(datasets):
        for ei, e in enumerate(entrants):
            v = ds_mat_d[d][e]
            if v is not None:
                mat[di, ei] = v

    fig, ax = plt.subplots(figsize=(10.2, 8.6))
    cmap = plt.cm.RdYlBu.copy()
    cmap.set_bad("#E0E0E0")
    im = ax.imshow(mat, cmap=cmap, vmin=-0.5, vmax=1.0, aspect="auto")
    for di in range(len(datasets)):
        for ei in range(len(entrants)):
            v = mat[di, ei]
            if np.isnan(v):
                ax.text(ei, di, "×", ha="center", va="center", fontsize=8.0, color="#555555")
            else:
                tc = "white" if (v < -0.15 or v > 0.80) else C_DARK
                ax.text(ei, di, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color=tc)
    ax.set_xticks(range(len(entrants)))
    ax.set_xticklabels([_short(e) for e in entrants], rotation=28, ha="right")
    ax.set_yticks(range(len(datasets)))
    ax.set_yticklabels([d.replace("oml_", "") for d in datasets], fontsize=7.6)
    cbar = fig.colorbar(im, ax=ax, shrink=0.65)
    cbar.set_label("Fixed-Baseline Skill Score (clipped [-0.5, 1.0] color scale)")
    ax.set_title("Per-Dataset Stage B Skill Matrix (30 Datasets × 10 Entrants; Diagnostic Rescore)\n'×' = no valid run (failure/timeout/missing proba); notice oml_eucalyptus_temporal & oml_pendigits")
    fig.savefig(out_dir / "06_per_dataset_heatmap.png")
    plt.close(fig)


def fig07_sensitivity(res: dict, out_dir: Path) -> None:
    off = {r["entrant_id"]: r for r in res["stage_b_official"]["standings"]}
    diag = {r["entrant_id"]: r for r in res["stage_b_diagnostic"]["standings"]}
    entrants = [r["entrant_id"] for r in res["stage_b_official"]["standings"]]

    def _to_ranks(vals: dict[str, float], higher: bool = False) -> dict[str, int]:
        s = sorted(entrants, key=lambda e: (-vals[e] if higher else vals[e], e))
        return {e: i + 1 for i, e in enumerate(s)}

    schemes = {
        "Official\nMR (30d)": _to_ranks({e: off[e]["mean_rank_ds"] for e in entrants}),
        "Official\nMR (60c)": _to_ranks({e: off[e]["mean_rank_cell"] for e in entrants}),
        "Official\nValidMean": _to_ranks({e: off[e]["mean_skill_valid"] for e in entrants}, higher=True),
        "Official\nFA (0)": _to_ranks({e: off[e]["fa_zero_mean"] for e in entrants}, higher=True),
        "Official\nFA (-1)": _to_ranks({e: off[e]["fa_neg1_mean"] for e in entrants}, higher=True),
        "Official\nBT (30d)": _to_ranks({e: off[e]["bt_ds"] for e in entrants}, higher=True),
        "Diag Rescore\nMR (30d)": _to_ranks({e: diag[e]["mean_rank_ds"] for e in entrants}),
        "Diag Rescore\nValidMean": _to_ranks({e: diag[e]["mean_skill_valid"] for e in entrants}, higher=True),
    }
    labels = list(schemes.keys())
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    palette = [C_BLUE, C_SKY, C_VERM, C_ORANGE, C_GREEN, C_PURPLE, "#8856A7", "#31A354", "#999999", "#222222"]
    for i, e in enumerate(entrants):
        ys = [schemes[l][e] for l in labels]
        lw = 3.0 if e in ("amde_v7_1_automl", "mljar_supervised", "h2o_automl_oss") else 1.5
        alpha = 0.98 if e in ("amde_v7_1_automl", "mljar_supervised", "h2o_automl_oss", "lightautoml", "autogluon_tabular", "flaml_automl") else 0.55
        ax.plot(x, ys, marker="o", lw=lw, alpha=alpha, color=palette[i % len(palette)], label=_short(e))
        ax.text(len(labels) - 0.88, ys[-1], f" {_short(e)}", va="center", fontsize=7.6, color=palette[i % len(palette)], fontweight="bold" if e in ("amde_v7_1_automl", "mljar_supervised") else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_yticks(range(1, 11))
    ax.invert_yaxis()
    ax.set_xlim(-0.2, len(labels) - 0.1)
    ax.set_ylabel("Standing (1 = best, 10 = worst)")
    ax.set_title("Ranking Sensitivity Across 8 Scoring / Failure-Handling Schemes\nHighlights Instability Under Referee Defect & Survivorship Bias (NO-GO Justification)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.savefig(out_dir / "07_ranking_sensitivity.png")
    plt.close(fig)


def fig08_bootstrap(res: dict, out_dir: Path) -> None:
    off = res["stage_b_official"]["standings"]
    diag = res["stage_b_diagnostic"]["standings"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9), sharey=True)
    for ax, rows, title in [
        (axes[0], off, "Official Recorded (Referee Bug Active)"),
        (axes[1], diag, "Diagnostic Rescore (Same R2 Blobs)"),
    ]:
        top_rows = rows[:6]
        x = np.arange(len(top_rows))
        w = 0.25
        ax.bar(x - w, [r["p_rank_1_pct"] for r in top_rows], width=w, color=C_BLUE, label="P(Rank #1)")
        ax.bar(x, [r["p_top_3_pct"] for r in top_rows], width=w, color=C_GREEN, label="P(Rank ≤ #3)")
        ax.bar(x + w, [r["p_top_4_pct"] for r in top_rows], width=w, color=C_ORANGE, label="P(Rank ≤ #4)")
        ax.set_xticks(x)
        ax.set_xticklabels([_short(r["entrant_id"]) for r in top_rows], rotation=22, ha="right")
        ax.set_ylim(0, 108)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Bootstrap Probability (%) across 5,000 Resamples")
    axes[1].legend(loc="upper right", frameon=True, fontsize=8.2)
    fig.suptitle("Bootstrap Rank-Probability Stability (Top 6 Entrants; 30-Dataset Cluster Resampling)", fontweight="bold", y=1.02)
    fig.savefig(out_dir / "08_bootstrap_rank_stability.png")
    plt.close(fig)


def fig09_scheduler(res: dict, summary: dict, out_dir: Path) -> None:
    obs = res["scheduler_positions_observed"]
    neutral = summary.get("neutral_scheduler_reference") or {}
    entrants = sorted(obs.keys())
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.9), sharey=True)
    for ax, data, title in [
        (axes[0], obs, "Observed: AMDE-GC2-ULTIMATE-001\n(LEGACY_FIXED_ORDER — Zero Rotation)"),
        (axes[1], neutral, "PR #36 Reference: 2.2.0-neutral-balanced-latin\n(Balanced Block-Cyclic Latin Rotation)"),
    ]:
        mat = np.array([data.get(e, [0] * 10) for e in entrants], dtype=float)
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=135, aspect="auto")
        for i in range(len(entrants)):
            for j in range(10):
                v = int(mat[i, j])
                if v > 0:
                    ax.text(j, i, str(v), ha="center", va="center", fontsize=7.5, color="white" if v > 65 else C_DARK, fontweight="bold")
        ax.set_xticks(range(10))
        ax.set_xticklabels([f"P{p}" for p in range(1, 11)])
        ax.set_title(title, fontsize=10.5)
    axes[0].set_yticks(range(len(entrants)))
    axes[0].set_yticklabels([_short(e) for e in entrants])
    fig.colorbar(im, ax=axes, shrink=0.82, label="Cohorts Assigned to Position (out of 135)")
    fig.suptitle("Scheduler Cohort-Position Exposure Audit (135 Cohorts × 10 Positions)", fontweight="bold", y=1.03)
    fig.savefig(out_dir / "09_scheduler_position_audit.png")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-json", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    _style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    res = json.loads(args.results_json.read_text(encoding="utf-8"))
    summary = json.loads(args.summary_json.read_text(encoding="utf-8"))

    fig01_ranks(res, args.out_dir)
    fig02_skill_ci(res, args.out_dir)
    fig03_outcomes(res, args.out_dir)
    fig04_runtime(res, args.out_dir)
    fig05_categories(res, args.out_dir)
    fig06_per_dataset(res, args.out_dir)
    fig07_sensitivity(res, args.out_dir)
    fig08_bootstrap(res, args.out_dir)
    fig09_scheduler(res, summary, args.out_dir)
    print(f"Generated 9 charts in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
