#!/usr/bin/env python3
"""Clean-room standalone reproduction script for AMDE-GC2-ULTIMATE-001 forensic audit.

Reads ONLY the sanitized CSV/JSON files inside ``./data/`` (zero D1/R2/network/host-path dependencies).
Reproduces every leaderboard table, diagnostic label-normalized sensitivity analysis,
category breakdown, pairwise Holm-Bonferroni test, bootstrap rank-stability probability,
and scheduler positional-distribution audit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy import stats


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _bt_mle(pw: dict[str, dict[str, float]], max_iter: int = 500, tol: float = 1e-10, laplace: float = 1e-4) -> dict[str, float]:
    es = sorted(pw.keys())
    n = len(es)
    if n == 0:
        return {}
    if n == 1:
        return {es[0]: 1500.0}
    idx = {e: i for i, e in enumerate(es)}
    w = np.zeros((n, n), dtype=np.float64)
    for a in es:
        for b, val in pw[a].items():
            if a != b:
                w[idx[a], idx[b]] = float(val) + laplace
    nm = w + w.T
    wi = np.sum(w, axis=1)
    pi = np.ones(n, dtype=np.float64)
    for _ in range(max_iter):
        po = pi.copy()
        dm = pi[:, None] + pi[None, :]
        np.fill_diagonal(dm, 1.0)
        pi = wi / np.maximum(np.sum(nm / dm, axis=1), 1e-15)
        pi = pi / np.exp(np.mean(np.log(np.maximum(pi, 1e-15))))
        if np.max(np.abs(pi - po)) < tol:
            break
    r = 1500.0 + 400.0 * np.log10(np.maximum(pi, 1e-15))
    r = r - np.mean(r) + 1500.0
    return {e: round(float(r[idx[e]]), 1) for e in es}


def _cluster_boot_ci(vals: list[float], reps: int = 2000, seed: int = 42, conf: float = 0.95) -> tuple[float, float]:
    if len(vals) <= 1:
        v = float(vals[0]) if vals else 0.0
        return round(v, 6), round(v, 6)
    import random

    rng = random.Random(seed)
    k = len(vals)
    bs = [sum(vals[rng.randrange(k)] for _ in range(k)) / k for _ in range(reps)]
    bs.sort()
    tail = (1.0 - conf) / 2.0
    lo = bs[max(0, int(np.floor(tail * (reps - 1))))]
    hi = bs[min(reps - 1, int(np.ceil((1.0 - tail) * (reps - 1))))]
    return round(float(lo), 6), round(float(hi), 6)


def _mc_sign_flip(diffs: np.ndarray, reps: int = 20000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(float(diffs.mean()))
    flips = rng.choice([-1.0, 1.0], size=(reps, len(diffs)))
    return float((np.sum(np.abs((flips * diffs).mean(axis=1)) >= obs - 1e-12) + 1) / (reps + 1))


def _holm(pmap: dict[str, float]) -> dict[str, float]:
    items = sorted(pmap.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    prev = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, p * (m - i)))
        out[k] = round(float(adj), 6)
        prev = adj
    return out


def _score_stage(rows: list[dict[str, str]], all_rows: list[dict[str, str]], stage_name: str, diag_map: dict[tuple[str, str, str, int], dict[str, str]] | None = None) -> dict:
    sub = [r for r in rows if r["stage"] == stage_name]
    entrants = sorted({r["entrant_id"] for r in sub})
    datasets = sorted({r["dataset_id"] for r in sub})
    cells = sorted({(r["dataset_id"], int(r["seed"])) for r in sub})
    cat_of = {r["dataset_id"]: r["category"] for r in sub}

    valid_by_ds: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    valid_by_cell: dict[tuple[str, int], dict[str, float]] = defaultdict(dict)
    valid_t: dict[str, list[float]] = defaultdict(list)
    all_t: dict[str, list[float]] = defaultdict(list)
    fit_t: dict[str, list[float]] = defaultdict(list)
    ok_cnt: Counter[str] = Counter()
    fail_cnt: Counter[str] = Counter()
    all_stage_ok: Counter[str] = Counter()

    for r in all_rows:
        e = r["entrant_id"]
        if r["state"] == "COMPLETED":
            all_stage_ok[e] += 1
        elif diag_map and r["error_class"] == "INVALID_ARTIFACT":
            d = diag_map.get((r["stage"], e, r["dataset_id"], int(r["seed"])))
            if d and d["status"] == "ok":
                all_stage_ok[e] += 1

    for r in sub:
        e, d, s = r["entrant_id"], r["dataset_id"], int(r["seed"])
        ts = float(r["train_time_s"]) if r["train_time_s"] != "" else 0.0
        if r["state"] == "COMPLETED" and r["skill_score"] != "":
            sk = float(r["skill_score"])
            valid_by_ds[d][e].append(sk)
            valid_by_cell[(d, s)][e] = sk
            valid_t[e].append(ts)
            all_t[e].append(ts)
            if r["reported_train_time_s"] != "":
                fit_t[e].append(float(r["reported_train_time_s"]))
            ok_cnt[e] += 1
        elif diag_map and r["error_class"] == "INVALID_ARTIFACT" and (stage_name, e, d, s) in diag_map and diag_map[(stage_name, e, d, s)]["status"] == "ok":
            dr = diag_map[(stage_name, e, d, s)]
            sk = float(dr["skill_score"])
            ht = float(dr["host_wall_time_s"])
            valid_by_ds[d][e].append(sk)
            valid_by_cell[(d, s)][e] = sk
            valid_t[e].append(ht)
            all_t[e].append(ht)
            fit_t[e].append(float(dr["train_time_s"]))
            ok_cnt[e] += 1
        else:
            all_t[e].append(ts)
            fail_cnt[e] += 1

    ds_means: dict[str, dict[str, float]] = defaultdict(dict)
    ranks_ds: dict[str, list[float]] = defaultdict(list)
    pw_ds: dict[str, dict[str, float]] = {a: {b: 0.0 for b in entrants if b != a} for a in entrants}

    ds_mat = np.full((len(datasets), len(entrants)), np.nan)
    for di, d in enumerate(datasets):
        ve = []
        for ei, e in enumerate(entrants):
            if valid_by_ds[d][e]:
                m = mean(valid_by_ds[d][e])
                ds_means[e][d] = m
                ds_mat[di, ei] = m
                ve.append((e, m))
        fe = [e for e in entrants if e not in dict(ve)]
        ordered = sorted(ve, key=lambda kv: kv[1], reverse=True)
        i = 0
        while i < len(ordered):
            j = i + 1
            while j < len(ordered) and abs(ordered[i][1] - ordered[j][1]) <= 1e-9:
                j += 1
            ar = sum(range(i + 1, j + 1)) / (j - i)
            for k in range(i, j):
                ranks_ds[ordered[k][0]].append(ar)
            i = j
        if fe:
            far = sum(range(len(ordered) + 1, len(ordered) + len(fe) + 1)) / len(fe)
            for e in fe:
                ranks_ds[e].append(far)
        vl = dict(ordered)
        part = [e for e, _ in ordered] + fe
        for ia, a in enumerate(part):
            for b in part[ia + 1 :]:
                va, vb = vl.get(a), vl.get(b)
                if va is not None and vb is not None:
                    if va - vb > 1e-9:
                        pw_ds[a][b] += 1.0
                    elif vb - va > 1e-9:
                        pw_ds[b][a] += 1.0
                    else:
                        pw_ds[a][b] += 0.5
                        pw_ds[b][a] += 0.5
                elif va is not None:
                    pw_ds[a][b] += 1.0
                elif vb is not None:
                    pw_ds[b][a] += 1.0
                else:
                    pw_ds[a][b] += 0.5
                    pw_ds[b][a] += 0.5

    ranks_cell: dict[str, list[float]] = defaultdict(list)
    pw_cell: dict[str, dict[str, float]] = {a: {b: 0.0 for b in entrants if b != a} for a in entrants}
    for cell in cells:
        ve = [(e, valid_by_cell[cell][e]) for e in entrants if e in valid_by_cell[cell]]
        fe = [e for e in entrants if e not in valid_by_cell[cell]]
        ordered = sorted(ve, key=lambda kv: kv[1], reverse=True)
        i = 0
        while i < len(ordered):
            j = i + 1
            while j < len(ordered) and abs(ordered[i][1] - ordered[j][1]) <= 1e-9:
                j += 1
            ar = sum(range(i + 1, j + 1)) / (j - i)
            for k in range(i, j):
                ranks_cell[ordered[k][0]].append(ar)
            i = j
        if fe:
            far = sum(range(len(ordered) + 1, len(ordered) + len(fe) + 1)) / len(fe)
            for e in fe:
                ranks_cell[e].append(far)
        vl = dict(ordered)
        part = [e for e, _ in ordered] + fe
        for ia, a in enumerate(part):
            for b in part[ia + 1 :]:
                va, vb = vl.get(a), vl.get(b)
                if va is not None and vb is not None:
                    if va - vb > 1e-9:
                        pw_cell[a][b] += 1.0
                    elif vb - va > 1e-9:
                        pw_cell[b][a] += 1.0
                    else:
                        pw_cell[a][b] += 0.5
                        pw_cell[b][a] += 0.5
                elif va is not None:
                    pw_cell[a][b] += 1.0
                elif vb is not None:
                    pw_cell[b][a] += 1.0
                else:
                    pw_cell[a][b] += 0.5
                    pw_cell[b][a] += 0.5

    bt_ds = _bt_mle(pw_ds)
    bt_cell = _bt_mle(pw_cell)

    # Bootstrap rank probabilities (5000 dataset resamples)
    rank_mat = np.zeros_like(ds_mat)
    for di in range(len(datasets)):
        row = ds_mat[di]
        ok = np.where(~np.isnan(row))[0]
        bad = np.where(np.isnan(row))[0]
        osrt = ok[np.argsort(-row[ok])]
        i = 0
        while i < len(osrt):
            j = i + 1
            while j < len(osrt) and abs(row[osrt[i]] - row[osrt[j]]) <= 1e-9:
                j += 1
            ar = (i + 1 + j) / 2.0
            for k in range(i, j):
                rank_mat[di, osrt[k]] = ar
            i = j
        if len(bad) > 0:
            ar = (len(osrt) + 1 + len(entrants)) / 2.0
            rank_mat[di, bad] = ar

    rng = np.random.default_rng(42)
    b_reps = 5000
    top1 = np.zeros(len(entrants))
    top3 = np.zeros(len(entrants))
    top4 = np.zeros(len(entrants))
    for _ in range(b_reps):
        idx = rng.integers(0, len(datasets), size=len(datasets))
        ord_e = np.argsort(rank_mat[idx].mean(axis=0))
        top1[ord_e[0]] += 1
        top3[ord_e[:3]] += 1
        top4[ord_e[:4]] += 1
    e_to_i = {e: i for i, e in enumerate(entrants)}

    cats = ["iid_classification", "iid_regression", "temporal_generalization", "grouped_generalization", "distribution_shift"]
    standings = []
    for e in entrants:
        vlist = [ds_means[e][d] for d in datasets if d in ds_means[e]]
        ci_lo, ci_hi = _cluster_boot_ci(vlist, reps=2000, seed=42)
        gen_ds = [d for d in datasets if cat_of[d] not in ("iid_classification", "iid_regression")]
        gen_vals = [ds_means[e][d] for d in gen_ds if d in ds_means[e]]
        cat_means = {}
        for c in cats:
            cds = [d for d in datasets if cat_of[d] == c]
            cvals = [ds_means[e][d] for d in cds if d in ds_means[e]]
            cat_means[c] = {"mean": round(mean(cvals), 4) if cvals else None, "valid_ds": len(cvals), "total_ds": len(cds)}
        ei = e_to_i[e]
        denom = ok_cnt[e] + fail_cnt[e]
        standings.append({
            "entrant_id": e,
            "mean_rank_ds": round(mean(ranks_ds[e]), 4),
            "mean_rank_cell": round(mean(ranks_cell[e]), 4),
            "mean_skill_valid": round(mean(vlist), 6) if vlist else None,
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "fa_zero_mean": round(mean([ds_means[e].get(d, 0.0) for d in datasets]), 4),
            "fa_neg1_mean": round(mean([ds_means[e].get(d, -1.0) for d in datasets]), 4),
            "bt_ds": bt_ds[e],
            "bt_cell": bt_cell[e],
            "beyond_iid_mean": round(mean(gen_vals), 4) if gen_vals else None,
            "valid_runs": ok_cnt[e],
            "total_stage_runs": denom,
            "stage_completion_pct": round(100.0 * ok_cnt[e] / max(1, denom), 2),
            "all_stage_valid_runs": all_stage_ok[e],
            "all_stage_coverage_pct": round(100.0 * all_stage_ok[e] / 135.0, 2),
            "mean_wall_time_valid_s": round(mean(valid_t[e]), 2) if valid_t[e] else 0.0,
            "mean_wall_time_all_s": round(mean(all_t[e]), 2) if all_t[e] else 0.0,
            "mean_fit_time_valid_s": round(mean(fit_t[e]), 2) if fit_t[e] else 0.0,
            "p_rank_1_pct": round(100.0 * top1[ei] / b_reps, 2),
            "p_top_3_pct": round(100.0 * top3[ei] / b_reps, 2),
            "p_top_4_pct": round(100.0 * top4[ei] / b_reps, 2),
            "categories": cat_means,
        })

    standings.sort(key=lambda r: (r["mean_rank_ds"], -(r["mean_skill_valid"] or -999), r["entrant_id"]))
    for rank, row in enumerate(standings, 1):
        row["rank"] = rank

    # Pairwise vs rank-1 leader over shared valid datasets
    leader = standings[0]["entrant_id"]
    opps = [r["entrant_id"] for r in standings[1:] if r["stage_completion_pct"] >= 75.0]
    raw_p: dict[str, float] = {}
    pairwise: dict[str, dict] = {}
    for o in opps:
        sh = sorted(set(ds_means[leader]) & set(ds_means[o]))
        diffs = np.asarray([ds_means[leader][d] - ds_means[o][d] for d in sh], dtype=np.float64)
        p_sf = _mc_sign_flip(diffs)
        raw_p[o] = p_sf
        _, p_w = stats.wilcoxon(diffs) if len(diffs) >= 2 and np.any(np.abs(diffs) > 1e-12) else (0.0, 1.0)
        lo, hi = _cluster_boot_ci(diffs.tolist(), reps=2000, seed=42)
        pairwise[o] = {
            "n_shared_datasets": len(sh),
            "mean_diff": round(float(diffs.mean()), 6),
            "ci_low": lo,
            "ci_high": hi,
            "wins_leader": int(np.sum(diffs > 1e-9)),
            "wins_opponent": int(np.sum(diffs < -1e-9)),
            "p_sign_flip": round(p_sf, 6),
            "wilcoxon_p": round(float(p_w), 6),
        }
    adj = _holm(raw_p)
    for o, pa in adj.items():
        pairwise[o]["p_holm"] = pa

    return {
        "stage": stage_name,
        "mode": "DIAGNOSTIC_LABEL_NORMALIZED" if diag_map else "OFFICIAL_RECORDED",
        "n_datasets": len(datasets),
        "n_cells": len(cells),
        "leader": leader,
        "standings": standings,
        "pairwise_vs_leader": pairwise,
        "per_dataset_matrix": {d: {e: (round(ds_means[e][d], 6) if d in ds_means[e] else None) for e in entrants} for d in datasets},
    }


def reproduce(data_dir: Path) -> dict:
    runs = _load_csv(data_dir / "runs_sanitized.csv")
    diag_rows = _load_csv(data_dir / "diagnostic_label_normalized_rescore.csv")
    diag_map = {(r["stage"], r["entrant_id"], r["dataset_id"], int(r["seed"])): r for r in diag_rows}

    # Outcome counts per entrant (deduplicated to final attempt per task!)
    latest_by_task: dict[tuple[str, str, str, int], dict[str, str]] = {}
    for r in runs:
        k = (r["stage"], r["entrant_id"], r["dataset_id"], int(r["seed"]))
        if k not in latest_by_task or int(r["attempt_number"]) >= int(latest_by_task[k]["attempt_number"]):
            latest_by_task[k] = r
    final_rows = list(latest_by_task.values())

    outcomes_135: dict[str, dict[str, int]] = {}
    for e in sorted({r["entrant_id"] for r in final_rows}):
        c: Counter[str] = Counter()
        for r in final_rows:
            if r["entrant_id"] != e:
                continue
            if r["stage"] in ("stage_c_robustness", "stage_d_independent_replay"):
                c["STAGE_CD_FALSE_LEAKAGE"] += 1
            elif r["state"] == "COMPLETED":
                c["VALID"] += 1
            else:
                c[r["error_class"] or "UNKNOWN_FAILURE"] += 1
        outcomes_135[e] = dict(sorted(c.items()))

    # Scheduler position histogram across all 1,350 tasks
    pos_hist: dict[str, list[int]] = {}
    for e in sorted({r["entrant_id"] for r in final_rows}):
        bins = [0] * 10
        for r in final_rows:
            if r["entrant_id"] == e and r["cohort_position"] != "":
                bins[int(r["cohort_position"]) - 1] += 1
        pos_hist[e] = bins

    return {
        "reconciliation": {
            "total_run_attempts": len(runs),
            "unique_scheduled_tasks": len(final_rows),
            "completed_tasks": sum(1 for r in final_rows if r["state"] == "COMPLETED"),
            "failed_tasks": sum(1 for r in final_rows if r["state"] != "COMPLETED"),
            "stage_c_d_false_leakage_tasks": sum(1 for r in final_rows if r["stage"] in ("stage_c_robustness", "stage_d_independent_replay") and r["error_class"] == "LEAKAGE_VIOLATION"),
            "stage_ab_invalid_artifact_tasks": sum(1 for r in final_rows if r["stage"] in ("stage_a_screening", "stage_b_confirmatory") and r["error_class"] == "INVALID_ARTIFACT"),
            "diagnostic_recoverable_ok": sum(1 for r in diag_rows if r["status"] == "ok"),
        },
        "stage_b_official": _score_stage(final_rows, final_rows, "stage_b_confirmatory", diag_map=None),
        "stage_b_diagnostic": _score_stage(final_rows, final_rows, "stage_b_confirmatory", diag_map=diag_map),
        "stage_a_official": _score_stage(final_rows, final_rows, "stage_a_screening", diag_map=None),
        "stage_a_diagnostic": _score_stage(final_rows, final_rows, "stage_a_screening", diag_map=diag_map),
        "outcomes_135_by_entrant": outcomes_135,
        "scheduler_positions_observed": pos_hist,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean-room GC2 forensic audit reproduction")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--verify-against", type=Path, default=None)
    args = parser.parse_args()

    result = reproduce(args.data_dir)
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        with args.out.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
    else:
        print(json.dumps(result["reconciliation"], indent=2))
        print("\nStage B Official:")
        for r in result["stage_b_official"]["standings"]:
            print(f"  #{r['rank']:2d} {r['entrant_id']:18s} MR={r['mean_rank_ds']:.4f} skill={r['mean_skill_valid']:.4f} BT={r['bt_ds']:.1f} comp={r['stage_completion_pct']:.1f}% cov={r['all_stage_coverage_pct']:.1f}%")
        print("\nStage B Diagnostic (label-normalized, exact same R2 blobs):")
        for r in result["stage_b_diagnostic"]["standings"]:
            print(f"  #{r['rank']:2d} {r['entrant_id']:18s} MR={r['mean_rank_ds']:.4f} skill={r['mean_skill_valid']:.4f} BT={r['bt_ds']:.1f} comp={r['stage_completion_pct']:.1f}% cov={r['all_stage_coverage_pct']:.1f}%")

    if args.verify_against:
        exp_bytes = args.verify_against.read_bytes()
        got_bytes = payload.encode("utf-8")
        exp_sha = hashlib.sha256(exp_bytes).hexdigest()
        got_sha = hashlib.sha256(got_bytes).hexdigest()
        ok = exp_sha == got_sha
        print(f"CLEAN_ROOM_VERIFY: match={ok} sha256={got_sha}")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
