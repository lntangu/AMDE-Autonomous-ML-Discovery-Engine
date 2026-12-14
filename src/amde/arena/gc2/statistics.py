"""Pre-registered GC2 evaluation metrics, order-invariant Bradley-Terry MLE, and 8-board ranking."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import mean, median
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)

from ..statistics.bootstrap import clustered_bootstrap_mean_ci
from ..statistics.multiple_comparisons import adjust_holm
from ..statistics.paired_tests import paired_cluster_comparison
from .protocol import GC2Verdict


def _compute_ece(y_true_bin: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error for binary probabilities."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true_bin))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if np.any(mask):
            acc = float(np.mean(y_true_bin[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def evaluate_gc2_predictions(
    *,
    task_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    y_train: np.ndarray | None = None,
    primary_metric: str | None = None,
) -> dict[str, Any]:
    """Compute GC2 metrics with scale-invariant regression skill and strict no-substitution rules."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)

    if task_type == "regression":
        y_tf = y_t.astype(np.float64)
        y_pf = y_p.astype(np.float64)
        rmse = float(root_mean_squared_error(y_tf, y_pf))
        mae = float(mean_absolute_error(y_tf, y_pf))
        r2 = float(r2_score(y_tf, y_pf)) if len(y_tf) >= 2 and np.std(y_tf) > 1e-12 else 0.0
        baseline_mean = float(np.mean(y_train.astype(np.float64))) if y_train is not None and len(y_train) > 0 else float(np.mean(y_tf))
        rmse_dummy = float(np.sqrt(np.mean((y_tf - baseline_mean) ** 2)))
        if rmse_dummy <= 1e-12:
            norm_rmse_skill = 1.0 if rmse <= 1e-12 else -1.0
        else:
            norm_rmse_skill = float(np.clip(1.0 - rmse / rmse_dummy, -1.0, 1.0))

        eff_metric = primary_metric or "norm_rmse_skill"
        primary_val = norm_rmse_skill if eff_metric == "norm_rmse_skill" else (-rmse if eff_metric == "neg_rmse" else r2)
        return {
            "status": "ok",
            "primary_metric_name": eff_metric,
            "primary_score": round(primary_val, 6),
            "norm_rmse_skill": round(norm_rmse_skill, 6),
            "rmse": round(rmse, 6),
            "mae": round(mae, 6),
            "r2": round(r2, 6),
        }

    eff_metric = primary_metric or ("roc_auc" if task_type == "binary" else "neg_log_loss")
    acc = float(accuracy_score(y_t, y_p))
    bal_acc = float(balanced_accuracy_score(y_t, y_p))
    f1_mac = float(f1_score(y_t, y_p, average="macro", zero_division=0))

    roc_auc: float | None = None
    pr_auc: float | None = None
    ll: float | None = None
    brier: float | None = None
    ece: float | None = None

    if y_proba is not None:
        probs = np.asarray(y_proba, dtype=np.float64)
        if probs.ndim == 2 and probs.shape[1] >= 2 and np.all(np.isfinite(probs)):
            probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
            probs = probs / np.sum(probs, axis=1, keepdims=True)
            classes = np.unique(y_t)
            try:
                ll_labels = np.arange(probs.shape[1]) if np.issubdtype(y_t.dtype, np.integer) and int(np.max(y_t)) < probs.shape[1] and int(np.min(y_t)) >= 0 else classes
                ll = float(log_loss(y_t, probs, labels=ll_labels))
            except Exception:
                ll = None
            if task_type == "binary" and probs.shape[1] == 2 and len(classes) == 2:
                pos_label = classes[-1]
                y_bin = (y_t == pos_label).astype(np.int64)
                try:
                    roc_auc = float(roc_auc_score(y_bin, probs[:, 1]))
                except Exception:
                    roc_auc = None
                try:
                    pr_auc = float(average_precision_score(y_bin, probs[:, 1]))
                except Exception:
                    pr_auc = None
                try:
                    brier = float(brier_score_loss(y_bin, probs[:, 1]))
                    ece = _compute_ece(y_bin, probs[:, 1])
                except Exception:
                    brier = None
                    ece = None
            elif probs.shape[1] > 2 and len(classes) >= 2:
                try:
                    roc_auc = float(roc_auc_score(y_t, probs, multi_class="ovr", average="macro"))
                except Exception:
                    roc_auc = None

    # Strict no-substitution rule: probabilistic pre-registered metrics fail cleanly if probabilities missing
    metric_lookup: dict[str, float | None] = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "neg_log_loss": (-ll if ll is not None else None),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "f1_macro": f1_mac,
    }
    primary_val = metric_lookup.get(eff_metric)
    if primary_val is None or not math.isfinite(primary_val):
        fail_status = "undefined_metric" if y_proba is not None else "missing_probabilities"
        return {
            "status": fail_status,
            "primary_metric_name": eff_metric,
            "primary_score": None,
            "accuracy": round(acc, 6),
            "balanced_accuracy": round(bal_acc, 6),
            "f1_macro": round(f1_mac, 6),
            "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
            "pr_auc": round(pr_auc, 6) if pr_auc is not None else None,
            "log_loss": round(ll, 6) if ll is not None else None,
            "brier_score": round(brier, 6) if brier is not None else None,
            "ece": round(ece, 6) if ece is not None else None,
        }

    return {
        "status": "ok",
        "primary_metric_name": eff_metric,
        "primary_score": round(float(primary_val), 6),
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "f1_macro": round(f1_mac, 6),
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 6) if pr_auc is not None else None,
        "log_loss": round(ll, 6) if ll is not None else None,
        "brier_score": round(brier, 6) if brier is not None else None,
        "ece": round(ece, 6) if ece is not None else None,
    }


def compute_bradley_terry_mle(
    pairwise_wins: Mapping[str, Mapping[str, float]],
    *,
    max_iter: int = 500,
    tol: float = 1e-10,
    laplace: float = 1e-4,
) -> dict[str, float]:
    """Compute strictly order-invariant Bradley-Terry ratings via MM fixed-point iteration."""
    entrants = sorted(pairwise_wins.keys())
    n = len(entrants)
    if n == 0:
        return {}
    if n == 1:
        return {entrants[0]: 1500.0}

    idx = {e: i for i, e in enumerate(entrants)}
    w = np.zeros((n, n), dtype=np.float64)
    for a in entrants:
        for b, val in pairwise_wins.get(a, {}).items():
            if b in idx and a != b:
                w[idx[a], idx[b]] = float(val) + laplace
    n_matches = w + w.T
    wins_i = np.sum(w, axis=1)

    pi = np.ones(n, dtype=np.float64)
    for _ in range(max_iter):
        pi_old = pi.copy()
        denom_mat = pi[:, None] + pi[None, :]
        np.fill_diagonal(denom_mat, 1.0)
        inv_sum = np.sum(n_matches / denom_mat, axis=1)
        pi = wins_i / np.maximum(inv_sum, 1e-15)
        pi = pi / np.exp(np.mean(np.log(np.maximum(pi, 1e-15))))
        if np.max(np.abs(pi - pi_old)) < tol:
            break

    ratings = 1500.0 + 400.0 * np.log10(np.maximum(pi, 1e-15))
    ratings = ratings - np.mean(ratings) + 1500.0
    return {e: round(float(ratings[idx[e]]), 1) for e in entrants}


def _normalize_records_per_dataset(
    records: Sequence[Mapping[str, Any]],
    *,
    failure_floor: float = -0.05,
) -> list[dict[str, Any]]:
    """Normalize completed scores to [0, 1] per dataset_id; assign penalized floor strictly below 0 to failures."""
    by_ds: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        if rec.get("status") == "ok" and isinstance(rec.get("score"), (int, float)) and math.isfinite(float(rec["score"])):
            by_ds[str(rec["dataset_id"])].append(float(rec["score"]))

    bounds = {ds: (min(vals), max(vals)) for ds, vals in by_ds.items()}
    out: list[dict[str, Any]] = []
    for rec in records:
        copy_rec = dict(rec)
        ds = str(rec["dataset_id"])
        is_ok = rec.get("status") == "ok" and isinstance(rec.get("score"), (int, float)) and math.isfinite(float(rec["score"]))
        if is_ok and ds in bounds:
            lo, hi = bounds[ds]
            val = float(rec["score"])
            norm = 1.0 if abs(hi - lo) <= 1e-12 else (val - lo) / (hi - lo)
            copy_rec["normalized_score"] = round(norm, 6)
            copy_rec["effective_score"] = round(norm, 6)
        else:
            copy_rec["normalized_score"] = failure_floor
            copy_rec["effective_score"] = failure_floor
        out.append(copy_rec)
    return out


def _rank_board(
    records: Sequence[Mapping[str, Any]],
    *,
    score_extractor: Any,
    higher_is_better: bool = True,
    missing_floor: float = -0.05,
    alpha: float = 0.05,
    bootstrap_reps: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Rank entrants on a subset of records using dataset-clustered mean, ranks, BT-MLE, and CIs."""
    all_entrants = sorted({str(r["entrant_id"]) for r in records})
    if not all_entrants:
        return {"standings": [], "bradley_terry": {}, "n_datasets": 0}

    by_ds_ent: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    fail_counts: dict[str, int] = defaultdict(int)
    total_counts: dict[str, int] = defaultdict(int)
    wall_times: dict[str, list[float]] = defaultdict(list)

    for r in records:
        ent = str(r["entrant_id"])
        ds = str(r["dataset_id"])
        total_counts[ent] += 1
        if isinstance(r.get("train_time_s"), (int, float)):
            wall_times[ent].append(float(r["train_time_s"]))
        if r.get("status") != "ok":
            fail_counts[ent] += 1
        val = score_extractor(r)
        if isinstance(val, (int, float)) and math.isfinite(float(val)):
            by_ds_ent[ds][ent].append(float(val))
        else:
            by_ds_ent[ds][ent].append(0.0)

    datasets = sorted(by_ds_ent.keys())
    ranks_per_ent: dict[str, list[float]] = defaultdict(list)
    ds_means_per_ent: dict[str, dict[str, float]] = defaultdict(dict)
    pairwise_wins: dict[str, dict[str, float]] = {a: {b: 0.0 for b in all_entrants if b != a} for a in all_entrants}

    for ds in datasets:
        entries: list[tuple[str, float]] = []
        for ent in all_entrants:
            vals = by_ds_ent[ds].get(ent) or [missing_floor]
            m = sum(vals) / len(vals)
            ds_means_per_ent[ent][ds] = m
            entries.append((ent, m))

        ordered = sorted(entries, key=lambda kv: kv[1], reverse=higher_is_better)
        i = 0
        while i < len(ordered):
            j = i + 1
            while j < len(ordered) and abs(ordered[i][1] - ordered[j][1]) <= 1e-9:
                j += 1
            avg_rank = sum(range(i + 1, j + 1)) / (j - i)
            for k in range(i, j):
                ranks_per_ent[ordered[k][0]].append(avg_rank)
            i = j

        for idx_a, a in enumerate(all_entrants):
            sa = ds_means_per_ent[a][ds]
            for b in all_entrants[idx_a + 1 :]:
                sb = ds_means_per_ent[b][ds]
                diff = (sa - sb) if higher_is_better else (sb - sa)
                if diff > 1e-9:
                    pairwise_wins[a][b] += 1.0
                elif diff < -1e-9:
                    pairwise_wins[b][a] += 1.0
                else:
                    pairwise_wins[a][b] += 0.5
                    pairwise_wins[b][a] += 0.5

    bt_ratings = compute_bradley_terry_mle(pairwise_wins)
    standings: list[dict[str, Any]] = []
    for ent in all_entrants:
        ds_map = {ds: [ds_means_per_ent[ent][ds]] for ds in datasets}
        ci = clustered_bootstrap_mean_ci(ds_map, repetitions=bootstrap_reps, seed=seed, confidence=1.0 - alpha) if datasets else {
            "mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "bootstrap_valid": False
        }
        tot = max(1, total_counts[ent])
        fails = fail_counts[ent]
        comp_rate = (tot - fails) / tot
        r_list = ranks_per_ent.get(ent) or [float(len(all_entrants))]
        standings.append(
            {
                "entrant_id": ent,
                "mean_rank": round(mean(r_list), 4),
                "median_rank": round(median(r_list), 4),
                "mean_score": ci["mean"],
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
                "bradley_terry_rating": bt_ratings.get(ent, 1500.0),
                "completion_rate": round(comp_rate, 4),
                "failures": fails,
                "total_runs": tot,
                "mean_train_time_s": round(mean(wall_times[ent]), 3) if wall_times[ent] else 0.0,
                "n_datasets": len(datasets),
            }
        )

    standings.sort(key=lambda row: (row["mean_rank"], -row["mean_score"], -row["bradley_terry_rating"], -row["completion_rate"]))
    for rank_pos, row in enumerate(standings, start=1):
        row["rank"] = rank_pos
    return {
        "standings": standings,
        "bradley_terry": bt_ratings,
        "n_datasets": len(datasets),
        "ds_means_per_ent": ds_means_per_ent,
    }


def compute_gc2_leaderboards_and_verdict(
    records: Sequence[Mapping[str, Any]],
    *,
    eligible_entrants: Sequence[str] | None = None,
    alpha: float = 0.05,
    rope_delta: float = 0.01,
    min_rank_gap: float = 0.25,
    min_completion_rate: float = 0.75,
    bootstrap_reps: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Produce all 8 GC2 leaderboards, Holm-Bonferroni inference, and the 6-state GC2Verdict."""
    if any(r.get("leakage_audit_passed") is False or r.get("invalidated") is True for r in records):
        return {
            "verdict": GC2Verdict.INVALIDATED.value,
            "reason": "One or more records failed leakage audit or evidence integrity verification.",
            "leaderboards": {},
            "pairwise_vs_leader": {},
        }

    entrants_present = sorted({str(r["entrant_id"]) for r in records})
    if eligible_entrants is not None and len(eligible_entrants) < 2:
        return {
            "verdict": GC2Verdict.NOT_ELIGIBLE.value,
            "reason": f"Fewer than 2 eligible entrants ({len(eligible_entrants)}).",
            "leaderboards": {},
            "pairwise_vs_leader": {},
        }
    if len(entrants_present) < 2:
        return {
            "verdict": GC2Verdict.INCOMPLETE.value,
            "reason": f"Need at least 2 entrants in records, got {len(entrants_present)}.",
            "leaderboards": {},
            "pairwise_vs_leader": {},
        }

    norm_recs = _normalize_records_per_dataset(records)

    # Strict separation: Stage B confirmatory inference never mixes with exploratory Stage A or Stage C/D.
    stage_b_recs = [r for r in norm_recs if r.get("stage") == "stage_b_confirmatory"]
    stage_a_recs = [r for r in norm_recs if r.get("stage") == "stage_a_screening"]
    non_confirmatory_only = False
    if stage_b_recs:
        primary_recs = stage_b_recs
        exploratory_only = False
    elif stage_a_recs:
        primary_recs = stage_a_recs
        exploratory_only = True
    else:
        untagged = [r for r in norm_recs if r.get("stage") is None]
        if untagged:
            primary_recs = untagged
            exploratory_only = False
        else:
            primary_recs = norm_recs
            exploratory_only = True
            non_confirmatory_only = True

    def _eff_score(r: Mapping[str, Any]) -> float:
        return float(r.get("effective_score", -0.05))

    def _compute_eff_score(r: Mapping[str, Any]) -> float:
        if r.get("status") != "ok":
            return -0.05
        t = max(0.01, float(r.get("train_time_s", 1.0)))
        b = max(1.0, float(r.get("budget_s", 60.0)))
        speed_bonus = max(0.0, 1.0 - t / b)
        return round(0.7 * max(0.0, float(r.get("effective_score", 0.0))) + 0.3 * speed_bonus, 6)

    def _reliability_score(r: Mapping[str, Any]) -> float:
        return 1.0 if r.get("status") == "ok" else 0.0

    pq_board = _rank_board(primary_recs, score_extractor=_eff_score, bootstrap_reps=bootstrap_reps, seed=seed)
    cls_recs = [r for r in primary_recs if r.get("task_type") in ("binary", "multiclass")]
    reg_recs = [r for r in primary_recs if r.get("task_type") == "regression"]
    gen_recs = [r for r in primary_recs if r.get("split_kind") in ("temporal", "grouped", "shift") or r.get("track_scope") == "beyond_iid"]
    rob_recs = [r for r in norm_recs if r.get("stage") == "stage_c_robustness"]

    cls_board = _rank_board(cls_recs, score_extractor=_eff_score, bootstrap_reps=bootstrap_reps, seed=seed) if cls_recs else {"standings": [], "n_datasets": 0}
    reg_board = _rank_board(reg_recs, score_extractor=_eff_score, bootstrap_reps=bootstrap_reps, seed=seed) if reg_recs else {"standings": [], "n_datasets": 0}
    gen_board = _rank_board(gen_recs, score_extractor=_eff_score, bootstrap_reps=bootstrap_reps, seed=seed) if gen_recs else {"standings": [], "n_datasets": 0}
    ce_board = _rank_board(primary_recs, score_extractor=_compute_eff_score, bootstrap_reps=bootstrap_reps, seed=seed)
    rel_board = _rank_board(norm_recs, score_extractor=_reliability_score, missing_floor=0.0, bootstrap_reps=bootstrap_reps, seed=seed)
    rob_board = _rank_board(rob_recs, score_extractor=_eff_score, bootstrap_reps=bootstrap_reps, seed=seed) if rob_recs else {"standings": [], "n_datasets": 0}

    # 8. Overall Complete AutoML composite with pre-registered weights (0.45/0.20/0.15/0.10/0.10).
    # Never fabricate missing Generalization or Robustness scores from Predictive Quality.
    def _lookup(board: Mapping[str, Any]) -> dict[str, float]:
        return {row["entrant_id"]: float(row["mean_score"]) for row in board.get("standings", [])}

    pq_map = _lookup(pq_board)
    gen_map = _lookup(gen_board)
    rel_map = _lookup(rel_board)
    rob_map = _lookup(rob_board)
    ce_map = _lookup(ce_board)

    weighted_components = [
        ("predictive_quality", 0.45, pq_map),
        ("generalization", 0.20, gen_map),
        ("reliability", 0.15, rel_map),
        ("robustness", 0.10, rob_map),
        ("compute_efficiency", 0.10, ce_map),
    ]
    active_weight_sum = sum(w for _, w, mp in weighted_components if mp) or 1.0

    overall_rows: list[dict[str, Any]] = []
    pq_by_ent = {row["entrant_id"]: row for row in pq_board["standings"]}
    for ent in entrants_present:
        comp = sum(w * mp.get(ent, 0.0) for _, w, mp in weighted_components if mp) / active_weight_sum
        base_row = dict(pq_by_ent.get(ent, {"entrant_id": ent, "mean_rank": len(entrants_present), "completion_rate": 0.0}))
        base_row["composite_score"] = round(comp, 6)
        base_row["components"] = {
            name: (mp.get(ent, 0.0) if mp else None)
            for name, _, mp in weighted_components
        }
        base_row["active_weight_sum"] = round(active_weight_sum, 4)
        overall_rows.append(base_row)
    overall_rows.sort(key=lambda r: (-r["composite_score"], r["mean_rank"], -float(r.get("completion_rate", 0.0))))
    for pos, row in enumerate(overall_rows, start=1):
        row["rank"] = pos

    leaderboards = {
        "predictive_quality": pq_board["standings"],
        "classification": cls_board["standings"],
        "regression": reg_board["standings"],
        "generalization": gen_board["standings"],
        "compute_efficiency": ce_board["standings"],
        "reliability": rel_board["standings"],
        "robustness": rob_board["standings"],
        "overall_complete_automl": overall_rows,
    }

    # Confirmatory statistical verdict computed on primary_recs (predictive quality)
    standings = pq_board["standings"]
    ds_means = pq_board["ds_means_per_ent"]
    seeds_by_ds: dict[str, set[int]] = defaultdict(set)
    for r in primary_recs:
        if r.get("seed") is not None:
            seeds_by_ds[str(r["dataset_id"])].add(int(r["seed"]))
    min_seeds_observed = min((len(s) for s in seeds_by_ds.values()), default=0)

    qualified = [r for r in standings if float(r["completion_rate"]) >= min_completion_rate]
    if len(qualified) < 2 or pq_board["n_datasets"] < 2 or min_seeds_observed < 2:
        return {
            "verdict": GC2Verdict.INCOMPLETE.value,
            "reason": (
                f"Insufficient qualified entrants ({len(qualified)}), datasets ({pq_board['n_datasets']}), "
                f"or min_seeds ({min_seeds_observed}) for statistical verdict."
            ),
            "exploratory_only": exploratory_only,
            "leader": standings[0]["entrant_id"] if standings else None,
            "runner_up": standings[1]["entrant_id"] if len(standings) > 1 else None,
            "leaderboards": leaderboards,
            "pairwise_vs_leader": {},
        }

    leader_id = qualified[0]["entrant_id"]
    runner_up_id = qualified[1]["entrant_id"]
    leader_units = ds_means[leader_id]

    pairwise: dict[str, Any] = {}
    raw_p: dict[str, float] = {}
    for opp in qualified[1:]:
        opp_id = opp["entrant_id"]
        opp_units = ds_means[opp_id]
        comp = paired_cluster_comparison(leader_units, opp_units, n_seeds=min_seeds_observed, seed=seed)
        shared = sorted(set(leader_units) & set(opp_units))
        diffs = [leader_units[u] - opp_units[u] for u in shared]
        diff_ci = clustered_bootstrap_mean_ci({u: [leader_units[u] - opp_units[u]] for u in shared}, repetitions=bootstrap_reps, seed=seed)
        try:
            _, w_p = stats.wilcoxon(diffs) if any(abs(d) > 1e-12 for d in diffs) else (0.0, 1.0)
        except Exception:
            w_p = 1.0
        comp["ci_low"] = diff_ci["ci_low"]
        comp["ci_high"] = diff_ci["ci_high"]
        comp["wilcoxon_p"] = round(float(w_p), 6) if math.isfinite(float(w_p)) else 1.0
        comp["rank_gap"] = round(abs(float(opp["mean_rank"]) - float(qualified[0]["mean_rank"])), 4)
        pairwise[opp_id] = comp
        if comp["significance_valid"]:
            raw_p[opp_id] = float(comp["p_value"])

    holm = adjust_holm(raw_p, alpha=alpha)
    for opp_id, adj in holm.items():
        pairwise[opp_id].update(adj)

    if exploratory_only:
        msg = (
            "Stage C/D-only runs cannot declare a championship winner; Stage B confirmatory runs are required."
            if non_confirmatory_only
            else (
                f"Stage A screening ({pq_board['n_datasets']} datasets) is exploratory only and cannot declare "
                "a winner; Stage B confirmatory runs are required."
            )
        )
        return {
            "verdict": GC2Verdict.INCOMPLETE.value,
            "reason": msg,
            "exploratory_only": True,
            "leader": leader_id,
            "runner_up": runner_up_id,
            "alpha": alpha,
            "rope_delta": rope_delta,
            "min_rank_gap": min_rank_gap,
            "n_datasets": pq_board["n_datasets"],
            "min_seeds_observed": min_seeds_observed,
            "leaderboards": leaderboards,
            "pairwise_vs_leader": pairwise,
        }

    top_comp = pairwise[runner_up_id]
    p_adj = float(top_comp.get("p_adjusted", 1.0))
    mean_diff = float(top_comp.get("mean_diff", 0.0))
    ci_low = float(top_comp.get("ci_low", 0.0))
    ci_high = float(top_comp.get("ci_high", 0.0))
    rank_gap = float(top_comp.get("rank_gap", 0.0))

    beats_all_opponents = all(
        float(c.get("p_adjusted", 1.0)) <= alpha and float(c.get("mean_diff", 0.0)) > 0.0 and float(c.get("ci_low", 0.0)) > 0.0
        for c in pairwise.values()
    )

    if beats_all_opponents and p_adj <= alpha and mean_diff >= rope_delta and ci_low > 0.0 and rank_gap >= min_rank_gap:
        verdict = GC2Verdict.VERIFIED_WINNER.value
        reason = (
            f"{leader_id} beats {runner_up_id} (and all qualified entrants) across {top_comp['n_units']} datasets "
            f"(mean_diff={mean_diff:+.4f}, 95% CI=[{ci_low:.4f}, {ci_high:.4f}], "
            f"Holm p_adj={p_adj:.4f} <= {alpha}, rank_gap={rank_gap:.4f})."
        )
    elif max(abs(ci_low), abs(ci_high)) <= rope_delta and rank_gap < min_rank_gap:
        verdict = GC2Verdict.VERIFIED_TIE.value
        reason = (
            f"{leader_id} and {runner_up_id} 95% CI [{ci_low:+.4f}, {ci_high:+.4f}] lies strictly within "
            f"pre-registered ROPE +/-{rope_delta} and rank_gap={rank_gap:.4f} < {min_rank_gap}."
        )
    else:
        verdict = GC2Verdict.INCONCLUSIVE.value
        reason = (
            f"{leader_id} leads {runner_up_id} numerically, but confirmatory Holm/ROPE criteria are not met "
            f"(mean_diff={mean_diff:+.4f}, Holm p_adj={p_adj:.4f}, 95% CI=[{ci_low:.4f}, {ci_high:.4f}])."
        )

    return {
        "verdict": verdict,
        "reason": reason,
        "leader": leader_id,
        "runner_up": runner_up_id,
        "alpha": alpha,
        "rope_delta": rope_delta,
        "min_rank_gap": min_rank_gap,
        "n_datasets": pq_board["n_datasets"],
        "min_seeds_observed": min_seeds_observed,
        "leaderboards": leaderboards,
        "pairwise_vs_leader": pairwise,
    }
