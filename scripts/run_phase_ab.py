"""Phase AB — Curated 17-Dataset Real-World Corpus, Pre-Registered Cluster Calibration,
Phase AA Tie Root-Cause, Train-Only Geometry, Nested-LODO Objective-Aware Selector & Transfer Audit.

Downloads cached cleanly under /tmp/amde_ab_datasets (NOT committed to Git).
Only commits provenance manifests, hashes, citations, and reproducible statistical results.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import resource
import statistics
import sys
import time
from typing import Any
import urllib.request

import numpy as np
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from amde_v75.classic import assert_zero_duplicate_leakage
from amde_v75.compute import load_verified_native_core, step_program
from amde_v8.algo_discovery import _make_candidate_pool
from amde_v8.compat import build_logistic_regression
from amde_v8.geometry import estimate_objective_geometry
from amde_v8.optimizer_selector import ObjectiveAwareSelector
from amde_v8.voi import ExperimentCandidateVOI, compute_brier_score, compute_ece, evaluate_voi_policies

CACHE_DIR = Path("/tmp/amde_ab_datasets")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

OPENML_CLF_IDS = [37, 44, 1464, 1480, 1489, 1494, 40982]
OPENML_REG_IDS = [196, 43918, 507, 227, 189]
APPROVED_LICENSES = {"Public", "CC BY 4.0", "CC0", "MIT", "BSD-3-Clause", "Public Domain"}


def _fetch_openml_cached(did: int, task_kind: str) -> tuple[dict[str, Any], np.ndarray, np.ndarray, list[str]]:
    meta_path = CACHE_DIR / f"oml_{did}_meta.json"
    if not meta_path.is_file():
        req = urllib.request.Request(f"https://www.openml.org/api/v1/json/data/{did}", headers={"User-Agent": "AMDE-V8-Research/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            meta_raw = r.read()
        meta_path.write_bytes(meta_raw)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))["data_set_description"]
    lic = str(meta.get("licence", ""))
    if lic not in APPROVED_LICENSES:
        raise RuntimeError(f"OpenML {did} license {lic!r} not in approved list")
    arff_path = CACHE_DIR / f"oml_{did}.arff"
    if not arff_path.is_file():
        url = str(meta["url"])
        req = urllib.request.Request(url, headers={"User-Agent": "AMDE-V8-Research/1.0"})
        with urllib.request.urlopen(req, timeout=45) as r:
            arff_path.write_bytes(r.read())
    raw_bytes = arff_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()

    from scipy.io import arff

    data, arff_meta = arff.loadarff(arff_path)
    target_name = str(meta.get("default_target_attribute", "")).split(",")[0].strip()
    if not target_name or target_name not in data.dtype.names:
        target_name = data.dtype.names[-1]
    feat_names = [c for c in data.dtype.names if c != target_name]

    cols_list = []
    for c in feat_names:
        arr = data[c]
        if arr.dtype.kind in ("S", "U", "O"):
            # Deterministic lexicographic integer encoding for nominal features (no target leakage)
            decoded = [x.decode("utf-8", errors="replace") if isinstance(x, bytes) else str(x) for x in arr]
            uniq = {v: float(i) for i, v in enumerate(sorted(set(decoded)))}
            col = np.array([np.nan if v in ("?", "nan", "None") else uniq[v] for v in decoded], dtype=np.float64)
        else:
            col = arr.astype(np.float64)
        cols_list.append(col)
    X = np.column_stack(cols_list) if cols_list else np.empty((len(data), 0), dtype=np.float64)

    y_raw = data[target_name]
    if task_kind == "classification":
        if y_raw.dtype.kind in ("S", "U", "O"):
            dec = [x.decode("utf-8", errors="replace") if isinstance(x, bytes) else str(x) for x in y_raw]
            classes = {v: i for i, v in enumerate(sorted(set(dec)))}
            y = np.array([classes[v] for v in dec], dtype=np.int64)
        else:
            vals = sorted(set(y_raw.tolist()))
            cmap = {v: i for i, v in enumerate(vals)}
            y = np.array([cmap[v] for v in y_raw.tolist()], dtype=np.int64)
    else:
        y = y_raw.astype(np.float64)
        keep = np.isfinite(y)
        X, y = X[keep], y[keep]

    manifest = {
        "dataset_id": f"openml_{did}",
        "name": f"{meta.get('name')}_oml{did}" if meta.get("name") == "diabetes" else str(meta.get("name")),
        "version": str(meta.get("version", "")),
        "origin": f"OpenML data/{did} ({meta.get('name')})",
        "url": str(meta.get("url")),
        "license": lic,
        "citation": str(meta.get("citation", ""))[:240],
        "collection_date": str(meta.get("upload_date", "")),
        "sha256": sha,
        "target": target_name,
        "task_type": task_kind,
        "rows": int(X.shape[0]),
        "features": int(X.shape[1]),
        "missing_values": int(np.sum(~np.isfinite(X))),
        "n_classes": int(len(np.unique(y))) if task_kind == "classification" else None,
        "inclusion": "INCLUDED",
    }
    return manifest, X, y, feat_names


def _row_groups(X: np.ndarray) -> np.ndarray:
    seen: dict[bytes, int] = {}
    out = []
    for i in range(X.shape[0]):
        k = np.nan_to_num(X[i], nan=-999999.0).tobytes()
        if k not in seen:
            seen[k] = len(seen)
        out.append(seen[k])
    return np.asarray(out, dtype=np.int64)


def _cluster_bootstrap_brier_ci(cluster_briers: list[float], n_resamples: int = 2000, seed: int = 2026) -> list[float]:
    rng = random.Random(seed)
    n = len(cluster_briers)
    ms = sorted(sum(cluster_briers[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return [round(ms[int(0.025 * (n_resamples - 1))], 6), round(ms[int(0.975 * (n_resamples - 1))], 6)]


def _reliability_bins(probs: list[float], outcomes: list[int], n_bins: int = 4) -> list[dict[str, Any]]:
    bins = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        pts = [(p, y) for p, y in zip(probs, outcomes, strict=True) if lo <= p < hi or (b == n_bins - 1 and p == 1.0)]
        if pts:
            bins.append({
                "bin": f"[{lo:.2f},{hi:.2f}]",
                "count": len(pts),
                "mean_pred": round(sum(p for p, _ in pts) / len(pts), 4),
                "emp_freq": round(sum(y for _, y in pts) / len(pts), 4),
            })
    return bins


def _run_opt_objective(prog: Any, X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, *, kind: str, lr: float, steps: int = 40, reg: float = 0.01) -> tuple[float, dict[str, Any]]:
    n_tr, d = X_tr.shape
    w = [0.0] * d
    m = [0.0] * d
    v = [0.0] * d
    pg = [0.0] * d
    px = list(w)
    use_native = load_verified_native_core() is not None

    if kind == "logistic":
        ys_tr = 2.0 * y_tr - 1.0
        ys_va = 2.0 * y_va - 1.0

        def _lg(wv):
            wa = np.asarray(wv, dtype=np.float64)
            z = ys_tr * (X_tr @ wa)
            loss = float(np.mean(np.logaddexp(0.0, -z)) + 0.5 * reg * np.dot(wa, wa))
            coeff = -ys_tr / (1.0 + np.exp(np.clip(z, -30.0, 30.0)))
            grad = (X_tr.T @ coeff) / n_tr + reg * wa
            return loss, grad.tolist()

        def _val(wv):
            wa = np.asarray(wv, dtype=np.float64)
            z = ys_va * (X_va @ wa)
            return float(np.mean(np.logaddexp(0.0, -z)))
    else:
        def _lg(wv):
            wa = np.asarray(wv, dtype=np.float64)
            err = X_tr @ wa - y_tr
            loss = float(0.5 * np.mean(err * err) + 0.5 * reg * np.dot(wa, wa))
            grad = (X_tr.T @ err) / n_tr + reg * wa
            return loss, grad.tolist()

        def _val(wv):
            wa = np.asarray(wv, dtype=np.float64)
            err = X_va @ wa - y_va
            return float(np.mean(err * err))

    geom = estimate_objective_geometry(_lg, X_tr, d, objective_family=kind)
    _, g = _lg(w)
    for t in range(1, steps + 1):
        nx, nm, nv, _nd, _ = step_program(prog, g, w, m, v, pg, px, float(t), lr, prefer_native=use_native)
        pg, px, w, m, v = g, w, nx, nm, nv
        _, g = _lg(w)
    return _val(w), geom


def main() -> int:
    t_all = time.perf_counter()
    ev_dir = REPO / "evidence"
    corpus_manifests: list[dict[str, Any]] = []
    loaded_clf: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]] = []
    loaded_reg: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]] = []

    # 1. Local BSD-3-Clause datasets
    for name, kind, origin, loader in (
        ("breast_cancer_wisconsin", "classification", "UCI / Street et al. 1993 via sklearn", datasets.load_breast_cancer),
        ("wine_uci", "classification", "UCI / Aeberhard et al. 1992 via sklearn", datasets.load_wine),
        ("iris_uci", "classification", "UCI / Fisher 1936 via sklearn", datasets.load_iris),
        ("digits_uci", "classification", "UCI / Kaynak 1995 via sklearn", datasets.load_digits),
        ("diabetes_efron2004", "regression", "Efron et al. 2004 via sklearn", datasets.load_diabetes),
    ):
        ds = loader()
        X = np.ascontiguousarray(ds.data, dtype=np.float64)
        y = np.ascontiguousarray(ds.target)
        groups = _row_groups(X)
        m = {
            "dataset_id": f"sklearn_{name}",
            "name": name,
            "version": "sklearn-builtin",
            "origin": origin,
            "url": "https://scikit-learn.org/stable/datasets/toy_dataset.html",
            "license": "BSD-3-Clause",
            "citation": origin,
            "collection_date": "builtin",
            "sha256": hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest(),
            "target": "target",
            "task_type": kind,
            "rows": int(X.shape[0]),
            "features": int(X.shape[1]),
            "missing_values": 0,
            "duplicate_rows": int(X.shape[0] - len(np.unique(groups))),
            "n_classes": int(len(np.unique(y))) if kind == "classification" else None,
            "inclusion": "INCLUDED",
        }
        corpus_manifests.append(m)
        (loaded_clf if kind == "classification" else loaded_reg).append((m, X, y, groups))

    # 2. License-verified OpenML datasets (cached under /tmp/amde_ab_datasets)
    for did in OPENML_CLF_IDS:
        try:
            m, X, y, _ = _fetch_openml_cached(did, "classification")
            groups = _row_groups(X)
            m["duplicate_rows"] = int(X.shape[0] - len(np.unique(groups)))
            corpus_manifests.append(m)
            loaded_clf.append((m, X, y, groups))
            print(f"Loaded clf {m['name']} ({m['rows']}x{m['features']}, lic={m['license']}, dups={m['duplicate_rows']})")
        except Exception as exc:
            corpus_manifests.append({"dataset_id": f"openml_{did}", "task_type": "classification", "inclusion": "EXCLUDED", "reason": f"{type(exc).__name__}:{exc}"})
            print(f"SKIP clf {did}: {exc}")

    for did in OPENML_REG_IDS:
        try:
            m, X, y, _ = _fetch_openml_cached(did, "regression")
            groups = _row_groups(X)
            m["duplicate_rows"] = int(X.shape[0] - len(np.unique(groups)))
            corpus_manifests.append(m)
            loaded_reg.append((m, X, y, groups))
            print(f"Loaded reg {m['name']} ({m['rows']}x{m['features']}, lic={m['license']}, dups={m['duplicate_rows']})")
        except Exception as exc:
            corpus_manifests.append({"dataset_id": f"openml_{did}", "task_type": "regression", "inclusion": "EXCLUDED", "reason": f"{type(exc).__name__}:{exc}"})
            print(f"SKIP reg {did}: {exc}")

    (ev_dir / "phase_ab_corpus_manifest.json").write_text(json.dumps({"total_included": len(loaded_clf) + len(loaded_reg), "clf_count": len(loaded_clf), "reg_count": len(loaded_reg), "datasets": corpus_manifests}, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # ---- AB4: Cluster-Level VOI LODO Calibration (11 clf datasets!) ----
    clf_results: list[dict[str, Any]] = []
    for m, X, y, groups in loaded_clf:
        splits = list(GroupKFold(n_splits=5).split(X, y, groups))
        for tr, va in splits:
            # Verify duplicate isolation on imputed/raw rows
            assert_zero_duplicate_leakage(np.nan_to_num(X[tr], nan=-999999.0).tolist(), np.nan_to_num(X[va], nan=-999999.0).tolist())
        t0 = time.perf_counter()
        lr_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), build_logistic_regression(c_value=1.0, max_iter=1000, random_state=42))
        lr_scores = cross_val_score(lr_pipe, X, y, cv=splits, scoring="accuracy")
        lr_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        rf_pipe = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=32, max_depth=None, random_state=42))
        rf_scores = cross_val_score(rf_pipe, X, y, cv=splits, scoring="accuracy")
        rf_ms = (time.perf_counter() - t1) * 1000.0
        clf_results.append({
            "name": m["name"],
            "rows": m["rows"],
            "features": m["features"],
            "n_classes": m["n_classes"],
            "logreg_c1_mean": round(float(np.mean(lr_scores)), 4),
            "rf_dnone_mean": round(float(np.mean(rf_scores)), 4),
            "logreg_ms": round(lr_ms, 2),
            "rf_ms": round(rf_ms, 2),
            "rf_wins_dataset": int(np.mean(rf_scores) > np.mean(lr_scores)),
            "fold_rf_wins": [int(r > l) for r, l in zip(rf_scores, lr_scores, strict=True)],
        })

    # Dataset-cluster-level LODO calibration!
    c_probs, c_outs, c_briers = [], [], []
    for i, target in enumerate(clf_results):
        inner = [r["rf_wins_dataset"] for j, r in enumerate(clf_results) if j != i]
        p = sum(inner) / len(inner)
        y_t = target["rf_wins_dataset"]
        c_probs.append(p)
        c_outs.append(y_t)
        c_briers.append((p - y_t) ** 2)
    brier_cluster = compute_brier_score(c_probs, c_outs)
    brier_ci = _cluster_bootstrap_brier_ci(c_briers)
    ece_4bin = compute_ece(c_probs, c_outs, n_bins=4)

    # AB4 VOI tie root-cause diagnosis & decision-time-only (ZERO-LEAKAGE) cost-weighted policy comparison
    # Decision-time inputs come ONLY from cheap baseline (logreg_c1_mean) — NEVER from held-out rf_dnone_mean!
    voi_cands = []
    for r in clf_results:
        headroom = max(0.001, 1.0 - r["logreg_c1_mean"])
        # Heuristic uncalibrated prior from cheap-baseline headroom only (no peeking at RF outcome)
        heur_p = round(max(0.05, min(0.95, 0.25 + 0.75 * min(1.0, headroom / 0.30))), 4)
        voi_cands.append(
            ExperimentCandidateVOI(
                f"rf_vs_lr:{r['name']}",
                f"H-{r['name']}",
                r["name"],
                heur_p,
                False,
                round(headroom, 4),
                1.0,
                max(1.0, r["rf_ms"]),
            )
        )
    # Post-hoc realized gain over cheap incumbent logreg_c1 (NEVER visible to policies)
    realized_gain = {f"rf_vs_lr:{r['name']}": round(max(0.0, r["rf_dnone_mean"] - r["logreg_c1_mean"]), 4) for r in clf_results}
    total_rf_cost = sum(r["rf_ms"] for r in clf_results)
    budget_tight = round(0.35 * total_rf_cost, 2)
    voi_comp = evaluate_voi_policies(voi_cands, realized_gain, budget_ms=budget_tight, seed=42)
    rand_regrets = [
        evaluate_voi_policies(voi_cands, realized_gain, budget_ms=budget_tight, seed=s)["policies"]["random"]["best_single_regret"]
        for s in range(100, 120)
    ]
    voi_comp["random_20seed_mean_best_single_regret"] = round(statistics.mean(rand_regrets), 4)
    voi_comp["random_20seed_min_max_regret"] = [round(min(rand_regrets), 4), round(max(rand_regrets), 4)]
    voi_comp["leakage_audit"] = "voi_candidates use ONLY cheap baseline headroom (1 - logreg_c1_mean); rf_dnone_mean is withheld until post-selection realized_gain scoring; rf_ms is measured compute cost."

    # ---- AB5 + AB6 + AB7: Objective Geometry & Nested-LODO Objective-Aware Selector (ALL binary clf + ALL reg!) ----
    pool = {p.name: p for p in _make_candidate_pool()}
    opt_names = ["sgd_base", "momentum_0.7", "norm_mom_rms", "rms_comm_a", "hybrid_blend_a"]
    obj_tasks: list[dict[str, Any]] = []

    # Binary classification real datasets -> L2 logistic loss
    for m, X, y, groups in loaded_clf:
        if m["n_classes"] != 2:
            continue
        splits = list(GroupKFold(n_splits=5).split(X, y, groups))
        per_opt: dict[str, list[float]] = {o: [] for o in opt_names}
        geom_first: dict[str, Any] = {}
        for fi, (tr, va) in enumerate(splits):
            imp = SimpleImputer(strategy="median")
            sc = StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(X[tr]))
            X_va = sc.transform(imp.transform(X[va]))
            for o in opt_names:
                val, geom = _run_opt_objective(pool[o], X_tr, y[tr], X_va, y[va], kind="logistic", lr=0.25, steps=40)
                per_opt[o].append(val)
                if fi == 0 and o == "sgd_base":
                    geom_first = geom
        means = {o: round(float(np.mean(per_opt[o])), 5) for o in opt_names}
        obj_tasks.append({
            "task_name": m["name"],
            "objective_kind": "logistic",
            "rows": m["rows"],
            "features": m["features"],
            "geometry_train_only": geom_first,
            "val_loss_means": means,
            "norm_mom_gain_vs_sgd": round(means["sgd_base"] - means["norm_mom_rms"], 5),
            "oracle_best": min(means, key=means.get),
            "oracle_loss": min(means.values()),
        })

    # Regression real datasets -> Standardized Ridge MSE
    for m, X, y, groups in loaded_reg:
        splits = list(GroupKFold(n_splits=5).split(X, y, groups))
        per_opt = {o: [] for o in opt_names}
        geom_first = {}
        for fi, (tr, va) in enumerate(splits):
            imp = SimpleImputer(strategy="median")
            sc = StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(X[tr]))
            X_va = sc.transform(imp.transform(X[va]))
            ym = float(np.mean(y[tr]))
            ys = max(float(np.std(y[tr])), 1e-12)
            y_tr_s, y_va_s = (y[tr] - ym) / ys, (y[va] - ym) / ys
            for o in opt_names:
                val, geom = _run_opt_objective(pool[o], X_tr, y_tr_s, X_va, y_va_s, kind="mse", lr=0.08, steps=40)
                per_opt[o].append(val)
                if fi == 0 and o == "sgd_base":
                    geom_first = geom
        means = {o: round(float(np.mean(per_opt[o])), 5) for o in opt_names}
        obj_tasks.append({
            "task_name": m["name"],
            "objective_kind": "mse",
            "rows": m["rows"],
            "features": m["features"],
            "geometry_train_only": geom_first,
            "val_loss_means": means,
            "norm_mom_gain_vs_sgd": round(means["sgd_base"] - means["norm_mom_rms"], 5),
            "oracle_best": min(means, key=means.get),
            "oracle_loss": min(means.values()),
        })

    # Nested LODO evaluation of all 7 arms (ZERO peeking at held-out task!)
    lodo_eval = []
    for i, target in enumerate(obj_tasks):
        inner = [t for j, t in enumerate(obj_tasks) if j != i]
        sel = ObjectiveAwareSelector(safe_fallback="sgd_base", adaptive_candidate="norm_mom_rms", min_gain_margin=0.002)
        sel.fit([{"geometry": t["geometry_train_only"], "adaptive_gain_vs_fallback": t["norm_mom_gain_vs_sgd"]} for t in inner])
        dec = sel.select(target["geometry_train_only"])
        # Inner best fixed optimizer
        best_fixed = min(opt_names, key=lambda o: statistics.mean(t["val_loss_means"][o] - t["oracle_loss"] for t in inner))
        # Simple heuristic: nonlinearity > 0.01 -> norm_mom_rms else sgd_base
        nl = target["geometry_train_only"]["metrics"]["nonlinearity_ratio"]["value"]
        heur_pick = "norm_mom_rms" if nl > 0.01 else "sgd_base"
        losses = target["val_loss_means"]
        lodo_eval.append({
            "task_name": target["task_name"],
            "objective_kind": target["objective_kind"],
            "nonlinearity_ratio": nl,
            "selector_status": dec.status,
            "selector_pick": dec.chosen_optimizer,
            "best_fixed_inner": best_fixed,
            "heuristic_pick": heur_pick,
            "oracle_best": target["oracle_best"],
            "regret_vs_oracle": {
                "fixed_sgd": round(losses["sgd_base"] - target["oracle_loss"], 5),
                "fixed_momentum": round(losses["momentum_0.7"] - target["oracle_loss"], 5),
                "fixed_norm_mom_rms": round(losses["norm_mom_rms"] - target["oracle_loss"], 5),
                "best_fixed_inner": round(losses[best_fixed] - target["oracle_loss"], 5),
                "objective_aware_selector": round(losses[dec.chosen_optimizer] - target["oracle_loss"], 5),
                "simple_heuristic": round(losses[heur_pick] - target["oracle_loss"], 5),
                "oracle_upper_bound": 0.0,
            },
            "negative_transfer_vs_sgd": {
                "norm_mom_rms": losses["norm_mom_rms"] > losses["sgd_base"] + 1e-4,
                "selector": losses[dec.chosen_optimizer] > losses["sgd_base"] + 1e-4,
            },
        })

    # Calibration status strictly per AB3 pre-registration
    ab3_cal_pass = len(clf_results) >= 12 and brier_ci[1] < 0.25 and ece_4bin <= 0.12
    results = {
        "corpus_summary": {"total_included": len(loaded_clf) + len(loaded_reg), "clf_clusters": len(clf_results), "reg_clusters": len(loaded_reg), "obj_selector_tasks": len(obj_tasks)},
        "ab4_cluster_voi_calibration": {
            "pre_registered_pass": ab3_cal_pass,
            "status": "PASS" if ab3_cal_pass else "INSUFFICIENT_EVIDENCE_UNCALIBRATED",
            "n_clusters": len(clf_results),
            "target": "P(rf_dnone_n32 > logreg_c1.0) at dataset level (LODO)",
            "brier_score": round(brier_cluster, 6),
            "brier_cluster_bootstrap_ci95": brier_ci,
            "ece_4bin": round(ece_4bin, 6),
            "reliability_bins": _reliability_bins(c_probs, c_outs, n_bins=4),
            "phase_aa_tie_diagnosis": "In Phase AA, budget_ms=45.0 allowed all 3 heuristics (VOI, lowest-cost, highest-uncertainty) to select cheap logreg_c0.2 (10ms) + logreg_c1.0 (25ms), giving identical 0.0 regret on the 2 easy target datasets.",
            "tight_budget_35pct_voi_comparison": {"budget_ms": budget_tight, **voi_comp},
        },
        "ab4_per_dataset_clf_scores": clf_results,
        "ab5_ab6_ab7_nested_lodo_optimizer_selection": {
            "n_tasks": len(obj_tasks),
            "selector_status_counts": {st: sum(1 for r in lodo_eval if r["selector_status"] == st) for st in ("SELECTED", "UNCERTAIN", "NO_SAFE_ADVANTAGE")},
            "negative_transfer_count_vs_sgd": {
                "always_norm_mom_rms": sum(1 for r in lodo_eval if r["negative_transfer_vs_sgd"]["norm_mom_rms"]),
                "objective_aware_selector": sum(1 for r in lodo_eval if r["negative_transfer_vs_sgd"]["selector"]),
            },
            "mean_regret_vs_oracle_across_tasks": {
                arm: round(statistics.mean(r["regret_vs_oracle"][arm] for r in lodo_eval), 5)
                for arm in ("fixed_sgd", "fixed_momentum", "fixed_norm_mom_rms", "best_fixed_inner", "objective_aware_selector", "simple_heuristic", "oracle_upper_bound")
            },
            "per_task_results": lodo_eval,
        },
        "ab9_perf": {
            "total_script_runtime_s": round(time.perf_counter() - t_all, 2),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
            "native_rust_core_used": load_verified_native_core() is not None,
        },
    }
    (ev_dir / "phase_ab_results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "ab4_per_dataset_clf_scores"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
