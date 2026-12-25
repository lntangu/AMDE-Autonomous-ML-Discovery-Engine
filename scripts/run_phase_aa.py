"""Phase AA — Real-World Validation, World Model Temporal Check, VOI LODO Calibration, Cross-Domain Transfer & Repeated Perf.

Uses ONLY genuine, peer-reviewed, BSD-3-Clause, zero-PII public datasets shipped with scikit-learn:
- Breast Cancer Wisconsin (Diagnostic) (569x30, Street et al. 1993)
- Wine Recognition (178x13, Aeberhard et al. 1992)
- Iris (150x4, Fisher 1936) — contains 1 real duplicate feature row caught by PR-003!
- Diabetes (442x10, Efron et al. 2004)
- Optical Recognition of Handwritten Digits (1797x64, Kaynak 1995)
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import random
import resource
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np
import sklearn
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from amde_v75.classic import assert_zero_duplicate_leakage
from amde_v75.compute import load_verified_native_core, step_program
from amde_v75.data import ArtifactRegistry
from amde_v75.sandbox import BoundedSubprocessRunner
from amde_v8.algo_discovery import _make_candidate_pool
from amde_v8.compat import build_logistic_regression
from amde_v8.domain_packs import DomainPackRegistry
from amde_v8.pipeline import DiscoveryPipeline
from amde_v8.voi import ExperimentCandidateVOI, ValueOfInformationEngine, compute_brier_score, compute_ece, evaluate_voi_policies
from amde_v8.world_model import WorldModelEngine


def _sha256_arrays(X: np.ndarray, y: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(X, dtype=np.float64).tobytes() + np.ascontiguousarray(y).tobytes()).hexdigest()


def _row_groups(X: np.ndarray) -> np.ndarray:
    seen: dict[bytes, int] = {}
    groups = []
    for i in range(X.shape[0]):
        k = np.ascontiguousarray(X[i], dtype=np.float64).tobytes()
        if k not in seen:
            seen[k] = len(seen)
        groups.append(seen[k])
    return np.asarray(groups, dtype=np.int64)


def _bootstrap_ci(vals: list[float], n_resamples: int = 1000, seed: int = 42) -> list[float]:
    if len(vals) < 2:
        return [round(vals[0], 6), round(vals[0], 6)] if vals else [0.0, 0.0]
    rng = random.Random(seed)
    n = len(vals)
    ms = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return [round(ms[int(0.025 * (n_resamples - 1))], 6), round(ms[int(0.975 * (n_resamples - 1))], 6)]


def _reliability_bins(probs: list[float], outcomes: list[int], n_bins: int = 5) -> list[dict[str, Any]]:
    bins = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        pts = [(p, y) for p, y in zip(probs, outcomes, strict=True) if lo <= p < hi or (b == n_bins - 1 and p == 1.0)]
        if pts:
            bins.append({
                "bin": f"[{lo:.1f},{hi:.1f}]",
                "count": len(pts),
                "mean_pred": round(sum(p for p, _ in pts) / len(pts), 4),
                "emp_freq": round(sum(y for _, y in pts) / len(pts), 4),
            })
    return bins


def _stats_summary(vals: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(vals), 4),
        "median": round(statistics.median(vals), 4),
        "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def _load_real_datasets() -> dict[str, dict[str, Any]]:
    specs = [
        ("breast_cancer_wisconsin", "classification", "UCI / Street et al. 1993 via scikit-learn", "BSD-3-Clause", datasets.load_breast_cancer),
        ("wine_uci", "classification", "UCI / Aeberhard et al. 1992 via scikit-learn", "BSD-3-Clause", datasets.load_wine),
        ("iris_uci", "classification", "UCI / Fisher 1936 via scikit-learn", "BSD-3-Clause", datasets.load_iris),
        ("digits_uci", "classification", "UCI / Kaynak 1995 via scikit-learn", "BSD-3-Clause", datasets.load_digits),
        ("diabetes_efron2004", "regression", "Efron et al. 2004 via scikit-learn", "BSD-3-Clause", datasets.load_diabetes),
    ]
    out: dict[str, dict[str, Any]] = {}
    for name, task, origin, lic, loader in specs:
        ds = loader()
        X = np.ascontiguousarray(ds.data, dtype=np.float64)
        y = np.ascontiguousarray(ds.target)
        groups = _row_groups(X)
        dups = int(X.shape[0] - len(np.unique(groups)))
        out[name] = {
            "name": name,
            "task": task,
            "origin": origin,
            "license": lic,
            "pii_risk": "NONE_PUBLIC_BENCHMARK",
            "shape": [int(X.shape[0]), int(X.shape[1])],
            "sha256": _sha256_arrays(X, y),
            "duplicate_feature_rows": dups,
            "non_finite_values": int(np.sum(~np.isfinite(X)) + np.sum(~np.isfinite(y))),
            "missing_outcomes": 0,
            "X": X,
            "y": y,
            "groups": groups,
            "cols": tuple(str(c) for c in getattr(ds, "feature_names", [f"f{i}" for i in range(X.shape[1])])),
        }
    return out


def _eval_l2_logreg_optimizer(prog: Any, X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, *, lr: float = 0.25, steps: int = 40, reg: float = 0.01) -> dict[str, Any]:
    """Optimize real-world binary L2 logistic loss using a frozen Slice 2 IR optimizer program."""
    n_tr, d = X_tr.shape
    w = [0.0] * d
    m = [0.0] * d
    v = [0.0] * d
    pg = [0.0] * d
    px = list(w)
    use_native = load_verified_native_core() is not None
    y_signed = 2.0 * y_tr - 1.0  # {-1, +1}

    def _loss_grad(wv: list[float]) -> tuple[float, list[float]]:
        wa = np.asarray(wv, dtype=np.float64)
        z = y_signed * (X_tr @ wa)
        # numerically stable log(1 + exp(-z))
        loss = float(np.mean(np.logaddexp(0.0, -z)) + 0.5 * reg * np.dot(wa, wa))
        coeff = -y_signed / (1.0 + np.exp(np.clip(z, -30.0, 30.0)))
        grad = (X_tr.T @ coeff) / n_tr + reg * wa
        return loss, grad.tolist()

    def _val_metrics(wv: list[float]) -> tuple[float, float]:
        wa = np.asarray(wv, dtype=np.float64)
        logits = X_va @ wa
        z = (2.0 * y_va - 1.0) * logits
        vloss = float(np.mean(np.logaddexp(0.0, -z)))
        acc = float(np.mean((logits >= 0.0).astype(np.int64) == y_va))
        return vloss, acc

    init_loss, g = _loss_grad(w)
    milestones: dict[str, float] = {}
    for t in range(1, steps + 1):
        nx, nm, nv, _nd, _ = step_program(prog, g, w, m, v, pg, px, float(t), lr, prefer_native=use_native)
        pg, px, w, m, v = g, w, nx, nm, nv
        _, g = _loss_grad(w)
        if t in (10, 20, steps):
            vl, acc = _val_metrics(w)
            milestones[f"val_loss_step_{t}"] = round(vl, 6)
            if t == steps:
                return {"init_train_loss": round(init_loss, 6), "final_val_loss": round(vl, 6), "final_val_acc": round(acc, 4), **milestones}
    raise RuntimeError("unreachable")


def _eval_ridge_optimizer(prog: Any, X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, *, lr: float = 0.08, steps: int = 40, reg: float = 0.01) -> dict[str, Any]:
    """Optimize real-world standardized L2 MSE (Ridge) loss using a frozen Slice 2 IR optimizer program."""
    n_tr, d = X_tr.shape
    w = [0.0] * d
    m = [0.0] * d
    v = [0.0] * d
    pg = [0.0] * d
    px = list(w)
    use_native = load_verified_native_core() is not None

    def _loss_grad(wv: list[float]) -> tuple[float, list[float]]:
        wa = np.asarray(wv, dtype=np.float64)
        err = X_tr @ wa - y_tr
        loss = float(0.5 * np.mean(err * err) + 0.5 * reg * np.dot(wa, wa))
        grad = (X_tr.T @ err) / n_tr + reg * wa
        return loss, grad.tolist()

    init_loss, g = _loss_grad(w)
    for t in range(1, steps + 1):
        nx, nm, nv, _nd, _ = step_program(prog, g, w, m, v, pg, px, float(t), lr, prefer_native=use_native)
        pg, px, w, m, v = g, w, nx, nm, nv
        _, g = _loss_grad(w)
    wa = np.asarray(w, dtype=np.float64)
    verr = X_va @ wa - y_va
    vmse = float(np.mean(verr * verr))
    return {"init_train_loss": round(init_loss, 6), "final_val_mse": round(vmse, 6)}


def main() -> int:
    ev_dir = REPO / "evidence"
    ev_dir.mkdir(exist_ok=True)
    agkti_pkg = REPO / "vendor" / "agkti_eng_pkg_v1.1.0"

    # ---- AA1: Immutable Baseline Evidence Bundle ----
    head_sha = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    baseline_bundle = {
        "bundle_schema": "amde-v8-phase-aa-baseline/1.0.0",
        "tested_v8_commit": head_sha,
        "prior_qualified_code_commit": "f93126e1e646d61d9f5f185cb5ef6164c18a16d0",
        "prior_audit_doc_commit": "e85975e56a0fb9bc2077e581b8d937e2f1c17266",
        "prior_ci_run_id": 51736810198,
        "v75_0_frozen": "980b7d56767ee24c6c7190b6ef0b4a6e98805e7b",
        "v75_1_patch": "37b0eb81465aa78a4232ce1b0615f2440d1a071c",
        "agkti_pin": json.loads((REPO / "vendor" / "AGKTI_PIN.json").read_text(encoding="utf-8")),
        "machine": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "sqlite": sqlite3.sqlite_version,
        },
        "domain_packs": DomainPackRegistry().validate_all(),
    }
    (ev_dir / "phase_aa_baseline_bundle.json").write_text(json.dumps(baseline_bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # ---- AA2 & AA3: Real Datasets & Leakage Audit ----
    ds_map = _load_real_datasets()
    aa2_aa3 = []
    for ds in ds_map.values():
        splitter = GroupKFold(n_splits=5)
        splits = list(splitter.split(ds["X"], ds["y"], ds["groups"]))
        for tr, va in splits:
            assert_zero_duplicate_leakage(ds["X"][tr].tolist(), ds["X"][va].tolist())
        aa2_aa3.append({
            "name": ds["name"],
            "task": ds["task"],
            "origin": ds["origin"],
            "license": ds["license"],
            "pii_risk": ds["pii_risk"],
            "shape": ds["shape"],
            "sha256": ds["sha256"],
            "duplicate_feature_rows_isolated_by_group_kfold": ds["duplicate_feature_rows"],
            "non_finite_values": ds["non_finite_values"],
            "missing_outcomes": ds["missing_outcomes"],
            "zero_leakage_5fold_verified": True,
        })

    # ---- AA4 & AA5: Real-World Tabular Evaluation, World Model Temporal Check & VOI LODO Calibration ----
    clf_names = ["breast_cancer_wisconsin", "wine_uci", "iris_uci", "digits_uci"]
    cand_builders = {
        "logreg_c0.2": lambda seed: make_pipeline(StandardScaler(), build_logistic_regression(c_value=0.2, max_iter=1000, random_state=seed)),
        "logreg_c1.0": lambda seed: make_pipeline(StandardScaler(), build_logistic_regression(c_value=1.0, max_iter=1000, random_state=seed)),
        "rf_d4_n24": lambda seed: RandomForestClassifier(n_estimators=24, max_depth=4, random_state=seed),
        "rf_dnone_n32": lambda seed: RandomForestClassifier(n_estimators=32, max_depth=None, random_state=seed),
    }
    real_scores: dict[str, dict[str, list[float]]] = {dn: {} for dn in clf_names}
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        with WorldModelEngine(tp / "aa4_wm.sqlite3") as wm:
            for dn in clf_names:
                ds = ds_map[dn]
                splits = list(GroupKFold(n_splits=5).split(ds["X"], ds["y"], ds["groups"]))
                wm.create_entity(f"ds:{dn}", "Dataset", {"shape": ds["shape"], "sha256": ds["sha256"], "dups": ds["duplicate_feature_rows"]}, provenance={"origin": ds["origin"], "license": ds["license"]}, validity_state="ACTIVE")
                for cn, fn in cand_builders.items():
                    fold_scores = [float(s) for s in cross_val_score(fn(42), ds["X"], ds["y"], cv=splits, scoring="accuracy")]
                    real_scores[dn][cn] = fold_scores
                    if wm.get_entity(f"alg:{cn}") is None:
                        wm.create_entity(f"alg:{cn}", "Algorithm", {"family": cn}, provenance={"suite": "aa4"}, validity_state="ACTIVE")
                    wm.add_relation(f"alg:{cn}", "EVALUATED_ON", f"ds:{dn}", evidence_refs=[ds["sha256"][:16]], provenance={"cv": "GroupKFold-5"})
                    for fi, sc in enumerate(fold_scores):
                        wm.record_observation(f"alg:{cn}", {"dataset": dn, "fold": fi, "score": sc}, provenance={"dataset_sha256": ds["sha256"][:16]})
            wm_consistency = wm.validate_consistency()
            wm_snap1 = wm.snapshot_state("aa4_pre_replay")
            wm_replay = wm.replay_changes()
            wm_snap2 = wm.snapshot_state("aa4_post_replay")
            wm_deterministic = wm_snap1["state_sha256"] == wm_snap2["state_sha256"]

        # Real diabetes regression check via Ridge + RF
        diab = ds_map["diabetes_efron2004"]
        diab_splits = list(GroupKFold(n_splits=5).split(diab["X"], diab["y"], diab["groups"]))
        diab_r2 = {
            "ridge_a1.0": round(float(np.mean(cross_val_score(make_pipeline(StandardScaler(), Ridge(alpha=1.0)), diab["X"], diab["y"], cv=diab_splits, scoring="r2"))), 4),
            "rf_reg_d4": round(float(np.mean(cross_val_score(RandomForestRegressor(n_estimators=24, max_depth=4, random_state=42), diab["X"], diab["y"], cv=diab_splits, scoring="r2"))), 4),
        }

        # AA5: Strict Leave-One-Dataset-Out (LODO) calibration: predict P(rf_dnone_n32 > logreg_c1.0) on unseen dataset
        lodo_probs: list[float] = []
        lodo_outcomes: list[int] = []
        for heldout_dn in clf_names:
            train_dns = [d for d in clf_names if d != heldout_dn]
            wins = [
                1 if real_scores[d]["rf_dnone_n32"][fi] > real_scores[d]["logreg_c1.0"][fi] else 0
                for d in train_dns for fi in range(5)
            ]
            p_hat = sum(wins) / len(wins)
            for fi in range(5):
                lodo_probs.append(p_hat)
                lodo_outcomes.append(1 if real_scores[heldout_dn]["rf_dnone_n32"][fi] > real_scores[heldout_dn]["logreg_c1.0"][fi] else 0)
        brier = compute_brier_score(lodo_probs, lodo_outcomes)
        ece = compute_ece(lodo_probs, lodo_outcomes, n_bins=5)
        brier_terms = [(p - y) ** 2 for p, y in zip(lodo_probs, lodo_outcomes, strict=True)]
        brier_ci = _bootstrap_ci(brier_terms, seed=101)

        # AA5: 5-policy VOI replay across real dataset candidate accuracies (cost proxy = CV runtime ms)
        voi_cands = [
            ExperimentCandidateVOI(cn, f"H-{cn}", f"real:{cn}", 0.5, False, max(0.01, statistics.mean(real_scores[d][cn][fi] for d in ("iris_uci", "wine_uci") for fi in range(5)) - 0.5), 1.0, float(10 + 15 * idx))
            for idx, cn in enumerate(cand_builders)
        ]
        realized_target = {cn: statistics.mean(real_scores[d][cn][fi] for d in ("breast_cancer_wisconsin", "digits_uci") for fi in range(5)) for cn in cand_builders}
        regrets: dict[str, list[float]] = {k: [] for k in ("voi_utility_per_cost", "lowest_cost_first", "highest_uncertainty_first", "random", "no_additional_experiment")}
        for sd in range(10):
            ev = evaluate_voi_policies(voi_cands, realized_target, budget_ms=45.0, seed=900 + sd)
            for pk, pv in ev["policies"].items():
                regrets[pk].append(pv["best_single_regret"])

        # AA6 Experiment 6A: Algorithm Transfer (frozen Slice 2 IR optimizers -> real Breast Cancer & Diabetes!)
        pool = {p.name: p for p in _make_candidate_pool()}
        transfer_opts = ["sgd_base", "momentum_0.7", "rms_comm_a", "norm_mom_rms", "hybrid_blend_a"]
        bc = ds_map["breast_cancer_wisconsin"]
        bc_splits = list(GroupKFold(n_splits=5).split(bc["X"], bc["y"], bc["groups"]))
        aa6_bc: dict[str, Any] = {}
        for on in transfer_opts:
            vlosses, vaccs = [], []
            for tr, va in bc_splits:
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(bc["X"][tr])
                X_va = scaler.transform(bc["X"][va])
                r = _eval_l2_logreg_optimizer(pool[on], X_tr, bc["y"][tr], X_va, bc["y"][va], lr=0.25, steps=40)
                vlosses.append(r["final_val_loss"])
                vaccs.append(r["final_val_acc"])
            aa6_bc[on] = {"val_loss": _stats_summary(vlosses), "val_acc": _stats_summary(vaccs)}
        sgd_bc_loss = aa6_bc["sgd_base"]["val_loss"]["mean"]
        for on in transfer_opts[1:]:
            delta = sgd_bc_loss - aa6_bc[on]["val_loss"]["mean"]
            aa6_bc[on]["loss_delta_vs_sgd_positive_is_better"] = round(delta, 4)
            aa6_bc[on]["transfer_direction"] = "POSITIVE_TRANSFER" if delta > 0.0 else "NEGATIVE_TRANSFER"

        aa6_diab: dict[str, Any] = {}
        for on in transfer_opts:
            vmses = []
            for tr, va in diab_splits:
                sx = StandardScaler()
                X_tr = sx.fit_transform(diab["X"][tr])
                X_va = sx.transform(diab["X"][va])
                ym = float(np.mean(diab["y"][tr]))
                ys = float(np.std(diab["y"][tr]))
                r = _eval_ridge_optimizer(pool[on], X_tr, (diab["y"][tr] - ym) / ys, X_va, (diab["y"][va] - ym) / ys, lr=0.08, steps=40)
                vmses.append(r["final_val_mse"])
            aa6_diab[on] = {"val_std_mse": _stats_summary(vmses)}
        sgd_diab_mse = aa6_diab["sgd_base"]["val_std_mse"]["mean"]
        for on in transfer_opts[1:]:
            delta = sgd_diab_mse - aa6_diab[on]["val_std_mse"]["mean"]
            aa6_diab[on]["mse_delta_vs_sgd_positive_is_better"] = round(delta, 4)
            aa6_diab[on]["transfer_direction"] = "POSITIVE_TRANSFER" if delta > 0.0 else "NEGATIVE_TRANSFER"

        # AA6 Experiment 6B: Search-Strategy Ranking Transfer ({iris, wine} -> {breast_cancer, digits})
        src_rank = sorted(cand_builders, key=lambda cn: -statistics.mean(real_scores[d][cn][fi] for d in ("iris_uci", "wine_uci") for fi in range(5)))
        tgt_bc_best = max(cand_builders, key=lambda cn: statistics.mean(real_scores["breast_cancer_wisconsin"][cn]))
        tgt_dg_best = max(cand_builders, key=lambda cn: statistics.mean(real_scores["digits_uci"][cn]))
        aa6_strategy = {
            "source_datasets": ["iris_uci", "wine_uci"],
            "source_top_ranked": src_rank[0],
            "source_full_ranking": src_rank,
            "target_breast_cancer": {
                "source_top_score": round(statistics.mean(real_scores["breast_cancer_wisconsin"][src_rank[0]]), 4),
                "default_logreg_score": round(statistics.mean(real_scores["breast_cancer_wisconsin"]["logreg_c1.0"]), 4),
                "oracle_best": tgt_bc_best,
                "oracle_score": round(statistics.mean(real_scores["breast_cancer_wisconsin"][tgt_bc_best]), 4),
            },
            "target_digits": {
                "source_top_score": round(statistics.mean(real_scores["digits_uci"][src_rank[0]]), 4),
                "default_logreg_score": round(statistics.mean(real_scores["digits_uci"]["logreg_c1.0"]), 4),
                "oracle_best": tgt_dg_best,
                "oracle_score": round(statistics.mean(real_scores["digits_uci"][tgt_dg_best]), 4),
            },
        }

        # AA7: End-to-end real-data tabular_ml DiscoveryPipeline run (breast_cancer!)
        s1_bc = DiscoveryPipeline(tp / "aa7_bc", agkti_package_dir=agkti_pkg).run(
            bc["X"].tolist(), bc["y"].tolist(), list(bc["cols"]), run_id="aa7-breast-cancer", dataset_id="breast_cancer_wisconsin", cv_folds=5, budget=4
        )

    # AA9: Repeated Operational & Performance Audit (5 trials each)
    wm_w_trials, wm_r_trials, voi_trials, cancel_trials = [], [], [], []
    runner = BoundedSubprocessRunner()
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        for rep in range(5):
            with WorldModelEngine(tp / f"wm_{rep}.sqlite3") as wm:
                t0 = time.perf_counter()
                for i in range(250):
                    wm.create_entity(f"e:{i}", "Algorithm", {"i": i}, provenance={"r": rep})
                wm_w_trials.append((time.perf_counter() - t0) * 1000.0)
                t1 = time.perf_counter()
                wm.replay_changes()
                wm_r_trials.append((time.perf_counter() - t1) * 1000.0)
            vc = [ExperimentCandidateVOI(f"c{i}", f"H{i}", "p", 0.5, False, 0.4, 1.0, 5.0 + i) for i in range(500)]
            t2 = time.perf_counter()
            ValueOfInformationEngine().select_next(vc, remaining_budget_ms=200.0)
            voi_trials.append((time.perf_counter() - t2) * 1000.0)
            ev = threading.Event()
            tm = threading.Timer(0.15, ev.set)
            tm.start()
            try:
                out = runner.run([sys.executable, "-c", "import time; time.sleep(20)"], timeout_s=5.0, grace_s=0.3, cancel_event=ev)
                assert out.cancelled and out.terminated_verified
                cancel_trials.append(out.elapsed_s * 1000.0)
            finally:
                tm.cancel()
        cas_reg = ArtifactRegistry(tp / "cas_perf")
        for i in range(50):
            cas_reg.put_bytes(f"obj-{i}".encode("utf-8"))
        t_cas = time.perf_counter()
        assert cas_reg.verify_all()[0]
        cas_ms = (time.perf_counter() - t_cas) * 1000.0

    fresh_rss = float(
        subprocess.check_output(
            [sys.executable, "-c", "import pathlib; print(int([l.split()[1] for l in pathlib.Path('/proc/self/status').read_text().splitlines() if l.startswith('VmRSS:')][0])/1024.0)"],
            text=True,
        ).strip()
    )

    results = {
        "aa2_aa3_real_datasets_and_leakage": aa2_aa3,
        "aa4_world_model": {
            "consistency": wm_consistency,
            "replay": wm_replay,
            "deterministic_snapshot_sha256_match": wm_deterministic,
            "real_dataset_mean_5fold_accuracy": {dn: {cn: round(statistics.mean(vs), 4) for cn, vs in dmap.items()} for dn, dmap in real_scores.items()},
            "diabetes_5fold_r2": diab_r2,
        },
        "aa5_voi_real_world_lodo_calibration": {
            "overall_calibration_status": "INSUFFICIENT_EVIDENCE_UNCALIBRATED",
            "reason": "4 classification UCI datasets (n=20 folds, n_domains=4 < 12 power floor) + 0 production field logs; LODO empirical metrics reported transparently without declaring general calibration.",
            "lodo_target": "P(rf_dnone_n32 > logreg_c1.0 on held-out dataset fold)",
            "brier_score": round(brier, 6),
            "brier_bootstrap_ci95": brier_ci,
            "ece_5bin": round(ece, 6),
            "reliability_bins": _reliability_bins(lodo_probs, lodo_outcomes, n_bins=5),
            "voi_5_policy_replay_10_seeds": {pk: _stats_summary(vs) for pk, vs in regrets.items()},
        },
        "aa6_cross_domain_transfer": {
            "exp_6a_algorithm_transfer_breast_cancer_l2_logreg": aa6_bc,
            "exp_6a_algorithm_transfer_diabetes_l2_ridge": aa6_diab,
            "exp_6b_search_strategy_ranking_transfer": aa6_strategy,
        },
        "aa7_real_data_discovery_pipeline": {
            "dataset": "breast_cancer_wisconsin",
            "status": s1_bc.status,
            "best_candidate": s1_bc.best_candidate_id,
            "cv_accuracy": s1_bc.best_cv_score,
            "dummy_margin": s1_bc.verdict_challenger["margin_over_dummy"],
            "replay_abs_diff": s1_bc.verdict_verifier["abs_diff"],
        },
        "aa9_repeated_perf_5_trials": {
            "fresh_vmrss_mb_no_heavy_ml": round(fresh_rss, 2),
            "peak_rss_mb_after_real_datasets": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
            "wm_250_write_ms": _stats_summary(wm_w_trials),
            "wm_250_replay_ms": _stats_summary(wm_r_trials),
            "voi_500_select_ms": _stats_summary(voi_trials),
            "posix_cancel_latency_ms": _stats_summary(cancel_trials),
            "cas_50_verify_ms": round(cas_ms, 2),
            "memory_limit_enforced": False,
            "enforcement_level": "MONITORED",
        },
    }
    (ev_dir / "phase_aa_validation_results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
