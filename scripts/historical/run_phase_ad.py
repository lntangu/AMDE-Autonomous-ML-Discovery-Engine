"""Phase AD — Asymmetric Downside-Risk Selectors, Fair Tuned Baselines (SGD/Momentum/Adam/L-BFGS),
Multi-Protocol Generalization, Geometry Stability, Cross-Objective Transfer, Multi-Budget VOI & Perf.

Strict discipline:
- Zero modifications to Phase AB/AC evidence artifacts or legacy selectors.
- Pre-registration (`evidence/phase_ad_preregistration.json`) frozen before running.
- All LR tuning strictly on an inner 80/20 split of `X_tr` (zero outer `X_va` leakage).
- Reuses cached ARFFs from `/tmp/amde_ab_datasets` and `/tmp/amde_ac_datasets` (zero redistribution).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import resource
import statistics
import sys
import time
from typing import Any

import numpy as np
from scipy.io import arff
from scipy.optimize import minimize
from sklearn import datasets
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from amde_v75.classic import assert_zero_duplicate_leakage
from amde_v75.compute import load_verified_native_core, step_program
from amde_v8.algo_discovery import _make_candidate_pool
from amde_v8.domain_packs import DomainPackRegistry
from amde_v8.geometry import estimate_objective_geometry
from amde_v8.optimizer_selector import (
    AsymmetricCVaRSelector,
    AsymmetricMADSelector,
    AsymmetricRiskSelector,
    ObjectiveAwareSelector,
    RevisedObjectiveAwareSelector,
)
from amde_v8.voi import ExperimentCandidateVOI, evaluate_voi_policies

AB_CACHE = Path("/tmp/amde_ab_datasets")
AC_CACHE = Path("/tmp/amde_ac_datasets")

SGD_LRS = [0.02, 0.08, 0.25, 0.8, 2.0]
MOM_LRS = [0.02, 0.08, 0.25, 0.8, 2.0]
ADAM_LRS = [0.01, 0.05, 0.1, 0.3, 0.8]
REG = 0.01
STEPS = 40


def _load_corpus() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifest = json.loads((REPO / "evidence" / "phase_ac_corpus_manifest.json").read_text(encoding="utf-8"))
    sklearn_map = {
        "sklearn_breast_cancer_wisconsin": datasets.load_breast_cancer,
        "sklearn_wine_uci": datasets.load_wine,
        "sklearn_iris_uci": datasets.load_iris,
        "sklearn_digits_uci": datasets.load_digits,
        "sklearn_diabetes_efron2004": datasets.load_diabetes,
    }
    clf_ds, opt_ds = [], []
    for m in manifest["datasets"]:
        if m.get("inclusion") != "INCLUDED":
            continue
        did = m["dataset_id"]
        if did in sklearn_map:
            ds = sklearn_map[did]()
            X = np.ascontiguousarray(ds.data, dtype=np.float64)
            y = np.ascontiguousarray(ds.target)
        else:
            num_id = did.split("_")[1]
            cache = AB_CACHE if m["cohort"] == "AB_DEV" else AC_CACHE
            data, _ = arff.loadarff(cache / f"oml_{num_id}.arff")
            meta = json.loads((cache / f"oml_{num_id}_meta.json").read_text(encoding="utf-8"))["data_set_description"]
            tname = str(meta.get("default_target_attribute", "")).split(",")[0].strip()
            if not tname or tname not in data.dtype.names:
                tname = data.dtype.names[-1]
            cols = []
            for c in data.dtype.names:
                if c == tname:
                    continue
                arr = data[c]
                if arr.dtype.kind in ("S", "U", "O"):
                    dec = [x.decode("utf-8", errors="replace") if isinstance(x, bytes) else str(x) for x in arr]
                    uniq = {v: float(i) for i, v in enumerate(sorted(set(dec) - {"?", "nan", "None"}))}
                    cols.append(np.array([np.nan if v in ("?", "nan", "None") else uniq[v] for v in dec], dtype=np.float64))
                else:
                    cols.append(arr.astype(np.float64))
            X = np.column_stack(cols)
            yr = data[tname]
            if m["task_type"] == "classification":
                if yr.dtype.kind in ("S", "U", "O"):
                    dec = [x.decode("utf-8", errors="replace") if isinstance(x, bytes) else str(x) for x in yr]
                    cmap = {v: i for i, v in enumerate(sorted(set(dec)))}
                    y = np.array([cmap[v] for v in dec], dtype=np.int64)
                else:
                    vals = sorted(set(yr.tolist()))
                    cmap = {v: i for i, v in enumerate(vals)}
                    y = np.array([cmap[v] for v in yr.tolist()], dtype=np.int64)
            else:
                y = yr.astype(np.float64)
                keep = np.isfinite(y)
                X, y = X[keep], y[keep]

        seen: dict[bytes, int] = {}
        grp = []
        for i in range(X.shape[0]):
            k = np.nan_to_num(X[i], nan=-999999.0).tobytes()
            if k not in seen:
                seen[k] = len(seen)
            grp.append(seen[k])
        entry = {"meta": m, "X": X, "y": y, "groups": np.asarray(grp, dtype=np.int64)}
        if m["task_type"] == "classification":
            clf_ds.append(entry)
            if m["n_classes"] == 2:
                opt_ds.append({**entry, "kind": "logistic"})
        else:
            opt_ds.append({**entry, "kind": "mse"})
    return clf_ds, opt_ds


def _make_obj(X: np.ndarray, y: np.ndarray, kind: str):
    n = max(1, X.shape[0])
    if kind == "logistic":
        ys = 2.0 * y - 1.0

        def lg(w: np.ndarray) -> tuple[float, np.ndarray]:
            z = ys * (X @ w)
            loss = float(np.mean(np.logaddexp(0.0, -z)) + 0.5 * REG * np.dot(w, w))
            g = (X.T @ (-ys / (1.0 + np.exp(np.clip(z, -30.0, 30.0))))) / n + REG * w
            return loss, g

        def val(w: np.ndarray) -> float:
            z = ys * (X @ w)
            return float(np.mean(np.logaddexp(0.0, -z)))
    else:
        def lg(w: np.ndarray) -> tuple[float, np.ndarray]:
            err = X @ w - y
            loss = float(0.5 * np.mean(err * err) + 0.5 * REG * np.dot(w, w))
            g = (X.T @ err) / n + REG * w
            return loss, g

        def val(w: np.ndarray) -> float:
            err = X @ w - y
            return float(np.mean(err * err))
    return lg, val


def _run_vec_opt(name: str, lg, dim: int, lr: float, steps: int = STEPS) -> np.ndarray:
    w = np.zeros(dim, dtype=np.float64)
    m = np.zeros(dim, dtype=np.float64)
    v = np.zeros(dim, dtype=np.float64)
    if name == "sgd":
        for _ in range(steps):
            _, g = lg(w)
            w = w - lr * g
    elif name == "momentum":
        for _ in range(steps):
            _, g = lg(w)
            m = 0.7 * m + g
            w = w - lr * m
    elif name == "adam":
        b1, b2, eps = 0.9, 0.999, 1e-8
        for t in range(1, steps + 1):
            _, g = lg(w)
            m = b1 * m + (1.0 - b1) * g
            v = b2 * v + (1.0 - b2) * (g * g)
            mh = m / (1.0 - b1 ** t)
            vh = v / (1.0 - b2 ** t)
            w = w - lr * mh / (np.sqrt(vh) + eps)
    return w


def _run_lbfgs(lg, dim: int, max_evals: int = STEPS) -> np.ndarray:
    res = minimize(
        lambda w: lg(w),
        np.zeros(dim, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_evals, "maxfun": max_evals},
    )
    w = res.x
    return w if np.all(np.isfinite(w)) else np.zeros(dim, dtype=np.float64)


def _tune_lr_inner(name: str, grid: list[float], X_tr: np.ndarray, y_tr: np.ndarray, kind: str) -> float:
    n = X_tr.shape[0]
    cut = max(2, int(0.8 * n))
    lg_in, val_in = _make_obj(X_tr[:cut], y_tr[:cut], kind)[0], _make_obj(X_tr[cut:], y_tr[cut:], kind)[1]
    best_lr, best_loss = grid[0], float("inf")
    for lr in grid:
        w = _run_vec_opt(name, lg_in, X_tr.shape[1], lr, steps=STEPS)
        vl = val_in(w)
        if math.isfinite(vl) and vl < best_loss:
            best_loss = vl
            best_lr = lr
    return best_lr


def _run_v8_prog(prog: Any, lg, dim: int, lr: float, use_native: bool) -> np.ndarray:
    w, m, v, pg = [0.0] * dim, [0.0] * dim, [0.0] * dim, [0.0] * dim
    px = list(w)
    _, g = lg(np.asarray(w, dtype=np.float64))
    gl = g.tolist()
    for t in range(1, STEPS + 1):
        nx, nm, nv, _nd, _ = step_program(prog, gl, w, m, v, pg, px, float(t), lr, prefer_native=use_native)
        pg, px, w, m, v = gl, w, nx, nm, nv
        _, g = lg(np.asarray(w, dtype=np.float64))
        gl = g.tolist()
    return np.asarray(w, dtype=np.float64)


def _cluster_ci(vals: list[float], n_resamples: int = 2000, seed: int = 2026) -> list[float]:
    if not vals:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(vals)
    ms = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return [round(ms[int(0.025 * (n_resamples - 1))], 6), round(ms[int(0.975 * (n_resamples - 1))], 6)]


def _geometry_scale_stability(opt_ds: list[dict[str, Any]]) -> dict[str, Any]:
    e = opt_ds[0]
    X_raw = e["X"][:150]
    y = e["y"][:150]
    out_vals = {}
    for scale in (1e-3, 1.0, 1e3):
        X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X_raw * scale))
        lg, _ = _make_obj(X, y, e["kind"])
        mid = max(1, len(y) // 2)
        h1, _ = _make_obj(X[:mid], y[:mid], e["kind"])
        h2, _ = _make_obj(X[mid:], y[mid:], e["kind"])
        fn = lambda w, _f=lg: (_f(np.asarray(w))[0], _f(np.asarray(w))[1].tolist())
        f1 = lambda w, _f=h1: (_f(np.asarray(w))[0], _f(np.asarray(w))[1].tolist())
        f2 = lambda w, _f=h2: (_f(np.asarray(w))[0], _f(np.asarray(w))[1].tolist())
        g = estimate_objective_geometry(fn, X, X.shape[1], objective_family=e["kind"], half_grad_fns=(f1, f2))
        out_vals[str(scale)] = {k: v["value"] for k, v in g["metrics"].items()}
    diffs = {k: round(max(abs(out_vals[s][k] - out_vals["1.0"][k]) for s in ("0.001", "1000.0")), 8) for k in out_vals["1.0"]}
    return {"dataset": e["meta"]["name"], "scales_tested": [1e-3, 1.0, 1e3], "max_abs_diff_vs_1_0": diffs, "stable_within_1e_4": all(v < 1e-4 for v in diffs.values())}


def _eval_selector_suite(train_ts: list[dict[str, Any]], test_ts: list[dict[str, Any]], *, fallback: str = "sgd_fixed", adaptive: str = "norm_mom_rms") -> list[dict[str, Any]]:
    recs = [{"geometry": t["geometry"], "adaptive_gain_vs_fallback": t["val_loss_means"][fallback] - t["val_loss_means"][adaptive]} for t in train_ts]
    s_old = ObjectiveAwareSelector(safe_fallback=fallback, adaptive_candidate=adaptive, min_gain_margin=0.002)
    s_sym = RevisedObjectiveAwareSelector(safe_fallback=fallback, adaptive_candidate=adaptive, ridge_alpha=5.0, z_crit=0.5)
    s_lpm = AsymmetricRiskSelector(safe_fallback=fallback, adaptive_candidate=adaptive, ridge_alpha=5.0, z_down=1.0)
    s_mad = AsymmetricMADSelector(safe_fallback=fallback, adaptive_candidate=adaptive, ridge_alpha=5.0, z_mad=0.5)
    s_cvar = AsymmetricCVaRSelector(safe_fallback=fallback, adaptive_candidate=adaptive, ridge_alpha=5.0)
    for s in (s_old, s_sym, s_lpm, s_mad, s_cvar):
        s.fit(recs)
    rows = []
    for t in test_ts:
        g = t["geometry"]
        nl = g["metrics"]["nonlinearity_ratio"]["value"]
        heur = adaptive if nl > 0.01 else fallback
        d_old, d_sym, d_lpm, d_mad, d_cvar = s_old.select(g), s_sym.select(g), s_lpm.select(g), s_mad.select(g), s_cvar.select(g)
        L = t["val_loss_means"]
        orac = min(L.values())
        rows.append({
            "task_name": t["task_name"], "cohort": t["cohort"], "domain_tag": t["domain_tag"], "objective_kind": t["objective_kind"],
            "fallback": fallback, "adaptive": adaptive,
            "decisions": {
                "current_1d": {"status": d_old.status, "pick": d_old.chosen_optimizer},
                "revised_sym_rmse": {"status": d_sym.status, "pick": d_sym.chosen_optimizer},
                "asym_lpm2": {"status": d_lpm.status, "pick": d_lpm.chosen_optimizer, "reason": d_lpm.rationale, "sigma_down": d_lpm.diagnostics_used.get("sigma_down")},
                "asym_mad": {"status": d_mad.status, "pick": d_mad.chosen_optimizer},
                "asym_cvar10": {"status": d_cvar.status, "pick": d_cvar.chosen_optimizer},
                "simple_heuristic": {"status": "SELECTED" if heur == adaptive else "NO_SAFE_ADVANTAGE", "pick": heur},
            },
            "regret_vs_oracle": {
                "sgd_fixed": round(L["sgd_fixed"] - orac, 5),
                "sgd_tuned": round(L["sgd_tuned"] - orac, 5),
                "momentum_tuned": round(L["momentum_tuned"] - orac, 5),
                "adam_tuned": round(L["adam_tuned"] - orac, 5),
                "lbfgs_matched": round(L["lbfgs_matched"] - orac, 5),
                "norm_mom_rms": round(L["norm_mom_rms"] - orac, 5),
                "rms_comm_a": round(L["rms_comm_a"] - orac, 5),
                "hybrid_blend_a": round(L["hybrid_blend_a"] - orac, 5),
                "simple_heuristic": round(L[heur] - orac, 5),
                "current_1d": round(L[d_old.chosen_optimizer] - orac, 5),
                "revised_sym_rmse": round(L[d_sym.chosen_optimizer] - orac, 5),
                "asym_lpm2": round(L[d_lpm.chosen_optimizer] - orac, 5),
                "asym_mad": round(L[d_mad.chosen_optimizer] - orac, 5),
                "asym_cvar10": round(L[d_cvar.chosen_optimizer] - orac, 5),
                "oracle_upper_bound": 0.0,
            },
            "gain_vs_fallback": {
                "direct_adaptive": round(L[fallback] - L[adaptive], 5),
                "asym_lpm2": round(L[fallback] - L[d_lpm.chosen_optimizer], 5),
                "revised_sym_rmse": round(L[fallback] - L[d_sym.chosen_optimizer], 5),
                "gain_vs_adam_direct": round(L["adam_tuned"] - L[adaptive], 5),
                "gain_vs_lbfgs_direct": round(L["lbfgs_matched"] - L[adaptive], 5),
                "gain_vs_sgd_tuned_direct": round(L["sgd_tuned"] - L[adaptive], 5),
            },
            "nt_vs_fallback": {
                "direct_adaptive": L[adaptive] > L[fallback] + 1e-4,
                "current_1d": L[d_old.chosen_optimizer] > L[fallback] + 1e-4,
                "revised_sym_rmse": L[d_sym.chosen_optimizer] > L[fallback] + 1e-4,
                "asym_lpm2": L[d_lpm.chosen_optimizer] > L[fallback] + 1e-4,
                "asym_mad": L[d_mad.chosen_optimizer] > L[fallback] + 1e-4,
                "asym_cvar10": L[d_cvar.chosen_optimizer] > L[fallback] + 1e-4,
            },
        })
    return rows


def _summarize_protocol(rows: list[dict[str, Any]]) -> dict[str, Any]:
    arms = list(rows[0]["regret_vs_oracle"].keys())
    summary_arms = {}
    for a in arms:
        regs = [r["regret_vs_oracle"][a] for r in rows]
        summary_arms[a] = {
            "mean_regret": round(statistics.mean(regs), 5),
            "ci95": _cluster_ci(regs),
            "median_regret": round(statistics.median(regs), 5),
            "worst_case_regret": round(max(regs), 5),
        }
    selectors = ("direct_adaptive", "current_1d", "revised_sym_rmse", "asym_lpm2", "asym_mad", "asym_cvar10")
    nt_counts = {s: sum(1 for r in rows if r["nt_vs_fallback"][s]) for s in selectors}
    coverage = {
        s: {
            "selected": sum(1 for r in rows if r["decisions"][s]["status"] == "SELECTED"),
            "uncertain": sum(1 for r in rows if r["decisions"][s]["status"] == "UNCERTAIN"),
            "no_safe_advantage": sum(1 for r in rows if r["decisions"][s]["status"] == "NO_SAFE_ADVANTAGE"),
        }
        for s in ("current_1d", "revised_sym_rmse", "asym_lpm2", "asym_mad", "asym_cvar10")
    }
    return {"n_tasks": len(rows), "arms": summary_arms, "nt_vs_fallback": nt_counts, "coverage": coverage}


def main() -> int:
    t_all = time.perf_counter()
    ev_dir = REPO / "evidence"
    use_native = load_verified_native_core() is not None
    assert use_native, "Expected rebuilt v7.5.1 native core loaded!"
    pool = {p.name: p for p in _make_candidate_pool()}

    _, opt_ds = _load_corpus()
    print(f"Loaded {len(opt_ds)} binary+regression optimizer datasets")

    # ---- AD3: Run ALL 8 optimizers (incl. inner-tuned SGD/Mom/Adam & matched L-BFGS) ----
    opt_tasks: list[dict[str, Any]] = []
    geom_ms_list: list[float] = []
    for e in opt_ds:
        m, X, y, groups, kind = e["meta"], e["X"], e["y"], e["groups"], e["kind"]
        splits = list(GroupKFold(n_splits=5).split(X, y, groups))
        all_opts = ("sgd_fixed", "sgd_tuned", "momentum_tuned", "adam_tuned", "lbfgs_matched", "norm_mom_rms", "rms_comm_a", "hybrid_blend_a")
        per_opt: dict[str, list[float]] = {o: [] for o in all_opts}
        chosen_lrs: dict[str, list[float]] = {"sgd": [], "momentum": [], "adam": []}
        geom_first: dict[str, Any] = {}
        sgd_def_lr = 0.25 if kind == "logistic" else 0.08
        for fi, (tr, va) in enumerate(splits):
            assert_zero_duplicate_leakage(np.nan_to_num(X[tr], nan=-999999.0).tolist(), np.nan_to_num(X[va], nan=-999999.0).tolist())
            imp, sc = SimpleImputer(strategy="median"), StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(X[tr]))
            X_va = sc.transform(imp.transform(X[va]))
            y_tr, y_va = y[tr], y[va]
            if kind == "mse":
                ym, ys = float(np.mean(y_tr)), max(float(np.std(y_tr)), 1e-12)
                y_tr, y_va = (y_tr - ym) / ys, (y_va - ym) / ys
            lg, val_fn = _make_obj(X_tr, y_tr, kind)[0], _make_obj(X_va, y_va, kind)[1]
            if fi == 0:
                mid = max(1, len(y_tr) // 2)
                h1, _ = _make_obj(X_tr[:mid], y_tr[:mid], kind)
                h2, _ = _make_obj(X_tr[mid:], y_tr[mid:], kind)
                t0 = time.perf_counter()
                geom_first = estimate_objective_geometry(
                    lambda w, _f=lg: (_f(np.asarray(w))[0], _f(np.asarray(w))[1].tolist()),
                    X_tr, X_tr.shape[1], objective_family=kind,
                    half_grad_fns=(
                        lambda w, _f=h1: (_f(np.asarray(w))[0], _f(np.asarray(w))[1].tolist()),
                        lambda w, _f=h2: (_f(np.asarray(w))[0], _f(np.asarray(w))[1].tolist()),
                    ),
                )
                geom_ms_list.append((time.perf_counter() - t0) * 1000.0)
            # Fair nested LR tuning strictly on inner 80/20 of X_tr
            lr_s = _tune_lr_inner("sgd", SGD_LRS, X_tr, y_tr, kind)
            lr_m = _tune_lr_inner("momentum", MOM_LRS, X_tr, y_tr, kind)
            lr_a = _tune_lr_inner("adam", ADAM_LRS, X_tr, y_tr, kind)
            chosen_lrs["sgd"].append(lr_s)
            chosen_lrs["momentum"].append(lr_m)
            chosen_lrs["adam"].append(lr_a)

            per_opt["sgd_fixed"].append(val_fn(_run_vec_opt("sgd", lg, X_tr.shape[1], sgd_def_lr)))
            per_opt["sgd_tuned"].append(val_fn(_run_vec_opt("sgd", lg, X_tr.shape[1], lr_s)))
            per_opt["momentum_tuned"].append(val_fn(_run_vec_opt("momentum", lg, X_tr.shape[1], lr_m)))
            per_opt["adam_tuned"].append(val_fn(_run_vec_opt("adam", lg, X_tr.shape[1], lr_a)))
            per_opt["lbfgs_matched"].append(val_fn(_run_lbfgs(lg, X_tr.shape[1], STEPS)))
            for pname in ("norm_mom_rms", "rms_comm_a", "hybrid_blend_a"):
                per_opt[pname].append(val_fn(_run_v8_prog(pool[pname], lg, X_tr.shape[1], sgd_def_lr, use_native)))

        means = {o: round(float(np.mean(per_opt[o])), 5) for o in all_opts}
        opt_tasks.append({
            "dataset_id": m["dataset_id"], "cohort": m["cohort"], "task_name": m["name"],
            "domain_tag": m["domain_tag"], "objective_kind": kind,
            "tuned_lrs_median": {k: statistics.median(v) for k, v in chosen_lrs.items()},
            "geometry": geom_first, "val_loss_means": means,
            "oracle_best": min(means, key=means.get),
        })
        print(f"  [{m['cohort']}] {m['name']:32s} {kind:8s} sgd={means['sgd_fixed']:.4f} sgdT={means['sgd_tuned']:.4f} adamT={means['adam_tuned']:.4f} lbfgs={means['lbfgs_matched']:.4f} nmr={means['norm_mom_rms']:.4f}")

    # 3-seed grouped split stability check for norm_mom_rms vs adam_tuned & sgd_tuned on 6 representative tasks
    seed_stability = []
    for e in opt_ds[:3] + opt_ds[13:16]:
        X, y, groups, kind = e["X"], e["y"], e["groups"], e["kind"]
        gss = GroupShuffleSplit(n_splits=3, test_size=0.2, random_state=2026)
        s_rows = []
        sgd_def_lr = 0.25 if kind == "logistic" else 0.08
        for tr, va in gss.split(X, y, groups):
            imp, sc = SimpleImputer(strategy="median"), StandardScaler()
            X_tr, X_va = sc.fit_transform(imp.fit_transform(X[tr])), sc.transform(imp.transform(X[va]))
            y_tr, y_va = y[tr], y[va]
            if kind == "mse":
                ym, ys = float(np.mean(y_tr)), max(float(np.std(y_tr)), 1e-12)
                y_tr, y_va = (y_tr - ym) / ys, (y_va - ym) / ys
            lg, val_fn = _make_obj(X_tr, y_tr, kind)[0], _make_obj(X_va, y_va, kind)[1]
            la = _tune_lr_inner("adam", ADAM_LRS, X_tr, y_tr, kind)
            s_rows.append({
                "adam_tuned": round(val_fn(_run_vec_opt("adam", lg, X_tr.shape[1], la)), 5),
                "lbfgs_matched": round(val_fn(_run_lbfgs(lg, X_tr.shape[1], STEPS)), 5),
                "norm_mom_rms": round(val_fn(_run_v8_prog(pool["norm_mom_rms"], lg, X_tr.shape[1], sgd_def_lr, use_native)), 5),
            })
        seed_stability.append({"task": e["meta"]["name"], "kind": kind, "splits": s_rows})

    # ---- AD4: All 4 Evaluation Protocols ----
    ab_ts = [t for t in opt_tasks if t["cohort"] == "AB_DEV"]
    ac_ts = [t for t in opt_tasks if t["cohort"] == "AC_HELDOUT"]

    t_sel_cold0 = time.perf_counter()
    blind_rows = _eval_selector_suite(ab_ts, ac_ts, fallback="sgd_fixed", adaptive="norm_mom_rms")
    sel_cold_ms = (time.perf_counter() - t_sel_cold0) * 1000.0
    t_sel_warm0 = time.perf_counter()
    _ = _eval_selector_suite(ab_ts, ac_ts, fallback="sgd_fixed", adaptive="norm_mom_rms")
    sel_warm_ms = (time.perf_counter() - t_sel_warm0) * 1000.0

    lodo_rows = []
    for i, t in enumerate(opt_tasks):
        lodo_rows.extend(_eval_selector_suite([x for j, x in enumerate(opt_tasks) if j != i], [t], fallback="sgd_fixed", adaptive="norm_mom_rms"))

    # Also test against strong fallback = adam_tuned (honest check!)
    blind_vs_adam = _eval_selector_suite(ab_ts, ac_ts, fallback="adam_tuned", adaptive="norm_mom_rms")
    lodo_vs_adam = []
    for i, t in enumerate(opt_tasks):
        lodo_vs_adam.extend(_eval_selector_suite([x for j, x in enumerate(opt_tasks) if j != i], [t], fallback="adam_tuned", adaptive="norm_mom_rms"))

    # Leave-one-domain-tag-out
    dom_tags = sorted({t["domain_tag"] for t in opt_tasks})
    lodo_dom_rows = []
    for dtag in dom_tags:
        lodo_dom_rows.extend(_eval_selector_suite([x for x in opt_tasks if x["domain_tag"] != dtag], [x for x in opt_tasks if x["domain_tag"] == dtag], fallback="sgd_fixed", adaptive="norm_mom_rms"))

    # Leave-one-objective-family-out (AC6!)
    l2m_rows = _eval_selector_suite([x for x in opt_tasks if x["objective_kind"] == "logistic"], [x for x in opt_tasks if x["objective_kind"] == "mse"], fallback="sgd_fixed", adaptive="norm_mom_rms")
    m2l_rows = _eval_selector_suite([x for x in opt_tasks if x["objective_kind"] == "mse"], [x for x in opt_tasks if x["objective_kind"] == "logistic"], fallback="sgd_fixed", adaptive="norm_mom_rms")

    # ---- AD5: Geometry Scale Stability ----
    geom_stability = _geometry_scale_stability(opt_ds)

    # ---- AD7: Multi-Budget (15%, 35%, 60%) & Multi-Difficulty VOI Benchmark on AC_HELDOUT ----
    ac_res_prev = json.loads((ev_dir / "phase_ac_results.json").read_text(encoding="utf-8"))
    clf_all = ac_res_prev["ac4_voi_calibration"]["per_dataset_clf"]
    ab_clf = [r for r in clf_all if r["cohort"] == "AB_DEV"]
    ac_clf = [r for r in clf_all if r["cohort"] == "AC_HELDOUT"]
    # Pre-run linear cost proxy fit strictly on AB_DEV rows*features
    from sklearn.linear_model import Ridge
    X_ct = np.asarray([[r["rows"] * r["features"], r["rows"]] for r in ab_clf], dtype=np.float64)
    y_ct = np.asarray([r["rf_ms"] for r in ab_clf], dtype=np.float64)
    cost_reg = Ridge(alpha=1.0).fit(X_ct, y_ct)
    ac_costs = [round(max(10.0, float(cost_reg.predict([[r["rows"] * r["features"], r["rows"]]])[0])), 2) for r in ac_clf]
    # Meta-conditioned probabilities from AB_DEV
    from sklearn.pipeline import make_pipeline
    from amde_v8.compat import build_logistic_regression
    def _mf(r):
        return [math.log1p(r["rows"]), math.log1p(r["features"]), 1.0 if r["n_classes"] > 2 else 0.0, r["logreg_c1_mean"], r["logreg_c1_std"], math.log1p(r["logreg_ms"])]
    mpipe = make_pipeline(StandardScaler(), build_logistic_regression(c_value=0.5, max_iter=1000, random_state=42))
    mpipe.fit(np.asarray([_mf(r) for r in ab_clf]), np.asarray([r["rf_wins_dataset"] for r in ab_clf]))
    ac_p_meta = [float(p) for p in mpipe.predict_proba(np.asarray([_mf(r) for r in ac_clf]))[:, 1]]

    def _run_voi_pool(items: list[tuple[dict[str, Any], float, float]], frac: float) -> dict[str, Any]:
        c_head, c_meta, realized = [], [], {}
        for r, pm, ce in items:
            hr = max(0.001, 1.0 - r["logreg_c1_mean"])
            hp = round(max(0.05, min(0.95, 0.25 + 0.75 * min(1.0, hr / 0.30))), 4)
            cid = f"rf_vs_lr:{r['name']}"
            c_head.append(ExperimentCandidateVOI(cid, f"H-{r['name']}", r["name"], hp, False, round(hr, 4), 1.0, ce))
            c_meta.append(ExperimentCandidateVOI(cid, f"H-{r['name']}", r["name"], round(max(0.05, min(0.95, pm)), 4), False, round(hr, 4), 1.0, ce))
            realized[cid] = round(max(0.0, r["rf_dnone_mean"] - r["logreg_c1_mean"]), 4)
        budget = round(frac * sum(ce for _, _, ce in items), 2)
        rh = evaluate_voi_policies(c_head, realized, budget_ms=budget, seed=42)
        rm = evaluate_voi_policies(c_meta, realized, budget_ms=budget, seed=42)
        rand200 = [evaluate_voi_policies(c_head, realized, budget_ms=budget, seed=s)["policies"]["random"]["best_single_regret"] for s in range(100, 300)]
        return {
            "budget_ms_est": budget,
            "best_possible_single_value": rh["best_possible_single_value"],
            "meta_voi": rh_pick(rm, "voi_utility_per_cost"),
            "headroom_voi": rh_pick(rh, "voi_utility_per_cost"),
            "lowest_cost": rh_pick(rh, "lowest_cost_first"),
            "highest_uncertainty": rh_pick(rh, "highest_uncertainty_first"),
            "no_experiment": rh_pick(rh, "no_additional_experiment"),
            "random_200_mean_regret": round(statistics.mean(rand200), 4),
            "random_200_range": [round(min(rand200), 4), round(max(rand200), 4)],
        }

    def rh_pick(res: dict[str, Any], key: str) -> dict[str, Any]:
        p = res["policies"][key]
        return {"regret": p["best_single_regret"], "realized": p["total_realized_value"], "cost": p["total_cost_ms"], "ig": p["total_ig_bits"]}

    full_items = list(zip(ac_clf, ac_p_meta, ac_costs, strict=True))
    hard_items = sorted(full_items, key=lambda x: x[2])[4:]  # exclude 4 cheapest tasks
    t_voi0 = time.perf_counter()
    voi_matrix = {
        "full_12": {f"{int(f*100)}pct": _run_voi_pool(full_items, f) for f in (0.15, 0.35, 0.60)},
        "hard_8": {f"{int(f*100)}pct": _run_voi_pool(hard_items, f) for f in (0.15, 0.35, 0.60)},
    }
    voi_ms = (time.perf_counter() - t_voi0) * 1000.0

    # ---- AD8: Domain Packs ----
    dreg = DomainPackRegistry()
    packs = {"validation": dreg.validate_all(), "packs": [{"domain_id": p["domain_id"], "lifecycle_state": p["lifecycle_state"], "manifest_sha256": p["manifest_sha256"]} for p in dreg.list_packs()]}

    # Compute exact win/loss of norm_mom_rms vs adam_tuned & lbfgs_matched across 27 tasks!
    strong_summary = {
        "vs_adam_tuned": {
            "norm_mom_rms_better_count": sum(1 for t in opt_tasks if t["val_loss_means"]["norm_mom_rms"] < t["val_loss_means"]["adam_tuned"] - 1e-4),
            "adam_tuned_better_count": sum(1 for t in opt_tasks if t["val_loss_means"]["adam_tuned"] < t["val_loss_means"]["norm_mom_rms"] - 1e-4),
            "tie_count": sum(1 for t in opt_tasks if abs(t["val_loss_means"]["adam_tuned"] - t["val_loss_means"]["norm_mom_rms"]) <= 1e-4),
            "mean_gain_nmr_over_adam": round(statistics.mean(t["val_loss_means"]["adam_tuned"] - t["val_loss_means"]["norm_mom_rms"] for t in opt_tasks), 5),
            "ci95": _cluster_ci([t["val_loss_means"]["adam_tuned"] - t["val_loss_means"]["norm_mom_rms"] for t in opt_tasks]),
        },
        "vs_lbfgs_matched": {
            "norm_mom_rms_better_count": sum(1 for t in opt_tasks if t["val_loss_means"]["norm_mom_rms"] < t["val_loss_means"]["lbfgs_matched"] - 1e-4),
            "lbfgs_matched_better_count": sum(1 for t in opt_tasks if t["val_loss_means"]["lbfgs_matched"] < t["val_loss_means"]["norm_mom_rms"] - 1e-4),
            "tie_count": sum(1 for t in opt_tasks if abs(t["val_loss_means"]["lbfgs_matched"] - t["val_loss_means"]["norm_mom_rms"]) <= 1e-4),
            "mean_gain_nmr_over_lbfgs": round(statistics.mean(t["val_loss_means"]["lbfgs_matched"] - t["val_loss_means"]["norm_mom_rms"] for t in opt_tasks), 5),
            "ci95": _cluster_ci([t["val_loss_means"]["lbfgs_matched"] - t["val_loss_means"]["norm_mom_rms"] for t in opt_tasks]),
        },
        "vs_sgd_tuned": {
            "norm_mom_rms_better_count": sum(1 for t in opt_tasks if t["val_loss_means"]["norm_mom_rms"] < t["val_loss_means"]["sgd_tuned"] - 1e-4),
            "sgd_tuned_better_count": sum(1 for t in opt_tasks if t["val_loss_means"]["sgd_tuned"] < t["val_loss_means"]["norm_mom_rms"] - 1e-4),
            "tie_count": sum(1 for t in opt_tasks if abs(t["val_loss_means"]["sgd_tuned"] - t["val_loss_means"]["norm_mom_rms"]) <= 1e-4),
            "mean_gain_nmr_over_sgd_tuned": round(statistics.mean(t["val_loss_means"]["sgd_tuned"] - t["val_loss_means"]["norm_mom_rms"] for t in opt_tasks), 5),
            "ci95": _cluster_ci([t["val_loss_means"]["sgd_tuned"] - t["val_loss_means"]["norm_mom_rms"] for t in opt_tasks]),
        },
    }

    results = {
        "schema": "amde-v8-phase-ad-results/1.0.0",
        "native_core_file": getattr(load_verified_native_core(), "__file__", None),
        "ad3_strong_baseline_head_to_head_27_tasks": strong_summary,
        "ad3_seed_stability_6_tasks": seed_stability,
        "ad4_blind_ab_to_ac_vs_sgd_fixed": {"summary": _summarize_protocol(blind_rows), "per_task": blind_rows},
        "ad4_lodo_27_vs_sgd_fixed": {"summary": _summarize_protocol(lodo_rows), "per_task": lodo_rows},
        "ad4_blind_ab_to_ac_vs_adam_tuned": {"summary": _summarize_protocol(blind_vs_adam), "per_task": blind_vs_adam},
        "ad4_lodo_27_vs_adam_tuned": {"summary": _summarize_protocol(lodo_vs_adam), "per_task": lodo_vs_adam},
        "ad4_leave_one_domain_out": {"summary": _summarize_protocol(lodo_dom_rows)},
        "ad5_geometry_scale_stability": geom_stability,
        "ad6_cross_objective_transfer": {
            "logistic_to_mse": _summarize_protocol(l2m_rows),
            "mse_to_logistic": _summarize_protocol(m2l_rows),
            "l2m_gain_vs_adam_direct_mean": round(statistics.mean(r["gain_vs_fallback"]["gain_vs_adam_direct"] for r in l2m_rows), 5),
            "l2m_gain_vs_lbfgs_direct_mean": round(statistics.mean(r["gain_vs_fallback"]["gain_vs_lbfgs_direct"] for r in l2m_rows), 5),
            "m2l_gain_vs_adam_direct_mean": round(statistics.mean(r["gain_vs_fallback"]["gain_vs_adam_direct"] for r in m2l_rows), 5),
            "m2l_gain_vs_lbfgs_direct_mean": round(statistics.mean(r["gain_vs_fallback"]["gain_vs_lbfgs_direct"] for r in m2l_rows), 5),
        },
        "ad7_voi_multi_budget_matrix": voi_matrix,
        "ad7_calibration_status": "INSUFFICIENT_EVIDENCE_UNCALIBRATED",
        "ad8_domain_packs": packs,
        "ad9_performance": {
            "total_runtime_s": round(time.perf_counter() - t_all, 2),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
            "mean_geometry_ms_per_task": round(statistics.mean(geom_ms_list), 3),
            "selector_cold_ms": round(sel_cold_ms, 3),
            "selector_warm_ms": round(sel_warm_ms, 3),
            "voi_6_cell_matrix_ms": round(voi_ms, 3),
            "memory_limit_enforced": False,
            "requires_cuda_llm_internet": False,
        },
        "per_task_tuned_losses": [{k: v for k, v in t.items() if k != "geometry"} for t in opt_tasks],
    }
    (ev_dir / "phase_ad_results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    compact = {
        "ad3_strong_baseline_head_to_head_27_tasks": strong_summary,
        "blind_vs_sgd_fixed": results["ad4_blind_ab_to_ac_vs_sgd_fixed"]["summary"],
        "lodo_27_vs_sgd_fixed": results["ad4_lodo_27_vs_sgd_fixed"]["summary"],
        "lodo_27_vs_adam_tuned": results["ad4_lodo_27_vs_adam_tuned"]["summary"],
        "ad5_geometry_scale_stability": geom_stability,
        "ad7_voi_multi_budget_matrix": voi_matrix,
        "ad9_performance": results["ad9_performance"],
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
