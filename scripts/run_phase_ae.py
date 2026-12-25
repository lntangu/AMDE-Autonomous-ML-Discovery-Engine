"""Phase AE — Multi-Regime Evaluation of `RegimeAwareOptimizerRouter`, L-BFGS-B Fairness & Wall-Clock Audit,
Stochastic Mini-Batch Regime B, Synthetic Stress Regime C, 3-Pool VOI Pilot Audit, Parity & SBOM.

Preserves all Phase AB, AC, AD evidence and legacy selectors untouched.
"""

from __future__ import annotations

import hashlib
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
from sklearn import datasets
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from amde_v75 import NUMERIC_CONTRACT_VERSION
from amde_v75.classic import assert_zero_duplicate_leakage
from amde_v75.compute import assert_bitwise_f64_equal, load_verified_native_core, step_program
from amde_v75.core import DivergenceError
from amde_v75.ir import step_program_ref
from amde_v8.algo_discovery import _make_candidate_pool
from amde_v8.compat import build_logistic_regression
from amde_v8.domain_packs import DomainPackRegistry
from amde_v8.geometry import estimate_objective_geometry
from amde_v8.optimizer_router import (
    REGIME_B,
    REGIME_C,
    RegimeAwareOptimizerRouter,
    WorkloadProfile,
    run_lbfgsb_optional,
)
from amde_v8.optimizer_selector import AsymmetricMADSelector, ObjectiveAwareSelector
from amde_v8.voi import ExperimentCandidateVOI, evaluate_voi_policies

AB_CACHE = Path("/tmp/amde_ab_datasets")
AC_CACHE = Path("/tmp/amde_ac_datasets")
REG = 0.01
STEPS = 40
SGD_LRS = [0.02, 0.08, 0.25, 0.8, 2.0]
ADAM_LRS = [0.01, 0.05, 0.1, 0.3, 0.8]


def _load_opt_corpus() -> list[dict[str, Any]]:
    manifest = json.loads((REPO / "evidence" / "phase_ac_corpus_manifest.json").read_text(encoding="utf-8"))
    sklearn_map = {
        "sklearn_breast_cancer_wisconsin": datasets.load_breast_cancer,
        "sklearn_wine_uci": datasets.load_wine,
        "sklearn_iris_uci": datasets.load_iris,
        "sklearn_digits_uci": datasets.load_digits,
        "sklearn_diabetes_efron2004": datasets.load_diabetes,
    }
    out = []
    for m in manifest["datasets"]:
        if m.get("inclusion") != "INCLUDED":
            continue
        if m["task_type"] == "classification" and m["n_classes"] != 2:
            continue
        did = m["dataset_id"]
        if did in sklearn_map:
            ds = sklearn_map[did]()
            X, y = np.ascontiguousarray(ds.data, dtype=np.float64), np.ascontiguousarray(ds.target)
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
        out.append({"meta": m, "X": X, "y": y, "groups": np.asarray(grp, dtype=np.int64), "kind": "logistic" if m["task_type"] == "classification" else "mse"})
    return out


def _make_obj(X: np.ndarray, y: np.ndarray, kind: str):
    n = max(1, X.shape[0])
    if kind == "logistic":
        ys = 2.0 * y - 1.0
        def lg(w: np.ndarray):
            z = ys * (X @ w)
            loss = float(np.mean(np.logaddexp(0.0, -z)) + 0.5 * REG * np.dot(w, w))
            g = (X.T @ (-ys / (1.0 + np.exp(np.clip(z, -30.0, 30.0))))) / n + REG * w
            return loss, g
        def val(w: np.ndarray) -> float:
            return float(np.mean(np.logaddexp(0.0, -ys * (X @ w))))
    else:
        def lg(w: np.ndarray):
            err = X @ w - y
            loss = float(0.5 * np.mean(err * err) + 0.5 * REG * np.dot(w, w))
            g = (X.T @ err) / n + REG * w
            return loss, g
        def val(w: np.ndarray) -> float:
            err = X @ w - y
            return float(np.mean(err * err))
    return lg, val


def _run_vec_opt(name: str, lg, dim: int, lr: float, steps: int = STEPS) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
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
        for t in range(1, steps + 1):
            _, g = lg(w)
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * (g * g)
            w = w - lr * (m / (1.0 - 0.9 ** t)) / (np.sqrt(v / (1.0 - 0.999 ** t)) + 1e-8)
    return w, (time.perf_counter() - t0) * 1000.0


def _tune_lr_inner(name: str, grid: list[float], X_tr: np.ndarray, y_tr: np.ndarray, kind: str) -> float:
    cut = max(2, int(0.8 * X_tr.shape[0]))
    lg_in, val_in = _make_obj(X_tr[:cut], y_tr[:cut], kind)[0], _make_obj(X_tr[cut:], y_tr[cut:], kind)[1]
    best_lr, best_loss = grid[0], float("inf")
    for lr in grid:
        w, _ = _run_vec_opt(name, lg_in, X_tr.shape[1], lr, steps=STEPS)
        vl = val_in(w)
        if math.isfinite(vl) and vl < best_loss:
            best_loss, best_lr = vl, lr
    return best_lr


def _run_v8_prog(prog: Any, lg, dim: int, lr: float, use_native: bool) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    w, m, v, pg = [0.0] * dim, [0.0] * dim, [0.0] * dim, [0.0] * dim
    px = list(w)
    _, g = lg(np.asarray(w, dtype=np.float64))
    gl = g.tolist()
    for t in range(1, STEPS + 1):
        nx, nm, nv, _nd, _ = step_program(prog, gl, w, m, v, pg, px, float(t), lr, prefer_native=use_native)
        pg, px, w, m, v = gl, w, nx, nm, nv
        _, g = lg(np.asarray(w, dtype=np.float64))
        gl = g.tolist()
    return np.asarray(w, dtype=np.float64), (time.perf_counter() - t0) * 1000.0


def _ci95(vals: list[float]) -> list[float]:
    if not vals:
        return [0.0, 0.0]
    rng = random.Random(2026)
    n = len(vals)
    ms = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(2000))
    return [round(ms[49], 6), round(ms[1949], 6)]


def _parity_and_stress_regime_c(pool: dict[str, Any]) -> dict[str, Any]:
    # 1) Full v75-fp64-exact-v1 bitwise parity incl. signed zero, subnormal, cancellation
    g = [1e-8, -3.141592653589793, 1e3, 0.0, -0.0, 1.0 / 3.0, 1e-16, (1e8 + 1.0) - 1e8]
    x = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8]
    m = [0.01 * i for i in range(8)]
    v = [0.02 * (i + 1) for i in range(8)]
    for p in pool.values():
        px, pm, pv, pd = step_program_ref(p, g, x, m, v, g, x, 3.0, 0.05)
        rx, rm, rv, rd, backend = step_program(p, g, x, m, v, g, x, 3.0, 0.05, prefer_native=True)
        assert backend == "rust_native"
        assert_bitwise_f64_equal(px, rx, label=f"{p.name}.x")
        assert_bitwise_f64_equal(pm, rm, label=f"{p.name}.m")
        assert_bitwise_f64_equal(pv, rv, label=f"{p.name}.v")
        assert_bitwise_f64_equal(pd, rd, label=f"{p.name}.d")

    # 2) Special value (NaN / Inf / overflow) divergence parity
    special_ok = True
    for bad in ([float("nan")] * 8, [float("inf")] * 8, [float("-inf")] * 8, [1e8] * 8):
        for p in (pool["norm_mom_rms"], pool["sgd_base"]):
            py_e = rs_e = False
            try:
                step_program_ref(p, bad, x, m, v, bad, x, 1.0, 0.05)
            except DivergenceError:
                py_e = True
            try:
                step_program(p, bad, x, m, v, bad, x, 1.0, 0.05, prefer_native=True)
            except DivergenceError:
                rs_e = True
            if py_e != rs_e:
                special_ok = False
    assert special_ok

    # 3) Synthetic Regime C engineering stress tests (NOT real-world calibration evidence!)
    rng = np.random.default_rng(7)
    X_ill = rng.standard_normal((80, 4)) * np.array([1.0, 1e2, 1e4, 1e8])
    g_ill = estimate_objective_geometry(lambda w: (float(0.5 * np.dot(w, w)), list(w)), X_ill, 4, objective_family="synthetic_ill_cond")
    router = RegimeAwareOptimizerRouter()
    dec_ill = router.route(g_ill, WorkloadProfile(is_full_batch=True, is_deterministic=True, dim=4, n_samples=80))
    dec_ovf = router.route(g_ill, WorkloadProfile(nonfinite_or_overflow_risk=True, dim=4, n_samples=80))
    rec_nan = run_lbfgsb_optional(lambda w: (float("nan"), [0.0] * 4), 4, max_evals=10)
    assert dec_ill.regime == REGIME_C and dec_ovf.regime == REGIME_C and rec_nan.nonfinite_fallback_triggered
    return {
        "label": "SYNTHETIC_ENGINEERING_STRESS_TEST_NOT_REAL_CALIBRATION",
        "numeric_contract": NUMERIC_CONTRACT_VERSION,
        "bitwise_parity_programs": len(pool),
        "special_value_divergence_parity_ok": special_ok,
        "ill_conditioned_1e8_regime": dec_ill.regime,
        "ill_conditioned_decision": dec_ill.status,
        "overflow_risk_regime": dec_ovf.regime,
        "overflow_risk_decision": dec_ovf.status,
        "lbfgsb_nan_fail_closed": rec_nan.nonfinite_fallback_triggered,
    }


def _regime_b_minibatch_eval(opt_ds: list[dict[str, Any]], pool: dict[str, Any], use_native: bool) -> dict[str, Any]:
    # 10 real datasets (5 binary clf + 5 reg) with genuine noisy mini-batch gradients (batch=32, 3 seeds, 40 steps)
    picked = [e for e in opt_ds if e["kind"] == "logistic"][:5] + [e for e in opt_ds if e["kind"] == "mse"][:5]
    router = RegimeAwareOptimizerRouter(safe_fallback="adam_tuned", adaptive_candidate="norm_mom_rms")
    rows = []
    for e in picked:
        X, y, kind = e["X"], e["y"], e["kind"]
        n = len(y)
        cut = int(0.8 * n)
        imp, sc = SimpleImputer(strategy="median"), StandardScaler()
        X_tr, X_va = sc.fit_transform(imp.fit_transform(X[:cut])), sc.transform(imp.transform(X[cut:]))
        y_tr, y_va = y[:cut], y[cut:]
        if kind == "mse":
            ym, ys = float(np.mean(y_tr)), max(float(np.std(y_tr)), 1e-12)
            y_tr, y_va = (y_tr - ym) / ys, (y_va - ym) / ys
        _, val_fn = _make_obj(X_va, y_va, kind)
        d = X_tr.shape[1]
        per_opt: dict[str, list[float]] = {"lbfgs_noisy": [], "norm_mom_rms": [], "adam_mb": [], "sgd_mb": []}
        lbfgs_fail = 0
        # Compute real Regime B geometry classification
        lg_full, _ = _make_obj(X_tr, y_tr, kind)
        mid = max(1, len(y_tr) // 2)
        h1, _ = _make_obj(X_tr[:mid], y_tr[:mid], kind)
        h2, _ = _make_obj(X_tr[mid:], y_tr[mid:], kind)
        geom = estimate_objective_geometry(
            lambda w, _f=lg_full: (_f(np.asarray(w))[0], _f(np.asarray(w))[1].tolist()),
            X_tr, d, objective_family=kind,
            half_grad_fns=(lambda w, _f=h1: (_f(np.asarray(w))[0], _f(np.asarray(w))[1].tolist()), lambda w, _f=h2: (_f(np.asarray(w))[0], _f(np.asarray(w))[1].tolist())),
        )
        rdec = router.route(geom, WorkloadProfile(is_full_batch=False, is_deterministic=False, dim=d, n_samples=len(y_tr), batch_size=32))
        if rdec.regime != REGIME_B:
            print(f"  [RegimeB eval] {e['meta']['name']} routed to {rdec.regime}: {rdec.rationale}")

        lr_sgd = 0.08 if kind == "logistic" else 0.03
        for seed in (0, 1, 2):
            rng = np.random.default_rng(100 + seed)
            def _mb_lg(wv, _rng=rng, _X=X_tr, _y=y_tr, _k=kind):
                idx = _rng.integers(0, len(_y), size=min(32, len(_y)))
                f_mb, _ = _make_obj(_X[idx], _y[idx], _k)
                lo, gr = f_mb(np.asarray(wv, dtype=np.float64))
                return lo, gr.tolist()
            # L-BFGS-B on stochastic mini-batch gradients (deliberately testing why Regime B avoids it!)
            rec_lb = run_lbfgsb_optional(_mb_lg, d, max_evals=STEPS)
            if not rec_lb.converged or rec_lb.nonfinite_fallback_triggered:
                lbfgs_fail += 1
            vl_lb = val_fn(np.asarray(rec_lb.params, dtype=np.float64))
            per_opt["lbfgs_noisy"].append(vl_lb if math.isfinite(vl_lb) and vl_lb < 1e4 else 10.0)

            # norm_mom_rms, adam, sgd on matching seeded mini-batch stream
            rng_s = np.random.default_rng(100 + seed)
            w_n, m_n, v_n, pg_n = [0.0] * d, [0.0] * d, [0.0] * d, [0.0] * d
            px_n = list(w_n)
            for t in range(1, STEPS + 1):
                idx = rng_s.integers(0, len(y_tr), size=min(32, len(y_tr)))
                f_mb, _ = _make_obj(X_tr[idx], y_tr[idx], kind)
                _, g_mb = f_mb(np.asarray(w_n, dtype=np.float64))
                gl = g_mb.tolist()
                nx, nm, nv, _, _ = step_program(pool["norm_mom_rms"], gl, w_n, m_n, v_n, pg_n, px_n, float(t), lr_sgd, prefer_native=use_native)
                pg_n, px_n, w_n, m_n, v_n = gl, w_n, nx, nm, nv
            per_opt["norm_mom_rms"].append(val_fn(np.asarray(w_n, dtype=np.float64)))

            rng_a = np.random.default_rng(100 + seed)
            wa, ma, va = np.zeros(d), np.zeros(d), np.zeros(d)
            for t in range(1, STEPS + 1):
                idx = rng_a.integers(0, len(y_tr), size=min(32, len(y_tr)))
                f_mb, _ = _make_obj(X_tr[idx], y_tr[idx], kind)
                _, ga = f_mb(wa)
                ma = 0.9 * ma + 0.1 * ga
                va = 0.999 * va + 0.001 * (ga * ga)
                wa = wa - 0.05 * (ma / (1.0 - 0.9 ** t)) / (np.sqrt(va / (1.0 - 0.999 ** t)) + 1e-8)
            per_opt["adam_mb"].append(val_fn(wa))

            rng_g = np.random.default_rng(100 + seed)
            wg = np.zeros(d)
            for _ in range(STEPS):
                idx = rng_g.integers(0, len(y_tr), size=min(32, len(y_tr)))
                f_mb, _ = _make_obj(X_tr[idx], y_tr[idx], kind)
                _, gg = f_mb(wg)
                wg = wg - lr_sgd * gg
            per_opt["sgd_mb"].append(val_fn(wg))

        rows.append({
            "task": e["meta"]["name"], "kind": kind, "router_regime": rdec.regime,
            "lbfgs_nonconv_of_3": lbfgs_fail,
            "mean_val_loss": {k: round(statistics.mean(v), 5) for k, v in per_opt.items()},
        })
    return {
        "n_tasks": len(rows), "batch_size": 32, "seeds": 3, "steps": STEPS,
        "all_routed_to_regime_b": all(r["router_regime"] == REGIME_B for r in rows),
        "all_refused_regime_a": all(r["router_regime"] in (REGIME_B, REGIME_C) for r in rows),
        "lbfgs_beats_norm_mom_rms": sum(1 for r in rows if r["mean_val_loss"]["lbfgs_noisy"] < r["mean_val_loss"]["norm_mom_rms"] - 1e-4),
        "norm_mom_rms_beats_lbfgs": sum(1 for r in rows if r["mean_val_loss"]["norm_mom_rms"] < r["mean_val_loss"]["lbfgs_noisy"] - 1e-4),
        "adam_beats_lbfgs": sum(1 for r in rows if r["mean_val_loss"]["adam_mb"] < r["mean_val_loss"]["lbfgs_noisy"] - 1e-4),
        "total_lbfgs_nonconv": sum(r["lbfgs_nonconv_of_3"] for r in rows),
        "per_task": rows,
    }


def _multi_pool_voi_audit() -> dict[str, Any]:
    ac_prev = json.loads((REPO / "evidence" / "phase_ac_results.json").read_text(encoding="utf-8"))
    clf = ac_prev["ac4_voi_calibration"]["per_dataset_clf"]
    ab_clf = [r for r in clf if r["cohort"] == "AB_DEV"]
    ac_clf = [r for r in clf if r["cohort"] == "AC_HELDOUT"]

    def _mf(r):
        return [math.log1p(r["rows"]), math.log1p(r["features"]), 1.0 if r["n_classes"] > 2 else 0.0, r["logreg_c1_mean"], r["logreg_c1_std"], math.log1p(r["logreg_ms"])]

    def _eval_pool(items: list[tuple[dict[str, Any], float, float]], frac: float) -> dict[str, Any]:
        ch, cm, real = [], [], {}
        for r, pm, ce in items:
            hr = max(0.001, 1.0 - r["logreg_c1_mean"])
            hp = round(max(0.05, min(0.95, 0.25 + 0.75 * min(1.0, hr / 0.30))), 4)
            cid = f"pilot:{r['name']}"
            ch.append(ExperimentCandidateVOI(cid, f"H-{r['name']}", r["name"], hp, False, round(hr, 4), 1.0, ce))
            cm.append(ExperimentCandidateVOI(cid, f"H-{r['name']}", r["name"], round(max(0.05, min(0.95, pm)), 4), False, round(hr, 4), 1.0, ce))
            real[cid] = round(max(0.0, r["rf_dnone_mean"] - r["logreg_c1_mean"]), 4)
        bud = round(frac * sum(ce for _, _, ce in items), 2)
        rh = evaluate_voi_policies(ch, real, budget_ms=bud, seed=42)
        rm = evaluate_voi_policies(cm, real, budget_ms=bud, seed=42)
        r200 = [evaluate_voi_policies(ch, real, budget_ms=bud, seed=s)["policies"]["random"]["best_single_regret"] for s in range(100, 300)]
        return {
            "budget_ms": bud,
            "meta_voi_regret": rm["policies"]["voi_utility_per_cost"]["best_single_regret"],
            "headroom_voi_regret": rh["policies"]["voi_utility_per_cost"]["best_single_regret"],
            "lowest_cost_regret": rh["policies"]["lowest_cost_first"]["best_single_regret"],
            "random_200_mean_regret": round(statistics.mean(r200), 4),
            "no_pilot_regret": rh["policies"]["no_additional_experiment"]["best_single_regret"],
        }

    # Pool 1 & 2: AC_HELDOUT trained on AB_DEV
    cr = Ridge(alpha=1.0).fit(np.asarray([[r["rows"] * r["features"], r["rows"]] for r in ab_clf]), np.asarray([r["rf_ms"] for r in ab_clf]))
    mp = make_pipeline(StandardScaler(), build_logistic_regression(c_value=0.5, max_iter=1000, random_state=42))
    mp.fit(np.asarray([_mf(r) for r in ab_clf]), np.asarray([r["rf_wins_dataset"] for r in ab_clf]))
    ac_items = [(r, float(p), round(max(10.0, float(c)), 2)) for r, p, c in zip(ac_clf, mp.predict_proba(np.asarray([_mf(r) for r in ac_clf]))[:, 1], cr.predict(np.asarray([[r["rows"] * r["features"], r["rows"]] for r in ac_clf])), strict=True)]

    # Pool 3: AB_DEV 11 clf (trained strictly on AC_HELDOUT — completely swapped independent third pool!)
    cr3 = Ridge(alpha=1.0).fit(np.asarray([[r["rows"] * r["features"], r["rows"]] for r in ac_clf]), np.asarray([r["rf_ms"] for r in ac_clf]))
    mp3 = make_pipeline(StandardScaler(), build_logistic_regression(c_value=0.5, max_iter=1000, random_state=42))
    mp3.fit(np.asarray([_mf(r) for r in ac_clf]), np.asarray([r["rf_wins_dataset"] for r in ac_clf]))
    ab_items = [(r, float(p), round(max(10.0, float(c)), 2)) for r, p, c in zip(ab_clf, mp3.predict_proba(np.asarray([_mf(r) for r in ab_clf]))[:, 1], cr3.predict(np.asarray([[r["rows"] * r["features"], r["rows"]] for r in ab_clf])), strict=True)]

    return {
        "calibration_status": "INSUFFICIENT_EVIDENCE_UNCALIBRATED",
        "pool_1_ac_full_12": {"15pct": _eval_pool(ac_items, 0.15), "35pct": _eval_pool(ac_items, 0.35)},
        "pool_2_ac_hard_8": {"15pct": _eval_pool(sorted(ac_items, key=lambda x: x[2])[4:], 0.15), "35pct": _eval_pool(sorted(ac_items, key=lambda x: x[2])[4:], 0.35)},
        "pool_3_ab_11_swapped": {"20pct": _eval_pool(ab_items, 0.20), "35pct": _eval_pool(ab_items, 0.35)},
    }


def _generate_sbom() -> dict[str, Any]:
    import importlib.metadata as md

    pkgs = []
    for name in ("amde-v8-foundation", "amde_v75_core", "numpy", "scikit-learn", "scipy"):
        try:
            ver = md.version(name)
        except md.PackageNotFoundError:
            ver = "not_installed_as_dist_in_dev_env"
        pkgs.append({"name": name, "version": ver})
    cargo_lock = REPO / "rust" / "amde_v75_core" / "Cargo.lock"
    return {
        "bomFormat": "AMDE-Minimal-SBOM/1.0",
        "python_version": sys.version.split()[0],
        "numeric_contract": NUMERIC_CONTRACT_VERSION,
        "rust_source_revision": "v7.5.1 (37b0eb81465aa78a4232ce1b0615f2440d1a071c)",
        "cargo_lock_sha256": hashlib.sha256(cargo_lock.read_bytes()).hexdigest(),
        "agkti_vendor_sha256": "af4897f3de5335852543324444c132d37c807ec8b9f9edce2dcb4d238dd02d9e",
        "components": pkgs,
    }


def main() -> int:
    t_all = time.perf_counter()
    ev_dir = REPO / "evidence"
    use_native = load_verified_native_core() is not None
    assert use_native
    pool = {p.name: p for p in _make_candidate_pool()}

    ae9_parity = _parity_and_stress_regime_c(pool)
    opt_ds = _load_opt_corpus()

    # ---- AE4 + AE6 Regime A (27 real datasets, full wall-clock + nfev + njev + convergence!) ----
    tasks = []
    router_latencies = []
    for e in opt_ds:
        m, X, y, groups, kind = e["meta"], e["X"], e["y"], e["groups"], e["kind"]
        splits = list(GroupKFold(n_splits=5).split(X, y, groups))
        per_opt: dict[str, list[float]] = {k: [] for k in ("sgd_fixed", "sgd_tuned", "momentum_0.7", "adam_tuned", "norm_mom_rms", "rms_comm_a", "hybrid_blend_a", "lbfgs_matched")}
        times_ms: dict[str, list[float]] = {k: [] for k in ("sgd_tuned", "adam_tuned", "norm_mom_rms", "lbfgs_matched")}
        lb_nfev, lb_njev, lb_conv = [], [], 0
        geom_first: dict[str, Any] = {}
        sgd_def = 0.25 if kind == "logistic" else 0.08
        for fi, (tr, va) in enumerate(splits):
            assert_zero_duplicate_leakage(np.nan_to_num(X[tr], nan=-999999.0).tolist(), np.nan_to_num(X[va], nan=-999999.0).tolist())
            imp, sc = SimpleImputer(strategy="median"), StandardScaler()
            X_tr, X_va = sc.fit_transform(imp.fit_transform(X[tr])), sc.transform(imp.transform(X[va]))
            y_tr, y_va = y[tr], y[va]
            if kind == "mse":
                ym, ys = float(np.mean(y_tr)), max(float(np.std(y_tr)), 1e-12)
                y_tr, y_va = (y_tr - ym) / ys, (y_va - ym) / ys
            lg, val_fn = _make_obj(X_tr, y_tr, kind)[0], _make_obj(X_va, y_va, kind)[1]
            d = X_tr.shape[1]
            if fi == 0:
                mid = max(1, len(y_tr) // 2)
                h1, _ = _make_obj(X_tr[:mid], y_tr[:mid], kind)
                h2, _ = _make_obj(X_tr[mid:], y_tr[mid:], kind)
                geom_first = estimate_objective_geometry(
                    lambda w, _f=lg: (_f(np.asarray(w))[0], _f(np.asarray(w))[1].tolist()),
                    X_tr, d, objective_family=kind,
                    half_grad_fns=(lambda w, _f=h1: (_f(np.asarray(w))[0], _f(np.asarray(w))[1].tolist()), lambda w, _f=h2: (_f(np.asarray(w))[0], _f(np.asarray(w))[1].tolist())),
                )
            ls = _tune_lr_inner("sgd", SGD_LRS, X_tr, y_tr, kind)
            la = _tune_lr_inner("adam", ADAM_LRS, X_tr, y_tr, kind)
            ws_f, _ = _run_vec_opt("sgd", lg, d, sgd_def)
            ws_t, ts_t = _run_vec_opt("sgd", lg, d, ls)
            wm_f, _ = _run_vec_opt("momentum", lg, d, sgd_def)
            wa_t, ta_t = _run_vec_opt("adam", lg, d, la)
            rec_lb = run_lbfgsb_optional(lambda w, _f=lg: (_f(np.asarray(w))[0], _f(np.asarray(w))[1].tolist()), d, max_evals=STEPS)
            lb_nfev.append(rec_lb.nfev)
            lb_njev.append(rec_lb.njev)
            if rec_lb.converged:
                lb_conv += 1
            wn, tn = _run_v8_prog(pool["norm_mom_rms"], lg, d, sgd_def, use_native)
            wr, _ = _run_v8_prog(pool["rms_comm_a"], lg, d, sgd_def, use_native)
            wh, _ = _run_v8_prog(pool["hybrid_blend_a"], lg, d, sgd_def, use_native)

            per_opt["sgd_fixed"].append(val_fn(ws_f))
            per_opt["sgd_tuned"].append(val_fn(ws_t))
            per_opt["momentum_0.7"].append(val_fn(wm_f))
            per_opt["adam_tuned"].append(val_fn(wa_t))
            per_opt["lbfgs_matched"].append(val_fn(np.asarray(rec_lb.params, dtype=np.float64)))
            per_opt["norm_mom_rms"].append(val_fn(wn))
            per_opt["rms_comm_a"].append(val_fn(wr))
            per_opt["hybrid_blend_a"].append(val_fn(wh))
            times_ms["sgd_tuned"].append(ts_t)
            times_ms["adam_tuned"].append(ta_t)
            times_ms["norm_mom_rms"].append(tn)
            times_ms["lbfgs_matched"].append(rec_lb.wall_clock_ms)

        means = {k: round(float(np.mean(v)), 5) for k, v in per_opt.items()}
        tasks.append({
            "task_name": m["name"], "cohort": m["cohort"], "domain_tag": m["domain_tag"], "objective_kind": kind,
            "dim": X.shape[1], "rows": X.shape[0], "geometry": geom_first, "val_loss_means": means,
            "lbfgs_accounting": {"mean_nfev": round(statistics.mean(lb_nfev), 1), "mean_njev": round(statistics.mean(lb_njev), 1), "converged_folds_of_5": lb_conv},
            "mean_wall_ms": {k: round(statistics.mean(v), 3) for k, v in times_ms.items()},
        })

    # Evaluate RegimeAwareOptimizerRouter vs ALL 11 other arms in 27-task LODO and blind AB->AC!
    def _eval_split(tr_ts, te_ts):
        recs = [{"geometry": t["geometry"], "adaptive_gain_vs_fallback": t["val_loss_means"]["sgd_fixed"] - t["val_loss_means"]["norm_mom_rms"]} for t in tr_ts]
        s_old = ObjectiveAwareSelector(safe_fallback="sgd_fixed", adaptive_candidate="norm_mom_rms")
        s_mad = AsymmetricMADSelector(safe_fallback="sgd_fixed", adaptive_candidate="norm_mom_rms")
        router = RegimeAwareOptimizerRouter(safe_fallback="sgd_fixed", adaptive_candidate="norm_mom_rms")
        s_old.fit(recs)
        s_mad.fit(recs)
        router.fit_risk_selector(recs)
        rows = []
        for t in te_ts:
            g = t["geometry"]
            L = t["val_loss_means"]
            orac = min(L.values())
            prof = WorkloadProfile(is_full_batch=True, is_deterministic=True, dim=t["dim"], n_samples=t["rows"], scipy_available=True)
            rd = router.route(g, prof)
            router_latencies.append(rd.routing_latency_ms)
            d_old, d_mad = s_old.select(g), s_mad.select(g)
            nl = g["metrics"]["nonlinearity_ratio"]["value"]
            heur = "norm_mom_rms" if nl > 0.01 else "sgd_fixed"
            rows.append({
                "task_name": t["task_name"], "cohort": t["cohort"], "domain_tag": t["domain_tag"], "objective_kind": t["objective_kind"],
                "router_regime": rd.regime, "router_status": rd.status, "router_pick": rd.chosen_optimizer,
                "regret": {
                    "sgd_fixed": round(L["sgd_fixed"] - orac, 5),
                    "sgd_tuned": round(L["sgd_tuned"] - orac, 5),
                    "momentum_0.7": round(L["momentum_0.7"] - orac, 5),
                    "adam_tuned": round(L["adam_tuned"] - orac, 5),
                    "norm_mom_rms": round(L["norm_mom_rms"] - orac, 5),
                    "lbfgs_matched": round(L["lbfgs_matched"] - orac, 5),
                    "simple_heuristic": round(L[heur] - orac, 5),
                    "current_1d": round(L[d_old.chosen_optimizer] - orac, 5),
                    "asym_mad": round(L[d_mad.chosen_optimizer] - orac, 5),
                    "regime_aware_router": round(L[rd.chosen_optimizer] - orac, 5),
                    "oracle_upper_bound": 0.0,
                },
                "nt_vs_sgd_fixed": L[rd.chosen_optimizer] > L["sgd_fixed"] + 1e-4,
                "nt_vs_adam_tuned": L[rd.chosen_optimizer] > L["adam_tuned"] + 1e-4,
            })
        return rows

    ab_ts = [t for t in tasks if t["cohort"] == "AB_DEV"]
    ac_ts = [t for t in tasks if t["cohort"] == "AC_HELDOUT"]
    blind_rows = _eval_split(ab_ts, ac_ts)
    lodo_rows = []
    for i, t in enumerate(tasks):
        lodo_rows.extend(_eval_split([x for j, x in enumerate(tasks) if j != i], [t]))

    def _sum(rows):
        arms = list(rows[0]["regret"].keys())
        return {
            "n_tasks": len(rows),
            "regimes": {rg: sum(1 for r in rows if r["router_regime"] == rg) for rg in sorted({r["router_regime"] for r in rows})},
            "router_nt_vs_sgd_fixed": sum(1 for r in rows if r["nt_vs_sgd_fixed"]),
            "router_nt_vs_adam_tuned": sum(1 for r in rows if r["nt_vs_adam_tuned"]),
            "arms": {a: {"mean": round(statistics.mean(r["regret"][a] for r in rows), 5), "ci95": _ci95([r["regret"][a] for r in rows]), "median": round(statistics.median(r["regret"][a] for r in rows), 5), "worst": round(max(r["regret"][a] for r in rows), 5)} for a in arms},
        }

    # ---- AE3/AE7 Regime B Real Mini-Batch Evaluation ----
    regime_b = _regime_b_minibatch_eval(opt_ds, pool, use_native)

    # ---- AE8 Multi-Pool VOI Pilot Audit ----
    voi_3pool = _multi_pool_voi_audit()

    # ---- AE10 SBOM & Domain Packs ----
    sbom = _generate_sbom()
    (ev_dir / "phase_ae_sbom.json").write_text(json.dumps(sbom, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    dreg = DomainPackRegistry()
    packs = {"validation": dreg.validate_all(), "packs": [{"domain_id": p["domain_id"], "lifecycle_state": p["lifecycle_state"]} for p in dreg.list_packs()]}

    # Wall-clock fairness summary
    wc = {k: round(statistics.mean(t["mean_wall_ms"][k] for t in tasks), 3) for k in ("sgd_tuned", "adam_tuned", "norm_mom_rms", "lbfgs_matched")}
    lb_nfev_mean = round(statistics.mean(t["lbfgs_accounting"]["mean_nfev"] for t in tasks), 2)
    lb_conv_total = sum(t["lbfgs_accounting"]["converged_folds_of_5"] for t in tasks)

    results = {
        "schema": "amde-v8-phase-ae-results/1.0.0",
        "ae9_parity_and_regime_c_stress": ae9_parity,
        "ae4_lbfgs_fairness_accounting": {
            "total_folds": len(tasks) * 5,
            "lbfgs_converged_folds": lb_conv_total,
            "lbfgs_mean_nfev_per_fold": lb_nfev_mean,
            "mean_wall_clock_ms_per_fold": wc,
            "note": "Matched maxfun=40 eval budget; L-BFGS-B line searches recorded explicitly alongside wall-clock ms.",
        },
        "ae6_regime_a_blind_ab_to_ac": {"summary": _sum(blind_rows), "per_task": blind_rows},
        "ae6_regime_a_lodo_27": {"summary": _sum(lodo_rows), "per_task": lodo_rows},
        "ae7_regime_b_minibatch_10_tasks": regime_b,
        "ae8_voi_3_pool_pilot_audit": voi_3pool,
        "ae10_domain_packs": packs,
        "ae9_performance": {
            "total_runtime_s": round(time.perf_counter() - t_all, 2),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
            "mean_routing_latency_ms": round(statistics.mean(router_latencies), 4),
            "memory_limit_enforced": False,
            "requires_cuda_llm_internet": False,
        },
    }
    (ev_dir / "phase_ae_results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    compact = {
        "ae9_parity_and_regime_c_stress": ae9_parity,
        "ae4_lbfgs_fairness_accounting": results["ae4_lbfgs_fairness_accounting"],
        "regime_a_lodo_27": results["ae6_regime_a_lodo_27"]["summary"],
        "regime_b_summary": {k: v for k, v in regime_b.items() if k != "per_task"},
        "ae8_voi_3_pool_pilot_audit": voi_3pool,
        "ae9_performance": results["ae9_performance"],
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
