"""Phase AC — Evidence Hardening, Dataset Licensing/Provenance, Power/Family Audit,
Zero-Leakage Robust VOI Calibration, 8-Arm Objective-Aware Selector (Blind AB->AC + Nested LODO),
Cross-Objective Transfer, Domain Pack Audit, Numerical Parity & Performance.

Strict rules:
- Phase AB artifacts remain untouched and preserved.
- Phase AC held-out datasets are disjoint from Phase AB dev corpus (and from each other's families).
- Pre-registration (`evidence/phase_ac_preregistration.json`) frozen before running.
- Never redistribute OpenML `Public` ARFFs; cache only under `/tmp/amde_ac_datasets`.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import re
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
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from amde_v75.classic import assert_zero_duplicate_leakage
from amde_v75.compute import assert_bitwise_f64_equal, load_verified_native_core, step_program
from amde_v75.ir import step_program_ref
from amde_v8.algo_discovery import _make_candidate_pool
from amde_v8.compat import build_logistic_regression
from amde_v8.domain_packs import DomainPackRegistry
from amde_v8.geometry import estimate_objective_geometry
from amde_v8.optimizer_selector import ObjectiveAwareSelector, RevisedObjectiveAwareSelector
from amde_v8.voi import ExperimentCandidateVOI, compute_brier_score, compute_ece, evaluate_voi_policies

AB_CACHE = Path("/tmp/amde_ab_datasets")
AC_CACHE = Path("/tmp/amde_ac_datasets")
AC_CACHE.mkdir(parents=True, exist_ok=True)

AB_CLF_IDS = [37, 44, 1464, 1480, 1489, 1494, 40982]
AB_REG_IDS = [196, 43918, 507, 227, 189]
AC_CLF_IDS = [54, 181, 1462, 1471, 1487, 1497, 40984, 40994, 1063, 4534, 1461, 31]
AC_REG_IDS = [183, 216, 223, 547, 503, 44066]

APPROVED_OPENML_LICENSES = {"Public", "CC BY 4.0", "CC0 Public Domain", "CC0", "MIT", "BSD-3-Clause", "Public Domain"}

# Explicit domain family & known data-risk tags (checked independently, never inferred from host!)
FAMILY_NOTES: dict[str, tuple[str, str, str]] = {
    "breast_cancer_wisconsin": ("wisconsin_breast_imaging", "medical_imaging", "none"),
    "wine_uci": ("italian_wine_chem", "chemistry", "none"),
    "iris_uci": ("fisher_iris", "botany", "1_duplicate_row"),
    "digits_uci": ("uci_optdigits", "handwriting_vision", "none"),
    "diabetes_efron2004": ("efron_diabetes_prog", "clinical_regression", "none"),
    "openml_37": ("pima_diabetes", "clinical_screening", "distinct_from_efron2004"),
    "openml_44": ("hp_spambase", "email_nlp", "394_duplicate_rows"),
    "openml_1464": ("taiwan_blood_transfusion", "clinical_donor", "246_duplicate_rows"),
    "openml_1480": ("indian_liver_patient", "clinical_hepatology", "13_duplicate_rows"),
    "openml_1489": ("roars_phoneme", "speech_acoustics", "9_duplicate_rows"),
    "openml_1494": ("qsar_biodeg", "chemoinformatics", "3_duplicate_rows"),
    "openml_40982": ("semeion_steel_plates", "industrial_vision", "none"),
    "openml_196": ("statlib_autompg", "automotive", "6_missing_values"),
    "openml_43918": ("uci_energy_efficiency", "building_physics", "none"),
    "openml_507": ("pace_barry_space_ga", "spatial_econometrics", "none"),
    "openml_227": ("delve_comp_activity", "computer_systems", "shared_collector_torgo_delve_with_kin8nm"),
    "openml_189": ("delve_kin8nm", "robotics_kinematics", "shared_collector_torgo_delve_with_cpu_small"),
    "openml_54": ("turing_vehicle_silhouettes", "computer_vision", "none"),
    "openml_181": ("uci_yeast_proteomics", "molecular_biology", "none"),
    "openml_1462": ("uci_banknote_wavelet", "forensics_imaging", "none"),
    "openml_1471": ("uci_eeg_eye_state", "neurophysiology", "temporal_stream_autocorrelation_risk"),
    "openml_1487": ("uci_ozone_8hr", "atmospheric_chemistry", "missing_values_and_temporal_order"),
    "openml_1497": ("uci_wall_robot", "robotics_sensors", "none"),
    "openml_40984": ("umass_image_segment", "computer_vision", "none"),
    "openml_40994": ("pop2_climate_crashes", "climate_simulation", "computer_simulation_ensemble_not_field_obs"),
    "openml_1063": ("nasa_mdp_kc2", "software_engineering", "single_rep_of_nasa_mdp_family"),
    "openml_4534": ("huddersfield_phishing", "cybersecurity", "none"),
    "openml_1461": ("uci_bank_marketing", "finance_telemarketing", "nominal_cols_lexicographic_enc"),
    "openml_31": ("statlog_german_credit", "credit_risk", "nominal_cols_lexicographic_enc"),
    "openml_183": ("uci_abalone", "marine_biology", "nominal_sex_col_lexicographic_enc"),
    "openml_216": ("f16_elevators", "aerospace_control", "shared_collector_torgo_with_delve_set"),
    "openml_223": ("statlib_stock", "finance_equities", "temporal_market_order_risk"),
    "openml_547": ("statlib_no2", "air_pollution", "none"),
    "openml_503": ("irish_wind", "meteorology", "temporal_station_autocorrelation_risk"),
    "openml_44066": ("king_county_house_sales", "real_estate", "none"),
}


def _spdx_and_policy(lic: str) -> tuple[str, str]:
    if lic == "BSD-3-Clause":
        return "BSD-3-Clause", "PERMISSIVE_SPDX_VERIFIED"
    if lic == "CC BY 4.0":
        return "CC-BY-4.0", "PERMISSIVE_CC_WITH_ATTRIBUTION"
    if lic in ("CC0 Public Domain", "CC0"):
        return "CC0-1.0", "PUBLIC_DOMAIN_DEDICATION_SPDX"
    # OpenML "Public" is a platform tag, NOT an SPDX license!
    return "UNSPECIFIED_NOT_SPDX", "RESEARCH_REFERENCE_ONLY_DO_NOT_REDISTRIBUTE"


def _extract_citation_from_meta(meta: dict[str, Any]) -> tuple[str, str]:
    cit = str(meta.get("citation") or "").strip()
    if cit and cit.lower() != "none":
        return cit[:300], "openml_citation_field"
    desc = str(meta.get("description") or "")
    for pat in (
        r"\*\*Please cite\*\*:\s*([^\n]+(?:\n(?!\*\*)[^\n]+){0,2})",
        r"Citation Request:\s*([^\n]+(?:\n[^\n]+){0,2})",
        r"used in:\s*([^\n]+(?:\n[^\n]+){0,2})",
        r"Original source:\s*([^\n]+)",
        r"\*\*Source\*\*:\s*([^\n]+)",
    ):
        m = re.search(pat, desc, re.I)
        if m:
            txt = re.sub(r"\s+", " ", m.group(1)).strip()
            if txt and txt.lower() not in ("none", "unknown -", "unknown - date unknown"):
                return txt[:300], "recovered_from_openml_description"
    return "UNRECOVERED_CITATION_MISSING", "missing_upstream"


def _load_openml(did: int, task_kind: str, cohort: str) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    cache = AB_CACHE if cohort == "AB_DEV" else AC_CACHE
    meta_path = cache / f"oml_{did}_meta.json"
    if not meta_path.is_file():
        req = urllib.request.Request(f"https://www.openml.org/api/v1/json/data/{did}", headers={"User-Agent": "AMDE-V8-PhaseAC/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            meta_raw = r.read()
        meta_path.write_bytes(meta_raw)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))["data_set_description"]
    lic = str(meta.get("licence") or "")
    if lic not in APPROVED_OPENML_LICENSES:
        raise RuntimeError(f"OpenML {did} license {lic!r} rejected")
    arff_path = cache / f"oml_{did}.arff"
    if not arff_path.is_file():
        req = urllib.request.Request(str(meta["url"]), headers={"User-Agent": "AMDE-V8-PhaseAC/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            arff_path.write_bytes(r.read())
    raw_bytes = arff_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()

    from scipy.io import arff

    data, _ = arff.loadarff(arff_path)
    target_name = str(meta.get("default_target_attribute", "")).split(",")[0].strip()
    if not target_name or target_name not in data.dtype.names:
        target_name = data.dtype.names[-1]
    feat_names = [c for c in data.dtype.names if c != target_name]

    transforms: list[str] = []
    cols_list = []
    n_nominal = 0
    for c in feat_names:
        arr = data[c]
        if arr.dtype.kind in ("S", "U", "O"):
            n_nominal += 1
            decoded = [x.decode("utf-8", errors="replace") if isinstance(x, bytes) else str(x) for x in arr]
            uniq = {v: float(i) for i, v in enumerate(sorted(set(decoded) - {"?", "nan", "None"}))}
            col = np.array([np.nan if v in ("?", "nan", "None") else uniq[v] for v in decoded], dtype=np.float64)
        else:
            col = arr.astype(np.float64)
        cols_list.append(col)
    if n_nominal:
        transforms.append(f"lexicographic_int_encoding_for_{n_nominal}_nominal_cols_no_target_leakage")
    X = np.column_stack(cols_list) if cols_list else np.empty((len(data), 0), dtype=np.float64)

    y_raw = data[target_name]
    if task_kind == "classification":
        if y_raw.dtype.kind in ("S", "U", "O"):
            dec = [x.decode("utf-8", errors="replace") if isinstance(x, bytes) else str(x) for x in y_raw]
            cmap = {v: i for i, v in enumerate(sorted(set(dec)))}
            y = np.array([cmap[v] for v in dec], dtype=np.int64)
        else:
            vals = sorted(set(y_raw.tolist()))
            cmap = {v: i for i, v in enumerate(vals)}
            y = np.array([cmap[v] for v in y_raw.tolist()], dtype=np.int64)
    else:
        y = y_raw.astype(np.float64)
        keep = np.isfinite(y)
        if int(np.sum(~keep)):
            transforms.append(f"dropped_{int(np.sum(~keep))}_nonfinite_target_rows")
        X, y = X[keep], y[keep]

    ds_id = f"openml_{did}"
    spdx, redist = _spdx_and_policy(lic)
    cit, cit_src = _extract_citation_from_meta(meta)
    fam, domain, risk = FAMILY_NOTES[ds_id]
    n_missing = int(np.sum(~np.isfinite(X)))
    if n_missing:
        transforms.append("median_imputation_fit_strictly_inside_each_training_fold")
    transforms.append("standard_scaler_fit_strictly_inside_each_training_fold_for_linear_and_optimizer_models")
    derived_sha = hashlib.sha256(np.nan_to_num(X, nan=-999999.0).tobytes() + y.tobytes()).hexdigest()
    name = f"{meta.get('name')}_oml{did}" if meta.get("name") == "diabetes" else str(meta.get("name"))
    manifest = {
        "dataset_id": ds_id,
        "cohort": cohort,
        "name": name,
        "version": str(meta.get("version", "")),
        "origin": f"OpenML data/{did} ({meta.get('name')})",
        "original_data_url": meta.get("original_data_url"),
        "download_url": str(meta.get("url")),
        "openml_licence_field": lic,
        "openml_visibility_field": str(meta.get("visibility") or ""),
        "spdx_identifier": spdx,
        "redistribution_policy": redist,
        "platform_terms_note": "OpenML visibility='public' indicates download accessibility, NOT copyright license.",
        "citation": cit,
        "citation_source": cit_src,
        "raw_sha256": sha,
        "derived_array_sha256": derived_sha,
        "family_cluster": fam,
        "domain_tag": domain,
        "known_risk_flags": risk,
        "transformation_history": transforms,
        "target": target_name,
        "task_type": task_kind,
        "rows": int(X.shape[0]),
        "features": int(X.shape[1]),
        "nominal_features_encoded": n_nominal,
        "missing_values": n_missing,
        "n_classes": int(len(np.unique(y))) if task_kind == "classification" else None,
        "upload_date": str(meta.get("upload_date", "")),
        "inclusion": "INCLUDED",
    }
    return manifest, X, y


def _row_groups(X: np.ndarray) -> np.ndarray:
    seen: dict[bytes, int] = {}
    out = []
    for i in range(X.shape[0]):
        k = np.nan_to_num(X[i], nan=-999999.0).tobytes()
        if k not in seen:
            seen[k] = len(seen)
        out.append(seen[k])
    return np.asarray(out, dtype=np.int64)


def _cluster_boot_ci(vals: list[float], n_resamples: int = 2000, seed: int = 2026) -> list[float]:
    if not vals:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(vals)
    ms = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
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


def _clf_meta_features(r: dict[str, Any]) -> list[float]:
    # STRICTLY pre-RF decision-time features only!
    return [
        math.log1p(r["rows"]),
        math.log1p(r["features"]),
        1.0 if r["n_classes"] > 2 else 0.0,
        r["logreg_c1_mean"],
        r["logreg_c1_std"],
        math.log1p(r["logreg_ms"]),
    ]


def _fit_predict_meta_prob(train_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]]) -> list[float]:
    X_tr = np.asarray([_clf_meta_features(r) for r in train_rows], dtype=np.float64)
    y_tr = np.asarray([r["rf_wins_dataset"] for r in train_rows], dtype=np.int64)
    X_te = np.asarray([_clf_meta_features(r) for r in test_rows], dtype=np.float64)
    if len(set(y_tr.tolist())) < 2:
        p = float(np.mean(y_tr))
        return [p] * len(test_rows)
    pipe = make_pipeline(StandardScaler(), build_logistic_regression(c_value=0.5, max_iter=1000, random_state=42))
    pipe.fit(X_tr, y_tr)
    return [float(p) for p in pipe.predict_proba(X_te)[:, 1]]


def _fit_predict_cost_ms(train_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]]) -> list[float]:
    # Pre-run linear cost proxy from rows * features (NEVER test-fold measured rf_ms!)
    X_tr = np.asarray([[r["rows"] * r["features"], r["rows"]] for r in train_rows], dtype=np.float64)
    y_tr = np.asarray([r["rf_ms"] for r in train_rows], dtype=np.float64)
    X_te = np.asarray([[r["rows"] * r["features"], r["rows"]] for r in test_rows], dtype=np.float64)
    reg = Ridge(alpha=1.0).fit(X_tr, y_tr)
    return [round(max(10.0, float(v)), 2) for v in reg.predict(X_te)]


def _run_opt_objective(prog: Any, X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, *, kind: str, lr: float, steps: int = 40, reg: float = 0.01) -> tuple[float, dict[str, Any], float]:
    n_tr, d = X_tr.shape
    mid = max(1, n_tr // 2)
    w = [0.0] * d
    m = [0.0] * d
    v = [0.0] * d
    pg = [0.0] * d
    px = list(w)
    use_native = load_verified_native_core() is not None

    if kind == "logistic":
        ys_tr = 2.0 * y_tr - 1.0
        ys_va = 2.0 * y_va - 1.0

        def _make_lg(X_sub, y_sub):
            ns = max(1, len(y_sub))
            def _fn(wv):
                wa = np.asarray(wv, dtype=np.float64)
                z = y_sub * (X_sub @ wa)
                loss = float(np.mean(np.logaddexp(0.0, -z)) + 0.5 * reg * np.dot(wa, wa))
                grad = (X_sub.T @ (-y_sub / (1.0 + np.exp(np.clip(z, -30.0, 30.0))))) / ns + reg * wa
                return loss, grad.tolist()
            return _fn

        _lg = _make_lg(X_tr, ys_tr)
        h1 = _make_lg(X_tr[:mid], ys_tr[:mid])
        h2 = _make_lg(X_tr[mid:], ys_tr[mid:])

        def _val(wv):
            wa = np.asarray(wv, dtype=np.float64)
            z = ys_va * (X_va @ wa)
            return float(np.mean(np.logaddexp(0.0, -z)))
    else:
        def _make_lg(X_sub, y_sub):
            ns = max(1, len(y_sub))
            def _fn(wv):
                wa = np.asarray(wv, dtype=np.float64)
                err = X_sub @ wa - y_sub
                loss = float(0.5 * np.mean(err * err) + 0.5 * reg * np.dot(wa, wa))
                grad = (X_sub.T @ err) / ns + reg * wa
                return loss, grad.tolist()
            return _fn

        _lg = _make_lg(X_tr, y_tr)
        h1 = _make_lg(X_tr[:mid], y_tr[:mid])
        h2 = _make_lg(X_tr[mid:], y_tr[mid:])

        def _val(wv):
            wa = np.asarray(wv, dtype=np.float64)
            err = X_va @ wa - y_va
            return float(np.mean(err * err))

    t0 = time.perf_counter()
    geom = estimate_objective_geometry(_lg, X_tr, d, objective_family=kind, half_grad_fns=(h1, h2))
    geom_ms = (time.perf_counter() - t0) * 1000.0
    _, g = _lg(w)
    for t in range(1, steps + 1):
        nx, nm, nv, _nd, _ = step_program(prog, g, w, m, v, pg, px, float(t), lr, prefer_native=use_native)
        pg, px, w, m, v = g, w, nx, nm, nv
        _, g = _lg(w)
    return _val(w), geom, geom_ms


def _run_parity_and_ac8_checks() -> dict[str, Any]:
    from amde_v75.core import DivergenceError

    pool = _make_candidate_pool()
    mod = load_verified_native_core()
    g = [1e-8, -3.141592653589793, 1e3, 0.0, -0.0, 1.0 / 3.0, 1e-16, 42.5]
    x = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8]
    m = [0.01 * i for i in range(8)]
    v = [0.02 * (i + 1) for i in range(8)]
    max_checked = 0
    for p in pool:
        nx_py, nm_py, nv_py, nd_py = step_program_ref(p, g, x, m, v, g, x, 3.0, 0.05)
        nx_rs, nm_rs, nv_rs, nd_rs, backend = step_program(p, g, x, m, v, g, x, 3.0, 0.05, prefer_native=True)
        assert backend == "rust_native"
        assert_bitwise_f64_equal(nx_py, nx_rs, label=f"{p.name}.x")
        assert_bitwise_f64_equal(nm_py, nm_rs, label=f"{p.name}.m")
        assert_bitwise_f64_equal(nv_py, nv_rs, label=f"{p.name}.v")
        assert_bitwise_f64_equal(nd_py, nd_rs, label=f"{p.name}.d")
        max_checked += 1
    # Also confirm overflow/divergence guard parity across ALL pool programs on g=[1e8]*8
    g_ovf = [1e8] * 8
    ovf_hits = 0
    for p in pool:
        ovf_py = ovf_rs = False
        try:
            step_program_ref(p, g_ovf, x, m, v, g_ovf, x, 3.0, 0.05)
        except DivergenceError:
            ovf_py = True
        try:
            step_program(p, g_ovf, x, m, v, g_ovf, x, 3.0, 0.05, prefer_native=True)
        except DivergenceError:
            ovf_rs = True
        assert ovf_py == ovf_rs, f"Overflow guard mismatch on {p.name}: py={ovf_py}, rs={ovf_rs}"
        if ovf_py:
            ovf_hits += 1
    assert ovf_hits >= 1, "Expected at least one program to trigger DivergenceError on g=[1e8]*8"
    return {
        "native_loaded": mod is not None,
        "native_file": getattr(mod, "__file__", None),
        "native_contract": mod.egraph_contract_version() if mod is not None else None,
        "is_stale_tmp_wheel": "amde_v75_unpack_0xXl7p" in str(getattr(mod, "__file__", "")),
        "programs_bitwise_parity_passed": max_checked,
        "overflow_guard_parity_programs": ovf_hits,
    }


def _arm_summary(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    regs = [r["regret_vs_oracle"][arm] for r in rows]
    return {
        "mean_regret": round(statistics.mean(regs), 5),
        "mean_regret_cluster_ci95": _cluster_boot_ci(regs),
        "median_regret": round(statistics.median(regs), 5),
        "worst_case_regret": round(max(regs), 5),
    }


def main() -> int:
    t_all = time.perf_counter()
    ev_dir = REPO / "evidence"
    ac8_parity = _run_parity_and_ac8_checks()
    assert not ac8_parity["is_stale_tmp_wheel"], "Refusing to run Phase AC against stale /tmp/amde_v75_unpack_0xXl7p wheel!"

    corpus_manifests: list[dict[str, Any]] = []
    clf_data: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]] = []
    reg_data: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]] = []

    # 1. Local sklearn BSD-3-Clause (AB_DEV)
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
        fam, domain, risk = FAMILY_NOTES[name]
        sha = hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest()
        m = {
            "dataset_id": f"sklearn_{name}", "cohort": "AB_DEV", "name": name, "version": "sklearn-builtin",
            "origin": origin, "original_data_url": "https://scikit-learn.org/stable/datasets/toy_dataset.html",
            "download_url": "bundled-in-scikit-learn", "openml_licence_field": "N/A (sklearn BSD-3-Clause)",
            "openml_visibility_field": "N/A", "spdx_identifier": "BSD-3-Clause",
            "redistribution_policy": "PERMISSIVE_SPDX_VERIFIED", "citation": origin,
            "citation_source": "sklearn_dataset_docs", "raw_sha256": sha, "derived_array_sha256": sha,
            "family_cluster": fam, "domain_tag": domain, "known_risk_flags": risk,
            "transformation_history": ["standard_scaler_fit_strictly_inside_each_training_fold_for_linear_and_optimizer_models"],
            "target": "target", "task_type": kind, "rows": int(X.shape[0]), "features": int(X.shape[1]),
            "nominal_features_encoded": 0, "missing_values": 0, "duplicate_rows": int(X.shape[0] - len(np.unique(groups))),
            "n_classes": int(len(np.unique(y))) if kind == "classification" else None, "inclusion": "INCLUDED",
        }
        corpus_manifests.append(m)
        (clf_data if kind == "classification" else reg_data).append((m, X, y, groups))

    # 2. Load AB_DEV OpenML + AC_HELDOUT OpenML
    for cohort, c_ids, r_ids in (("AB_DEV", AB_CLF_IDS, AB_REG_IDS), ("AC_HELDOUT", AC_CLF_IDS, AC_REG_IDS)):
        for did in c_ids:
            try:
                m, X, y = _load_openml(did, "classification", cohort)
                groups = _row_groups(X)
                m["duplicate_rows"] = int(X.shape[0] - len(np.unique(groups)))
                corpus_manifests.append(m)
                clf_data.append((m, X, y, groups))
                print(f"[{cohort}] CLF {m['name']} ({m['rows']}x{m['features']}, c={m['n_classes']}, spdx={m['spdx_identifier']}, dups={m['duplicate_rows']})")
            except Exception as exc:
                corpus_manifests.append({"dataset_id": f"openml_{did}", "cohort": cohort, "task_type": "classification", "inclusion": "EXCLUDED", "reason": f"{type(exc).__name__}:{exc}"})
                print(f"[{cohort}] SKIP CLF {did}: {exc}")
        for did in r_ids:
            try:
                m, X, y = _load_openml(did, "regression", cohort)
                groups = _row_groups(X)
                m["duplicate_rows"] = int(X.shape[0] - len(np.unique(groups)))
                corpus_manifests.append(m)
                reg_data.append((m, X, y, groups))
                print(f"[{cohort}] REG {m['name']} ({m['rows']}x{m['features']}, spdx={m['spdx_identifier']}, dups={m['duplicate_rows']})")
            except Exception as exc:
                corpus_manifests.append({"dataset_id": f"openml_{did}", "cohort": cohort, "task_type": "regression", "inclusion": "EXCLUDED", "reason": f"{type(exc).__name__}:{exc}"})
                print(f"[{cohort}] SKIP REG {did}: {exc}")

    # Verify AC3 family uniqueness across included datasets!
    families = [m["family_cluster"] for m in corpus_manifests if m.get("inclusion") == "INCLUDED"]
    assert len(families) == len(set(families)), "Duplicate generating family detected!"
    (ev_dir / "phase_ac_corpus_manifest.json").write_text(
        json.dumps({
            "schema": "amde-v8-phase-ac-corpus-manifest/1.0.0",
            "total_included": len(families),
            "unique_family_clusters": len(set(families)),
            "ab_dev_count": sum(1 for m in corpus_manifests if m.get("inclusion") == "INCLUDED" and m["cohort"] == "AB_DEV"),
            "ac_heldout_count": sum(1 for m in corpus_manifests if m.get("inclusion") == "INCLUDED" and m["cohort"] == "AC_HELDOUT"),
            "spdx_breakdown": {
                k: sum(1 for m in corpus_manifests if m.get("inclusion") == "INCLUDED" and m["spdx_identifier"] == k)
                for k in sorted({m["spdx_identifier"] for m in corpus_manifests if m.get("inclusion") == "INCLUDED"})
            },
            "datasets": corpus_manifests,
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )

    # ---- AC4: Robust VOI Calibration (AB_DEV -> AC_HELDOUT blind + full 23-cluster LODO) ----
    clf_rows: list[dict[str, Any]] = []
    for m, X, y, groups in clf_data:
        splits = list(GroupKFold(n_splits=5).split(X, y, groups))
        for tr, va in splits:
            assert_zero_duplicate_leakage(np.nan_to_num(X[tr], nan=-999999.0).tolist(), np.nan_to_num(X[va], nan=-999999.0).tolist())
        t0 = time.perf_counter()
        lr_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), build_logistic_regression(c_value=1.0, max_iter=1000, random_state=42))
        lr_scores = cross_val_score(lr_pipe, X, y, cv=splits, scoring="accuracy")
        lr_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        rf_pipe = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=32, max_depth=None, random_state=42))
        rf_scores = cross_val_score(rf_pipe, X, y, cv=splits, scoring="accuracy")
        rf_ms = (time.perf_counter() - t1) * 1000.0
        clf_rows.append({
            "dataset_id": m["dataset_id"], "cohort": m["cohort"], "name": m["name"], "domain_tag": m["domain_tag"],
            "rows": m["rows"], "features": m["features"], "n_classes": m["n_classes"],
            "logreg_c1_mean": round(float(np.mean(lr_scores)), 4), "logreg_c1_std": round(float(np.std(lr_scores)), 4),
            "rf_dnone_mean": round(float(np.mean(rf_scores)), 4),
            "logreg_ms": round(lr_ms, 2), "rf_ms": round(rf_ms, 2),
            "rf_wins_dataset": int(np.mean(rf_scores) > np.mean(lr_scores)),
        })

    ab_clf = [r for r in clf_rows if r["cohort"] == "AB_DEV"]
    ac_clf = [r for r in clf_rows if r["cohort"] == "AC_HELDOUT"]

    # 1) Blind AB_DEV -> AC_HELDOUT calibration
    ab_base_p = sum(r["rf_wins_dataset"] for r in ab_clf) / len(ab_clf)
    ac_outs = [r["rf_wins_dataset"] for r in ac_clf]
    ac_const_probs = [ab_base_p] * len(ac_clf)
    ac_meta_probs = _fit_predict_meta_prob(ab_clf, ac_clf)
    ac_const_briers = [(p - y) ** 2 for p, y in zip(ac_const_probs, ac_outs, strict=True)]
    ac_meta_briers = [(p - y) ** 2 for p, y in zip(ac_meta_probs, ac_outs, strict=True)]

    # 2) Full 23-cluster LODO
    lodo_const_p, lodo_meta_p, lodo_y = [], [], []
    for i, target in enumerate(clf_rows):
        inner = [r for j, r in enumerate(clf_rows) if j != i]
        lodo_const_p.append(sum(r["rf_wins_dataset"] for r in inner) / len(inner))
        lodo_meta_p.append(_fit_predict_meta_prob(inner, [target])[0])
        lodo_y.append(target["rf_wins_dataset"])
    lodo_const_b = [(p - y) ** 2 for p, y in zip(lodo_const_p, lodo_y, strict=True)]
    lodo_meta_b = [(p - y) ** 2 for p, y in zip(lodo_meta_p, lodo_y, strict=True)]

    # 3) Zero-leakage tight-budget VOI policy comparison on untouched AC_HELDOUT using PRE-RUN cost proxy!
    ac_est_costs = _fit_predict_cost_ms(ab_clf, ac_clf)
    t_voi0 = time.perf_counter()
    cands_headroom = []
    cands_meta = []
    realized_ac: dict[str, float] = {}
    for r, p_meta, c_est in zip(ac_clf, ac_meta_probs, ac_est_costs, strict=True):
        headroom = max(0.001, 1.0 - r["logreg_c1_mean"])
        heur_p = round(max(0.05, min(0.95, 0.25 + 0.75 * min(1.0, headroom / 0.30))), 4)
        cid = f"rf_vs_lr:{r['name']}"
        cands_headroom.append(ExperimentCandidateVOI(cid, f"H-{r['name']}", r["name"], heur_p, False, round(headroom, 4), 1.0, c_est))
        cands_meta.append(ExperimentCandidateVOI(cid, f"H-{r['name']}", r["name"], round(max(0.05, min(0.95, p_meta)), 4), False, round(headroom, 4), 1.0, c_est))
        realized_ac[cid] = round(max(0.0, r["rf_dnone_mean"] - r["logreg_c1_mean"]), 4)
    voi_budget = round(0.35 * sum(ac_est_costs), 2)
    res_head = evaluate_voi_policies(cands_headroom, realized_ac, budget_ms=voi_budget, seed=42)
    res_meta = evaluate_voi_policies(cands_meta, realized_ac, budget_ms=voi_budget, seed=42)
    voi_overhead_ms = (time.perf_counter() - t_voi0) * 1000.0
    rand200 = [evaluate_voi_policies(cands_headroom, realized_ac, budget_ms=voi_budget, seed=s)["policies"]["random"]["best_single_regret"] for s in range(100, 300)]

    ac_meta_brier_ci = _cluster_boot_ci(ac_meta_briers)
    ac_meta_ece = compute_ece(ac_meta_probs, ac_outs, n_bins=4)
    ac4_pass = len(ac_clf) >= 12 and ac_meta_brier_ci[1] < 0.25 and ac_meta_ece <= 0.12

    # ---- AC5 & AC6: Objective Geometry, 8-Arm Selector & Cross-Domain Transfer ----
    pool = {p.name: p for p in _make_candidate_pool()}
    opt_names = ["sgd_base", "momentum_0.7", "norm_mom_rms", "rms_comm_a", "hybrid_blend_a"]
    obj_tasks: list[dict[str, Any]] = []
    geom_times_ms: list[float] = []

    for m, X, y, groups in clf_data:
        if m["n_classes"] != 2:
            continue
        splits = list(GroupKFold(n_splits=5).split(X, y, groups))
        per_opt: dict[str, list[float]] = {o: [] for o in opt_names}
        geom_first: dict[str, Any] = {}
        for fi, (tr, va) in enumerate(splits):
            imp, sc = SimpleImputer(strategy="median"), StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(X[tr]))
            X_va = sc.transform(imp.transform(X[va]))
            for o in opt_names:
                val, geom, gms = _run_opt_objective(pool[o], X_tr, y[tr], X_va, y[va], kind="logistic", lr=0.25, steps=40)
                per_opt[o].append(val)
                if fi == 0 and o == "sgd_base":
                    geom_first = geom
                    geom_times_ms.append(gms)
        means = {o: round(float(np.mean(per_opt[o])), 5) for o in opt_names}
        obj_tasks.append({
            "dataset_id": m["dataset_id"], "cohort": m["cohort"], "task_name": m["name"],
            "domain_tag": m["domain_tag"], "objective_kind": "logistic",
            "geometry_train_only": geom_first, "val_loss_means": means,
            "norm_mom_gain_vs_sgd": round(means["sgd_base"] - means["norm_mom_rms"], 5),
            "oracle_best": min(means, key=means.get), "oracle_loss": min(means.values()),
        })

    for m, X, y, groups in reg_data:
        splits = list(GroupKFold(n_splits=5).split(X, y, groups))
        per_opt = {o: [] for o in opt_names}
        geom_first = {}
        for fi, (tr, va) in enumerate(splits):
            imp, sc = SimpleImputer(strategy="median"), StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(X[tr]))
            X_va = sc.transform(imp.transform(X[va]))
            ym, ys = float(np.mean(y[tr])), max(float(np.std(y[tr])), 1e-12)
            for o in opt_names:
                val, geom, gms = _run_opt_objective(pool[o], X_tr, (y[tr] - ym) / ys, X_va, (y[va] - ym) / ys, kind="mse", lr=0.08, steps=40)
                per_opt[o].append(val)
                if fi == 0 and o == "sgd_base":
                    geom_first = geom
                    geom_times_ms.append(gms)
        means = {o: round(float(np.mean(per_opt[o])), 5) for o in opt_names}
        obj_tasks.append({
            "dataset_id": m["dataset_id"], "cohort": m["cohort"], "task_name": m["name"],
            "domain_tag": m["domain_tag"], "objective_kind": "mse",
            "geometry_train_only": geom_first, "val_loss_means": means,
            "norm_mom_gain_vs_sgd": round(means["sgd_base"] - means["norm_mom_rms"], 5),
            "oracle_best": min(means, key=means.get), "oracle_loss": min(means.values()),
        })

    def _eval_split(train_ts: list[dict[str, Any]], test_ts: list[dict[str, Any]], mode: str) -> tuple[list[dict[str, Any]], float]:
        t_sel0 = time.perf_counter()
        out = []
        if mode == "blind":
            sel_old = ObjectiveAwareSelector(safe_fallback="sgd_base", adaptive_candidate="norm_mom_rms", min_gain_margin=0.002)
            sel_old.fit([{"geometry": t["geometry_train_only"], "adaptive_gain_vs_fallback": t["norm_mom_gain_vs_sgd"]} for t in train_ts])
            sel_new = RevisedObjectiveAwareSelector(safe_fallback="sgd_base", adaptive_candidate="norm_mom_rms", ridge_alpha=5.0, z_crit=0.5)
            sel_new.fit([{"geometry": t["geometry_train_only"], "adaptive_gain_vs_fallback": t["norm_mom_gain_vs_sgd"]} for t in train_ts])
            best_fixed = min(opt_names, key=lambda o: statistics.mean(t["val_loss_means"][o] - t["oracle_loss"] for t in train_ts))
            for target in test_ts:
                d_old = sel_old.select(target["geometry_train_only"])
                d_new = sel_new.select(target["geometry_train_only"])
                nl = target["geometry_train_only"]["metrics"]["nonlinearity_ratio"]["value"]
                heur = "norm_mom_rms" if nl > 0.01 else "sgd_base"
                losses = target["val_loss_means"]
                out.append({
                    "task_name": target["task_name"], "cohort": target["cohort"], "domain_tag": target["domain_tag"],
                    "objective_kind": target["objective_kind"], "nonlinearity_ratio": nl,
                    "old_selector_status": d_old.status, "old_selector_pick": d_old.chosen_optimizer,
                    "revised_selector_status": d_new.status, "revised_selector_pick": d_new.chosen_optimizer,
                    "revised_pred_gain": d_new.diagnostics_used.get("pred_gain"),
                    "revised_lcb": d_new.diagnostics_used.get("lcb"),
                    "revised_ucb": d_new.diagnostics_used.get("ucb"),
                    "best_fixed_inner": best_fixed, "heuristic_pick": heur, "oracle_best": target["oracle_best"],
                    "regret_vs_oracle": {
                        "fixed_sgd": round(losses["sgd_base"] - target["oracle_loss"], 5),
                        "fixed_momentum": round(losses["momentum_0.7"] - target["oracle_loss"], 5),
                        "fixed_norm_mom_rms": round(losses["norm_mom_rms"] - target["oracle_loss"], 5),
                        "best_fixed_inner": round(losses[best_fixed] - target["oracle_loss"], 5),
                        "simple_heuristic": round(losses[heur] - target["oracle_loss"], 5),
                        "current_selector": round(losses[d_old.chosen_optimizer] - target["oracle_loss"], 5),
                        "revised_selector": round(losses[d_new.chosen_optimizer] - target["oracle_loss"], 5),
                        "oracle_upper_bound": 0.0,
                    },
                    "negative_transfer_vs_sgd": {
                        "norm_mom_rms": losses["norm_mom_rms"] > losses["sgd_base"] + 1e-4,
                        "current_selector": losses[d_old.chosen_optimizer] > losses["sgd_base"] + 1e-4,
                        "revised_selector": losses[d_new.chosen_optimizer] > losses["sgd_base"] + 1e-4,
                    },
                    "gain_vs_sgd": {
                        "direct_norm_mom_rms": round(losses["sgd_base"] - losses["norm_mom_rms"], 5),
                        "revised_selector": round(losses["sgd_base"] - losses[d_new.chosen_optimizer], 5),
                    },
                })
        else:
            for i, target in enumerate(test_ts):
                inner = [t for j, t in enumerate(test_ts) if j != i]
                row, _ = _eval_split(inner, [target], "blind")
                out.extend(row)
        return out, (time.perf_counter() - t_sel0) * 1000.0

    ab_tasks = [t for t in obj_tasks if t["cohort"] == "AB_DEV"]
    ac_tasks = [t for t in obj_tasks if t["cohort"] == "AC_HELDOUT"]
    blind_eval, sel_blind_ms = _eval_split(ab_tasks, ac_tasks, "blind")
    lodo_eval, sel_lodo_ms = _eval_split([], obj_tasks, "lodo")

    # AC6 Cross-objective transfer: AB_logistic -> AC_mse AND AB_mse -> AC_logistic!
    ab_log = [t for t in ab_tasks if t["objective_kind"] == "logistic"]
    ab_mse = [t for t in ab_tasks if t["objective_kind"] == "mse"]
    ac_log = [t for t in ac_tasks if t["objective_kind"] == "logistic"]
    ac_mse = [t for t in ac_tasks if t["objective_kind"] == "mse"]
    log_to_mse, _ = _eval_split(ab_log, ac_mse, "blind")
    mse_to_log, _ = _eval_split(ab_mse, ac_log, "blind")
    log_to_log, _ = _eval_split(ab_log, ac_log, "blind")
    mse_to_mse, _ = _eval_split(ab_mse, ac_mse, "blind")

    def _xfer_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        dg = [r["gain_vs_sgd"]["direct_norm_mom_rms"] for r in rows]
        rg = [r["gain_vs_sgd"]["revised_selector"] for r in rows]
        return {
            "n_targets": len(rows),
            "direct_mean_gain_vs_sgd": round(statistics.mean(dg), 5) if dg else 0.0,
            "direct_ci95": _cluster_boot_ci(dg),
            "direct_nt_count": sum(1 for r in rows if r["negative_transfer_vs_sgd"]["norm_mom_rms"]),
            "revised_mean_gain_vs_sgd": round(statistics.mean(rg), 5) if rg else 0.0,
            "revised_ci95": _cluster_boot_ci(rg),
            "revised_nt_count": sum(1 for r in rows if r["negative_transfer_vs_sgd"]["revised_selector"]),
            "revised_coverage_selected": sum(1 for r in rows if r["revised_selector_status"] == "SELECTED"),
        }

    # AC6 gate: cross-objective transfer established ONLY if BOTH cross directions have revised CI95 > 0
    l2m = _xfer_stats(log_to_mse)
    m2l = _xfer_stats(mse_to_log)
    xfer_established = (l2m["revised_ci95"][0] > 0.0 and m2l["revised_ci95"][0] > 0.0)

    arms = ("fixed_sgd", "fixed_momentum", "fixed_norm_mom_rms", "best_fixed_inner", "simple_heuristic", "current_selector", "revised_selector", "oracle_upper_bound")

    # AC7 Domain Packs
    reg_packs = DomainPackRegistry()
    packs = {
        "validation": reg_packs.validate_all(),
        "packs": [{"domain_id": p["domain_id"], "version": p["version"], "lifecycle_state": p["lifecycle_state"], "manifest_sha256": p["manifest_sha256"]} for p in reg_packs.list_packs()],
    }

    results = {
        "schema": "amde-v8-phase-ac-results/1.0.0",
        "ac8_native_parity": ac8_parity,
        "corpus_summary": {
            "total_datasets": len(clf_rows) + len(reg_data),
            "clf_total": len(clf_rows), "clf_ab_dev": len(ab_clf), "clf_ac_heldout": len(ac_clf),
            "reg_total": len(reg_data),
            "opt_tasks_total": len(obj_tasks), "opt_ab_dev": len(ab_tasks), "opt_ac_heldout": len(ac_tasks),
        },
        "ac4_voi_calibration": {
            "ac_heldout_status": "PASS" if ac4_pass else "INSUFFICIENT_EVIDENCE_UNCALIBRATED",
            "ac_heldout_constant_ab_prior": {
                "n_clusters": len(ac_clf), "prior_p": round(ab_base_p, 4),
                "brier": round(compute_brier_score(ac_const_probs, ac_outs), 6),
                "brier_ci95": _cluster_boot_ci(ac_const_briers),
                "ece_4bin": round(compute_ece(ac_const_probs, ac_outs, n_bins=4), 6),
                "reliability_bins": _reliability_bins(ac_const_probs, ac_outs, 4),
            },
            "ac_heldout_meta_conditioned_blind": {
                "n_clusters": len(ac_clf),
                "brier": round(compute_brier_score(ac_meta_probs, ac_outs), 6),
                "brier_ci95": ac_meta_brier_ci,
                "ece_4bin": round(ac_meta_ece, 6),
                "reliability_bins": _reliability_bins(ac_meta_probs, ac_outs, 4),
            },
            "combined_23_lodo_constant": {
                "n_clusters": len(clf_rows),
                "brier": round(compute_brier_score(lodo_const_p, lodo_y), 6),
                "brier_ci95": _cluster_boot_ci(lodo_const_b),
                "ece_4bin": round(compute_ece(lodo_const_p, lodo_y, n_bins=4), 6),
            },
            "combined_23_lodo_meta_conditioned": {
                "n_clusters": len(clf_rows),
                "brier": round(compute_brier_score(lodo_meta_p, lodo_y), 6),
                "brier_ci95": _cluster_boot_ci(lodo_meta_b),
                "ece_4bin": round(compute_ece(lodo_meta_p, lodo_y, n_bins=4), 6),
            },
            "ac_heldout_prerun_cost_voi_policy_benchmark": {
                "budget_ms_est": voi_budget,
                "voi_overhead_ms": round(voi_overhead_ms, 3),
                "existing_headroom_voi": res_head["policies"]["voi_utility_per_cost"],
                "domain_meta_conditioned_voi": res_meta["policies"]["voi_utility_per_cost"],
                "lowest_cost_first": res_head["policies"]["lowest_cost_first"],
                "highest_uncertainty_first": res_head["policies"]["highest_uncertainty_first"],
                "no_additional_experiment": res_head["policies"]["no_additional_experiment"],
                "random_200seed_mean_regret": round(statistics.mean(rand200), 4),
                "random_200seed_ci_range": [round(min(rand200), 4), round(max(rand200), 4)],
                "best_possible_single_value": res_head["best_possible_single_value"],
            },
            "per_dataset_clf": clf_rows,
        },
        "ac5_blind_ab_to_ac_selector": {
            "n_targets": len(blind_eval),
            "arms": {a: _arm_summary(blind_eval, a) for a in arms},
            "negative_transfer_vs_sgd": {
                "norm_mom_rms": sum(1 for r in blind_eval if r["negative_transfer_vs_sgd"]["norm_mom_rms"]),
                "current_selector": sum(1 for r in blind_eval if r["negative_transfer_vs_sgd"]["current_selector"]),
                "revised_selector": sum(1 for r in blind_eval if r["negative_transfer_vs_sgd"]["revised_selector"]),
            },
            "revised_status_counts": {st: sum(1 for r in blind_eval if r["revised_selector_status"] == st) for st in ("SELECTED", "UNCERTAIN", "NO_SAFE_ADVANTAGE")},
            "current_status_counts": {st: sum(1 for r in blind_eval if r["old_selector_status"] == st) for st in ("SELECTED", "UNCERTAIN", "NO_SAFE_ADVANTAGE")},
            "per_task_results": blind_eval,
        },
        "ac5_combined_nested_lodo_selector": {
            "n_tasks": len(lodo_eval),
            "arms": {a: _arm_summary(lodo_eval, a) for a in arms},
            "negative_transfer_vs_sgd": {
                "norm_mom_rms": sum(1 for r in lodo_eval if r["negative_transfer_vs_sgd"]["norm_mom_rms"]),
                "current_selector": sum(1 for r in lodo_eval if r["negative_transfer_vs_sgd"]["current_selector"]),
                "revised_selector": sum(1 for r in lodo_eval if r["negative_transfer_vs_sgd"]["revised_selector"]),
            },
            "revised_status_counts": {st: sum(1 for r in lodo_eval if r["revised_selector_status"] == st) for st in ("SELECTED", "UNCERTAIN", "NO_SAFE_ADVANTAGE")},
            "current_status_counts": {st: sum(1 for r in lodo_eval if r["old_selector_status"] == st) for st in ("SELECTED", "UNCERTAIN", "NO_SAFE_ADVANTAGE")},
            "per_task_results": lodo_eval,
        },
        "ac6_cross_domain_transfer": {
            "status": "ESTABLISHED" if xfer_established else "NOT_ESTABLISHED",
            "within_logistic_ab_to_ac": _xfer_stats(log_to_log),
            "within_mse_ab_to_ac": _xfer_stats(mse_to_mse),
            "cross_logistic_to_mse": l2m,
            "cross_mse_to_logistic": m2l,
        },
        "ac7_domain_packs": packs,
        "ac8_performance": {
            "total_script_runtime_s": round(time.perf_counter() - t_all, 2),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
            "mean_geometry_ms_per_task": round(statistics.mean(geom_times_ms), 3) if geom_times_ms else 0.0,
            "selector_blind_ms_total": round(sel_blind_ms, 3),
            "selector_lodo_ms_total": round(sel_lodo_ms, 3),
            "voi_policy_eval_ms": round(voi_overhead_ms, 3),
        },
    }
    (ev_dir / "phase_ac_results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {k: v for k, v in results.items() if k not in ("ac7_domain_packs",)}
    summary["ac4_voi_calibration"] = {k: v for k, v in results["ac4_voi_calibration"].items() if k != "per_dataset_clf"}
    summary["ac5_blind_ab_to_ac_selector"] = {k: v for k, v in results["ac5_blind_ab_to_ac_selector"].items() if k != "per_task_results"}
    summary["ac5_combined_nested_lodo_selector"] = {k: v for k, v in results["ac5_combined_nested_lodo_selector"].items() if k != "per_task_results"}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
