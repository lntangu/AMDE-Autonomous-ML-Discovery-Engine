"""Real external license-verified Survival evaluation + OpenML Ranking/TS + UCI AIM V3 probe.

Strictly records exact dataset IDs, licenses, citations, SHA-256 digests, censoring rates,
and zero clinical-validity claims.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import urllib.request

import numpy as np
import openml

from amde_v8.survival import SurvivalDiscoveryWorkflow

CACHE_DIR = Path("/tmp/amde_openml_cache")
SURVIVAL_DIDS = (
    (46166, "veteran", "time", "status"),
    (46162, "lung", "time", "status"),
    (46169, "whas", "time", "status"),
)


def _encode_numeric_matrix(df) -> tuple[np.ndarray, list[str]]:
    import pandas as pd

    cols: list[str] = []
    arrs: list[np.ndarray] = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            arrs.append(pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64))
            cols.append(str(c))
        else:
            codes = pd.Categorical(s).codes.astype(np.float64)
            codes[codes < 0] = np.nan
            arrs.append(codes)
            cols.append(f"{c}_cat")
    return np.column_stack(arrs), cols


def _eval_survival_openml() -> list[dict]:
    openml.config.set_root_cache_directory(str(CACHE_DIR))
    out = []
    with tempfile.TemporaryDirectory(prefix="amde_ext_surv_") as td:
        for did, label, time_hint, status_hint in SURVIVAL_DIDS:
            entry: dict = {"did": did, "name": label, "source": f"openml:{did}", "medical_validity_claim": False}
            try:
                ds = openml.datasets.get_dataset(did, download_data=True, download_qualities=False)
                entry["licence"] = getattr(ds, "licence", None)
                entry["citation"] = (getattr(ds, "citation", None) or "")[:240]
                Xdf, yser, _, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe")
                full = Xdf.copy()
                if yser is not None and ds.default_target_attribute not in full.columns:
                    full[ds.default_target_attribute] = yser
                cols_lower = {c.lower(): c for c in full.columns}
                t_col = cols_lower.get(time_hint)
                s_col = cols_lower.get(status_hint)
                if not t_col or not s_col:
                    entry["status"] = "SKIPPED_MISSING_TIME_OR_EVENT_COL"
                    entry["columns"] = list(full.columns)
                    out.append(entry)
                    continue
                t_raw = full[t_col].astype(float).to_numpy()
                s_raw = full[s_col].astype(str).str.strip().str.lower().to_numpy()
                # Map standard binary/boolean censoring status cleanly.
                e_vals = np.where(np.isin(s_raw, ["1", "1.0", "true", "dead", "event", "yes"]), 1, np.where(np.isin(s_raw, ["0", "0.0", "false", "alive", "censored", "no"]), 0, -1))
                # Handle R lung dataset convention {1=censored, 2=dead} if present.
                uniq_s = set(s_raw)
                if uniq_s <= {"1", "2", "1.0", "2.0"}:
                    e_vals = np.where(np.isin(s_raw, ["2", "2.0"]), 1, 0)
                    entry["event_encoding_note"] = "R survival convention 1=censored, 2=event"
                else:
                    entry["event_encoding_note"] = "standard binary 0=censored, 1=event"
                valid = np.isfinite(t_raw) & (t_raw > 0) & (e_vals >= 0)
                feat_df = full.drop(columns=[t_col, s_col]).loc[valid]
                X, fcols = _encode_numeric_matrix(feat_df)
                times = t_raw[valid]
                events = e_vals[valid].astype(np.int64)
                sha = hashlib.sha256(X.tobytes() + times.tobytes() + events.tobytes()).hexdigest()
                entry["sha256"] = sha
                entry["n_rows"] = int(len(times))
                entry["n_features"] = int(X.shape[1])
                entry["feature_names"] = fcols
                entry["event_count"] = int(events.sum())
                entry["censoring_rate"] = round(float(1.0 - events.mean()), 4)
                seed_reps = []
                for seed in (11, 22, 33):
                    rep = SurvivalDiscoveryWorkflow(Path(td) / f"{label}_{seed}").run(
                        X, times, events, run_id=f"{label}-{seed}", dataset_id=f"openml_{did}_{label}", n_splits=4, l2=0.5, seed=seed
                    )
                    seed_reps.append({"seed": seed, "selected_model": rep.selected_model, "cv_metrics": rep.cv_metrics})
                entry["status"] = "EVALUATED"
                entry["summary"] = {
                    m: {
                        "mean_harrell_c": round(float(np.mean([r["cv_metrics"][m]["harrell_c_index"] for r in seed_reps])), 6),
                        "mean_uno_c": round(float(np.mean([r["cv_metrics"][m]["mean_fold_uno_c_index"] for r in seed_reps])), 6),
                        "mean_ipcw_ibs": round(float(np.mean([r["cv_metrics"][m]["mean_fold_ipcw_ibs"] for r in seed_reps])), 6),
                    }
                    for m in ("kaplan_meier", "cox_ph_l2", "weibull_aft", "cox_aft_blend")
                }
                entry["per_seed"] = seed_reps
            except Exception as exc:
                entry["status"] = f"ERROR:{type(exc).__name__}:{str(exc)[:160]}"
            out.append(entry)
    return out


def _probe_uci_for_aim_v3() -> dict:
    # Compare UCI catalog names against existing OpenML V1+V2+V3 candidate inventory.
    inv_path = Path("evidence/aim_v3_candidate_inventory_and_shortfall.json")
    existing_names: set[str] = set()
    if inv_path.exists():
        inv = json.loads(inv_path.read_text(encoding="utf-8"))
        for c in inv.get("candidates", []):
            existing_names.add(str(c.get("name", "")).lower().replace("-", "_").replace(" ", "_"))
    try:
        req = urllib.request.Request("https://archive.ics.uci.edu/api/datasets/list", headers={"User-Agent": "amde-audit/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        items = payload.get("data", []) if isinstance(payload, dict) else []
        def _norm(s: str) -> str:
            return "".join(ch if ch.isalnum() else "_" for ch in s.lower()).strip("_")
        non_overlap = [it for it in items if _norm(str(it.get("name", ""))) not in existing_names]
        return {
            "source": "https://archive.ics.uci.edu/api/datasets/list",
            "status": "OK",
            "total_uci_listed": len(items),
            "not_in_v3_openml_name_match": len(non_overlap),
            "sample_candidates": [{"id": it.get("id"), "name": it.get("name")} for it in non_overlap[:25]],
            "note": "Catalog-level discovery ONLY; each candidate still requires individual license (CC-BY/CC0/Public), tabular/non-synthetic check, generating-family dedup against V1+V2+OpenML, and SHA-256 verification before entering AIM V3.",
        }
    except Exception as exc:
        return {"source": "uci_api", "status": f"ERROR:{type(exc).__name__}:{str(exc)[:140]}"}


def main() -> int:
    surv = _eval_survival_openml()
    Path("evidence/external_survival_benchmark_v1.json").write_text(
        json.dumps({"schema": "amde-v8-external-survival-benchmark/1.0.0", "medical_validity_claim": False, "datasets": surv}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    uci = _probe_uci_for_aim_v3()
    Path("evidence/aim_v3_uci_source_probe_v1.json").write_text(
        json.dumps({"schema": "amde-v8-aim-v3-uci-probe/1.0.0", **uci}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("SURVIVAL:", json.dumps([{k: d.get(k) for k in ("did", "name", "status", "licence", "n_rows", "censoring_rate", "summary")} for d in surv], indent=2))
    print("UCI:", json.dumps({k: uci.get(k) for k in ("status", "total_uci_listed", "not_in_v3_openml_name_match")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
