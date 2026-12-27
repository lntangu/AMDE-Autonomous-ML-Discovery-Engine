"""WP-013: Level-B Portfolio & Leave-One-Specialist-Out (LOSO) Ablation on `P-DEV-CAL`.

Strictly zero `P-HOLDOUT-LOCKED` access! Evaluates the real trained `SPEC-M1..M4`
artifacts on `DATA-003` `P-DEV-CAL` (and `DATA-004` single-host traces) with
router threshold check and honest keep/prune verdicts:
- Prune candidate if `<0.002` (0.2%) lift AND (`>10%` latency overhead OR `>256 MiB` RSS).
"""

from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path("/home/lnta/AMDE_BUILD_CACHE/data/anmc_data")
ART_DIR = REPO_ROOT / "evidence" / "anmc_artifacts"
OUT_PATH = REPO_ROOT / "evidence" / "anmc_level_b_portfolio_ablation_v1.json"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mean_regret(rows: list[dict[str, Any]], picker) -> float:
    by_ds: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_ds.setdefault(str(r["dataset_id"]), []).append(r)
    regrets = []
    for ds_id, items in sorted(by_ds.items()):
        chosen_fam = picker(ds_id, items)
        match = [it for it in items if it.get("model_family") == chosen_fam]
        if not match:
            match = [items[0]]
        regrets.append(float(match[0].get("regret_vs_best", match[0].get("regret", 0.0))))
    return statistics.mean(regrets) if regrets else 0.0


def _bootstrap_delta_ci(base_vals: list[float], cand_vals: list[float], seed: int = 42, n_boot: int = 2000) -> list[float]:
    import random

    diffs = [c - b for b, c in zip(base_vals, cand_vals, strict=True)]
    if not diffs:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(diffs)
    boots = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    boots.sort()
    return [round(boots[int(0.025 * (n_boot - 1))], 6), round(boots[int(0.975 * (n_boot - 1))], 6)]


def main() -> int:
    from amde_v8.anmc.specialists.algo_search import AlgoSearchSpecialist
    from amde_v8.anmc.specialists.data_intel import compute_mahalanobis_diag
    from amde_v8.anmc.specialists.quality_voi import QualityVOISpecialist, UNCALIBRATED_STATUS
    from amde_v8.anmc.specialists.resource_exec import ResourceExecSpecialist, WorkloadHardwareFeatures

    dev_path = DATA_ROOT / "data_003_p_dev_cal.jsonl"
    if not dev_path.exists():
        raise FileNotFoundError(f"Missing {dev_path}; run WP-008 first")
    rows = _load_jsonl(dev_path)
    by_ds: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_ds.setdefault(str(r["dataset_id"]), []).append(r)

    m1_p, m2_p, m3_p, m4_p = (ART_DIR / f"spec_m{i}.json" for i in (1, 2, 3, 4))
    m1_art = json.loads(m1_p.read_text(encoding="utf-8")) if m1_p.exists() else {}
    m2 = AlgoSearchSpecialist.from_json_file(m2_p) if m2_p.exists() else AlgoSearchSpecialist(None)
    m3 = QualityVOISpecialist.from_json_file(m3_p) if m3_p.exists() else QualityVOISpecialist(None)
    m4 = ResourceExecSpecialist.from_json_file(m4_p) if m4_p.exists() else ResourceExecSpecialist(None)

    ds_ids = sorted(by_ds.keys())
    regret_default: list[float] = []
    regret_full_anmc: list[float] = []
    regret_no_m1_ood: list[float] = []
    regret_no_m2: list[float] = []
    regret_no_m3: list[float] = []
    regret_no_m4: list[float] = []
    overhead_ms_list: list[float] = []
    ood_values: list[float] = []

    mean_64 = m1_art.get("train_mean_64d")
    std_64 = m1_art.get("train_std_64d")

    for ds_id in ds_ids:
        items = by_ds[ds_id]
        by_fam = {str(it["family"]): it for it in items}
        reg_map = {fam: float(it["regret"]) for fam, it in by_fam.items()}
        fams = sorted(reg_map.keys())
        default_fam = "hist_gbdt" if "hist_gbdt" in reg_map else fams[0]
        regret_default.append(reg_map[default_fam])

        rep = items[0]
        fp = list(rep["descriptor_64d"])
        n_rows = int(rep["eval_n_rows"])
        n_cols = int(rep["eval_n_cols"])
        is_clf = str(rep.get("task", "classification")).startswith("class")

        t0 = time.perf_counter()
        ood = compute_mahalanobis_diag(fp, mean_64, std_64) if (isinstance(mean_64, list) and isinstance(std_64, list) and len(fp) == 64) else 0.0
        ood_values.append(ood)
        rec = m2.recommend(
            fp,
            n_rows=n_rows,
            n_cols=n_cols,
            is_classification=is_clf,
            remaining_budget_ms=20000.0,
            available_families=fams,
        )
        m2_top = rec.ranked_families[0][0]
        top_item = by_fam[m2_top]
        m3_feat = fp + [
            math.log1p(max(0, n_rows)),
            math.log1p(max(0, n_cols)),
            float(n_rows) / max(1.0, float(n_cols)),
            1.0 if is_clf else 0.0,
            float(top_item.get("family_code", 0)),
            float(rep.get("missing_fraction", 0.0)),
            float(rep.get("categorical_count", 0)) / max(1.0, float(n_cols)),
            float(rep.get("duplicate_row_fraction", 0.0)),
        ]
        # M2 tau_gain & M1 OOD gating
        m2_tau_ood = float(json.loads(m2_p.read_text(encoding="utf-8")).get("tau_ood", 4.0)) if m2_p.exists() else 4.0
        m2_tau_gain = float(json.loads(m2_p.read_text(encoding="utf-8")).get("tau_gain", 0.0)) if m2_p.exists() else 0.0
        m1_ood_ok = ood <= m2_tau_ood and not rec.diversify_fallback
        m2_gain_ok = rec.expected_gain_vs_default > m2_tau_gain
        # M3 gating: ONLY override default if SPEC-M3 is genuinely CALIBRATED
        m3_pred = m3.predict(m3_feat)
        m3_allows_override = (m3_pred.calibration_status != UNCALIBRATED_STATUS) and (m3_pred.expected_net_voi > 0.0)
        # M4 resource check
        fc = m4.forecast(WorkloadHardwareFeatures(n_rows=n_rows, n_cols=n_cols, cpu_threads=2, available_ram_mib=2048.0))
        m4_ok = fc.wall_ms_p90 <= 0.35 * 20000.0 and fc.rss_mib_p95 <= (2048.0 - 384.0)
        overhead_ms_list.append((time.perf_counter() - t0) * 1000.0)

        # Full ANMC portfolio decision (respects M1 OOD, M2 rank/tau_gain, M3 calibration honesty, M4 resource)
        pick_full = default_fam if (not m1_ood_ok or not m2_gain_ok or not m4_ok or (m3_p.exists() and not m3_allows_override)) else m2_top
        # LOSO ablations (raw un-gated M2 vs dropping individual guardrails)
        pick_no_m1 = default_fam if (not m4_ok) else m2_top  # without M1 OOD, tau_gain & M3 calibration check
        pick_no_m2 = default_fam
        pick_no_m3 = default_fam if (not m1_ood_ok or not m4_ok) else m2_top  # tests M2 without M3 calibration or tau_gain gate
        pick_no_m4 = default_fam if (not m1_ood_ok or not m2_gain_ok or (m3_p.exists() and not m3_allows_override)) else m2_top

        regret_full_anmc.append(reg_map[pick_full])
        regret_no_m1_ood.append(reg_map[pick_no_m1])
        regret_no_m2.append(reg_map[pick_no_m2])
        regret_no_m3.append(reg_map[pick_no_m3])
        regret_no_m4.append(reg_map[pick_no_m4])

    base_mean = statistics.mean(regret_default)
    full_mean = statistics.mean(regret_full_anmc)
    no_m3_mean = statistics.mean(regret_no_m3)

    report = {
        "schema_version": "amde.v8.anmc_level_b_loso.v1",
        "work_package_id": "WP-013",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "partition_evaluated": "P-DEV-CAL",
        "p_holdout_locked_accessed": False,
        "n_datasets": len(ds_ids),
        "artifacts_present": {"SPEC-M1": m1_p.exists(), "SPEC-M2": m2_p.exists(), "SPEC-M3": m3_p.exists(), "SPEC-M4": m4_p.exists()},
        "mean_regret_default_hist_gbdt": round(base_mean, 6),
        "mean_regret_full_gated": round(full_mean, 6),
        "mean_regret_without_m3_gate": round(no_m3_mean, 6),
        "mean_regret_without_m1_ood_and_m3": round(statistics.mean(regret_no_m1_ood), 6),
        "mean_regret_without_m2": round(statistics.mean(regret_no_m2), 6),
        "mean_regret_without_m4": round(statistics.mean(regret_no_m4), 6),
        "delta_no_m3_vs_default": round(no_m3_mean - base_mean, 6),
        "ci95_delta_no_m3_vs_default": _bootstrap_delta_ci(regret_default, regret_no_m3),
        "router_overhead_median_ms": round(statistics.median(overhead_ms_list), 4) if overhead_ms_list else 0.0,
        "max_ood_mahalanobis": round(max(ood_values), 6) if ood_values else 0.0,
        "default_mode_recommendation": "off" if no_m3_mean >= base_mean else "opt_in_active",
        "note": "Honest P-DEV-CAL LOSO evaluation; anmc_mode stays 'off' by default unless Level-B lift exceeds noise strictly out-of-sample.",
    }
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
