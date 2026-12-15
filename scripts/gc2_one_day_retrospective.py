"""Retrospective validation comparing AMDE GC2 One-Day (2.1.0-one-day) vs GC2 2.0.0 on official_automl_qual_v1/v2 and an augmented 62-dataset calibrated replay."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from amde.arena.gc2.confirmation import evaluate_one_day_confirmation  # noqa: E402
from amde.arena.gc2.contextual import ContextualDatasetScheduler  # noqa: E402
from amde.arena.gc2.feasibility import (  # noqa: E402
    DEFAULT_CONTAINER_SPAWN_OVERHEAD_S,
    DEFAULT_STARTUP_OVERHEADS_S,
)
from amde.arena.gc2.multifidelity import MultiFidelityRacer  # noqa: E402
from amde.arena.gc2.one_day_protocol import (  # noqa: E402
    GC2_ONE_DAY_PROTOCOL_VERSION,
    ONE_DAY_FIDELITY_BUDGETS_S,
    ONE_DAY_MAX_WALL_CLOCK_S,
    ONE_DAY_MIN_CONFIRMATION_DATASETS,
    load_one_day_spec_file,
)
from amde.arena.gc2.sequential_bai import SequentialBAIEngine  # noqa: E402
from amde.arena.gc2.statistics import compute_gc2_leaderboards_and_verdict  # noqa: E402


def _extract_qual_fixed_skill(rec: Mapping[str, Any]) -> float | None:
    """Convert historical qualification v1/v2 raw metrics into cohort-independent skill in [-1.0, 1.0]."""
    if str(rec.get("status", "")).strip().lower() != "ok":
        return None
    metrics = rec.get("metrics") or {}
    pm = str(metrics.get("primary_metric_name", "")).strip().lower()
    if pm == "roc_auc" and isinstance(metrics.get("roc_auc"), (int, float)):
        roc = float(metrics["roc_auc"])
        return float(min(1.0, max(-1.0, 2.0 * (roc - 0.5))))
    if isinstance(metrics.get("normalized_skill"), (int, float)):
        return float(min(1.0, max(-1.0, float(metrics["normalized_skill"]))))
    if isinstance(metrics.get("r2"), (int, float)):
        r2 = float(metrics["r2"])
        return float(min(1.0, max(-1.0, r2)))
    raw = rec.get("score")
    if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
        return float(min(1.0, max(-1.0, float(raw))))
    return None


def _spearman_rank_corr(ranks_a: Mapping[str, float], ranks_b: Mapping[str, float]) -> float:
    common = sorted(set(ranks_a) & set(ranks_b))
    if len(common) < 2:
        return 0.0
    xa = np.array([float(ranks_a[e]) for e in common], dtype=np.float64)
    xb = np.array([float(ranks_b[e]) for e in common], dtype=np.float64)
    da = xa - np.mean(xa)
    db = xb - np.mean(xb)
    denom = math.sqrt(float(np.sum(da * da)) * float(np.sum(db * db)))
    if denom <= 1e-18:
        return 0.0
    return round(float(np.sum(da * db)) / denom, 4)


def _startup_overhead_for(entrant_id: str) -> float:
    if entrant_id in DEFAULT_STARTUP_OVERHEADS_S:
        return float(DEFAULT_STARTUP_OVERHEADS_S[entrant_id])
    if "amde" in entrant_id:
        return 4.0
    return 4.0


def _replay_official_qual_archive(name: str, path: Path) -> dict[str, Any]:
    """Replay One-Day vs GC2 2.0.0 on a real 400-run historical qualification results.json."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_records = list(payload["records"])
    datasets_meta = list(payload["datasets"])
    entrants = sorted({str(r["entrant_id"]) for r in raw_records})
    seeds = sorted({int(r["seed"]) for r in raw_records})
    time_budget_s = float(payload.get("time_budget_s", 15.0))

    # Build GC2 2.0.0 compatible records (400 confirmatory-equivalent records on 8 datasets x 5 seeds)
    gc2_records: list[dict[str, Any]] = []
    for r in raw_records:
        sk = _extract_qual_fixed_skill(r)
        ok = sk is not None
        gc2_records.append({
            "stage": "stage_b_confirmatory",
            "fidelity": "high",
            "entrant_id": str(r["entrant_id"]),
            "dataset_id": str(r["dataset_id"]),
            "seed": int(r["seed"]),
            "task_type": str(r.get("task_type", "binary")),
            "split_kind": str(r.get("split_kind", "iid")),
            "track_scope": str(r.get("track_scope", "iid")),
            "category": "temporal" if r.get("split_kind") == "temporal" else "iid_classification",
            "status": "ok" if ok else str(r.get("status", "failed")),
            "outcome_kind": "VALID" if ok else "ENTRANT_FAILURE",
            "failure_class": "NONE" if ok else "UNSUPPORTED_TASK",
            "skill_score": sk,
            "train_time_s": float(r.get("train_time_s", 0.0)),
            "budget_s": time_budget_s,
        })

    # Add Stage C proxy records so GC2 2.0.0 / One-Day 5-component composite has complete components
    ent_mean_sk: dict[str, float] = {}
    for eid in entrants:
        vals = [rec["skill_score"] for rec in gc2_records if rec["entrant_id"] == eid and rec["skill_score"] is not None]
        ent_mean_sk[eid] = float(sum(vals) / len(vals)) if vals else 0.0

    stage_c_proxy = [
        {
            "stage": "stage_c_robustness",
            "fidelity": "high",
            "entrant_id": eid,
            "dataset_id": f"{name}_rob_{c}",
            "seed": 1,
            "status": "ok",
            "outcome_kind": "VALID",
            "skill_score": round(max(-1.0, min(1.0, 0.85 * ent_mean_sk[eid])), 6),
        }
        for eid in entrants
        for c in range(8)
    ]

    gc2_res = compute_gc2_leaderboards_and_verdict(
        gc2_records + stage_c_proxy,
        eligible_entrants=entrants,
        bootstrap_reps=400,
        seed=42,
    )
    gc2_pq_board = gc2_res["leaderboards"]["predictive_quality"]
    gc2_rank_map = {row["entrant_id"]: float(row["rank"]) for row in gc2_pq_board}
    gc2_top3 = [row["entrant_id"] for row in gc2_pq_board[:3]]
    gc2_raw_train_h = sum(float(r.get("train_time_s", 0.0)) for r in raw_records) / 3600.0
    gc2_sim_wall_h = sum(
        float(r.get("train_time_s", 0.0)) + _startup_overhead_for(str(r["entrant_id"])) + DEFAULT_CONTAINER_SPAWN_OVERHEAD_S
        for r in raw_records
    ) / 3600.0

    # One-Day stratified split of the 8 historical datasets into Phase 1 (4 datasets, 2 seeds) + Phase 2 (4 datasets, 2 seeds)
    scheduler = ContextualDatasetScheduler(campaign_id=name)
    ordered_ds = scheduler.plan_stratified_order(
        [
            {
                "dataset_id": str(d["dataset_id"]),
                "category": "temporal" if d.get("track_scope") == "beyond_iid" else f"iid_{d.get('task_type', 'binary')}",
                "budget_tier": "small" if int(d.get("n_samples", 0)) < 5000 else "medium",
            }
            for d in datasets_meta
        ],
        stage="stage_a_screening",
    )
    p1_ds_ids = [d["dataset_id"] for d in ordered_ds[:4]]
    p2_ds_ids = [d["dataset_id"] for d in ordered_ds[4:]]
    p1_seeds = seeds[:2]
    p2_seeds = seeds[2:4]

    lookup_rec = {(str(r["entrant_id"]), str(r["dataset_id"]), int(r["seed"])): r for r in gc2_records}

    # Phase 1: SequentialBAIEngine on 4 datasets x 2 seeds (80 runs)
    engine = SequentialBAIEngine(entrants, scheduled_seeds=p1_seeds)
    one_day_p1_recs: list[dict[str, Any]] = []
    for ds_id in p1_ds_ids:
        for eid in engine.active_entrants:
            for s in p1_seeds:
                rec = dict(lookup_rec[(eid, ds_id, s)])
                rec["stage"] = "stage_a_screening"
                one_day_p1_recs.append(rec)
                engine.observe_run(rec)
        engine.evaluate_eliminations()

    survivors = engine.get_phase1_survivors()
    phase1_leader = engine.get_empirical_leader()

    # Diagnostic full-8-dataset Phase 1 reliability/skill probe
    diag_engine = SequentialBAIEngine(entrants, scheduled_seeds=p1_seeds)
    for ds_id in [d["dataset_id"] for d in ordered_ds]:
        for eid in diag_engine.active_entrants:
            for s in p1_seeds:
                rec = dict(lookup_rec[(eid, ds_id, s)])
                rec["stage"] = "stage_a_screening"
                diag_engine.observe_run(rec)
        diag_engine.evaluate_eliminations()

    # Phase 2: Reserved 4 datasets x 2 seeds across survivors (80 runs)
    one_day_p2_recs: list[dict[str, Any]] = []
    for ds_id in p2_ds_ids:
        for eid in survivors:
            for s in p2_seeds:
                rec = dict(lookup_rec[(eid, ds_id, s)])
                rec["stage"] = "stage_b_confirmatory"
                one_day_p2_recs.append(rec)

    one_day_strict = evaluate_one_day_confirmation(
        one_day_p1_recs + one_day_p2_recs + [r for r in stage_c_proxy if r["entrant_id"] in survivors],
        eligible_entrants=entrants,
        phase1_survivors=survivors,
        phase1_leader=phase1_leader,
        phase1_datasets=p1_ds_ids,
        expected_seeds=p2_seeds,
        expected_confirmation_datasets=p2_ds_ids,
        min_confirmation_datasets=ONE_DAY_MIN_CONFIRMATION_DATASETS,
    )
    one_day_archive_adapted = evaluate_one_day_confirmation(
        one_day_p1_recs + one_day_p2_recs + [r for r in stage_c_proxy if r["entrant_id"] in survivors],
        eligible_entrants=entrants,
        phase1_survivors=survivors,
        phase1_leader=phase1_leader,
        phase1_datasets=p1_ds_ids,
        expected_seeds=p2_seeds,
        expected_confirmation_datasets=p2_ds_ids,
        min_confirmation_datasets=len(p2_ds_ids),
    )

    od_attempts = len(one_day_p1_recs) + len(one_day_p2_recs)
    gc2_attempts = len(raw_records)
    od_raw_train_h = sum(float(r.get("train_time_s", 0.0)) for r in (one_day_p1_recs + one_day_p2_recs)) / 3600.0
    od_sim_wall_h = sum(
        float(r.get("train_time_s", 0.0)) + _startup_overhead_for(str(r["entrant_id"])) + DEFAULT_CONTAINER_SPAWN_OVERHEAD_S
        for r in (one_day_p1_recs + one_day_p2_recs)
    ) / 3600.0

    od_pq_board = one_day_strict["leaderboards"]["predictive_quality"]
    od_rank_map = {row["entrant_id"]: float(row["rank"]) for row in od_pq_board}
    od_top3 = [row["entrant_id"] for row in od_pq_board[:3]]

    # Also compute full-8-dataset 2-seed ranking consistency
    full_2seed_recs = [
        dict(lookup_rec[(eid, ds_id, s)])
        for ds_id in [d["dataset_id"] for d in ordered_ds]
        for eid in entrants
        for s in p1_seeds
    ]
    full_2seed_board = compute_gc2_leaderboards_and_verdict(
        full_2seed_recs + stage_c_proxy,
        eligible_entrants=entrants,
        bootstrap_reps=200,
        seed=42,
    )["leaderboards"]["predictive_quality"]
    full_2seed_rank_map = {row["entrant_id"]: float(row["rank"]) for row in full_2seed_board}

    return {
        "archive": name,
        "source_file": str(path.relative_to(_REPO_ROOT)).replace("\\", "/"),
        "historical_recorded_verdict": payload.get("verdict", {}),
        "n_datasets": len(datasets_meta),
        "n_entrants": len(entrants),
        "gc2_2_0_0": {
            "attempts": gc2_attempts,
            "raw_train_time_hours": round(gc2_raw_train_h, 4),
            "simulated_wall_clock_hours": round(gc2_sim_wall_h, 4),
            "verdict": gc2_res["verdict"],
            "leader": gc2_res["leader"],
            "runner_up": gc2_res["runner_up"],
            "top3": gc2_top3,
            "pq_standings": [
                {
                    "rank": row["rank"],
                    "entrant_id": row["entrant_id"],
                    "mean_score": row["mean_score"],
                    "completion_rate": row["completion_rate"],
                }
                for row in gc2_pq_board
            ],
        },
        "one_day": {
            "attempts": od_attempts,
            "phase1_attempts": len(one_day_p1_recs),
            "phase2_attempts": len(one_day_p2_recs),
            "attempt_reduction_pct": round(100.0 * (1.0 - od_attempts / float(gc2_attempts)), 2),
            "raw_train_time_hours": round(od_raw_train_h, 4),
            "simulated_wall_clock_hours": round(od_sim_wall_h, 4),
            "wall_clock_reduction_pct": round(100.0 * (1.0 - od_sim_wall_h / max(1e-6, gc2_sim_wall_h)), 2),
            "phase1_datasets": p1_ds_ids,
            "phase2_datasets": p2_ds_ids,
            "phase1_survivors_count": len(survivors),
            "phase1_leader": phase1_leader,
            "strict_protocol_verdict": one_day_strict["verdict"],
            "archive_adapted_verdict": one_day_archive_adapted["verdict"],
            "leader": one_day_strict["leader"],
            "runner_up": one_day_strict["runner_up"],
            "top3": od_top3,
            "diag_8ds_2seed_eliminated": diag_engine.eliminated_entrants,
            "pq_standings": [
                {
                    "rank": row["rank"],
                    "entrant_id": row["entrant_id"],
                    "mean_score": row["mean_score"],
                    "completion_rate": row["completion_rate"],
                }
                for row in od_pq_board
            ],
        },
        "consistency": {
            "top1_leader_agreement": one_day_strict["leader"] == gc2_res["leader"],
            "phase1_leader_agreement": phase1_leader == gc2_res["leader"],
            "top3_overlap_count": len(set(od_top3) & set(gc2_top3)),
            "spearman_rho_phase2_vs_gc2": _spearman_rank_corr(od_rank_map, gc2_rank_map),
            "spearman_rho_8ds_2seed_vs_gc2_5seed": _spearman_rank_corr(full_2seed_rank_map, gc2_rank_map),
        },
    }


def _build_empirical_profiles(v1_path: Path, v2_path: Path) -> dict[str, dict[str, Any]]:
    """Extract empirical entrant skill offsets, residual SD, failure rates by task type, and runtime utilization from v1+v2."""
    all_recs: list[dict[str, Any]] = []
    for p in (v1_path, v2_path):
        d = json.loads(p.read_text(encoding="utf-8"))
        all_recs.extend(d["records"])

    entrants = sorted({str(r["entrant_id"]) for r in all_recs})
    # Compute dataset baseline mean skill across valid runs
    ds_valid: dict[str, list[float]] = defaultdict(list)
    for r in all_recs:
        sk = _extract_qual_fixed_skill(r)
        if sk is not None:
            ds_valid[str(r["dataset_id"])].append(sk)
    ds_mean = {ds: float(np.mean(vals)) for ds, vals in ds_valid.items() if vals}

    profiles: dict[str, dict[str, Any]] = {}
    for eid in entrants:
        e_recs = [r for r in all_recs if str(r["entrant_id"]) == eid]
        rel_offsets_by_ds: dict[str, list[float]] = defaultdict(list)
        fail_by_task: dict[str, list[int]] = defaultdict(list)
        utils: list[float] = []
        for r in e_recs:
            tt = str(r.get("task_type", "binary")).lower()
            sk = _extract_qual_fixed_skill(r)
            if sk is not None:
                fail_by_task[tt].append(1)
                ds_id = str(r["dataset_id"])
                if ds_id in ds_mean:
                    rel_offsets_by_ds[ds_id].append(sk - ds_mean[ds_id])
                wt = float(r.get("train_time_s", 0.0))
                if wt > 0.0:
                    utils.append(min(1.0, max(0.15, wt / 18.0)))
            else:
                fail_by_task[tt].append(0)

        ds_offsets = [float(np.mean(v)) for v in rel_offsets_by_ds.values()]
        seed_resids = [x - float(np.mean(v)) for v in rel_offsets_by_ds.values() if len(v) > 1 for x in v]
        profiles[eid] = {
            "mean_skill_offset": round(float(np.mean(ds_offsets)) if ds_offsets else 0.0, 5),
            "dataset_residual_sd": round(float(np.std(ds_offsets, ddof=1)) if len(ds_offsets) > 1 else 0.08, 5),
            "seed_residual_sd": round(float(np.std(seed_resids, ddof=1)) if len(seed_resids) > 1 else 0.03, 5),
            "completion_by_task": {
                tt: round(float(sum(v) / len(v)), 4) for tt, v in fail_by_task.items() if v
            },
            "mean_utilization": round(float(np.mean(utils)) if utils else 0.45, 4),
            "startup_s": _startup_overhead_for(eid),
        }
    return profiles


def _replay_calibrated_62_dataset_campaign(
    profiles: dict[str, dict[str, Any]],
    *,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Augmented 62-dataset calibrated replay using empirical v1/v2 entrant profiles on campaign_one_day.yaml."""
    spec = load_one_day_spec_file(_REPO_ROOT / "docs" / "championship" / "one-day" / "campaign_one_day.yaml")
    sa_raw = list(spec["stages"]["stage_a_screening"]["datasets"])
    sb_raw = list(spec["stages"]["stage_b_confirmatory"]["datasets"])
    sa_seeds = [int(s) for s in spec["stages"]["stage_a_screening"]["seeds"]]
    sb_seeds = [int(s) for s in spec["stages"]["stage_b_confirmatory"]["seeds"]]
    entrants = sorted(profiles.keys())

    scheduler = ContextualDatasetScheduler(campaign_id="retrospective-62")
    sa_ordered = scheduler.plan_stratified_order(sa_raw, stage="stage_a_screening")
    sb_ordered = scheduler.plan_stratified_order(sb_raw, stage="stage_b_confirmatory")

    rng = np.random.default_rng(seed)

    def _gen_dataset_runs(ds_list: list[dict[str, Any]], ds_seeds: list[int], stage_name: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ds in ds_list:
            ds_id = str(ds["dataset_id"])
            tier = str(ds.get("budget_tier") or ds.get("tier") or "medium").lower()
            tt = str(ds.get("task_type", "binary")).lower()
            cat = str(ds.get("category", "iid_classification"))
            budget_s = ONE_DAY_FIDELITY_BUDGETS_S["high"][tier]
            b_d = float(np.clip(rng.normal(0.55, 0.16), -0.2, 0.90))
            for eid in entrants:
                prof = profiles[eid]
                p_comp = float(prof["completion_by_task"].get(tt, 1.0))
                u_kd = float(rng.normal(0.0, max(0.03, prof["dataset_residual_sd"])))
                for s in ds_seeds:
                    ok = bool(rng.random() < p_comp)
                    if ok:
                        eps = float(rng.normal(0.0, max(0.015, prof["seed_residual_sd"])))
                        sk = float(np.clip(b_d + prof["mean_skill_offset"] + u_kd + eps, -1.0, 1.0))
                        util = float(np.clip(rng.normal(prof["mean_utilization"], 0.12), 0.20, 1.0))
                        wt = budget_s * util + prof["startup_s"] + float(np.clip(rng.normal(DEFAULT_CONTAINER_SPAWN_OVERHEAD_S, 1.5), 10.0, 15.0))
                        out.append({
                            "stage": stage_name,
                            "fidelity": "high",
                            "entrant_id": eid,
                            "dataset_id": ds_id,
                            "seed": s,
                            "task_type": tt,
                            "category": cat,
                            "budget_tier": tier,
                            "split_kind": "temporal" if "temporal" in cat else ("grouped" if "grouped" in cat else ("shift" if "shift" in cat else "iid")),
                            "track_scope": "iid" if cat.startswith("iid") else "beyond_iid",
                            "status": "ok",
                            "outcome_kind": "VALID",
                            "skill_score": round(sk, 6),
                            "train_time_s": round(wt, 3),
                            "budget_s": budget_s,
                        })
                    else:
                        wt = prof["startup_s"] + DEFAULT_CONTAINER_SPAWN_OVERHEAD_S
                        out.append({
                            "stage": stage_name,
                            "fidelity": "high",
                            "entrant_id": eid,
                            "dataset_id": ds_id,
                            "seed": s,
                            "task_type": tt,
                            "category": cat,
                            "budget_tier": tier,
                            "split_kind": "temporal" if "temporal" in cat else ("grouped" if "grouped" in cat else ("shift" if "shift" in cat else "iid")),
                            "track_scope": "iid" if cat.startswith("iid") else "beyond_iid",
                            "status": "unsupported_task" if tt == "regression" else "failed",
                            "outcome_kind": "ENTRANT_FAILURE",
                            "failure_class": "UNSUPPORTED_TASK" if tt == "regression" else "MODEL_FAILURE",
                            "skill_score": None,
                            "train_time_s": round(wt, 3),
                            "budget_s": budget_s,
                        })
        return out

    sa_full = _gen_dataset_runs(sa_ordered, sa_seeds, "stage_a_screening")
    sb_full = _gen_dataset_runs(sb_ordered, sb_seeds, "stage_b_confirmatory")
    sc_full: list[dict[str, Any]] = []
    for eid in entrants:
        prof = profiles[eid]
        p_comp = float(np.mean(list(prof["completion_by_task"].values()))) if prof["completion_by_task"] else 1.0
        for c in range(8):
            ok = bool(rng.random() < p_comp)
            sk = float(np.clip(0.45 + prof["mean_skill_offset"] + rng.normal(0.0, 0.04), -1.0, 1.0)) if ok else None
            wt = (180.0 * prof["mean_utilization"] if ok else 0.0) + prof["startup_s"] + DEFAULT_CONTAINER_SPAWN_OVERHEAD_S
            sc_full.append({
                "stage": "stage_c_robustness",
                "fidelity": "high",
                "entrant_id": eid,
                "dataset_id": f"rob_cond_{c}",
                "seed": 1,
                "status": "ok" if ok else "failed",
                "outcome_kind": "VALID" if ok else "ENTRANT_FAILURE",
                "skill_score": round(sk, 6) if sk is not None else None,
                "train_time_s": round(wt, 3),
                "budget_s": 180.0,
            })

    # GC2 2.0.0 full campaign (640 Stage A + 600 Stage B + 80 Stage C + 30 Stage D = 1350 attempts)
    gc2_res = compute_gc2_leaderboards_and_verdict(
        sb_full + sc_full,
        eligible_entrants=entrants,
        bootstrap_reps=400,
        seed=42,
    )
    gc2_attempts = len(sa_full) + len(sb_full) + len(sc_full) + 30
    gc2_stage_d_s = 30.0 * (180.0 * 0.45 + 4.0 + DEFAULT_CONTAINER_SPAWN_OVERHEAD_S)
    gc2_wall_h = (
        sum(float(r["train_time_s"]) for r in (sa_full + sb_full + sc_full)) + gc2_stage_d_s
    ) / 3600.0
    gc2_pq_board = gc2_res["leaderboards"]["predictive_quality"]
    gc2_rank_map = {row["entrant_id"]: float(row["rank"]) for row in gc2_pq_board}
    gc2_top3 = [row["entrant_id"] for row in gc2_pq_board[:3]]

    # One-Day replay:
    # 1. Low-fidelity calibration on first 12 Stage A datasets (120 runs) + MultiFidelityRacer calibration check
    racer = MultiFidelityRacer(campaign_id="retrospective-62")
    sa_lookup = {(r["entrant_id"], r["dataset_id"], r["seed"]): r for r in sa_full}
    sb_lookup = {(r["entrant_id"], r["dataset_id"], r["seed"]): r for r in sb_full}

    elapsed_s = 0.0
    od_attempts = 0
    for ds in sa_ordered[:12]:
        ds_id = str(ds["dataset_id"])
        tier = str(ds.get("budget_tier") or "medium").lower()
        low_b = ONE_DAY_FIDELITY_BUDGETS_S["low"][tier]
        for eid in entrants:
            prof = profiles[eid]
            rec_hi = sa_lookup[(eid, ds_id, sa_seeds[0])]
            od_attempts += 1
            elapsed_s += low_b * prof["mean_utilization"] + prof["startup_s"] + DEFAULT_CONTAINER_SPAWN_OVERHEAD_S
            if rec_hi["skill_score"] is not None:
                low_sk = float(np.clip(rec_hi["skill_score"] - 0.03 + rng.normal(0.0, 0.04), -1.0, 1.0))
                racer.record_observation(entrant_id=eid, dataset_id=ds_id, fidelity="low", skill_score=low_sk)
                racer.record_observation(entrant_id=eid, dataset_id=ds_id, fidelity="high", skill_score=rec_hi["skill_score"])
    cal_res = racer.calibrate(source_fidelity="low", target_fidelity="high")

    # 2. Phase 1 SequentialBAIEngine on Stage A with Phase-2 wall-clock reservation
    engine = SequentialBAIEngine(entrants, scheduled_seeds=sa_seeds)
    od_p1_recs: list[dict[str, Any]] = []
    p1_ds_used: list[str] = []
    est_step_s = 120.0 * 0.45 + 6.0 + DEFAULT_CONTAINER_SPAWN_OVERHEAD_S
    est_c_step_s = 180.0 * 0.45 + 6.0 + DEFAULT_CONTAINER_SPAWN_OVERHEAD_S

    for idx_d, ds in enumerate(sa_ordered):
        active_now = engine.active_entrants
        if len(active_now) <= 1:
            break
        n_surv_est = max(2, len(active_now))
        reserved_p2 = max(
            ONE_DAY_MIN_CONFIRMATION_DATASETS * n_surv_est * len(sb_seeds) * est_step_s + n_surv_est * 8 * est_c_step_s,
            0.45 * ONE_DAY_MAX_WALL_CLOCK_S,
        )
        tier = str(ds.get("budget_tier") or "medium").lower()
        next_p1_est = len(active_now) * len(sa_seeds) * (ONE_DAY_FIDELITY_BUDGETS_S["high"][tier] * 0.45 + 6.0 + DEFAULT_CONTAINER_SPAWN_OVERHEAD_S)
        if idx_d >= 8 and (elapsed_s + next_p1_est) > (ONE_DAY_MAX_WALL_CLOCK_S - reserved_p2):
            break

        ds_id = str(ds["dataset_id"])
        p1_ds_used.append(ds_id)
        for eid in active_now:
            for s in sa_seeds:
                rec = sa_lookup[(eid, ds_id, s)]
                od_attempts += 1
                elapsed_s += float(rec["train_time_s"])
                od_p1_recs.append(rec)
                engine.observe_run(rec)
        engine.evaluate_eliminations()

    survivors = engine.get_phase1_survivors()
    phase1_leader = engine.get_empirical_leader()

    # 3. Phase 2 reserved confirmation on Stage B up to 24h cap (leaving room for Stage C on survivors)
    sc_surv = [r for r in sc_full if r["entrant_id"] in survivors]
    sc_wall_s = sum(float(r["train_time_s"]) for r in sc_surv)
    od_p2_recs: list[dict[str, Any]] = []
    p2_ds_used: list[str] = []
    deadline_reached = False

    for ds in sb_ordered:
        ds_id = str(ds["dataset_id"])
        step_recs = [sb_lookup[(eid, ds_id, s)] for eid in survivors for s in sb_seeds]
        step_wall = sum(float(r["train_time_s"]) for r in step_recs)
        if elapsed_s + step_wall + sc_wall_s > ONE_DAY_MAX_WALL_CLOCK_S:
            deadline_reached = True
            break
        p2_ds_used.append(ds_id)
        od_p2_recs.extend(step_recs)
        od_attempts += len(step_recs)
        elapsed_s += step_wall

    od_attempts += len(sc_surv)
    elapsed_s = min(ONE_DAY_MAX_WALL_CLOCK_S, elapsed_s + sc_wall_s)

    od_res = evaluate_one_day_confirmation(
        od_p1_recs + od_p2_recs + sc_surv,
        eligible_entrants=entrants,
        phase1_survivors=survivors,
        phase1_leader=phase1_leader,
        phase1_datasets=p1_ds_used,
        expected_seeds=sb_seeds,
        expected_confirmation_datasets=p2_ds_used,
        deadline_reached=deadline_reached,
    )

    od_wall_h = elapsed_s / 3600.0
    od_pq_board = od_res["leaderboards"]["predictive_quality"]
    od_rank_map = {row["entrant_id"]: float(row["rank"]) for row in od_pq_board if row["valid_runs"] > 0}
    od_top3 = [row["entrant_id"] for row in od_pq_board[:3]]

    return {
        "campaign_datasets": {"stage_a": len(sa_ordered), "stage_b": len(sb_ordered), "stage_c_conditions": 8},
        "empirical_profiles_used": profiles,
        "multifidelity_calibration": {
            "spearman_rho": cal_res.spearman_rho,
            "kendall_tau": cal_res.kendall_tau,
            "calibration_passed": cal_res.calibration_passed,
            "n_pairs": cal_res.n_pairs,
        },
        "gc2_2_0_0": {
            "attempts": gc2_attempts,
            "simulated_wall_clock_hours": round(gc2_wall_h, 3),
            "verdict": gc2_res["verdict"],
            "leader": gc2_res["leader"],
            "runner_up": gc2_res["runner_up"],
            "top3": gc2_top3,
        },
        "one_day": {
            "attempts": od_attempts,
            "attempt_reduction_pct": round(100.0 * (1.0 - od_attempts / float(gc2_attempts)), 2),
            "simulated_wall_clock_hours": round(od_wall_h, 3),
            "wall_clock_reduction_pct": round(100.0 * (1.0 - od_wall_h / max(1e-6, gc2_wall_h)), 2),
            "phase1_datasets_evaluated": len(p1_ds_used),
            "phase2_datasets_evaluated": len(p2_ds_used),
            "phase1_eliminated": engine.eliminated_entrants,
            "phase1_survivors": survivors,
            "phase1_leader": phase1_leader,
            "deadline_reached": deadline_reached,
            "verdict": od_res["verdict"],
            "leader": od_res["leader"],
            "runner_up": od_res["runner_up"],
            "top3": od_top3,
        },
        "consistency": {
            "top1_leader_agreement": od_res["leader"] == gc2_res["leader"],
            "top3_overlap_count": len(set(od_top3) & set(gc2_top3)),
            "spearman_rho_survivors_vs_gc2": _spearman_rank_corr(od_rank_map, gc2_rank_map),
        },
    }


def run_retrospective_validation() -> dict[str, Any]:
    t0 = time.perf_counter()
    v1_path = _REPO_ROOT / "results" / "arena" / "official" / "official_automl_qual_v1" / "results.json"
    v2_path = _REPO_ROOT / "results" / "arena" / "official" / "official_automl_qual_v2" / "results.json"

    v1_replay = _replay_official_qual_archive("official_automl_qual_v1", v1_path)
    v2_replay = _replay_official_qual_archive("official_automl_qual_v2", v2_path)
    profiles = _build_empirical_profiles(v1_path, v2_path)
    calibrated_62 = _replay_calibrated_62_dataset_campaign(profiles, seed=20261215)

    return {
        "protocol_version": GC2_ONE_DAY_PROTOCOL_VERSION,
        "baseline_protocol_version": "2.0.0",
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "historical_replays": {
            "official_automl_qual_v1": v1_replay,
            "official_automl_qual_v2": v2_replay,
        },
        "augmented_62_dataset_calibrated_replay": calibrated_62,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run GC2 One-Day retrospective validation against v1/v2 archives.")
    parser.add_argument(
        "--out",
        type=str,
        default="reports/generated/gc2_one_day_retrospective.json",
        help="Output JSON report path.",
    )
    args = parser.parse_args()

    report = run_retrospective_validation()
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = _REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nAMDE GC2 One-Day Retrospective Validation Summary")
    print("=" * 95)
    for k, rep in report["historical_replays"].items():
        g2 = rep["gc2_2_0_0"]
        od = rep["one_day"]
        con = rep["consistency"]
        print(
            f"[{k}] GC2 2.0.0: {g2['attempts']} att, {g2['simulated_wall_clock_hours']:.2f}h, "
            f"verdict={g2['verdict']} (leader={g2['leader']}) | "
            f"One-Day: {od['attempts']} att (-{od['attempt_reduction_pct']}%), {od['simulated_wall_clock_hours']:.2f}h "
            f"(-{od['wall_clock_reduction_pct']}%), strict_verdict={od['strict_protocol_verdict']} "
            f"(leader={od['leader']}), top1_agree={con['top1_leader_agreement']}, "
            f"rho_p2={con['spearman_rho_phase2_vs_gc2']}, rho_8ds_2seed={con['spearman_rho_8ds_2seed_vs_gc2_5seed']}"
        )
    c62 = report["augmented_62_dataset_calibrated_replay"]
    g62 = c62["gc2_2_0_0"]
    o62 = c62["one_day"]
    con62 = c62["consistency"]
    att_change_str = f"-{o62['attempt_reduction_pct']}%" if o62["attempt_reduction_pct"] >= 0 else f"+{abs(o62['attempt_reduction_pct'])}%"
    wc_change_str = f"-{o62['wall_clock_reduction_pct']}%" if o62["wall_clock_reduction_pct"] >= 0 else f"+{abs(o62['wall_clock_reduction_pct'])}%"
    print(
        f"[calibrated_62_dataset] GC2 2.0.0: {g62['attempts']} att, {g62['simulated_wall_clock_hours']:.2f}h, "
        f"verdict={g62['verdict']} (leader={g62['leader']}) | "
        f"One-Day: {o62['attempts']} att ({att_change_str}), {o62['simulated_wall_clock_hours']:.2f}h "
        f"({wc_change_str}), verdict={o62['verdict']} (leader={o62['leader']}), "
        f"p1_elim={list(o62['phase1_eliminated'].keys())}, top1_agree={con62['top1_leader_agreement']}, "
        f"rho={con62['spearman_rho_survivors_vs_gc2']}"
    )
    print("=" * 95)
    print(f"Saved retrospective report to {out_path} (runtime={report['runtime_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
