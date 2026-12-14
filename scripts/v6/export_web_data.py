"""Export verified AMDE v6 Campaign 2 artifacts and static PWA icons for web/."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import struct
import zlib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "research" / "v6" / "artifacts"
WEB = ROOT / "web"


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def _sanitize_rfc8259(obj: Any) -> Any:
    """Replace non-finite floats with RFC 8259-compliant strings without fabricating numbers."""
    if isinstance(obj, float) and not math.isfinite(obj):
        if math.isnan(obj):
            return "NaN"
        return "Infinity" if obj > 0 else "-Infinity"
    if isinstance(obj, dict):
        return {k: _sanitize_rfc8259(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_rfc8259(v) for v in obj]
    return obj


def _write_png_icon(path: Path, size: int) -> None:
    """Create a deterministic, clean RGBA PNG badge icon using stdlib zlib."""
    rows: list[bytes] = []
    cx = (size - 1) / 2.0
    cy = (size - 1) / 2.0
    r_outer = size * 0.45
    r_inner = size * 0.25
    for y in range(size):
        row = bytearray([0])  # filter type 0
        for x in range(size):
            dx = x - cx
            dy = y - cy
            dist = math.hypot(dx, dy)
            # Rounded square deep slate background (#0b1220) with cyan/emerald ring
            if abs(dx) > size * 0.46 or abs(dy) > size * 0.46:
                r, g, b, a = 11, 18, 32, 0
            elif r_inner <= dist <= r_outer and (abs(dx - dy) < size * 0.09 or abs(dx + dy) < size * 0.09 or dist > r_outer * 0.72):
                # Gradient cyan (#38bdf8) -> emerald (#10b981)
                t = x / max(1, size - 1)
                r = int(16 + (56 - 16) * (1.0 - t))
                g = int(185 + (189 - 185) * t)
                b = int(129 + (248 - 129) * (1.0 - t))
                a = 255
            elif dist < size * 0.14:
                r, g, b, a = 248, 250, 252, 255
            else:
                r, g, b, a = 15, 23, 42, 255
            row.extend((r, g, b, a))
        rows.append(bytes(row))

    raw = b"".join(rows)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, 9)) + _chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def export_all() -> Path:
    manifest = json.loads((ART / "campaign_manifest.json").read_text(encoding="utf-8"))
    exp1_sum = json.loads((ART / "exp1_ablation_summary.json").read_text(encoding="utf-8"))
    exp2 = json.loads((ART / "exp2_sealed_ood_results.json").read_text(encoding="utf-8"))
    exp3 = json.loads((ART / "exp3_meta_discovery_results.json").read_text(encoding="utf-8"))
    with (ART / "exp1_ablation_raw.csv").open(encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))

    seeds = sorted({int(r["seed"]) for r in raw_rows})
    method_stats: list[dict[str, Any]] = []
    by_method: dict[str, list[dict[str, str]]] = {}
    for row in raw_rows:
        by_method.setdefault(row["method"], []).append(row)

    full_by_seed = {int(r["seed"]): r for r in by_method["AMDE_V6_Full"]}

    for summary_item in exp1_sum:
        m_name = summary_item["method"]
        m_rows = by_method[m_name]
        disc = sorted(float(r["discovery_fitness"]) for r in m_rows)
        val = sorted(float(r["validation_fitness"]) for r in m_rows)
        wall_sum = round(sum(float(r["wall_time_s"]) for r in m_rows), 2)

        m_by_seed = {int(r["seed"]): r for r in m_rows}
        disc_wlt = [
            sum(1 for s in seeds if float(full_by_seed[s]["discovery_fitness"]) > float(m_by_seed[s]["discovery_fitness"]) + 1e-12),
            sum(1 for s in seeds if float(full_by_seed[s]["discovery_fitness"]) < float(m_by_seed[s]["discovery_fitness"]) - 1e-12),
            sum(1 for s in seeds if abs(float(full_by_seed[s]["discovery_fitness"]) - float(m_by_seed[s]["discovery_fitness"])) <= 1e-12),
        ]
        val_wlt = [
            sum(1 for s in seeds if float(full_by_seed[s]["validation_fitness"]) > float(m_by_seed[s]["validation_fitness"]) + 1e-12),
            sum(1 for s in seeds if float(full_by_seed[s]["validation_fitness"]) < float(m_by_seed[s]["validation_fitness"]) - 1e-12),
            sum(1 for s in seeds if abs(float(full_by_seed[s]["validation_fitness"]) - float(m_by_seed[s]["validation_fitness"])) <= 1e-12),
        ]

        method_stats.append(
            {
                **summary_item,
                "discovery_median": round(_percentile(disc, 50), 6),
                "discovery_iqr": round(_percentile(disc, 75) - _percentile(disc, 25), 6),
                "discovery_var": round(statistics.pvariance(disc), 6),
                "discovery_min": round(disc[0], 6),
                "discovery_max": round(disc[-1], 6),
                "validation_median": round(_percentile(val, 50), 6),
                "validation_iqr": round(_percentile(val, 75) - _percentile(val, 25), 6),
                "validation_var": round(statistics.pvariance(val), 6),
                "total_wall_time_s": wall_sum,
                "full_vs_method_disc_wlt": disc_wlt,
                "full_vs_method_val_wlt": val_wlt,
            }
        )

    baselines_ood = []
    for name, bdata in exp2["baselines_ood"].items():
        audit = exp2["statistical_audit"][name]
        baselines_ood.append(
            {
                "name": name,
                "frozen_val_lr": bdata["frozen_val_lr"],
                "validation_fitness": bdata["validation_fitness"],
                "ood_mean_fitness": bdata["ood_mean_fitness"],
                "champ_minus_baseline": audit["mean_diff"],
                "ci95": audit["ci95"],
                "raw_p": audit["raw_p"],
                "holm_adjusted_p": audit["holm_adjusted_p"],
                "holm_significant": audit["holm_significant"],
                "wins_losses_ties_for_champ": [audit["wins"], audit["losses"], audit["ties"]],
            }
        )
    baselines_ood.sort(key=lambda item: item["ood_mean_fitness"], reverse=True)

    payload = {
        "schema": "amde-v6-results-v1",
        "version": "6.0.0",
        "data_provenance": {
            "source_manifest": "research/v6/artifacts/campaign_manifest.json",
            "campaign_wall_time_s": manifest["total_wall_time_s"],
            "budget_per_seed": manifest["budget"],
            "preregistered_seeds": manifest["seeds"],
            "ledger_verified": manifest["ledger_verified"],
            "ledger_message": manifest["ledger_message"],
            "artifact_sha256": manifest["artifact_sha256"],
        },
        "experiment1": {
            "title": "SE-QDM Ablation Campaign (8 Methods x 5 Seeds = 40 Runs)",
            "methods": method_stats,
        },
        "experiment2": {
            "title": "Sealed OOD Generalization (8 Families) & Independent Verification",
            "selected_champion": {
                "seed": exp2["champion"]["seed"],
                "program_hash": exp2["champion"]["program_hash"],
                "program_pretty": exp2["champion"]["program_pretty"],
                "frozen_lr": exp2["champion"]["frozen_lr"],
                "discovery_fitness": exp2["champion"]["discovery_fitness"],
                "validation_fitness": exp2["champion"]["validation_fitness"],
                "composite_score": exp2["champion"]["composite_score"],
                "ood_mean_fitness": exp2["champion"]["ood_mean_fitness"],
                "ood_per_task": exp2["champion"]["ood_per_task"],
            },
            "per_seed_champions_ood": exp2["per_seed_ood"],
            "baselines_ood": baselines_ood,
            "adversarial_checks": exp2["adversarial_checks"],
            "pytorch_mlp_verification": exp2["pytorch_verification"]["summary"],
        },
        "experiment3": {
            "title": "Controlled Meta-Discovery & Safety Rollback Gate",
            "meta_gate_status": exp3["meta_gate_status"],
            "promoted": exp3["promoted"],
            "default_meta_val_score": exp3["default_meta_val_score"],
            "candidate_meta_val_score": exp3["candidate_meta_val_score"],
            "rollback_verification": exp3["rollback_verification"],
            "heldout_confirmation": exp3["heldout_confirmation"],
        },
        "synthetic_preview": {
            "data_status": "PRECOMPUTED_BOUNDED_SAMPLE_NOT_BENCHMARK_PROOF",
            "note": (
                "Safe static browser preview of bounded CLI `amde-v6 demo` trace and AlgIR "
                "canonicalization examples. Runs zero remote Python on hosting servers."
            ),
            "sample_demos": [
                {
                    "id": "demo_seed11_b8",
                    "label": "Verified Local CLI Demo Output (seed=11, budget=8)",
                    "seed": 11,
                    "budget": 8,
                    "evals_consumed": 8,
                    "discovery_fitness": 0.655111,
                    "best_lr": 0.1,
                    "program_pretty": "m_t     = add(max_abs(prev_g), sub(lr, prev_x))\nv_t     = 0\ndelta_t = clip_sym(div_pos(g, max(g, 2)), log1p_abs(mean_dot(prev_g, x)))",
                    "program_hash": "1723de5902b3b95f6a65931c4789471ecd721718f5710c687041938fa5ecc87b",
                },
                {
                    "id": "seed23_generalizer",
                    "label": "Campaign 2 Seed 23 Discovery Champion (Top-3 Validation Selected)",
                    "seed": 23,
                    "budget": 120,
                    "evals_consumed": 120,
                    "discovery_fitness": 0.632561,
                    "validation_fitness": 0.669669,
                    "ood_mean_fitness": 0.838316,
                    "best_lr": 0.03,
                    "program_pretty": "m_t     = v\nv_t     = log1p_abs(lerp(v, prev_g, 0.5))\ndelta_t = div_pos(g, rms_norm(g))",
                    "program_hash": "5522170478d94b4d4c1ad1b4b666166f9c5fe0a2d278e5492082d68cfb7faacf",
                },
                {
                    "id": "seed37_composite_champ",
                    "label": "Campaign 2 Selected Composite Champion (seed=37)",
                    "seed": 37,
                    "budget": 120,
                    "evals_consumed": 120,
                    "discovery_fitness": 0.690072,
                    "validation_fitness": 0.645595,
                    "ood_mean_fitness": 0.44609,
                    "best_lr": 0.1,
                    "program_pretty": exp2["champion"]["program_pretty"],
                    "program_hash": exp2["champion"]["program_hash"],
                },
            ],
        },
    }

    out_path = WEB / "data" / "research_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_payload = _sanitize_rfc8259(payload)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(clean_payload, indent=2, allow_nan=False) + "\n")
    _write_png_icon(WEB / "icons" / "icon-192.png", 192)
    _write_png_icon(WEB / "icons" / "icon-512.png", 512)
    print(f"Exported {out_path} ({out_path.stat().st_size} bytes, sha256={hashlib.sha256(out_path.read_bytes()).hexdigest()[:12]})")
    export_arena_display()
    export_v7_1_confirmatory()
    return out_path


def _compact_v1_run(run: dict[str, Any]) -> dict[str, Any]:
    standings = run.get("standings_overall") or []
    return {
        "run_id": run.get("run_id"),
        "version_tier": run.get("version_tier", "v1_superseded_historical"),
        "suite": run.get("suite"),
        "budget_protocol": run.get("budget_protocol"),
        "track_scope": run.get("track_scope"),
        "seeds": run.get("seeds") or [],
        "n_independent_units": run.get("n_independent_units"),
        "verdict": run.get("verdict") or {},
        "standings_overall": standings[:3],
    }


def _collect_official_bundle_provenance() -> list[dict[str, str]]:
    official_root = ROOT / "results" / "arena" / "official"
    bundles: list[dict[str, str]] = []
    if not official_root.is_dir():
        return bundles
    for d in sorted(official_root.iterdir()):
        manifest_path = d / "manifest.json"
        if not d.is_dir() or not manifest_path.is_file():
            continue
        raw = manifest_path.read_bytes()
        mdata = json.loads(raw.decode("utf-8"))
        bundles.append(
            {
                "run_id": str(mdata.get("run_id") or d.name),
                "championship": str(mdata.get("championship") or ""),
                "officiality": str(mdata.get("officiality") or ""),
                "result_hash": str(mdata.get("result_hash") or ""),
                "manifest_sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    return bundles


def export_arena_display(
    source_path: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    """Create compact browser-safe Arena display JSON derived from arena_leaderboard.json."""
    src = source_path or (WEB / "data" / "arena_leaderboard.json")
    dst = out_path or (WEB / "data" / "arena_display.json")
    raw_bytes = src.read_bytes()
    lb = json.loads(raw_bytes.decode("utf-8"))

    official_src = lb.get("official_championships") or {}

    # 1. AutoML Championship (strictly category-separated)
    auto_src = official_src.get("automl") or {}
    auto_v2 = []
    for run in auto_src.get("v2_runs") or []:
        by_scope = {}
        for scope_name, scope_val in (run.get("by_track_scope") or {}).items():
            cats_compact = {}
            for cat_name, cat_val in (scope_val.get("by_category") or {}).items():
                cats_compact[cat_name] = {"ranking": cat_val.get("ranking") or []}
            by_scope[scope_name] = {"by_category": cats_compact}
        auto_v2.append(
            {
                "run_id": run.get("run_id"),
                "version_tier": run.get("version_tier"),
                "officiality": run.get("officiality"),
                "suite": run.get("suite"),
                "budget_protocol": run.get("budget_protocol"),
                "hardware_track": run.get("hardware_track"),
                "time_budget_s": run.get("time_budget_s"),
                "max_evals": run.get("max_evals"),
                "seeds": run.get("seeds") or [],
                "n_seeds": run.get("n_seeds"),
                "finished_utc": run.get("finished_utc"),
                "category_separated": bool(run.get("category_separated", True)),
                "verdict": run.get("verdict") or {},
                "verdicts_by_category": run.get("verdicts_by_category") or {},
                "verdicts_by_scope": run.get("verdicts_by_scope") or {},
                "by_track_scope": by_scope,
                "failure_summary": run.get("failure_summary") or {},
            }
        )

    # 2. Discovery Championship (sample & compute budget divisions)
    disc_src = official_src.get("discovery") or {}
    disc_v2 = []
    for run in disc_src.get("v2_runs") or []:
        disc_v2.append(
            {
                "run_id": run.get("run_id"),
                "version_tier": run.get("version_tier"),
                "officiality": run.get("officiality"),
                "suite": run.get("suite"),
                "budget_protocol": run.get("budget_protocol"),
                "hardware_track": run.get("hardware_track"),
                "search_budget": run.get("search_budget"),
                "time_budget_s": run.get("time_budget_s"),
                "seeds": run.get("seeds") or [],
                "n_independent_units": run.get("n_independent_units"),
                "total_task_seed_observations": run.get("total_task_seed_observations"),
                "finished_utc": run.get("finished_utc"),
                "verdict": run.get("verdict") or {},
                "standings_overall": run.get("standings_overall") or [],
                "reproduction_rates": run.get("reproduction_rates") or {},
                "search_telemetry_summary": run.get("search_telemetry_summary") or {},
            }
        )

    # 3. Novelty & Generalization (keep V2.1 erratum authoritative, preserve V2 erratum note + V1 archive)
    nov_src = official_src.get("novelty") or {}
    nov_v2_runs = []
    nov_v2_superseded = []
    for run in nov_src.get("v2_runs") or []:
        if run.get("run_id") == "official_novelty_qual_v2_1" or run.get("version_tier") == "v2_1_current":
            assessments = run.get("novelty_assessments") or {}
            class_counts: dict[str, int] = {}
            ranked_items = []
            for cid, info in assessments.items():
                ncls = str(info.get("novelty_class") or "UNKNOWN")
                class_counts[ncls] = class_counts.get(ncls, 0) + 1
                nm = info.get("nearest_match") or {}
                rep = info.get("replication_statuses") or {}
                ranked_items.append(
                    {
                        "algorithm_id": info.get("algorithm_id") or cid,
                        "novelty_class": ncls,
                        "fresh_referee_ood_mean": info.get("fresh_referee_ood_mean"),
                        "reused_discovery_sealed_ood_mean": info.get("reused_discovery_sealed_ood_mean"),
                        "generalization_gap": info.get("generalization_gap"),
                        "nearest_match": {
                            "reference_id": nm.get("reference_id"),
                            "combined_similarity": nm.get("combined_similarity"),
                        },
                        "replication_statuses": {
                            "DETERMINISTIC_REPEAT_VERIFIED": bool(rep.get("DETERMINISTIC_REPEAT_VERIFIED")),
                            "MULTI_SEED_REPRODUCED": bool(rep.get("MULTI_SEED_REPRODUCED")),
                            "INDEPENDENT_PROCESS_REPRODUCED": bool(rep.get("INDEPENDENT_PROCESS_REPRODUCED")),
                            "INDEPENDENT_RUNNER_REPRODUCED": bool(rep.get("INDEPENDENT_RUNNER_REPRODUCED")),
                        },
                        "independent_replication_verified": bool(info.get("independent_replication_verified")),
                    }
                )
            ranked_items.sort(
                key=lambda x: float(x.get("fresh_referee_ood_mean") or 0.0),
                reverse=True,
            )
            human_baselines = [
                row
                for row in (run.get("standings_overall") or [])
                if str(row.get("entrant_id") or "").startswith("baseline_")
            ]
            nov_v2_runs.append(
                {
                    "run_id": run.get("run_id"),
                    "version_tier": run.get("version_tier"),
                    "officiality": run.get("officiality"),
                    "ood_suite_id": run.get("ood_suite_id"),
                    "seeds": run.get("seeds") or [],
                    "n_independent_units": run.get("n_independent_units"),
                    "total_task_seed_observations": run.get("total_task_seed_observations"),
                    "finished_utc": run.get("finished_utc"),
                    "verdict": run.get("verdict") or {},
                    "replication_evidence_summary": run.get("replication_evidence_summary") or {},
                    "novelty_class_counts": class_counts,
                    "human_baselines_standings": human_baselines,
                    "top_candidates": ranked_items[:15],
                }
            )
        else:
            nov_v2_superseded.append(
                {
                    "run_id": run.get("run_id"),
                    "version_tier": run.get("version_tier"),
                    "note": "Superseded by official_novelty_qual_v2_1 erratum (corrected independent_replication_verified semantics).",
                }
            )

    unofficial_compact = {}
    for champ, runs in (lb.get("unofficial_community_runs") or {}).items():
        unofficial_compact[champ] = [
            {
                "run_id": r.get("run_id"),
                "officiality": r.get("officiality"),
                "suite": r.get("suite"),
                "track_scope": r.get("track_scope"),
                "seeds": r.get("seeds") or [],
                "standings_overall": (r.get("standings_overall") or [])[:1],
            }
            for r in (runs or [])
        ]

    entrants = lb.get("entrants_inventory") or []
    counts_by_status: dict[str, int] = {}
    for ent in entrants:
        st = str(ent.get("status") or "UNKNOWN")
        counts_by_status[st] = counts_by_status.get(st, 0) + 1

    display_payload = {
        "schema": "amde-arena-display-v1",
        "version": "6.0.0",
        "protocol_version": lb.get("protocol_version", "1.0.0"),
        "generated_utc": lb.get("generated_utc"),
        "official_notice": lb.get("official_notice"),
        "verification_audit": lb.get("verification_audit") or {},
        "source_provenance": {
            "arena_leaderboard_path": "web/data/arena_leaderboard.json",
            "arena_leaderboard_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "arena_leaderboard_bytes": len(raw_bytes),
            "official_bundles": _collect_official_bundle_provenance(),
            "verify_command": "amde-arena verify --run-dir results/arena/official/official_automl_qual_v2 --json",
        },
        "official_championships": {
            "automl": {
                "championship": "automl",
                "status": auto_src.get("status"),
                "verdict": auto_src.get("verdict"),
                "verdict_detail": auto_src.get("verdict_detail") or {},
                "verdicts_by_category": auto_src.get("verdicts_by_category") or {},
                "official_run_count": auto_src.get("official_run_count", 0),
                "v2_run_count": auto_src.get("v2_run_count", 0),
                "v1_historical_count": auto_src.get("v1_historical_count", 0),
                "latest_run_id": auto_src.get("latest_run_id"),
                "category_separated": bool(auto_src.get("category_separated", True)),
                "v2_runs": auto_v2,
                "v1_historical_runs": [_compact_v1_run(r) for r in (auto_src.get("v1_historical_runs") or [])],
            },
            "discovery": {
                "championship": "discovery",
                "status": disc_src.get("status"),
                "verdict": disc_src.get("verdict"),
                "verdict_detail": disc_src.get("verdict_detail") or {},
                "official_run_count": disc_src.get("official_run_count", 0),
                "v2_run_count": disc_src.get("v2_run_count", 0),
                "v1_historical_count": disc_src.get("v1_historical_count", 0),
                "latest_run_id": disc_src.get("latest_run_id"),
                "v2_runs": disc_v2,
                "v1_historical_runs": [_compact_v1_run(r) for r in (disc_src.get("v1_historical_runs") or [])],
            },
            "novelty": {
                "championship": "novelty",
                "status": nov_src.get("status"),
                "verdict": nov_src.get("verdict"),
                "verdict_detail": nov_src.get("verdict_detail") or {},
                "official_run_count": nov_src.get("official_run_count", 0),
                "v2_run_count": nov_src.get("v2_run_count", 0),
                "v1_historical_count": nov_src.get("v1_historical_count", 0),
                "latest_run_id": nov_src.get("latest_run_id"),
                "v2_runs": nov_v2_runs,
                "v2_superseded_runs": nov_v2_superseded,
                "v1_historical_runs": [_compact_v1_run(r) for r in (nov_src.get("v1_historical_runs") or [])],
            },
        },
        "unofficial_community_runs": unofficial_compact,
        "entrants_summary": {
            "total": len(entrants),
            "counts_by_status": counts_by_status,
            "entrants": [
                {
                    "entrant_id": ent.get("entrant_id"),
                    "category": ent.get("category"),
                    "status": ent.get("status"),
                    "installed_version": ent.get("installed_version"),
                }
                for ent in entrants
            ],
        },
    }

    dst.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_rfc8259(display_payload)
    with dst.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(clean, indent=2, allow_nan=False) + "\n")
    digest = hashlib.sha256(dst.read_bytes()).hexdigest()[:12]
    print(f"Exported {dst} ({dst.stat().st_size} bytes, sha256={digest})")
    return dst


def export_v7_1_confirmatory(
    source_path: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    """Export compact browser-safe V7.1 confirmatory OOD JSON with exact provenance."""
    src = source_path or (ROOT / "reports" / "v7" / "omega_confirmatory_v2_frozen_lr.json")
    dst = out_path or (WEB / "data" / "v7_1_confirmatory.json")
    raw_bytes = src.read_bytes()
    canonical_bytes = raw_bytes.replace(b"\r\n", b"\n")
    data = json.loads(raw_bytes.decode("utf-8"))

    hb_rows = []
    for name, b in (data.get("human_baselines") or {}).items():
        hb_rows.append(
            {
                "name": name,
                "frozen_lr": float(b["frozen_lr"]),
                "val_best_lr": float(b["val_best_lr"]),
                "confirmatory_best_lr": float(b["confirmatory_best_lr"]),
                "discovery_fitness": round(float(b["discovery_fitness"]), 6),
                "validation_fitness": round(float(b["validation_fitness"]), 6),
                "confirmatory_ood_fitness": round(float(b["confirmatory_ood_fitness"]), 6),
                "nodes": int(b["nodes"]),
            }
        )
    hb_rows.sort(key=lambda row: row["confirmatory_ood_fitness"], reverse=True)

    proto_a = data.get("protocol_a_eval_budget") or {}
    paired_ood = ((proto_a.get("paired_stats_v7_omega_vs_baselines") or {}).get(
        "V7_Omega_vs_baselines_confirmatory_ood_fitness"
    ) or {})
    a_methods = []
    for m_name, m_val in (proto_a.get("summary") or {}).items():
        p_row = paired_ood.get(m_name)
        a_methods.append(
            {
                "method": m_name,
                "mean_evals": float(m_val["mean_evals"]),
                "mean_elapsed_s": round(float(m_val["mean_elapsed_s"]), 4),
                "mean_evals_per_sec": round(float(m_val["mean_evals_per_sec"]), 3),
                "mean_discovery": round(float(m_val["mean_discovery"]), 6),
                "mean_validation": round(float(m_val["mean_validation"]), 6),
                "mean_confirmatory_ood": round(float(m_val["mean_confirmatory_ood"]), 6),
                "std_confirmatory_ood": round(float(m_val["std_confirmatory_ood"]), 6),
                "median_confirmatory_ood": round(float(m_val["median_confirmatory_ood"]), 6),
                "mean_selected_nodes": round(float(m_val["mean_selected_nodes"]), 2),
                "paired_vs_v7_omega_ood": (
                    {
                        "mean_diff": round(float(p_row["mean_diff"]), 6),
                        "ci95_diff": [round(float(p_row["ci95_diff"][0]), 6), round(float(p_row["ci95_diff"][1]), 6)],
                        "p_holm": round(float(p_row["p_holm"]), 6),
                        "wins": int(p_row["wins"]),
                        "losses": int(p_row["losses"]),
                        "ties": int(p_row["ties"]),
                        "verdict": str(p_row["verdict"]),
                    }
                    if p_row
                    else None
                ),
            }
        )
    a_methods.sort(key=lambda row: row["mean_confirmatory_ood"], reverse=True)

    proto_b = data.get("protocol_b_compute_budget") or {}
    b_methods = []
    for m_name, m_val in (proto_b.get("summary") or {}).items():
        b_methods.append(
            {
                "method": m_name,
                "mean_evals": round(float(m_val["mean_evals"]), 2),
                "mean_elapsed_s": round(float(m_val["mean_elapsed_s"]), 4),
                "mean_evals_per_sec": round(float(m_val["mean_evals_per_sec"]), 3),
                "mean_discovery": round(float(m_val["mean_discovery"]), 6),
                "mean_validation": round(float(m_val["mean_validation"]), 6),
                "mean_confirmatory_ood": round(float(m_val["mean_confirmatory_ood"]), 6),
                "std_confirmatory_ood": round(float(m_val["std_confirmatory_ood"]), 6),
            }
        )
    b_methods.sort(key=lambda row: row["mean_confirmatory_ood"], reverse=True)

    payload = {
        "schema": "amde-v7-1-confirmatory-display-v1",
        "version": "7.1.0",
        "ood_lr_protocol": data.get("ood_lr_protocol"),
        "supersedes": data.get("supersedes"),
        "supersession_note": data.get("supersession_note"),
        "timestamp_utc": data.get("timestamp_utc"),
        "platform": data.get("platform"),
        "python": data.get("python"),
        "native_rust_available": bool(data.get("native_rust_available")),
        "cuda_used": bool(data.get("cuda_used")),
        "confirmatory_suite_sha256": data.get("confirmatory_suite_sha256"),
        "confirmatory_task_ids": list(data.get("confirmatory_task_ids") or []),
        "guard_opened_once": bool(data.get("guard_opened_once")),
        "omega_config_note": data.get("omega_config_note"),
        "source_provenance": {
            "source_artifact": "reports/v7/omega_confirmatory_v2_frozen_lr.json",
            "source_sha256": hashlib.sha256(canonical_bytes).hexdigest(),
            "source_bytes": len(canonical_bytes),
        },
        "human_baselines": hb_rows,
        "protocol_a_eval_budget": {
            "eval_budget": int(proto_a.get("eval_budget") or 0),
            "validation_top_k": int(proto_a.get("validation_top_k") or 0),
            "seeds": list(proto_a.get("seeds") or []),
            "methods": a_methods,
        },
        "protocol_b_compute_budget": {
            "time_budget_s": float(proto_b.get("time_budget_s") or 0.0),
            "seeds": list(proto_b.get("seeds") or []),
            "methods": b_methods,
        },
    }

    dst.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_rfc8259(payload)
    with dst.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(clean, indent=2, allow_nan=False) + "\n")
    digest = hashlib.sha256(dst.read_bytes()).hexdigest()[:12]
    print(f"Exported {dst} ({dst.stat().st_size} bytes, sha256={digest})")
    return dst


if __name__ == "__main__":
    export_all()
