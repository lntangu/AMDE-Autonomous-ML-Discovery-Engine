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
        "schema": "amde-v6-public-beta-results-v1",
        "version": "6.0.0b1",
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
    out_path.write_text(json.dumps(clean_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_png_icon(WEB / "icons" / "icon-192.png", 192)
    _write_png_icon(WEB / "icons" / "icon-512.png", 512)
    print(f"Exported {out_path} ({out_path.stat().st_size} bytes, sha256={hashlib.sha256(out_path.read_bytes()).hexdigest()[:12]})")
    return out_path


if __name__ == "__main__":
    export_all()
