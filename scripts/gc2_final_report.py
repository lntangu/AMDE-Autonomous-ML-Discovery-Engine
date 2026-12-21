"""Reconcile authoritative Referee results and build the GC2 publication bundle.

Generates:
- GC2_FINAL_REPORT.md
- GC2_FINAL_LEADERBOARD.csv
- GC2_FINAL_LEADERBOARD.json
- GC2_FINAL_LEADERBOARD.html
- GC2_FINAL_EVIDENCE_MANIFEST.json
- GC2_FINAL_CHECKSUMS.txt
Refuses to declare a final winner if campaign coverage or event integrity is incomplete.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from amde.arena.gc2.registry import validate_competitor_registry
from amde.arena.gc2.statistics import compute_gc2_leaderboards_and_verdict


def _fetch_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/json"}), timeout=20.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def compute_campaign_leaderboard_doc(
    *,
    repo_root: Path,
    control_plane_url: str,
    campaign_id: str,
    provisional: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], int]:
    """Reconcile Referee-verified runs via the Control Plane without writing final bundle files."""
    cp = control_plane_url.rstrip("/")
    health = _fetch_json(f"{cp}/api/v2/health")
    if not (health.get("event_chain") or {}).get("valid"):
        raise RuntimeError("Event-chain integrity check failed; refusing leaderboard publication.")

    runs: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = _fetch_json(f"{cp}/api/v2/runs?campaign_id={urllib.parse.quote(campaign_id)}&limit=200&offset={offset}")
        batch = page.get("runs") or []
        runs.extend(batch)
        if len(batch) < 200 or len(runs) >= int(page.get("total", len(runs))):
            break
        offset += 200

    official_refereed = [
        r
        for r in runs
        if r.get("officiality") == "OFFICIAL_SANDBOXED"
        and r.get("referee_evaluated") is True
        and r.get("state") in ("COMPLETED", "FAILED", "CANCELLED")
    ]

    reg_doc = json.loads((repo_root / "docs" / "championship" / "global-v2" / "competitor_registry_draft.json").read_text(encoding="utf-8"))
    schema_doc = json.loads((repo_root / "docs" / "championship" / "global-v2" / "competitor_registry.schema.json").read_text(encoding="utf-8"))
    reg_summary = validate_competitor_registry(reg_doc, schema_doc)
    eligible = list(reg_summary["eligible_main_track_ids"])

    ds_manifest = json.loads((repo_root / "docs" / "championship" / "global-v2" / "dataset_staging_manifest.json").read_text(encoding="utf-8"))
    stage_b_ds = [d["dataset_id"] for d in ds_manifest.get("datasets", []) if d.get("stage") == "stage_b_confirmatory"]

    scheduled_runs_by_entrant: dict[str, int] | None = None
    try:
        cl = _fetch_json(f"{cp}/api/v2/cluster/status?campaign_id={urllib.parse.quote(campaign_id)}")
        total_tasks = int(cl.get("total_tasks") or 0)
        if total_tasks > 0 and eligible and total_tasks % len(eligible) == 0:
            per_ent = total_tasks // len(eligible)
            scheduled_runs_by_entrant = {e: per_ent for e in eligible}
    except Exception:
        scheduled_runs_by_entrant = None

    analysis = compute_gc2_leaderboards_and_verdict(
        official_refereed,
        eligible_entrants=eligible,
        expected_stage_b_datasets=stage_b_ds,
        scheduled_runs_by_entrant=scheduled_runs_by_entrant,
    )
    lb_doc = {
        "campaign_id": campaign_id,
        "deployment_profile": health.get("deployment_profile", "SELF_HOSTED_LOCAL"),
        "protocol_version": "2.0.0",
        "ranking_implementation_version": analysis.get("ranking_implementation_version", "2.1.0-common-cohort"),
        "provisional_ranking_mode": bool(analysis.get("provisional_ranking_mode", True)),
        "provisional": bool(provisional or analysis.get("verdict") == "INCOMPLETE" or analysis.get("provisional_ranking_mode", False)),
        "composite_all_complete": bool(analysis.get("composite_all_complete", False)),
        "exploratory_only": bool(analysis.get("exploratory_only", True)),
        "verdict": analysis.get("verdict"),
        "reason": analysis.get("reason"),
        "leader": analysis.get("leader"),
        "runner_up": analysis.get("runner_up"),
        "common_cohort": analysis.get("common_cohort", {}),
        "refereed_run_count": len(official_refereed),
        "expected_stage_b_datasets": len(stage_b_ds),
        "leaderboards": analysis.get("leaderboards", {}),
        "pairwise_vs_leader": analysis.get("pairwise_vs_leader", {}),
    }
    return lb_doc, analysis, health, len(stage_b_ds)


def generate_final_bundle(
    *,
    repo_root: Path,
    control_plane_url: str,
    campaign_id: str,
    out_dir: Path,
    allow_incomplete_snapshot: bool = False,
) -> dict[str, Any]:
    lb_doc, analysis, health, stage_b_count = compute_campaign_leaderboard_doc(
        repo_root=repo_root,
        control_plane_url=control_plane_url,
        campaign_id=campaign_id,
        provisional=allow_incomplete_snapshot,
    )
    if not allow_incomplete_snapshot and analysis.get("verdict") == "INCOMPLETE":
        raise RuntimeError(f"Campaign verdict is INCOMPLETE ({analysis.get('reason')}); refusing final publication.")

    out_dir.mkdir(parents=True, exist_ok=True)
    overall = analysis.get("leaderboards", {}).get("overall_complete_automl") or analysis.get("leaderboards", {}).get("predictive_quality") or []
    official_refereed_count = int(lb_doc.get("refereed_run_count", 0))

    lb_json = out_dir / "GC2_FINAL_LEADERBOARD.json"
    lb_csv = out_dir / "GC2_FINAL_LEADERBOARD.csv"
    lb_html = out_dir / "GC2_FINAL_LEADERBOARD.html"
    report_md = out_dir / "GC2_FINAL_REPORT.md"
    manifest_json = out_dir / "GC2_FINAL_EVIDENCE_MANIFEST.json"
    sums_txt = out_dir / "GC2_FINAL_CHECKSUMS.txt"
    lb_json.write_text(json.dumps(lb_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with lb_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "rank",
            "entrant_id",
            "mean_rank",
            "mean_score",
            "composite_score",
            "composite_status",
            "bradley_terry_rating",
            "stage_b_completion_rate",
            "all_stage_coverage_pct",
            "mean_train_time_s",
            "mean_wall_time_all_attempts_s",
            "verdict",
            "provisional",
            "deployment_profile",
        ])
        for row in overall:
            writer.writerow(
                [
                    row.get("rank", ""),
                    row.get("entrant_id", ""),
                    row.get("mean_rank", ""),
                    row.get("mean_score", ""),
                    row.get("composite_score", ""),
                    row.get("composite_status", ""),
                    row.get("bradley_terry_rating", ""),
                    row.get("stage_b_completion_rate", row.get("completion_rate", "")),
                    row.get("all_stage_coverage_pct", row.get("coverage_pct", "")),
                    row.get("mean_train_time_s", ""),
                    row.get("mean_wall_time_all_attempts_s", ""),
                    analysis.get("verdict"),
                    lb_doc["provisional"],
                    lb_doc["deployment_profile"],
                ]
            )

    rows_html = "\n".join(
        f"<tr><td>{html.escape(str(r.get('rank','')))}</td>"
        f"<td>{html.escape(str(r.get('entrant_id','')))}</td>"
        f"<td>{html.escape(str(r.get('mean_score','')))}</td>"
        f"<td>{html.escape(str(r.get('completion_rate','')))}</td></tr>"
        for r in overall
    )
    lb_html.write_text(
        f"<!doctype html><html><head><meta charset='utf-8'><title>GC2 Leaderboard {html.escape(campaign_id)}</title></head>"
        f"<body><h1>AMDE Global Championship II ({html.escape(campaign_id)})</h1>"
        f"<p>Deployment Profile: <code>{html.escape(str(lb_doc['deployment_profile']))}</code> | Verdict: <strong>{html.escape(str(analysis.get('verdict')))}</strong></p>"
        f"<table border='1'><tr><th>Rank</th><th>Entrant</th><th>Mean Score</th><th>Completion</th></tr>{rows_html}</table></body></html>\n",
        encoding="utf-8",
    )

    report_md.write_text(
        "\n".join(
            [
                f"# AMDE Global Championship II — Final Report (`{campaign_id}`)",
                "",
                f"- **Deployment Profile:** `{lb_doc['deployment_profile']}` (distinct from Cloudflare-hosted cloud edition)",
                f"- **Verdict:** `{analysis.get('verdict')}`",
                f"- **Reason:** {analysis.get('reason')}",
                f"- **Authoritative Referee Runs:** `{official_refereed_count}`",
                f"- **Stage B Confirmatory Denominator:** `{stage_b_count}` datasets",
                f"- **Event Chain Valid:** `{health['event_chain'].get('valid')}` (checked `{health['event_chain'].get('checked_events')}` events)",
                "",
                "Results are finite-suite OpenML Option-A evaluations under Protocol 2.0.0; public OpenML labels are not secret holdouts.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    artifacts = [lb_json, lb_csv, lb_html, report_md]
    ev_manifest = {
        "campaign_id": campaign_id,
        "deployment_profile": lb_doc["deployment_profile"],
        "event_chain_head_hash": health["event_chain"].get("head_hash"),
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in artifacts
        },
    }
    manifest_json.write_text(json.dumps(ev_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    all_files = artifacts + [manifest_json]
    sums_txt.write_text(
        "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in all_files),
        encoding="utf-8",
    )
    return lb_doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate final GC2 leaderboard and signed evidence bundle")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--control-plane-url", default="http://127.0.0.1:8787")
    parser.add_argument("--campaign-id", default="AMDE-GC2-ULTIMATE-001")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "gc2_final")
    parser.add_argument("--allow-incomplete-snapshot", action="store_true")
    args = parser.parse_args(argv)

    doc = generate_final_bundle(
        repo_root=args.repo_root.resolve(),
        control_plane_url=args.control_plane_url,
        campaign_id=args.campaign_id,
        out_dir=args.out_dir.resolve(),
        allow_incomplete_snapshot=bool(args.allow_incomplete_snapshot),
    )
    print(json.dumps({"verdict": doc["verdict"], "refereed_run_count": doc["refereed_run_count"], "out_dir": str(args.out_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
