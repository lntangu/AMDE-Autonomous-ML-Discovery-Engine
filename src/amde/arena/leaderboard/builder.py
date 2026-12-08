"""Verified leaderboard aggregator with strict separation of official vs non-official runs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from ..artifacts.hashing import safe_json_loads
from ..artifacts.verifier import verify_run_bundle
from ..protocol import ARENA_PROTOCOL_VERSION, ChampionshipType, ChampionshipVerdict, RunOfficiality
from ..registry import EntrantRegistry

NO_OFFICIAL_RESULTS_LABEL = "NO OFFICIAL CHAMPIONSHIP RESULTS YET"


def discover_verified_run_bundles(
    results_root: str | Path = "results/arena",
) -> list[dict[str, Any]]:
    """Discover and cryptographically verify all run bundles under results_root/{official,community,reference}."""
    root = Path(results_root)
    bundles: list[dict[str, Any]] = []
    if not root.exists():
        return bundles

    for bucket in ("official", "community", "reference"):
        bucket_dir = root / bucket
        if not bucket_dir.is_dir():
            continue
        for candidate in sorted(bucket_dir.iterdir()):
            if not candidate.is_dir():
                continue
            if not (candidate / "manifest.json").is_file():
                continue
            ver = verify_run_bundle(candidate)
            if not ver.passed:
                bundles.append(
                    {
                        "run_id": candidate.name,
                        "bucket": bucket,
                        "run_dir": f"results/arena/{bucket}/{candidate.name}",
                        "verified": False,
                        "errors": ver.errors,
                        "officiality": ver.officiality,
                        "championship": ver.championship,
                    }
                )
                continue
            res_data = safe_json_loads((candidate / "results.json").read_text(encoding="utf-8"))
            bundles.append(
                {
                    "run_id": candidate.name,
                    "bucket": bucket,
                    "run_dir": f"results/arena/{bucket}/{candidate.name}",
                    "verified": True,
                    "errors": [],
                    "officiality": str(res_data.get("officiality", ver.officiality)),
                    "championship": str(res_data.get("championship", ver.championship)),
                    "suite": str(res_data.get("suite", "")),
                    "finished_utc": str(res_data.get("finished_utc", "")),
                    "results": res_data,
                }
            )
    return bundles


def _empty_official_championship_section(champ: ChampionshipType) -> dict[str, Any]:
    return {
        "championship": champ.value,
        "status": NO_OFFICIAL_RESULTS_LABEL,
        "verdict": ChampionshipVerdict.NO_OFFICIAL_RESULTS.value,
        "official_run_count": 0,
        "official_runs": [],
        "standings": [],
        "note": (
            "Official standings require verified sandboxed runs executed with OFFICIAL_SANDBOXED status "
            "and valid SHA-256 bundles."
        ),
    }


def _summarize_bundle_summary(entry: dict[str, Any]) -> dict[str, Any]:
    res = entry["results"]
    champ = entry["championship"]
    rid = entry["run_id"]
    if "_v2_1" in rid:
        tier = "v2_1_current"
    elif "_v2" in rid:
        tier = "v2_current"
    elif "_v1" in rid:
        tier = "v1_superseded_historical"
    else:
        tier = "official"
    base: dict[str, Any] = {
        "run_id": rid,
        "version_tier": tier,
        "bucket": entry["bucket"],
        "championship": champ,
        "officiality": entry["officiality"],
        "suite": res.get("suite", ""),
        "track_scope": res.get("track_scope", ""),
        "budget_protocol": res.get("budget_protocol", ""),
        "hardware_track": res.get("hardware_track", ""),
        "seeds": res.get("seeds", []),
        "n_independent_units": res.get("n_independent_units"),
        "n_seeds": res.get("n_seeds", len(res.get("seeds", []))),
        "total_task_seed_observations": res.get("total_task_seed_observations"),
        "time_budget_s": res.get("time_budget_s"),
        "max_evals": res.get("max_evals"),
        "search_budget": res.get("search_budget"),
        "finished_utc": res.get("finished_utc", ""),
        "verdict": res.get("verdict", {}),
        "standings_overall": res.get("standings_overall", []),
        "statistical_audit": res.get("statistical_audit", {}),
    }
    if champ == ChampionshipType.AUTOML.value:
        base["category_separated"] = bool(res.get("category_separated", False))
        base["by_track_scope"] = res.get("by_track_scope", {})
        base["by_category_and_scope"] = res.get("by_category_and_scope", {})
        base["verdicts_by_category"] = res.get("verdicts_by_category", {})
        base["verdicts_by_scope"] = res.get("verdicts_by_scope", {})
        base["statistical_audit_by_category"] = res.get("statistical_audit_by_category", {})
        base["failure_summary"] = res.get("failure_summary", {})
        base["datasets"] = res.get("datasets", [])
    elif champ == ChampionshipType.DISCOVERY.value:
        base["by_discovery_category"] = res.get("by_discovery_category", {})
        base["reproduction_rates"] = res.get("reproduction_rates", {})
        base["search_telemetry_summary"] = res.get("search_telemetry_summary", {})
        base["emitted_artifact_ids"] = sorted((res.get("emitted_artifacts") or {}).keys())
    elif champ == ChampionshipType.NOVELTY.value:
        base["ood_suite_id"] = res.get("ood_suite_id", "sealed_ood_plus_unseen")
        base["replication_evidence_summary"] = res.get("replication_evidence_summary", {})
        base["novelty_assessments"] = res.get("novelty_assessments", {})
    return base


def build_arena_leaderboard(
    *,
    championship: str = "all",
    results_root: str | Path = "results/arena",
    registry: Optional[EntrantRegistry] = None,
) -> dict[str, Any]:
    """Build strictly verified official vs unofficial leaderboard data for CLI and Web UI."""
    reg = registry or EntrantRegistry()
    discovered = discover_verified_run_bundles(results_root)
    verified = [b for b in discovered if b["verified"]]
    rejected = [b for b in discovered if not b["verified"]]

    target_champs = (
        [ChampionshipType.AUTOML, ChampionshipType.DISCOVERY, ChampionshipType.NOVELTY]
        if championship == "all"
        else [ChampionshipType(championship)]
    )

    official_sections: dict[str, Any] = {}
    unofficial_sections: dict[str, list[dict[str, Any]]] = {}

    for champ in target_champs:
        cval = champ.value
        matching = [b for b in verified if b["championship"] == cval]
        official_runs = [
            b
            for b in matching
            if b["officiality"] == RunOfficiality.OFFICIAL_SANDBOXED.value and b["bucket"] == "official"
        ]
        unofficial_runs = [b for b in matching if b not in official_runs]

        if not official_runs:
            official_sections[cval] = _empty_official_championship_section(champ)
        else:
            ordered_official = sorted(
                official_runs,
                key=lambda x: (
                    2 if "_v2_1" in x["run_id"] else (1 if "_v2" in x["run_id"] else 0),
                    x.get("finished_utc", ""),
                ),
                reverse=True,
            )
            latest = ordered_official[0]
            res_latest = latest["results"]
            verdict_info = res_latest.get("verdict") or {}
            summaries = [_summarize_bundle_summary(r) for r in ordered_official]
            v2_summaries = [s for s in summaries if s["version_tier"] in ("v2_1_current", "v2_current")]
            v1_summaries = [s for s in summaries if s["version_tier"] == "v1_superseded_historical"]
            sec_payload: dict[str, Any] = {
                "championship": cval,
                "status": "OFFICIAL_SANDBOXED_VERIFIED",
                "verdict": verdict_info.get("verdict", ChampionshipVerdict.INCONCLUSIVE.value),
                "verdict_detail": verdict_info,
                "official_run_count": len(official_runs),
                "v2_run_count": len(v2_summaries),
                "v1_historical_count": len(v1_summaries),
                "official_runs": summaries,
                "v2_runs": v2_summaries,
                "v1_historical_runs": v1_summaries,
                "standings": res_latest.get("standings_overall", []),
                "latest_run_id": latest["run_id"],
            }
            if cval == ChampionshipType.AUTOML.value:
                sec_payload["category_separated"] = bool(res_latest.get("category_separated", False))
                sec_payload["verdicts_by_category"] = res_latest.get("verdicts_by_category", {})
            elif cval == ChampionshipType.DISCOVERY.value:
                sec_payload["by_budget_protocol"] = {
                    s["budget_protocol"]: s for s in (v2_summaries or summaries)
                }
            official_sections[cval] = sec_payload

        unofficial_sections[cval] = [_summarize_bundle_summary(r) for r in unofficial_runs]

    entrants_status = reg.list_entrants()
    return {
        "protocol_version": ARENA_PROTOCOL_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "championship_filter": championship,
        "official_notice": (
            "Official standings only include cryptographically verified OFFICIAL_SANDBOXED runs "
            "stored under results/arena/official/. Local smoke and community runs are displayed separately."
        ),
        "official_championships": official_sections,
        "unofficial_community_runs": unofficial_sections,
        "entrants_inventory": entrants_status,
        "verification_audit": {
            "total_discovered": len(discovered),
            "verified_count": len(verified),
            "rejected_count": len(rejected),
            "rejected_runs": rejected,
        },
    }
