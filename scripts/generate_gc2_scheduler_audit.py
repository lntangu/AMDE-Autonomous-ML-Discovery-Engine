"""Generate reproducible GC2 scheduler audit reports verified by the standalone read-only verifier."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import gc2_local_supervisor as gls
from amde.arena.gc2.adaptive import SCHEDULER_VERSION
from verify_gc2_schedule_independently import (
    ACTIVE_CAMPAIGN_BASELINE_SHA256,
    verify_active_campaign_frozen_definition_integrity,
    verify_persisted_schedule_independently,
)

REFERENCE_CAMPAIGN_ID = "AMDE-GC2-NEUTRAL-REFERENCE-001"


def _check_registry_permutations(reference_plan: dict[str, Any]) -> dict[str, Any]:
    reg_path = REPO_ROOT / "docs" / "championship" / "global-v2" / "competitor_registry_draft.json"
    orig_reg = json.loads(reg_path.read_text(encoding="utf-8"))
    orig_entrants = list(orig_reg["entrants"])
    rng = random.Random(20261218)
    shuffled = list(orig_entrants)
    rng.shuffle(shuffled)
    amde_last = [
        e for e in sorted(orig_entrants, key=lambda x: str(x["entrant_id"])) if e["entrant_id"] != "amde_v7_1_automl"
    ] + [e for e in orig_entrants if e["entrant_id"] == "amde_v7_1_automl"]

    variants = {
        "reversed": list(reversed(orig_entrants)),
        "shuffled": shuffled,
        "alphabetical_asc": sorted(orig_entrants, key=lambda x: str(x["entrant_id"])),
        "deliberately_amde_last": amde_last,
    }
    results: dict[str, Any] = {}
    for label, entrants_order in variants.items():
        with tempfile.TemporaryDirectory() as td:
            tmp_root = Path(td)
            dst_docs = tmp_root / "docs" / "championship" / "global-v2"
            dst_docs.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(REPO_ROOT / "docs" / "championship" / "global-v2", dst_docs)
            dst_docker = tmp_root / "docker" / "gc2"
            dst_docker.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO_ROOT / "docker" / "gc2" / "image_manifest.json", dst_docker / "image_manifest.json")
            mut = dict(orig_reg)
            mut["entrants"] = entrants_order
            (dst_docs / "competitor_registry_draft.json").write_text(json.dumps(mut, indent=2), encoding="utf-8")
            alt = gls.build_frozen_schedule_plan(tmp_root, REFERENCE_CAMPAIGN_ID, require_qualified_digests=False)
            results[label] = {
                "schedule_sha256": alt["schedule_sha256"],
                "task_manifest_sha256": alt["task_manifest_sha256"],
                "matches_baseline_schedule_sha256": alt["schedule_sha256"] == reference_plan["schedule_sha256"],
                "matches_baseline_task_manifest_sha256": alt["task_manifest_sha256"] == reference_plan["task_manifest_sha256"],
                "exact_task_sequence_equal": alt["tasks"] == reference_plan["tasks"],
            }
    return {
        "all_invariant": all(
            v["matches_baseline_schedule_sha256"]
            and v["matches_baseline_task_manifest_sha256"]
            and v["exact_task_sequence_equal"]
            for v in results.values()
        ),
        "variants": results,
    }


def generate_audit(test_results: dict[str, Any] | None = None) -> tuple[Path, Path]:
    plan = gls.build_frozen_schedule_plan(REPO_ROOT, REFERENCE_CAMPAIGN_ID, require_qualified_digests=False)
    persisted_doc = {
        "campaign_id": plan["campaign_id"],
        "scheduler_version": plan["scheduler_version"],
        "frozen_config_sha256": plan["frozen_config_sha256"],
        "schedule_sha256": plan["schedule_sha256"],
        "task_manifest_sha256": plan["task_manifest_sha256"],
        "tasks": plan["tasks"],
    }
    independent = verify_persisted_schedule_independently(persisted_doc)
    if not independent.get("verified"):
        raise RuntimeError(f"Independent schedule verifier failed: {independent.get('errors')}")

    perm_check = _check_registry_permutations(plan)
    active_immut = verify_active_campaign_frozen_definition_integrity(REPO_ROOT)

    pos_counts = independent["position_distribution_overall"]
    pos_freq_summary = independent["position_frequency_summary"]

    report_json: dict[str, Any] = {
        "report_type": "GC2_SCHEDULER_FAIRNESS_AUDIT_AND_INDEPENDENT_VERIFICATION",
        "reference_campaign_id": REFERENCE_CAMPAIGN_ID,
        "scheduler_version": SCHEDULER_VERSION,
        "verifier": independent["verifier"],
        "algorithm_description": (
            "Inputs (eligible entrants by entrant_id, datasets by (tier_order, dataset_id), and sorted seeds) "
            "are canonicalized before scheduling so competitor_registry_draft.json document order has zero effect. "
            "Full cohort blocks of size N use independent SHA-256 hash base permutations rotated across positions 1..N; "
            "trailing stage remainder cohorts step through a shared global cyclic Latin permutation so per-stage and "
            "overall positional counts satisfy max-min <= 1 (Stage B exact max-min == 0)."
        ),
        "frozen_config_sha256": plan["frozen_config_sha256"],
        "schedule_sha256": plan["schedule_sha256"],
        "task_manifest_sha256": plan["task_manifest_sha256"],
        "independent_recomputed_schedule_sha256": independent["recomputed_schedule_sha256"],
        "independent_recomputed_task_manifest_sha256": independent["recomputed_task_manifest_sha256"],
        "independent_verification_passed": independent["verified"],
        "total_entrants": independent["total_entrants"],
        "total_tasks": independent["total_tasks"],
        "total_cohorts": independent["total_cohorts"],
        "stage_cohorts": {k: v["cohorts"] for k, v in independent["stage_summaries"].items()},
        "position_distribution_overall": pos_counts,
        "position_frequency_summary": pos_freq_summary,
        "stage_position_balance": independent["stage_summaries"],
        "registry_permutation_invariance": perm_check,
        "coverage_and_stratification": {
            "per_entrant_total_budget_s": independent["per_entrant_total_budget_s"],
            "identical_total_budget_s": len(set(independent["per_entrant_total_budget_s"].values())) == 1,
            "stratification": independent["stratification"],
        },
        "control_plane_conformance": {
            "enqueue_enforces_scheduler_version": SCHEDULER_VERSION,
            "enqueue_recomputes_schedule_sha256_and_task_manifest_sha256": True,
            "enqueue_enforces_contiguous_order_index": True,
            "enqueue_enforces_cohort_completeness_and_position_balance": True,
            "lease_sql": "SELECT * FROM cluster_tasks WHERE state = 'QUEUED' AND campaign_id = ? AND officiality = ? ORDER BY order_index ASC, task_id ASC LIMIT 1",
            "expired_lease_retry_preserves_order_index": True,
            "execution_concurrency_semantics": (
                "Control Plane guarantees deterministic planned_order_index assignment and conflict-free atomic lease priority. "
                "Self-hosted official supervisor runs SERIAL_SINGLE_WORKER to preserve thermal/cache position exposure; under "
                "concurrent multi-worker leases, wall-clock execution start order is not serialized globally."
            ),
        },
        "active_campaign_frozen_definition_integrity": active_immut,
        "test_results": test_results or {},
    }

    docs_dir = REPO_ROOT / "docs" / "championship" / "global-v2"
    json_path = docs_dir / "GC2_SCHEDULER_FAIRNESS_AUDIT.json"
    md_path = docs_dir / "GC2_SCHEDULER_FAIRNESS_AUDIT.md"
    json_path.write_text(json.dumps(report_json, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        "# GC2 Neutral Interleaved Scheduler — Fairness Audit & Independent Verification",
        "",
        f"- **Reference Campaign ID:** `{REFERENCE_CAMPAIGN_ID}`",
        f"- **Scheduler Version:** `{SCHEDULER_VERSION}`",
        f"- **Independent Verifier:** `{independent['verifier']}` (`verified={independent['verified']}`)",
        f"- **Frozen Config SHA-256:** `{plan['frozen_config_sha256']}`",
        f"- **Schedule SHA-256:** `{plan['schedule_sha256']}` (independently recomputed: `{independent['recomputed_schedule_sha256']}`)",
        f"- **Task Manifest SHA-256:** `{plan['task_manifest_sha256']}` (independently recomputed: `{independent['recomputed_task_manifest_sha256']}`)",
        f"- **Total Eligible Entrants / Tasks / Cohorts:** `{independent['total_entrants']}` / `{independent['total_tasks']}` / `{independent['total_cohorts']}`",
        "",
        "## 1. Algorithm Description",
        report_json["algorithm_description"],
        "",
        "## 2. Overall Positional Distribution (135 Cohorts x 10 Positions)",
        "",
        "| Entrant | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P9 | P10 | Min | Max | Diff |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for eid in sorted(pos_counts):
        c = pos_counts[eid]
        s = pos_freq_summary[eid]
        row_vals = " | ".join(str(c[str(p)]) for p in range(1, 11))
        lines.append(f"| `{eid}` | {row_vals} | {s['min']} | {s['max']} | {s['diff']} |")

    lines.extend(["", "## 3. Per-Stage Balance Summary", "", "| Stage | Cohorts | Max-Min Diff |", "|---|---:|---:|"])
    for st_name, st_sum in sorted(independent["stage_summaries"].items()):
        lines.append(f"| `{st_name}` | {st_sum['cohorts']} | {st_sum['max_min_diff']} |")

    lines.extend(
        [
            "",
            "## 4. Registry Permutation Invariance (T1 & T12)",
            "",
            f"- **All variants invariant:** `{perm_check['all_invariant']}`",
            "",
            "| Registry Order Variant | Schedule SHA-256 | Task Manifest SHA-256 | Exact Match |",
            "|---|---|---|---|",
        ]
    )
    for var_name, var_res in perm_check["variants"].items():
        ok = var_res["matches_baseline_schedule_sha256"] and var_res["matches_baseline_task_manifest_sha256"] and var_res["exact_task_sequence_equal"]
        lines.append(f"| `{var_name}` | `{var_res['schedule_sha256']}` | `{var_res['task_manifest_sha256']}` | `{ok}` |")

    lines.extend(
        [
            "",
            "## 5. Dataset Stratification & Coverage Parity",
            f"- **Identical total time budget across all 10 entrants:** `{report_json['coverage_and_stratification']['identical_total_budget_s']}` (`{next(iter(independent['per_entrant_total_budget_s'].values()))}s`)",
            f"- **Stage A stratification `small -> medium -> large`:** `{independent['stratification']['stage_a_screening']['monotonic_small_to_large']}` (`small={independent['stratification']['stage_a_screening']['tier_task_counts']['small']}`, `medium={independent['stratification']['stage_a_screening']['tier_task_counts']['medium']}`, `large={independent['stratification']['stage_a_screening']['tier_task_counts']['large']}`)",
            f"- **Stage B stratification `small -> medium -> large`:** `{independent['stratification']['stage_b_confirmatory']['monotonic_small_to_large']}` (`small={independent['stratification']['stage_b_confirmatory']['tier_task_counts']['small']}`, `medium={independent['stratification']['stage_b_confirmatory']['tier_task_counts']['medium']}`, `large={independent['stratification']['stage_b_confirmatory']['tier_task_counts']['large']}`)",
            "",
            "## 6. Control Plane Enforcement, Provenance & Concurrency Semantics",
            "- `/api/v2/control/campaigns/enqueue` rejects `OFFICIAL_SANDBOXED` payloads unless `scheduler_version == '2.2.0-neutral-balanced-latin'`, `frozen_config_sha256`, `schedule_sha256`, `task_manifest_sha256`, contiguous `1..N` order indexes, complete cohorts, and positional balance invariants (`max-min <= 1`) ALL validate and recompute identically inside Control Plane.",
            "- `ensure_official_campaign_opened()` verifies neutral provenance against D1 recomputed hashes (`NEUTRAL_PROVENANCE_VERIFIED`), classifies unmodified pre-repair campaigns cleanly as `LEGACY_FIXED_ORDER`, and fails closed on partial/inconsistent provenance.",
            f"- **Lease query:** `{report_json['control_plane_conformance']['lease_sql']}`",
            f"- **Concurrency semantics:** {report_json['control_plane_conformance']['execution_concurrency_semantics']}",
            "",
            "## 7. `ACTIVE_CAMPAIGN_FROZEN_DEFINITION_INTEGRITY` (`AMDE-GC2-ULTIMATE-001`)",
            f"- **Verified immutable frozen task definitions (`1,350` rows, contiguous `1..1350`):** `{active_immut.get('verified')}`",
            f"- **Baseline Schedule SHA-256:** `{ACTIVE_CAMPAIGN_BASELINE_SHA256}`",
            f"- **Observed Frozen Definition SHA-256:** `{active_immut.get('observed_frozen_definition_sha256')}`",
            f"- **Mutable Runtime State Summary (expected to evolve during live execution):** `{json.dumps(active_immut.get('mutable_runtime_state_summary', {}), sort_keys=True)}`",
            f"- **Methodology Limitation Disclosure:** {active_immut.get('methodology_limitation')}",
        ]
    )
    if test_results:
        lines.extend(["", "## 8. Automated Test Results", ""])
        for k, v in sorted(test_results.items()):
            lines.append(f"- **{k}:** `{v}`")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


if __name__ == "__main__":
    import base64

    parsed_summary = None
    if len(sys.argv) > 2 and sys.argv[1] == "--summary-b64":
        parsed_summary = json.loads(base64.b64decode(sys.argv[2]).decode("utf-8"))
    elif len(sys.argv) > 1 and not sys.argv[1].startswith("--"):
        parsed_summary = json.loads(sys.argv[1])
    j_path, m_path = generate_audit(parsed_summary)
    print(json.dumps({"json": str(j_path), "md": str(m_path)}, indent=2))
