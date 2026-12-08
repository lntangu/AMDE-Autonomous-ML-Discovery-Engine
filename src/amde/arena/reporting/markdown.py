"""Markdown report generator for verified AMDE Championship Arena runs."""

from __future__ import annotations

from typing import Any, Mapping


def _fmt(val: Any) -> str:
    if val is None:
        return "-"
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def render_run_markdown_report(results_payload: Mapping[str, Any]) -> str:
    """Render an auditable Markdown championship report preserving scope & novelty caveats."""
    run_id = results_payload.get("run_id", "unknown")
    champ = results_payload.get("championship", "unknown")
    officiality = results_payload.get("officiality", "SMOKE_NON_OFFICIAL")
    suite = results_payload.get("suite", "unknown")
    protocol_ver = results_payload.get("protocol_version", "1.0.0")
    verdict = results_payload.get("verdict") or {}

    lines = [
        f"# AMDE Championship Arena Report — `{run_id}`",
        "",
        f"- **Protocol Version:** `{protocol_ver}`",
        f"- **Championship:** `{champ}`",
        f"- **Suite:** `{suite}`",
        f"- **Officiality:** `{officiality}`",
        f"- **Seeds:** `{results_payload.get('seeds', [])}`",
        f"- **Official Verdict:** `{verdict.get('verdict', 'N/A')}` — {verdict.get('reason', '')}",
        "",
    ]

    if "n_independent_units" in results_payload:
        lines.append(
            f"- **Statistical Units:** `n_independent_units={results_payload.get('n_independent_units')}` "
            f"(`{results_payload.get('independent_unit_type', 'task')}`), `n_seeds={results_payload.get('n_seeds')}`, "
            f"`task_x_seed_observations={results_payload.get('total_task_seed_observations')}`"
        )
        lines.append("")

    if officiality != "OFFICIAL_SANDBOXED":
        lines.extend(
            [
                "> **NOTICE (NON-OFFICIAL RUN):** This report summarizes a local/community run and is **not** an official Championship Arena standing.",
                "",
            ]
        )

    if champ == "automl" and results_payload.get("by_category_and_scope"):
        by_cat = results_payload.get("by_category_and_scope") or {}
        verdicts_cat = results_payload.get("verdicts_by_category") or {}
        stats_cat = results_payload.get("statistical_audit_by_category") or {}
        for cat in sorted(by_cat.keys()):
            lines.append(f"## Category: `{cat}` (Strictly Separated)")
            lines.append("")
            for scope, sc_data in sorted((by_cat[cat] or {}).items()):
                if scope == "all_scopes":
                    continue
                v_sc = (verdicts_cat.get(cat) or {}).get(scope) or {}
                lines.append(f"### Scope `{scope}` — Verdict `{v_sc.get('verdict', 'N/A')}`")
                lines.append("")
                if v_sc.get("reason"):
                    lines.append(f"> {v_sc['reason']}")
                    lines.append("")
                lines.extend(
                    [
                        "| Rank | Entrant ID | Mean Rank | Median Rank | Win Rate | Elo (2nd) | Fails | Holm p vs Ref |",
                        "|---:|---|---:|---:|---:|---:|---:|---:|",
                    ]
                )
                pw = ((stats_cat.get(cat) or {}).get(scope) or {}).get("pairwise_vs_reference") or {}
                for idx, st in enumerate(sc_data.get("ranking") or [], 1):
                    eid = str(st.get("entrant_id", ""))
                    p_holm = pw.get(eid, {}).get("p_holm")
                    lines.append(
                        f"| {idx} | `{eid}` | {_fmt(st.get('mean_rank'))} | "
                        f"{_fmt(st.get('median_rank'))} | {_fmt(st.get('pairwise_win_rate'))} | "
                        f"{_fmt(st.get('elo_secondary'))} | {int(st.get('failures', 0))} | {_fmt(p_holm)} |"
                    )
                lines.append("")
    else:
        lines.extend(
            [
                "## Overall Standings",
                "",
                "| Rank | Entrant ID | Mean Rank | Median Rank | Win Rate | Elo (Secondary) | Failures | Holm p vs Ref |",
                "|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        pw = ((results_payload.get("statistical_audit") or {}).get("pairwise_vs_reference")) or {}
        for idx, st in enumerate(results_payload.get("standings_overall") or [], 1):
            eid = str(st.get("entrant_id", ""))
            p_holm = pw.get(eid, {}).get("p_holm")
            lines.append(
                f"| {idx} | `{eid}` | {_fmt(st.get('mean_rank'))} | "
                f"{_fmt(st.get('median_rank'))} | {_fmt(st.get('pairwise_win_rate'))} | "
                f"{_fmt(st.get('elo_secondary'))} | {int(st.get('failures', 0))} | {_fmt(p_holm)} |"
            )
        lines.append("")

    if champ == "discovery" and results_payload.get("search_telemetry_summary"):
        lines.extend(
            [
                "## Search Operator & Budget Telemetry",
                "",
                "| Entrant ID | Mean Init Pop | Mean Generations | Mutations | Crossovers | Aging Evictions | Unique Evals | Overruns |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for eid, t in sorted((results_payload.get("search_telemetry_summary") or {}).items()):
            lines.append(
                f"| `{eid}` | {_fmt(t.get('mean_initial_population_size'))} | "
                f"{_fmt(t.get('mean_evolutionary_generations'))} | {int(t.get('total_mutation_count', 0))} | "
                f"{int(t.get('total_crossover_count', 0))} | {int(t.get('total_aging_eviction_count', 0))} | "
                f"{_fmt(t.get('mean_unique_evaluated'))} | {int(t.get('overrun_runs', 0))} |"
            )
        lines.append("")

    if champ == "novelty":
        rep_sum = results_payload.get("replication_evidence_summary") or {}
        if rep_sum:
            lines.extend(
                [
                    "## Replication Evidence Summary",
                    "",
                    f"- **Total Candidates:** `{rep_sum.get('total_candidates', 0)}`",
                    f"- **Deterministic Repeat Verified (same-host repeat):** `{rep_sum.get('deterministic_repeat_verified_count', 0)}`",
                    f"- **Multi-Seed Reproduced (`>=2` seeds):** `{rep_sum.get('multi_seed_reproduced_count', 0)}`",
                    f"- **Subprocess Reproduction Attempted / Passed:** `{rep_sum.get('subprocess_reproduction_attempted_count', 0)}` / `{rep_sum.get('independent_process_reproduced_count', 0)}`",
                    f"- **Independent Runner Verified (`>=1` external host attestation):** `{rep_sum.get('independent_runner_verified_count', 0)}`",
                    f"- **Independent Replication Verified (requires Independent Runner):** `{rep_sum.get('independent_replication_verified_count', 0)}`",
                    f"- **Independently Validated Novel (Layer 4 signed human review + independent runner):** `{rep_sum.get('independently_validated_novel_count', 0)}`",
                    "",
                ]
            )
        assessments = results_payload.get("novelty_assessments") or {}
        if assessments:
            lines.extend(
                [
                    "## Four-Layer Novelty & Replication Screening",
                    "",
                    "| Candidate ID | Novelty Class | Fresh Referee OOD | Reused Sealed | Multi-Seed | Subprocess Repro | Indep. Runner | Nearest Prior Art | Combined Sim |",
                    "|---|---|---:|---:|---|---|---|---|---:|",
                ]
            )
            for aid, info in sorted(assessments.items()):
                nm = info.get("nearest_match") or {}
                rs = info.get("replication_statuses") or {}
                lines.append(
                    f"| `{aid}` | `{info.get('novelty_class', '')}` | {_fmt(info.get('fresh_referee_ood_mean', info.get('mean_ood_score')))} | "
                    f"{_fmt(info.get('reused_discovery_sealed_ood_mean'))} | {rs.get('MULTI_SEED_REPRODUCED', '-')} | "
                    f"{rs.get('INDEPENDENT_PROCESS_REPRODUCED', '-')} | {rs.get('INDEPENDENT_RUNNER_REPRODUCED', False)} | "
                    f"`{nm.get('reference_id', '')}` | {_fmt(nm.get('combined_similarity'))} |"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"
