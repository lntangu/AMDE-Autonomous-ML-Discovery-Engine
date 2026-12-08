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

    lines = [
        f"# AMDE Championship Arena Report — `{run_id}`",
        "",
        f"- **Protocol Version:** `{protocol_ver}`",
        f"- **Championship:** `{champ}`",
        f"- **Suite:** `{suite}`",
        f"- **Officiality:** `{officiality}`",
        f"- **Seeds:** `{results_payload.get('seeds', [])}`",
        "",
    ]

    if officiality != "OFFICIAL_SANDBOXED":
        lines.extend(
            [
                "> **NOTICE (NON-OFFICIAL RUN):** This report summarizes a local/community run and is **not** an official Championship Arena standing.",
                "",
            ]
        )

    lines.extend(
        [
            "## Overall Standings",
            "",
            "| Rank | Entrant ID | Mean Rank | Median Rank | Win Rate | Elo (Secondary) | Failures |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for idx, st in enumerate(results_payload.get("standings_overall") or [], 1):
        lines.append(
            f"| {idx} | `{st.get('entrant_id', '')}` | {_fmt(st.get('mean_rank'))} | "
            f"{_fmt(st.get('median_rank'))} | {_fmt(st.get('pairwise_win_rate'))} | "
            f"{_fmt(st.get('elo_secondary'))} | {int(st.get('failures', 0))} |"
        )
    lines.append("")

    if champ == "novelty":
        assessments = results_payload.get("novelty_assessments") or {}
        if assessments:
            lines.extend(
                [
                    "## Four-Layer Novelty & Prior-Art Screening",
                    "",
                    "| Candidate ID | Novelty Class | Nearest Prior Art | Combined Similarity | Canonical Hash |",
                    "|---|---|---|---:|---|",
                ]
            )
            for aid, info in sorted(assessments.items()):
                nm = info.get("nearest_match") or {}
                lines.append(
                    f"| `{aid}` | `{info.get('novelty_class', '')}` | `{nm.get('reference_id', '')}` | "
                    f"{_fmt(nm.get('combined_similarity'))} | `{str(info.get('canonical_structural_hash', ''))[:12]}` |"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"
