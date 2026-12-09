"""Static CSP-clean HTML report renderer for verified AMDE Championship Arena runs."""

from __future__ import annotations

import html
from typing import Any, Mapping


def render_run_html_report(results_payload: Mapping[str, Any]) -> str:
    """Render a standalone static HTML report without inline scripts or inline style attributes."""
    run_id = html.escape(str(results_payload.get("run_id", "unknown")))
    champ = html.escape(str(results_payload.get("championship", "unknown")))
    officiality = html.escape(str(results_payload.get("officiality", "SMOKE_NON_OFFICIAL")))
    suite = html.escape(str(results_payload.get("suite", "unknown")))

    rows_html: list[str] = []
    for idx, st in enumerate(results_payload.get("standings_overall") or [], 1):
        rows_html.append(
            "<tr>"
            f"<td>{idx}</td>"
            f"<td><code>{html.escape(str(st.get('entrant_id', '')))}</code></td>"
            f"<td>{st.get('mean_rank', '-')}</td>"
            f"<td>{st.get('median_rank', '-')}</td>"
            f"<td>{st.get('pairwise_win_rate', '-')}</td>"
            f"<td>{st.get('elo_secondary', '-')}</td>"
            f"<td>{int(st.get('failures', 0))}</td>"
            "</tr>"
        )

    banner = (
        ""
        if officiality == "OFFICIAL_SANDBOXED"
        else "<p><strong>Notice:</strong> Local / non-official run — not an official championship standing.</p>"
    )
    verdict_info = results_payload.get("verdict") or {}
    verdict_html = (
        f"<p>Verdict: <strong>{html.escape(str(verdict_info.get('verdict', 'N/A')))}</strong> — "
        f"{html.escape(str(verdict_info.get('reason', '')))}</p>"
        if verdict_info
        else ""
    )
    return "\n".join(
        [
            "<!doctype html>",
            "<html lang=\"en\">",
            "<head>",
            "  <meta charset=\"utf-8\">",
            f"  <title>AMDE Arena Report — {run_id}</title>",
            "</head>",
            "<body>",
            f"  <h1>AMDE Championship Arena Report: {run_id}</h1>",
            f"  <p>Championship: <strong>{champ}</strong> | Suite: <strong>{suite}</strong> | Officiality: <strong>{officiality}</strong></p>",
            f"  {verdict_html}",
            f"  {banner}",
            "  <table border=\"1\" cellpadding=\"6\" cellspacing=\"0\">",
            "    <thead><tr><th>#</th><th>Entrant</th><th>Mean Rank</th><th>Median Rank</th><th>Win Rate</th><th>Elo (Secondary)</th><th>Failures</th></tr></thead>",
            f"    <tbody>{''.join(rows_html)}</tbody>",
            "  </table>",
            "</body>",
            "</html>",
        ]
    )
