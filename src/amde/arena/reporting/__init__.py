"""Reporting builders (CSV/JSON tables, Markdown summaries, static HTML reports)."""

from .html import render_run_html_report
from .markdown import render_run_markdown_report
from .tables import extract_standings_rows, write_standings_csv

__all__ = [
    "extract_standings_rows",
    "render_run_html_report",
    "render_run_markdown_report",
    "write_standings_csv",
]
