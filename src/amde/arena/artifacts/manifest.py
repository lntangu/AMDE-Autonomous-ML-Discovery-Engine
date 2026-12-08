"""Immutable result bundle writer and SHA-256 manifest builder."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..protocol import ARENA_PROTOCOL_VERSION, RunOfficiality
from .hashing import canonical_json_sha256, sha256_file, write_rfc8259_json


class ImmutabilityViolationError(FileExistsError):
    """Raised when attempting to overwrite an existing immutable championship run bundle."""


@dataclass
class ImmutableBundlePaths:
    run_dir: Path
    manifest_json: Path
    results_json: Path
    results_csv: Path
    raw_log: Path
    hardware_json: Path
    checksums_txt: Path
    report_md: Path | None = None
    report_html: Path | None = None


def build_default_run_id(championship: str, suite: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{championship}_{suite}_{stamp}"


def write_immutable_run_bundle(
    *,
    output_root: str | Path,
    run_id: str,
    manifest_payload: Mapping[str, Any],
    results_payload: Mapping[str, Any],
    tabular_rows: Sequence[Mapping[str, Any]],
    hardware_payload: Mapping[str, Any],
    log_lines: Sequence[str],
    officiality: RunOfficiality,
    report_markdown: str | None = None,
    report_html: str | None = None,
) -> ImmutableBundlePaths:
    """Create a write-once run directory with strict RFC 8259 JSON, CSV, logs, and SHA256SUMS.txt."""
    run_dir = Path(output_root) / run_id
    if run_dir.exists():
        raise ImmutabilityViolationError(
            f"Run directory already exists and cannot be overwritten: {run_dir}"
        )
    run_dir.mkdir(parents=True, exist_ok=False)

    manifest_copy = dict(manifest_payload)
    manifest_copy["protocol_version"] = manifest_copy.get("protocol_version", ARENA_PROTOCOL_VERSION)
    manifest_copy["run_id"] = run_id
    manifest_copy["officiality"] = officiality.value
    manifest_copy["result_hash"] = canonical_json_sha256(results_payload)

    hardware_path = run_dir / "hardware.json"
    write_rfc8259_json(hardware_path, dict(hardware_payload))

    results_path = run_dir / "results.json"
    write_rfc8259_json(results_path, dict(results_payload))

    csv_path = run_dir / "results.csv"
    if tabular_rows:
        fieldnames = sorted({k for row in tabular_rows for k in row.keys()})
    else:
        fieldnames = ["run_id", "status"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in tabular_rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    log_path = run_dir / "evaluation.log"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    report_md_path: Path | None = None
    if report_markdown is not None:
        report_md_path = run_dir / "summary.md"
        report_md_path.write_text(report_markdown, encoding="utf-8")

    report_html_path: Path | None = None
    if report_html is not None:
        report_html_path = run_dir / "report.html"
        report_html_path.write_text(report_html, encoding="utf-8")

    manifest_path = run_dir / "manifest.json"
    # Record file checksums inside manifest before final checksum file
    bundle_files = sorted(
        p.name for p in run_dir.iterdir() if p.is_file() and p.name not in ("manifest.json", "SHA256SUMS.txt")
    )
    manifest_copy["artifact_checksums"] = {name: sha256_file(run_dir / name) for name in bundle_files}
    write_rfc8259_json(manifest_path, manifest_copy)

    # Write GNU-compatible SHA256SUMS.txt covering every file except itself
    all_files = sorted(p.name for p in run_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
    checksum_lines = [f"{sha256_file(run_dir / name)}  {name}\n" for name in all_files]
    checksums_path = run_dir / "SHA256SUMS.txt"
    checksums_path.write_text("".join(checksum_lines), encoding="utf-8", newline="\n")

    return ImmutableBundlePaths(
        run_dir=run_dir,
        manifest_json=manifest_path,
        results_json=results_path,
        results_csv=csv_path,
        raw_log=log_path,
        hardware_json=hardware_path,
        checksums_txt=checksums_path,
        report_md=report_md_path,
        report_html=report_html_path,
    )
