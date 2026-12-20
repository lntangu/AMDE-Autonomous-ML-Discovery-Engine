#!/usr/bin/env python3
"""Download and verify source ZIP snapshots for the AMDE Git tags.

Uses only the Python standard library. Run from any working directory:
    python scripts/archive_tag_snapshots.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = "lntangu/AMDE-Autonomous-ML-Discovery-Engine"
API_ROOT = f"https://api.github.com/repos/{REPO}"
MANIFEST_PATH = Path(__file__).resolve().parents[1] / "archive" / "TAG_ARCHIVE_MANIFEST.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "dist" / "source-archives"
USER_AGENT = "AMDE-Tagged-Source-Archive/1.0"


class ArchiveError(RuntimeError):
    """Raised when a source archive cannot be safely verified."""


def read_manifest() -> dict[str, Any]:
    try:
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArchiveError(f"Cannot read archive manifest {MANIFEST_PATH}: {exc}") from exc
    if data.get("repository") != REPO or not isinstance(data.get("tags"), list):
        raise ArchiveError("Archive manifest has an unexpected repository or schema.")
    return data


def request_json(url: str) -> Any:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": USER_AGENT,
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArchiveError(f"GitHub API request failed for {url}: {exc}") from exc


def resolve_tag_commit(tag: str) -> str:
    encoded = urllib.parse.quote(tag, safe="")
    ref_data = request_json(f"{API_ROOT}/git/ref/tags/{encoded}")
    obj = ref_data.get("object", {})
    object_type = obj.get("type")
    object_sha = obj.get("sha")
    if not object_sha:
        raise ArchiveError(f"Tag {tag!r} has no Git object SHA.")

    # Annotated tags point to a tag object, which in turn points to a commit.
    while object_type == "tag":
        tag_data = request_json(f"{API_ROOT}/git/tags/{object_sha}")
        target = tag_data.get("object", {})
        object_type = target.get("type")
        object_sha = target.get("sha")
        if not object_sha:
            raise ArchiveError(f"Annotated tag {tag!r} has an invalid target.")

    if object_type != "commit":
        raise ArchiveError(f"Tag {tag!r} resolves to {object_type!r}, not a commit.")
    return object_sha


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_zip(path: Path) -> None:
    if not zipfile.is_zipfile(path):
        raise ArchiveError(f"Downloaded file is not a ZIP archive: {path.name}")
    try:
        with zipfile.ZipFile(path) as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise ArchiveError(
                    f"ZIP CRC validation failed in {path.name}: {bad_member}"
                )
    except (OSError, zipfile.BadZipFile) as exc:
        raise ArchiveError(f"Cannot validate ZIP {path.name}: {exc}") from exc


def download_archive(url: str, destination: Path, max_bytes: int) -> None:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/zip"},
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".part", dir=destination.parent
    )
    os.close(fd)
    temp_path = Path(temp_name)
    total = 0
    try:
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                with temp_path.open("wb") as output:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        total += len(block)
                        if total > max_bytes:
                            raise ArchiveError(
                                f"{destination.name} exceeds the configured limit "
                                f"of {max_bytes} bytes."
                            )
                        output.write(block)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ArchiveError(f"Download failed for {url}: {exc}") from exc

        validate_zip(temp_path)
        os.replace(temp_path, destination)
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify AMDE source ZIPs for pinned Git tags."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Destination directory (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--tag",
        action="append",
        dest="selected_tags",
        help="Download only this tag; repeat the option to select multiple tags.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing ZIPs after re-downloading and validating them.",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=2 * 1024 * 1024 * 1024,
        help="Maximum permitted size per downloaded ZIP (default: 2 GiB).",
    )
    args = parser.parse_args()

    if args.max_bytes <= 0:
        parser.error("--max-bytes must be a positive integer.")

    try:
        manifest = read_manifest()
    except ArchiveError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    records = manifest["tags"]
    by_tag = {record["tag"]: record for record in records}
    selected = args.selected_tags or [record["tag"] for record in records]
    unknown = [tag for tag in selected if tag not in by_tag]
    if unknown:
        print(f"ERROR: Unknown tag(s): {', '.join(unknown)}", file=sys.stderr)
        return 2

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    failures = 0

    for tag in selected:
        record = by_tag[tag]
        expected_commit = record["commit"]
        filename = f"AMDE_{tag}_SOURCE.zip"
        destination = output_dir / filename
        url = record["source_zip_url"]

        try:
            actual_commit = resolve_tag_commit(tag)
            if actual_commit.lower() != expected_commit.lower():
                raise ArchiveError(
                    f"Tag {tag} moved: manifest pins {expected_commit}, "
                    f"GitHub currently resolves it to {actual_commit}. Refusing to archive."
                )

            if destination.exists() and not args.force:
                validate_zip(destination)
                source = "existing-verified-file"
            else:
                download_archive(url, destination, args.max_bytes)
                source = "downloaded"

            digest = sha256_file(destination)
            results.append(
                {
                    "tag": tag,
                    "commit": actual_commit,
                    "filename": filename,
                    "size_bytes": destination.stat().st_size,
                    "sha256": digest,
                    "source": source,
                    "source_url": url,
                    "status": "verified",
                }
            )
            print(f"OK  {tag:24} {destination.stat().st_size:>12} bytes  sha256={digest}")
        except (ArchiveError, OSError) as exc:
            failures += 1
            results.append({"tag": tag, "status": "failed", "error": str(exc)})
            print(f"FAIL {tag}: {exc}", file=sys.stderr)

    output_manifest = {
        "schema_version": "1.0",
        "repository": REPO,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_directory": str(output_dir),
        "verified_count": sum(item.get("status") == "verified" for item in results),
        "failed_count": failures,
        "archives": results,
    }
    (output_dir / "download_manifest.json").write_text(
        json.dumps(output_manifest, indent=2) + "\n", encoding="utf-8"
    )

    checksum_lines = [
        f"{item['sha256']}  {item['filename']}"
        for item in results
        if item.get("status") == "verified"
    ]
    (output_dir / "SHA256SUMS.txt").write_text(
        ("\n".join(checksum_lines) + "\n") if checksum_lines else "",
        encoding="utf-8",
    )

    print(
        f"\nCompleted: {len(results) - failures}/{len(results)} verified; "
        f"{failures} failed. Output: {output_dir}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
