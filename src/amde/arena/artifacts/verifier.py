"""Tamper-evident run bundle verifier for AMDE Championship Arena."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .hashing import canonical_json_sha256, safe_json_loads, sha256_file


REQUIRED_BUNDLE_FILES: tuple[str, ...] = (
    "manifest.json",
    "results.json",
    "results.csv",
    "hardware.json",
    "evaluation.log",
    "SHA256SUMS.txt",
)


@dataclass
class VerificationReport:
    run_id: str
    run_dir: str
    passed: bool
    checked_files: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    officiality: str = "UNKNOWN"
    championship: str = "UNKNOWN"

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "run_dir": self.run_dir,
            "passed": self.passed,
            "checked_files": self.checked_files,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "officiality": self.officiality,
            "championship": self.championship,
        }


def verify_run_bundle(run_dir: str | Path) -> VerificationReport:
    """Verify integrity, strict RFC 8259 JSON, SHA-256 digests, and manifest consistency."""
    target = Path(run_dir)
    run_id = target.name
    errors: list[str] = []
    warnings: list[str] = []

    if not target.is_dir():
        return VerificationReport(
            run_id=run_id,
            run_dir=str(target),
            passed=False,
            checked_files=0,
            errors=[f"Run directory does not exist: {target}"],
        )

    for req_name in REQUIRED_BUNDLE_FILES:
        if not (target / req_name).is_file():
            errors.append(f"Missing required bundle file: {req_name}")

    checksum_path = target / "SHA256SUMS.txt"
    checked = 0
    expected_hashes: dict[str, str] = {}
    if checksum_path.is_file():
        for lineno, raw_line in enumerate(checksum_path.read_text(encoding="utf-8").splitlines(), 1):
            if not raw_line.strip():
                continue
            parts = raw_line.split("  ", 1)
            if len(parts) != 2 or len(parts[0]) != 64:
                errors.append(f"SHA256SUMS.txt line {lineno}: malformed entry")
                continue
            digest, fname = parts
            if fname in expected_hashes:
                errors.append(f"SHA256SUMS.txt duplicate entry: {fname}")
                continue
            resolved = (target / fname).resolve()
            try:
                resolved.relative_to(target.resolve())
            except ValueError:
                errors.append(f"SHA256SUMS.txt path escape attempt: {fname}")
                continue
            expected_hashes[fname] = digest.lower()

        for fname, exp in expected_hashes.items():
            fpath = target / fname
            if not fpath.is_file() or fpath.is_symlink():
                errors.append(f"Missing or unsafe manifest target: {fname}")
                continue
            checked += 1
            actual = sha256_file(fpath)
            if actual != exp:
                errors.append(f"SHA-256 mismatch for {fname}: expected={exp} actual={actual}")

    manifest_data: dict[str, Any] = {}
    results_data: dict[str, Any] = {}
    manifest_file = target / "manifest.json"
    results_file = target / "results.json"

    if manifest_file.is_file():
        try:
            manifest_data = safe_json_loads(manifest_file.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid manifest.json: {exc}")

    if results_file.is_file():
        try:
            results_data = safe_json_loads(results_file.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid results.json: {exc}")

    if manifest_data and results_data:
        if "manifest.json" not in expected_hashes or "results.json" not in expected_hashes:
            errors.append("SHA256SUMS.txt must cover both manifest.json and results.json.")

        expected_result_hash = canonical_json_sha256(results_data)
        if manifest_data.get("result_hash") != expected_result_hash:
            errors.append(
                f"Inconsistent manifest result_hash: manifest={manifest_data.get('result_hash')} computed={expected_result_hash}"
            )
        if manifest_data.get("run_id") != run_id:
            errors.append(f"Manifest run_id mismatch: {manifest_data.get('run_id')!r} != {run_id!r}")

        art_sums = manifest_data.get("artifact_checksums", {})
        if not isinstance(art_sums, dict) or not art_sums:
            errors.append("manifest.json missing artifact_checksums mapping.")
        else:
            for fname, exp_sum in art_sums.items():
                fp = target / fname
                if not fp.is_file():
                    errors.append(f"manifest.json artifact missing on disk: {fname}")
                elif sha256_file(fp) != exp_sum:
                    errors.append(f"manifest.json artifact checksum mismatch for {fname}")

        leakage = manifest_data.get("leakage_audit", {})
        if isinstance(leakage, dict) and leakage.get("passed") is False:
            errors.append(f"Leakage audit failed inside run manifest: {leakage}")

        seeds = manifest_data.get("seeds")
        if not isinstance(seeds, list) or not seeds:
            errors.append("manifest.json missing non-empty seeds list.")

    officiality = str(manifest_data.get("officiality", "UNKNOWN")) if manifest_data else "UNKNOWN"
    championship = str(manifest_data.get("championship", "UNKNOWN")) if manifest_data else "UNKNOWN"
    if officiality != "OFFICIAL_SANDBOXED":
        warnings.append(f"Run is marked {officiality}; cannot be promoted to official leaderboard without clean sandbox verification.")

    return VerificationReport(
        run_id=run_id,
        run_dir=str(target),
        passed=len(errors) == 0,
        checked_files=checked,
        errors=errors,
        warnings=warnings,
        officiality=officiality,
        championship=championship,
    )
