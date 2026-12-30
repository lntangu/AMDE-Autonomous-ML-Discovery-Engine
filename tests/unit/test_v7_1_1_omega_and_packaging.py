"""Black-box acceptance tests for R5 / M4 / M5: OMEGA v3.0 immutability, v3.1 provenance, and packaging."""

from __future__ import annotations

import csv
import hashlib
import json
import unittest
from pathlib import Path

import amde
import amde.v7 as amde_v7


REPO_ROOT = Path(__file__).resolve().parents[2]

BASELINE_OMEGA_V3_0_SHA256 = {
    "README.md": "0959e5173cd5ba04feb690a72334baaa20947fb42bc7dc2e50724480d8847050",
    "benchmark_matrix.csv": "10628c666046412a2ded57d256caa3d72dbbafb6adcaaaf2125259fe32f10603",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class V711OmegaAndPackagingTests(unittest.TestCase):
    def test_omega_v3_0_artifacts_remain_immutable(self) -> None:
        v3_dir = REPO_ROOT / "benchmarks" / "OMEGA" / "v3.0"
        self.assertTrue(v3_dir.is_dir())
        for fname, expected_sha in BASELINE_OMEGA_V3_0_SHA256.items():
            fpath = v3_dir / fname
            self.assertTrue(fpath.is_file(), f"Missing protected OMEGA v3.0 file: {fpath}")
            self.assertEqual(
                _sha256(fpath),
                expected_sha,
                f"Protected immutable artifact modified: {fpath}",
            )

    def test_package_metadata_and_runtime_version_are_consistent(self) -> None:
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib  # type: ignore[no-redef]

        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        is_v8_layout = (REPO_ROOT / "manifests" / "v8.0.0" / "SHA256SUMS_V8.txt").is_file()
        pkg_version = pyproject["project"]["version"]
        compat_version = "7.1.1"
        self.assertEqual(pkg_version, "8.0.2.dev0" if is_v8_layout else compat_version)
        cargo_ws = tomllib.loads((REPO_ROOT / "rust" / "Cargo.toml").read_text(encoding="utf-8"))
        self.assertEqual(cargo_ws["workspace"]["package"]["version"], compat_version)
        amde_py_pyproject = tomllib.loads(
            (REPO_ROOT / "rust" / "crates" / "amde_py" / "pyproject.toml").read_text(encoding="utf-8")
        )
        self.assertEqual(amde_py_pyproject["project"]["version"], compat_version)
        self.assertEqual(amde.__version__, compat_version)
        self.assertEqual(amde_v7.__version__, compat_version)
        self.assertTrue((REPO_ROOT / "docs" / "releases" / "AMDE_7.1.0_RELEASE_NOTES.md").is_file())

    def test_omega_v3_1_runner_and_provenance_contract(self) -> None:
        v31_dir = REPO_ROOT / "benchmarks" / "OMEGA" / "v3.1"
        runner = v31_dir / "run_omega_v3_1.py"
        if not runner.is_file():
            self.skipTest("M4 OMEGA v3.1 runner not yet landed")

        runner_src = runner.read_text(encoding="utf-8")
        self.assertNotIn("shell=True", runner_src)

        provenance_path = v31_dir / "provenance.json"
        summary_path = v31_dir / "omega_v3_1_summary.json"
        results_csv = v31_dir / "omega_v3_1_results.csv"
        if not (provenance_path.is_file() and summary_path.is_file() and results_csv.is_file()):
            self.skipTest("M4 OMEGA v3.1 run outputs not yet generated")

        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        for key in ("git_sha", "pip_freeze", "dataset_and_split_hashes", "hardware", "reconstructable_command"):
            self.assertIn(key, provenance, f"Missing provenance key: {key}")
        self.assertTrue(bool(provenance["git_sha"]))
        self.assertGreater(len(provenance["pip_freeze"]), 0)
        self.assertGreater(len(provenance["dataset_and_split_hashes"]), 0)

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertIsInstance(summary, dict)

        with results_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertGreater(len(rows), 0)

        required_cols = {"dataset", "exec_status", "budget_ok", "quality_ok", "pass", "amde_fit_s"}
        self.assertTrue(required_cols.issubset(rows[0].keys()), f"Missing CSV cols in {rows[0].keys()}")

        # Verify D13 constant-target row exists and is evaluated honestly (not hardcoded pass without check)
        d13_rows = [r for r in rows if "D13" in r.get("dataset", "")]
        self.assertGreater(len(d13_rows), 0, "D13 constant-target scenario missing from OMEGA v3.1 results")
        for r in d13_rows:
            self.assertIn(r["exec_status"], ("COMPLETED", "TIMEOUT", "FAILED"))
            self.assertIn(r["pass"], ("True", "False"))
            self.assertEqual(r["quality_ok"], "True")
            self.assertEqual(r["amde"], "1.0")


if __name__ == "__main__":
    unittest.main()
