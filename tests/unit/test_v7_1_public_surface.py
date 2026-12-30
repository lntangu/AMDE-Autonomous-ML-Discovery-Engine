"""Unit tests for durable V7.1 public release-surface consistency verification."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]


def _load_verifier():
    path = ROOT / "scripts" / "release" / "verify_v7_1_public_surface.py"
    spec = importlib.util.spec_from_file_location("verify_v7_1_public_surface", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class V71PublicSurfaceVerificationTests(unittest.TestCase):
    """Ensure active docs, package metadata, workflows, and web/ stay at V7.1.1."""

    def test_public_release_surface_passes_on_repository(self) -> None:
        mod = _load_verifier()
        summary = mod.run_all_checks(ROOT)
        self.assertGreaterEqual(len(summary["metadata"]), 9)
        self.assertGreaterEqual(len(summary["documentation"]), 10)
        self.assertEqual(len(summary["notebooks"]), 3)
        self.assertGreaterEqual(len(summary["web"]), 7)
        self.assertEqual(len(summary["workflows"]), 2)

    def test_historical_allowlist_preserves_v6_and_alpha_artifacts(self) -> None:
        mod = _load_verifier()
        self.assertIn("docs/V7_ALPHA_COMPARISON.md", mod.HISTORICAL_ALLOWLIST)
        self.assertIn("reports/v7/omega_confirmatory_v1.json", mod.HISTORICAL_ALLOWLIST)
        self.assertIn("results/arena/official/", mod.HISTORICAL_ALLOWLIST)
        self.assertTrue((ROOT / "docs" / "releases" / "AMDE_7.1.0_RELEASE_NOTES.md").is_file())
        self.assertTrue(
            any("AMDE_7.1.0" in item for item in mod.HISTORICAL_ALLOWLIST),
            "Historical allowlist must preserve AMDE_7.1.0_RELEASE_NOTES.md",
        )

    def test_python310_zero_dependency_toml_fallback_parser(self) -> None:
        mod = _load_verifier()
        with mock.patch.object(mod, "tomllib", None):
            checked = mod.verify_version_metadata(ROOT)
            self.assertIn("pyproject.toml", checked)
            self.assertIn("rust/crates/amde_py/pyproject.toml", checked)
            root_parsed = mod._load_toml_basic((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
            expected_root_ver = "8.0.2.dev0" if (ROOT / "manifests" / "v8.0.0" / "SHA256SUMS_V8.txt").is_file() else "7.1.1"
            self.assertEqual(root_parsed["project"]["version"], expected_root_ver)
            self.assertIn("Development Status :: 5 - Production/Stable", root_parsed["project"]["classifiers"])
            self.assertEqual(
                root_parsed["project"]["urls"]["Homepage"],
                "https://amde-autonomous-ml-discovery-engine.pages.dev/",
            )


if __name__ == "__main__":
    unittest.main()
