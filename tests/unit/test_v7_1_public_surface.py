"""Unit tests for durable V7.1 public release-surface consistency verification."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]


def _load_verifier():
    path = ROOT / "scripts" / "release" / "verify_v7_1_public_surface.py"
    spec = importlib.util.spec_from_file_location("verify_v7_1_public_surface", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class V71PublicSurfaceVerificationTests(unittest.TestCase):
    """Ensure active docs, package metadata, workflows, and web/ stay at V7.1.0."""

    def test_public_release_surface_passes_on_repository(self) -> None:
        mod = _load_verifier()
        summary = mod.run_all_checks(ROOT)
        self.assertGreaterEqual(len(summary["metadata"]), 9)
        self.assertGreaterEqual(len(summary["documentation"]), 10)
        self.assertGreaterEqual(len(summary["web"]), 7)
        self.assertEqual(len(summary["workflows"]), 2)

    def test_historical_allowlist_preserves_v6_and_alpha_artifacts(self) -> None:
        mod = _load_verifier()
        self.assertIn("docs/V7_ALPHA_COMPARISON.md", mod.HISTORICAL_ALLOWLIST)
        self.assertIn("reports/v7/omega_confirmatory_v1.json", mod.HISTORICAL_ALLOWLIST)
        self.assertIn("results/arena/official/", mod.HISTORICAL_ALLOWLIST)


if __name__ == "__main__":
    unittest.main()
