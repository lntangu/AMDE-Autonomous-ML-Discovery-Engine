"""Regression tests for web/ data integrity, Pareto frontier extraction, and Arena display sync."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


def _load_export_demo_module():
    spec = importlib.util.spec_from_file_location(
        "export_demo_runs", ROOT / "scripts" / "v6" / "export_demo_runs.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reject_constants(token: str) -> None:
    raise ValueError(f"Invalid non-RFC8259 token: {token}")


class WebDataIntegrityTests(unittest.TestCase):
    """Validates demo_runs Pareto extraction, arena_display sync, and official README state."""

    def test_extract_pareto_handles_pareto_archive_dict_format(self) -> None:
        mod = _load_export_demo_module()
        fake_cand = SimpleNamespace(
            genome={"model": {"family": "xgboost"}},
            canonical_hash="abc123def4567890",
        )
        rows = mod.extract_pareto_frontier_preview(
            [
                {
                    "candidate": fake_cand,
                    "candidate_hash": "abc123def4567890",
                    "loss": -0.9688,
                    "latency": 2.41,
                    "memory": 312.5,
                    "objectives": (-0.9688, 2.41, 312.5),
                }
            ]
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["family"], "xgboost")
        self.assertAlmostEqual(rows[0]["val_score"], 0.9688, places=4)
        self.assertAlmostEqual(rows[0]["latency_ms"], 2.41, places=3)
        self.assertAlmostEqual(rows[0]["memory_mb"], 312.5, places=2)
        self.assertEqual(rows[0]["candidate_hash"], "abc123def456")

    def test_rejects_unknown_and_zero_placeholder_pareto_entries(self) -> None:
        mod = _load_export_demo_module()
        # Verify extractor filters out unknown/zero entries
        filtered = mod.extract_pareto_frontier_preview(
            [
                {
                    "candidate": SimpleNamespace(genome={"model": {"family": "unknown"}}),
                    "loss": 0.0,
                    "latency": 0.0,
                    "memory": 0.0,
                }
            ]
        )
        self.assertEqual(filtered, [])

        bad_cases = [
            [{"family": "unknown", "val_score": -0.0, "latency_ms": 0.0, "memory_mb": 0.0}],
            [{"family": "xgboost", "val_score": 0.95, "latency_ms": 0.0, "memory_mb": 300.0}],
            [{"family": "xgboost", "val_score": 0.95, "latency_ms": 1.2, "memory_mb": 0.0}],
            [{"family": "", "val_score": 0.95, "latency_ms": 1.2, "memory_mb": 300.0}],
            [{"family": "lgbm", "val_score": math.nan, "latency_ms": 1.2, "memory_mb": 300.0}],
        ]
        for bad in bad_cases:
            with self.assertRaises(ValueError):
                mod.validate_pareto_frontier_preview(bad)

    def test_checked_in_demo_runs_json_has_valid_pareto_and_no_path_leaks(self) -> None:
        mod = _load_export_demo_module()
        path = ROOT / "web" / "data" / "demo_runs.json"
        raw_text = path.read_text(encoding="utf-8")
        self.assertNotIn("/mnt/", raw_text)
        self.assertNotIn("/home/", raw_text)
        data = json.loads(raw_text, parse_constant=_reject_constants)
        self.assertEqual(data["version"], "7.1.0")
        self.assertEqual(
            data["execution_disclosure"],
            "PRECOMPUTED_REAL_AMDE_EXECUTION_ZERO_SERVER_PYTHON",
        )
        for key in ("tabular_quickstart_run", "tabular_regression_quickstart_run"):
            self.assertIn(key, data)
            t_run = data[key]
            self.assertTrue(t_run["provenance"]["ledger_verified"])
            self.assertGreaterEqual(len(t_run["trials_preview"]), 1)
            pareto = t_run["pareto_frontier_preview"]
            self.assertGreaterEqual(len(pareto), 1)
            mod.validate_pareto_frontier_preview(pareto)

    def test_checked_in_v7_1_confirmatory_matches_source_hash(self) -> None:
        disp_path = ROOT / "web" / "data" / "v7_1_confirmatory.json"
        src_path = ROOT / "reports" / "v7" / "omega_confirmatory_v2_frozen_lr.json"
        self.assertTrue(disp_path.is_file(), "web/data/v7_1_confirmatory.json missing")
        self.assertLess(disp_path.stat().st_size, 50_000)
        disp = json.loads(disp_path.read_text(encoding="utf-8"), parse_constant=_reject_constants)
        self.assertEqual(disp["schema"], "amde-v7-1-confirmatory-display-v1")
        self.assertEqual(disp["version"], "7.1.0")
        self.assertFalse(disp["cuda_used"])
        self.assertEqual(len(disp["human_baselines"]), 9)
        for row in disp["human_baselines"]:
            self.assertEqual(row["frozen_lr"], row["val_best_lr"])
            self.assertEqual(row["frozen_lr"], row["confirmatory_best_lr"])
        expected_sha = hashlib.sha256(src_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        self.assertEqual(disp["source_provenance"]["source_sha256"], expected_sha)

    def test_checked_in_arena_display_compact_and_matches_source_hashes(self) -> None:
        disp_path = ROOT / "web" / "data" / "arena_display.json"
        lb_path = ROOT / "web" / "data" / "arena_leaderboard.json"
        self.assertTrue(disp_path.is_file(), "web/data/arena_display.json missing")
        self.assertLess(disp_path.stat().st_size, 150_000, "arena_display.json must stay compact (<150 KB)")

        disp = json.loads(disp_path.read_text(encoding="utf-8"), parse_constant=_reject_constants)
        self.assertEqual(disp["schema"], "amde-arena-display-v1")
        self.assertEqual(disp["version"], "6.0.0")

        expected_lb_sha = hashlib.sha256(lb_path.read_bytes()).hexdigest()
        self.assertEqual(disp["source_provenance"]["arena_leaderboard_sha256"], expected_lb_sha)
        self.assertEqual(len(disp["source_provenance"]["official_bundles"]), 9)

        auto = disp["official_championships"]["automl"]
        self.assertTrue(auto["category_separated"])
        iid_cats = set(auto["v2_runs"][0]["by_track_scope"]["iid"]["by_category"].keys())
        self.assertEqual(iid_cats, {"complete_automl_system", "model_only"})

        nov = disp["official_championships"]["novelty"]
        self.assertEqual(nov["latest_run_id"], "official_novelty_qual_v2_1")
        self.assertEqual(nov["v2_runs"][0]["run_id"], "official_novelty_qual_v2_1")
        ev = nov["v2_runs"][0]["replication_evidence_summary"]
        self.assertEqual(ev["independent_runner_verified_count"], 0)
        self.assertEqual(ev["independent_replication_verified_count"], 0)

    def test_official_arena_readme_reconciled_with_bundles(self) -> None:
        readme = (ROOT / "results" / "arena" / "official" / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("NO OFFICIAL CHAMPIONSHIP RESULTS YET", readme)
        expected_bundles = [
            "official_automl_qual_v1",
            "official_automl_qual_v2",
            "official_discovery_sample_qual_v1",
            "official_discovery_sample_qual_v2",
            "official_discovery_compute_qual_v1",
            "official_discovery_compute_qual_v2",
            "official_novelty_qual_v1",
            "official_novelty_qual_v2",
            "official_novelty_qual_v2_1",
        ]
        for b in expected_bundles:
            self.assertIn(b, readme)


if __name__ == "__main__":
    unittest.main()
