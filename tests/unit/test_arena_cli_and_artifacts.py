"""Artifact serialization (RFC 8259), immutability, verification, and CLI contract tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from amde.arena.artifacts.hashing import safe_json_dumps, safe_json_loads
from amde.arena.artifacts.manifest import ImmutabilityViolationError, write_immutable_run_bundle
from amde.arena.artifacts.verifier import verify_run_bundle
from amde.arena.cli import main as arena_cli_main
from amde.arena.leaderboard.builder import NO_OFFICIAL_RESULTS_LABEL, build_arena_leaderboard
from amde.arena.protocol import RunOfficiality


class ArenaCliAndArtifactTests(unittest.TestCase):
    def test_strict_rfc8259_rejects_bare_nan_and_sanitizes_floats(self) -> None:
        with self.assertRaises(ValueError):
            safe_json_dumps_bad = '{"x": NaN}'
            safe_json_loads(safe_json_dumps_bad)

        encoded = safe_json_dumps({"nan_v": float("nan"), "inf_v": float("inf"), "ok": 1.25})
        parsed = safe_json_loads(encoded)
        self.assertEqual(parsed["nan_v"], "NaN")
        self.assertEqual(parsed["inf_v"], "Infinity")
        self.assertEqual(parsed["ok"], 1.25)

    def test_immutable_bundle_write_verify_and_overwrite_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = write_immutable_run_bundle(
                output_root=root,
                run_id="run_test_1",
                manifest_payload={"championship": "automl", "suite": "smoke", "seeds": [11]},
                results_payload={"championship": "automl", "officiality": "SMOKE_NON_OFFICIAL", "standings_overall": []},
                tabular_rows=[{"run_id": "run_test_1", "status": "ok"}],
                hardware_payload={"python_version": "3.14"},
                log_lines=["start", "done"],
                officiality=RunOfficiality.SMOKE_NON_OFFICIAL,
            )
            rep = verify_run_bundle(bundle.run_dir)
            self.assertTrue(rep.passed, f"Expected clean verification, got errors={rep.errors}")

            with self.assertRaises(ImmutabilityViolationError):
                write_immutable_run_bundle(
                    output_root=root,
                    run_id="run_test_1",
                    manifest_payload={"championship": "automl"},
                    results_payload={"championship": "automl"},
                    tabular_rows=[],
                    hardware_payload={},
                    log_lines=[],
                    officiality=RunOfficiality.SMOKE_NON_OFFICIAL,
                )

    def test_cli_readonly_commands_and_empty_leaderboard_official_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "official").mkdir()
            (root / "community").mkdir()
            (root / "reference").mkdir()
            lb = build_arena_leaderboard(championship="all", results_root=root)
            for cval, sec in lb["official_championships"].items():
                self.assertEqual(sec["official_run_count"], 0, cval)
                self.assertEqual(sec["status"], NO_OFFICIAL_RESULTS_LABEL, cval)

        rc_doc = arena_cli_main(["doctor", "--json"])
        self.assertEqual(rc_doc, 0)
        rc_ch = arena_cli_main(["championships", "list", "--json"])
        self.assertEqual(rc_ch, 0)

    def test_calibrate_planner_thresholds_runs_cleanly(self) -> None:
        from amde.arena.runners.calibration import calibrate_planner_thresholds

        res = calibrate_planner_thresholds(dims=(16,), steps_per_trial=3, trials=1)
        self.assertEqual(res["optimizer"], "adam")
        self.assertIn(16, res["recommended_by_dim_local"])


if __name__ == "__main__":
    unittest.main()
