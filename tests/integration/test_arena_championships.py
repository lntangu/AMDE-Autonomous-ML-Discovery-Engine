"""End-to-end integration test executing AutoML, Discovery, Novelty, Verify, Reproduce & Leaderboard."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from amde.arena.artifacts.verifier import verify_run_bundle
from amde.arena.championships.automl import AutoMLChampionshipConfig, run_automl_championship
from amde.arena.championships.discovery import DiscoveryChampionshipConfig, run_discovery_championship
from amde.arena.championships.novelty import (
    NoveltyChampionshipConfig,
    reproduce_candidate_artifact,
    run_novelty_championship,
)
from amde.arena.leaderboard.builder import NO_OFFICIAL_RESULTS_LABEL, build_arena_leaderboard
from amde.arena.protocol import NoveltyClass, RunOfficiality
from amde.arena.reporting.html import render_run_html_report
from amde.arena.reporting.markdown import render_run_markdown_report


class ArenaChampionshipIntegrationTests(unittest.TestCase):
    def test_end_to_end_automl_discovery_novelty_and_leaderboard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "results" / "arena"
            comm = root / "community"
            (root / "official").mkdir(parents=True)
            comm.mkdir(parents=True)
            (root / "reference").mkdir(parents=True)

            res_auto = run_automl_championship(
                AutoMLChampionshipConfig(
                    suite="smoke",
                    seeds=(11,),
                    max_evals=2,
                    time_budget_s=4.0,
                    max_datasets=2,
                    entrants=("random_forest_model", "hist_gbdt_model", "amde_v5_classifier"),
                    output_root=comm,
                    run_id="it_automl",
                    officiality=RunOfficiality.SMOKE_NON_OFFICIAL,
                )
            )
            self.assertTrue(verify_run_bundle(res_auto["bundle_dir"]).passed)

            res_disc = run_discovery_championship(
                DiscoveryChampionshipConfig(
                    suite="smoke",
                    seeds=(11,),
                    search_budget=4,
                    time_budget_s=8.0,
                    entrants=("amde_v6_full", "random_search_discovery"),
                    output_root=comm,
                    run_id="it_discovery",
                    officiality=RunOfficiality.SMOKE_NON_OFFICIAL,
                )
            )
            self.assertTrue(verify_run_bundle(res_disc["bundle_dir"]).passed)
            self.assertGreaterEqual(len(res_disc["emitted_artifacts"]), 1)

            rep = reproduce_candidate_artifact(res_disc["bundle_dir"], suite="smoke", seed=11)
            self.assertTrue(rep["deterministic_parity"])

            res_nov = run_novelty_championship(
                NoveltyChampionshipConfig(
                    suite="smoke",
                    seeds=(11,),
                    output_root=comm,
                    run_id="it_novelty",
                    officiality=RunOfficiality.SMOKE_NON_OFFICIAL,
                )
            )
            self.assertTrue(verify_run_bundle(res_nov["bundle_dir"]).passed)
            for info in res_nov["novelty_assessments"].values():
                self.assertNotEqual(info["novelty_class"], NoveltyClass.INDEPENDENTLY_VALIDATED_NOVEL.value)

            md = render_run_markdown_report(res_nov)
            html_out = render_run_html_report(res_nov)
            self.assertIn("NON-OFFICIAL", md)
            self.assertNotIn("style=", html_out)

            lb = build_arena_leaderboard(championship="all", results_root=root)
            self.assertEqual(lb["verification_audit"]["verified_count"], 3)
            for champ in ("automl", "discovery", "novelty"):
                self.assertEqual(lb["official_championships"][champ]["status"], NO_OFFICIAL_RESULTS_LABEL)
                self.assertEqual(len(lb["unofficial_community_runs"][champ]), 1)


if __name__ == "__main__":
    unittest.main()
