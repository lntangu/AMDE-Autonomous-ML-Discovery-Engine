"""End-to-end integration test executing AutoML, Discovery, Novelty, Verify, Reproduce & Leaderboard."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from amde.arena.artifacts.verifier import verify_run_bundle
from amde.arena.championships.automl import AutoMLChampionshipConfig, merge_automl_shards, run_automl_championship
from amde.arena.championships.discovery import DiscoveryChampionshipConfig, run_discovery_championship
from amde.arena.championships.novelty import (
    NoveltyChampionshipConfig,
    reproduce_candidate_artifact,
    run_novelty_championship,
)
from amde.arena.leaderboard.builder import NO_OFFICIAL_RESULTS_LABEL, build_arena_leaderboard
from amde.arena.protocol import BudgetProtocol, NoveltyClass, RunOfficiality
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
            self.assertIn("verdict", res_auto)
            self.assertIn("failure_summary", res_auto)

            shard_a = run_automl_championship(
                AutoMLChampionshipConfig(
                    suite="smoke",
                    seed_shard=11,
                    max_evals=1,
                    time_budget_s=2.0,
                    max_datasets=2,
                    entrants=("random_forest_model", "hist_gbdt_model"),
                    output_root=comm / "shards",
                    run_id="shard_11",
                    officiality=RunOfficiality.SMOKE_NON_OFFICIAL,
                )
            )
            shard_b = run_automl_championship(
                AutoMLChampionshipConfig(
                    suite="smoke",
                    seed_shard=23,
                    max_evals=1,
                    time_budget_s=2.0,
                    max_datasets=2,
                    entrants=("random_forest_model", "hist_gbdt_model"),
                    output_root=comm / "shards",
                    run_id="shard_23",
                    officiality=RunOfficiality.SMOKE_NON_OFFICIAL,
                )
            )
            merged = merge_automl_shards(
                [Path(shard_a["bundle_dir"]), Path(shard_b["bundle_dir"])],
                output_root=comm,
                run_id="it_automl_merged",
                officiality=RunOfficiality.SMOKE_NON_OFFICIAL,
            )
            self.assertTrue(verify_run_bundle(merged["bundle_dir"]).passed)
            self.assertEqual(merged["seeds"], [11, 23])

            res_disc = run_discovery_championship(
                DiscoveryChampionshipConfig(
                    suite="smoke",
                    budget_protocol=BudgetProtocol.COMPUTE_EFFICIENCY,
                    seeds=(11,),
                    search_budget=2,
                    time_budget_s=1.0,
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
                    from_discovery_bundle=Path(res_disc["bundle_dir"]),
                    seeds=(11,),
                    output_root=comm,
                    run_id="it_novelty",
                    officiality=RunOfficiality.SMOKE_NON_OFFICIAL,
                )
            )
            self.assertTrue(verify_run_bundle(res_nov["bundle_dir"]).passed)
            self.assertGreaterEqual(len(res_nov["novelty_assessments"]), 1)
            for info in res_nov["novelty_assessments"].values():
                self.assertNotEqual(info["novelty_class"], NoveltyClass.INDEPENDENTLY_VALIDATED_NOVEL.value)
                self.assertIn("four_view_screening", info)
                self.assertIn("unseen_shifted_mean_score", info)

            md = render_run_markdown_report(res_nov)
            html_out = render_run_html_report(res_nov)
            self.assertIn("NON-OFFICIAL", md)
            self.assertNotIn("style=", html_out)

            lb = build_arena_leaderboard(championship="all", results_root=root)
            self.assertEqual(lb["verification_audit"]["verified_count"], 4)
            for champ in ("automl", "discovery", "novelty"):
                self.assertEqual(lb["official_championships"][champ]["status"], NO_OFFICIAL_RESULTS_LABEL)
                expected_cnt = 2 if champ == "automl" else 1
                self.assertEqual(len(lb["unofficial_community_runs"][champ]), expected_cnt)

    def test_v2_forensic_repairs_category_separation_gp_evolution_and_v1_v2_leaderboard(self) -> None:
        from amde.arena.artifacts.manifest import write_immutable_run_bundle
        from amde.arena.protocol import EntrantCategory

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "results" / "arena"
            comm = root / "community"
            off = root / "official"
            off.mkdir(parents=True)
            comm.mkdir(parents=True)
            (root / "reference").mkdir(parents=True)

            # 1. AutoML category separation (complete_automl_system vs model_only never merged)
            res_auto = run_automl_championship(
                AutoMLChampionshipConfig(
                    suite="smoke",
                    budget_protocol=BudgetProtocol.COMPUTE_BUDGET,
                    seeds=(11,),
                    max_evals=3,
                    time_budget_s=4.0,
                    max_datasets=4,
                    entrants=("amde_v5_classifier", "random_forest_model"),
                    output_root=comm,
                    run_id="it_auto_sep",
                    officiality=RunOfficiality.SMOKE_NON_OFFICIAL,
                )
            )
            self.assertTrue(res_auto["category_separated"])
            self.assertTrue(res_auto["cross_category_ranking_prohibited"])
            v_cats = res_auto["verdicts_by_category"]
            self.assertIn(EntrantCategory.AUTOML_SYSTEM.value, v_cats)
            self.assertIn(EntrantCategory.MODEL_ONLY.value, v_cats)
            # Only 1 dataset per scope in smoke -> Beyond-IID must be INCOMPLETE (< 3 units)
            self.assertEqual(
                v_cats[EntrantCategory.AUTOML_SYSTEM.value]["beyond_iid"]["verdict"],
                "INCOMPLETE",
            )

            # 2. Discovery sample efficiency: GP generations/mutation/crossover & RegEvo eviction & independent units
            res_disc = run_discovery_championship(
                DiscoveryChampionshipConfig(
                    suite="smoke",
                    budget_protocol=BudgetProtocol.SAMPLE_EFFICIENCY,
                    seeds=(11, 23),
                    search_budget=16,
                    time_budget_s=20.0,
                    entrants=(
                        "amde_v6_full",
                        "standard_gp_discovery",
                        "regularized_evolution_discovery",
                        "random_search_discovery",
                    ),
                    output_root=comm,
                    run_id="it_disc_v2",
                    officiality=RunOfficiality.SMOKE_NON_OFFICIAL,
                )
            )
            self.assertTrue(verify_run_bundle(res_disc["bundle_dir"]).passed)
            self.assertEqual(res_disc["independent_unit_type"], "ood_task")
            self.assertEqual(res_disc["n_independent_units"], 4)
            self.assertEqual(res_disc["total_task_seed_observations"], 8)
            telem = res_disc["search_telemetry_summary"]
            self.assertGreaterEqual(telem["standard_gp_discovery"]["mean_evolutionary_generations"], 1)
            self.assertGreaterEqual(
                telem["standard_gp_discovery"]["total_mutation_count"]
                + telem["standard_gp_discovery"]["total_crossover_count"],
                2,
            )
            self.assertGreaterEqual(telem["regularized_evolution_discovery"]["total_aging_eviction_count"], 2)
            self.assertEqual(telem["random_search_discovery"]["total_mutation_count"], 0)
            self.assertEqual(telem["random_search_discovery"]["total_crossover_count"], 0)

            # Invalid budget rejection for GP/RegEvo under sample_efficiency < 6
            res_invalid = run_discovery_championship(
                DiscoveryChampionshipConfig(
                    suite="smoke",
                    budget_protocol=BudgetProtocol.SAMPLE_EFFICIENCY,
                    seeds=(11,),
                    search_budget=4,
                    time_budget_s=10.0,
                    entrants=("standard_gp_discovery", "regularized_evolution_discovery", "random_search_discovery"),
                    output_root=comm,
                    run_id="it_disc_invalid_budget",
                    officiality=RunOfficiality.SMOKE_NON_OFFICIAL,
                )
            )
            by_eid = {r["entrant_id"]: r for r in res_invalid["records"]}
            self.assertEqual(by_eid["standard_gp_discovery"]["status"], "invalid_budget")
            self.assertEqual(by_eid["regularized_evolution_discovery"]["status"], "invalid_budget")
            self.assertEqual(by_eid["random_search_discovery"]["status"], "ok")

            # 3. Novelty V2.1 multi-seed fresh referee + independent subprocess verification (strict replication semantics)
            res_nov = run_novelty_championship(
                NoveltyChampionshipConfig(
                    suite="smoke",
                    from_discovery_bundle=Path(res_disc["bundle_dir"]),
                    seeds=(11, 23),
                    verify_subprocess_repro=True,
                    output_root=comm,
                    run_id="it_nov_v2",
                    officiality=RunOfficiality.SMOKE_NON_OFFICIAL,
                )
            )
            self.assertTrue(verify_run_bundle(res_nov["bundle_dir"]).passed)
            self.assertEqual(res_nov["ood_suite_id"], "fresh_referee_ood_v2")
            self.assertGreaterEqual(len(res_nov["novelty_assessments"]), 4)
            rep_sum = res_nov["replication_evidence_summary"]
            self.assertLessEqual(rep_sum["subprocess_reproduction_attempted_count"], 3)
            self.assertLessEqual(rep_sum["independent_process_reproduced_count"], 3)
            self.assertEqual(rep_sum["independent_runner_verified_count"], 0)
            self.assertEqual(rep_sum["independent_replication_verified_count"], 0)
            self.assertEqual(rep_sum["independently_validated_novel_count"], 0)
            for info in res_nov["novelty_assessments"].values():
                self.assertIn("fresh_referee_ood_mean", info)
                self.assertIn("reused_discovery_sealed_ood_mean", info)
                self.assertFalse(info["independent_runner_verified"])
                self.assertFalse(info["independent_replication_verified"])
                self.assertFalse(info["replication_statuses"]["INDEPENDENT_RUNNER_REPRODUCED"])
                self.assertFalse(info["replication_statuses"]["INDEPENDENTLY_VALIDATED_NOVEL"])
                if not info["subprocess_reproduction_attempted"]:
                    self.assertFalse(info["independent_process_reproduced"])
                    self.assertFalse(info["replication_statuses"]["INDEPENDENT_PROCESS_REPRODUCED"])

            # Without verify_subprocess_repro=True, subprocess evidence must stay False for all candidates
            res_nov_no_sub = run_novelty_championship(
                NoveltyChampionshipConfig(
                    suite="smoke",
                    from_discovery_bundle=Path(res_disc["bundle_dir"]),
                    seeds=(11, 23),
                    verify_subprocess_repro=False,
                    output_root=comm,
                    run_id="it_nov_no_sub",
                    officiality=RunOfficiality.SMOKE_NON_OFFICIAL,
                )
            )
            self.assertEqual(res_nov_no_sub["replication_evidence_summary"]["subprocess_reproduction_attempted_count"], 0)
            self.assertEqual(res_nov_no_sub["replication_evidence_summary"]["independent_process_reproduced_count"], 0)
            self.assertEqual(res_nov_no_sub["replication_evidence_summary"]["independent_replication_verified_count"], 0)

            # 4. V1 vs V2 official bundle side-by-side in leaderboard builder
            write_immutable_run_bundle(
                output_root=off,
                run_id="official_discovery_sample_qual_v1",
                manifest_payload={"championship": "discovery", "suite": "smoke", "seeds": [11]},
                results_payload={
                    "championship": "discovery",
                    "run_id": "official_discovery_sample_qual_v1",
                    "officiality": "OFFICIAL_SANDBOXED",
                    "seeds": [11],
                    "finished_utc": "2026-12-08T01:00:00Z",
                    "verdict": {"verdict": "INCONCLUSIVE", "reason": "v1"},
                    "standings_overall": [{"entrant_id": "amde_v6_full", "mean_rank": 1.0}],
                },
                tabular_rows=[{"run_id": "official_discovery_sample_qual_v1", "status": "ok"}],
                hardware_payload={},
                log_lines=["v1"],
                officiality=RunOfficiality.OFFICIAL_SANDBOXED,
            )
            write_immutable_run_bundle(
                output_root=off,
                run_id="official_discovery_sample_qual_v2",
                manifest_payload={"championship": "discovery", "suite": "smoke", "seeds": [11, 23]},
                results_payload={
                    "championship": "discovery",
                    "run_id": "official_discovery_sample_qual_v2",
                    "officiality": "OFFICIAL_SANDBOXED",
                    "seeds": [11, 23],
                    "finished_utc": "2026-12-08T02:00:00Z",
                    "verdict": {"verdict": "VERIFIED_WINNER", "reason": "v2"},
                    "standings_overall": [{"entrant_id": "amde_v6_full", "mean_rank": 1.0}],
                },
                tabular_rows=[{"run_id": "official_discovery_sample_qual_v2", "status": "ok"}],
                hardware_payload={},
                log_lines=["v2"],
                officiality=RunOfficiality.OFFICIAL_SANDBOXED,
            )
            lb = build_arena_leaderboard(championship="all", results_root=root)
            d_sec = lb["official_championships"]["discovery"]
            self.assertEqual(d_sec["status"], "OFFICIAL_SANDBOXED_VERIFIED")
            self.assertEqual(len(d_sec["v2_runs"]), 1)
            self.assertEqual(len(d_sec["v1_historical_runs"]), 1)
            self.assertEqual(d_sec["v2_runs"][0]["run_id"], "official_discovery_sample_qual_v2")
            self.assertEqual(d_sec["v1_historical_runs"][0]["run_id"], "official_discovery_sample_qual_v1")


if __name__ == "__main__":
    unittest.main()
