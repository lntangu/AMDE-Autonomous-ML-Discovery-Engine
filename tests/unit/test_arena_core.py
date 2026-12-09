"""Core protocol, registry, config, schema, and V6 operator metadata regression tests."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

from amde.arena import (
    ARENA_PROTOCOL_VERSION,
    CHAMPIONSHIP_SPECS,
    ArenaRunConfig,
    BudgetProtocol,
    ChampionshipType,
    DiscoveryCategory,
    EntrantCategory,
    EntrantRegistry,
    EntrantStatus,
    HardwareTrack,
    NoveltyClass,
    RunOfficiality,
    TrackScope,
)
from amde.arena.artifacts.schema import validate_submission_file, validate_submission_mapping
from amde.v6.ir import REDUCTION_BINARY_OPS


ROOT = Path(__file__).resolve().parents[2]


class ArenaCoreTests(unittest.TestCase):
    def test_v6_cli_info_includes_reduction_binary_mean_dot(self) -> None:
        self.assertIn("mean_dot", REDUCTION_BINARY_OPS)
        proc = subprocess.run(
            [sys.executable, "-m", "amde.v6.cli", "info", "--json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        )
        payload = json.loads(proc.stdout)
        algir_ops = payload["algir_ops"]
        self.assertIn("reduction_binary", algir_ops)
        self.assertIn("mean_dot", algir_ops["reduction_binary"])

    def test_protocol_enums_and_championship_specs(self) -> None:
        self.assertEqual(ARENA_PROTOCOL_VERSION, "1.0.0")
        self.assertEqual(set(CHAMPIONSHIP_SPECS.keys()), set(ChampionshipType))
        self.assertEqual(BudgetProtocol.EVALUATION_BUDGET.value, "evaluation_budget")
        self.assertEqual(EntrantCategory.MODEL_ONLY.value, "model_only")
        self.assertEqual(DiscoveryCategory.MODEL_FREE.value, "model_free_non_llm")
        self.assertEqual(NoveltyClass.INDEPENDENTLY_VALIDATED_NOVEL.value, "INDEPENDENTLY_VALIDATED_NOVEL")
        self.assertEqual(TrackScope.BEYOND_IID.value, "beyond_iid")
        self.assertEqual(HardwareTrack.CPU_ONLY.value, "cpu_only")
        self.assertEqual(RunOfficiality.OFFICIAL_SANDBOXED.value, "OFFICIAL_SANDBOXED")

    def test_entrant_registry_live_probe_and_duplicate_guard(self) -> None:
        reg = EntrantRegistry()
        listed = reg.list_entrants()
        self.assertGreaterEqual(len(listed), 25)
        ids = {row["entrant_id"]: row for row in listed}
        self.assertEqual(ids["amde_v5_classifier"]["status"], EntrantStatus.VERIFIED_LOCAL.value)
        self.assertEqual(ids["amde_v6_full"]["status"], EntrantStatus.VERIFIED_LOCAL.value)
        for sk_id in ("random_forest_model", "extra_trees_model", "hist_gbdt_model", "mlp_sklearn_model"):
            self.assertEqual(ids[sk_id]["status"], EntrantStatus.VERIFIED_LOCAL.value, sk_id)
        self.assertEqual(ids["alphaevolve_ref"]["status"], EntrantStatus.PAPER_REFERENCE_ONLY.value)
        with self.assertRaises(ValueError):
            reg.register(reg.get("amde_v5_classifier"))

    def test_submission_validation_examples_and_malformed_rejection(self) -> None:
        for rel in (
            "submissions/examples/amde_v5_example.yaml",
            "submissions/examples/amde_v6_discovery_example.yaml",
            "submissions/examples/novelty_candidate_example.json",
            "submissions/templates/automl_submission_template.yaml",
            "submissions/templates/discovery_submission_template.yaml",
            "submissions/templates/novelty_artifact_template.json",
        ):
            res = validate_submission_file(ROOT / rel)
            self.assertTrue(res.valid, f"Expected valid submission for {rel}, got errors={res.errors}")

        bad = validate_submission_mapping({"entrant_id": "INVALID UPPERCASE"})
        self.assertFalse(bad.valid)
        self.assertGreater(len(bad.errors), 0)

    def test_run_config_from_mapping(self) -> None:
        cfg = ArenaRunConfig.from_mapping(
            {
                "championship": "automl",
                "suite": "smoke",
                "seeds": [11, 23],
                "budget_protocol": "evaluation_budget",
            }
        )
        self.assertEqual(cfg.championship, ChampionshipType.AUTOML)
        self.assertEqual(cfg.seeds, (11, 23))


if __name__ == "__main__":
    unittest.main()
