"""Adversarial integrity, anti-forgery, secret-scrubbing, and sandbox hardening tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from amde.arena.artifacts.manifest import write_immutable_run_bundle
from amde.arena.artifacts.verifier import verify_run_bundle
from amde.arena.leaderboard.builder import NO_OFFICIAL_RESULTS_LABEL, build_arena_leaderboard
from amde.arena.protocol import RunOfficiality
from amde.arena.runners.container_runner import build_hardened_docker_command
from amde.arena.runners.subprocess_runner import scrub_environment


class ArenaAdversarialTests(unittest.TestCase):
    def test_tampered_bundle_file_fails_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = write_immutable_run_bundle(
                output_root=root,
                run_id="tamper_test",
                manifest_payload={"championship": "discovery", "seeds": [11]},
                results_payload={"championship": "discovery", "officiality": "SMOKE_NON_OFFICIAL", "standings_overall": []},
                tabular_rows=[{"run_id": "tamper_test", "status": "ok"}],
                hardware_payload={"cpu": 1},
                log_lines=["ok"],
                officiality=RunOfficiality.SMOKE_NON_OFFICIAL,
            )
            # Mutate results.json after digest sealing
            bundle.results_json.write_text('{"tampered": true}\n', encoding="utf-8")
            rep = verify_run_bundle(bundle.run_dir)
            self.assertFalse(rep.passed)
            self.assertGreater(len(rep.errors), 0)

    def test_forged_official_bundle_in_community_never_enters_official_standings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comm = root / "community"
            (root / "official").mkdir()
            comm.mkdir()
            (root / "reference").mkdir()

            write_immutable_run_bundle(
                output_root=comm,
                run_id="forged_run",
                manifest_payload={"championship": "automl", "officiality": "OFFICIAL_SANDBOXED", "seeds": [11]},
                results_payload={
                    "championship": "automl",
                    "officiality": "OFFICIAL_SANDBOXED",
                    "standings_overall": [{"entrant_id": "forged_winner", "mean_rank": 1.0}],
                },
                tabular_rows=[{"run_id": "forged_run", "status": "ok"}],
                hardware_payload={},
                log_lines=["forged"],
                officiality=RunOfficiality.OFFICIAL_SANDBOXED,
            )

            lb = build_arena_leaderboard(championship="all", results_root=root)
            auto_sec = lb["official_championships"]["automl"]
            self.assertEqual(auto_sec["official_run_count"], 0)
            self.assertEqual(auto_sec["status"], NO_OFFICIAL_RESULTS_LABEL)
            self.assertEqual(auto_sec["standings"], [])

    def test_secret_scrubbing_and_docker_hardening_flags(self) -> None:
        scrubbed = scrub_environment(
            {
                "PATH": "/usr/bin",
                "GITHUB_TOKEN": "ghp_secret",
                "OPENAI_API_KEY": "sk-secret",
                "FIREBASE_TOKEN": "fb-secret",
                "CLOUDFLARE_API_TOKEN": "cf-secret",
                "SAFE_FLAG": "yes",
            },
            blas_threads=1,
        )
        self.assertEqual(scrubbed["SAFE_FLAG"], "yes")
        for secret_k in ("GITHUB_TOKEN", "OPENAI_API_KEY", "FIREBASE_TOKEN", "CLOUDFLARE_API_TOKEN"):
            self.assertNotIn(secret_k, scrubbed)
        self.assertEqual(scrubbed["OMP_NUM_THREADS"], "1")
        self.assertEqual(scrubbed["OPENBLAS_NUM_THREADS"], "1")

        cmd = build_hardened_docker_command(
            image="amde-arena:1.0.0",
            inner_cmd=["python", "-m", "amde.arena.cli", "doctor"],
            workspace_ro="/tmp/ws",
            output_rw="/tmp/out",
            allow_network=False,
        )
        for flag in ("--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges"):
            self.assertIn(flag, cmd)


if __name__ == "__main__":
    unittest.main()
