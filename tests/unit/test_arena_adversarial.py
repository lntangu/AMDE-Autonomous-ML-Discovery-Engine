"""Adversarial integrity, anti-forgery, secret-scrubbing, and sandbox hardening tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from amde.arena.adapters.automl.builtin import AMDEv5ClassifierAdapter
from amde.arena.artifacts.manifest import write_immutable_run_bundle
from amde.arena.artifacts.verifier import verify_run_bundle
from amde.arena.datasets.provenance import build_dataset_provenance
from amde.arena.datasets.registry import ArenaDataset
from amde.arena.datasets.staging import StagedTaskSpec, load_staged_datasets, stage_qualification_datasets
from amde.arena.leaderboard.builder import NO_OFFICIAL_RESULTS_LABEL, build_arena_leaderboard
from amde.arena.protocol import RunOfficiality, TrackScope
from amde.arena.runners.container_runner import build_hardened_docker_command, run_container_security_self_test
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
        for flag in (
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user",
            "10001:10001",
            "HOME=/tmp/amde_home",
        ):
            self.assertIn(flag, cmd)

    def test_container_security_self_test_structure(self) -> None:
        sec = run_container_security_self_test()
        self.assertIn("all_passed", sec)
        for key in (
            "non_root_user",
            "read_only_rootfs",
            "capabilities_dropped",
            "no_new_privs",
            "network_disabled",
        ):
            self.assertIn(key, sec["checks"])

    def test_amde_v5_adapter_fits_only_x_train_without_val_concat(self) -> None:
        rng = np.random.RandomState(42)
        X_tr = rng.randn(40, 6)
        y_tr = rng.randint(0, 2, size=40)
        X_va = rng.randn(15, 6)
        y_va = rng.randint(0, 2, size=15)
        X_te = rng.randn(15, 6)
        seen_shapes: list[tuple[int, int]] = []

        class _MockClf:
            def __init__(self, **kwargs):
                pass

            def fit(self, X, y):
                seen_shapes.append(X.shape)
                return self

            def predict(self, X):
                return np.zeros(len(X), dtype=np.int64)

            def predict_proba(self, X):
                return np.full((len(X), 2), 0.5)

            def close(self):
                pass

        with patch("amde.wrapper.AMDEClassifier", _MockClf):
            res = AMDEv5ClassifierAdapter().run_task(
                X_train=X_tr,
                y_train=y_tr,
                X_val=X_va,
                y_val=y_va,
                X_test=X_te,
                task_type="binary",
                seed=11,
                time_budget_s=2.0,
                max_evals=2,
                max_workers=1,
            )
        self.assertEqual(res.status, "ok")
        self.assertEqual(seen_shapes, [(40, 6)])

    def test_dataset_staging_and_sha256_tamper_detection(self) -> None:
        rng = np.random.RandomState(7)
        X = rng.randn(60, 5)
        y = (X[:, 0] > 0).astype(np.int64)
        fake_ds = ArenaDataset(
            dataset_id="openml_task_31",
            task_type="binary",
            track_scope=TrackScope.IID,
            split_kind="iid",
            X=X,
            y=y,
            provenance=build_dataset_provenance(
                dataset_id="openml_task_31",
                source="https://www.openml.org/t/31",
                task_type="binary",
                track_scope=TrackScope.IID.value,
                license_spdx="Public",
                X=X,
                y=y,
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            stage_dir = Path(tmp) / "staged"
            with patch("amde.arena.datasets.staging.load_openml_task_dataset", return_value=fake_ds):
                stage_qualification_datasets(
                    stage_dir,
                    specs=(StagedTaskSpec(31, TrackScope.IID, "iid", None, "test"),),
                )
            loaded = load_staged_datasets(stage_dir)
            self.assertEqual(len(loaded), 1)
            self.assertTrue(np.array_equal(loaded[0].X, X))

            # Corrupt staged archive and confirm SHA-256 verification catches it
            (stage_dir / "openml_task_31.npz").write_bytes(b"corrupted-archive")
            with self.assertRaises(RuntimeError):
                load_staged_datasets(stage_dir)


if __name__ == "__main__":
    unittest.main()
