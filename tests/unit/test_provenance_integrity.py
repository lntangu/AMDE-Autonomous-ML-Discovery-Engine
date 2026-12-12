"""Unit tests for Remediation E: Result and Evidence Provenance Integrity in AMDE."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np

from amde.runtime.provenance import (
    TestIsolationError,
    capture_environment_fingerprint,
    compute_array_sha256,
    compute_row_feature_hashes,
    compute_sha256_file,
    generate_provenance_manifest,
    verify_test_isolation,
)


class TestProvenanceIntegrity(unittest.TestCase):
    """Verifies cryptographic hashing, manifest generation, and test-data isolation checks."""

    def test_array_hashing_determinism_and_sensitivity(self):
        a1 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        a2 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        a3 = np.array([1.0, 2.0, 3.0001], dtype=np.float32)

        h1 = compute_array_sha256(a1)
        h2 = compute_array_sha256(a2)
        h3 = compute_array_sha256(a3)

        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)

    def test_file_hashing(self):
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"AMDE_PROVENANCE_HASH_TEST_PAYLOAD")
            tf_path = Path(tf.name)

        try:
            h = compute_sha256_file(tf_path)
            self.assertIsInstance(h, str)
            self.assertEqual(len(h), 64)
        finally:
            tf_path.unlink()

    def test_environment_fingerprint(self):
        env = capture_environment_fingerprint()
        self.assertIn("python_version", env)
        self.assertIn("platform", env)
        self.assertIn("packages", env)
        self.assertIn("amde", env["packages"])
        self.assertIn("sklearn", env["packages"])
        self.assertIn("distribution_version", env)
        self.assertIn("source_origin", env)
        self.assertIn("package_origin", env)
        self.assertIn("git", env)
        self.assertIn("available", env["git"])
        self.assertIn("commit", env["git"])
        self.assertIn("branch", env["git"])
        self.assertIn("dirty", env["git"])
        self.assertIn("untracked_count", env["git"])
        self.assertTrue(bool(env["git"]["branch"]))
        if env["git"]["available"]:
            self.assertNotEqual(env["git"]["branch"], "unknown")
            self.assertNotEqual(env["git"]["commit"], "unknown")

    def test_environment_fingerprint_modes(self):
        from unittest.mock import patch

        # Use a committed temporary checkout so this contract does not depend on
        # the caller's repository metadata, dirty state, or branch.
        with tempfile.TemporaryDirectory(prefix="amde-provenance-git-") as td:
            fixture_root = Path(td)
            repo_root = fixture_root / "checkout"
            repo_root.mkdir()
            isolated_home = fixture_root / "home"
            isolated_home.mkdir()
            (isolated_home / ".gitconfig").write_text("", encoding="utf-8")
            (isolated_home / ".config").mkdir()

            # Drop inherited Git repository/config overrides. The parent process
            # can inject GIT_CONFIG_COUNT/KEY/VALUE entries, including empty
            # values, which are intentionally covered by the malformed-config
            # assertion below instead of the valid-checkout fixture.
            clean_git_env = {
                key: value
                for key, value in os.environ.items()
                if not key.upper().startswith("GIT_")
            }
            clean_git_env.update(
                {
                    "HOME": str(isolated_home),
                    "USERPROFILE": str(isolated_home),
                    "XDG_CONFIG_HOME": str(isolated_home / ".config"),
                    "GIT_CONFIG_NOSYSTEM": "1",
                }
            )

            def run_fixture_git(*args: str) -> str:
                proc = subprocess.run(
                    ["git", *args],
                    cwd=str(repo_root),
                    env=clean_git_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"Git fixture command failed ({args!r}): {proc.stderr.strip()}",
                )
                return proc.stdout.strip()

            run_fixture_git("init", "--quiet")
            run_fixture_git("config", "user.name", "AMDE Provenance Test")
            run_fixture_git("config", "user.email", "amde-provenance@example.invalid")
            (repo_root / "fixture.txt").write_text("provenance fixture\n", encoding="utf-8")
            run_fixture_git("add", "fixture.txt")
            run_fixture_git("commit", "--quiet", "-m", "provenance fixture")
            expected_commit = run_fixture_git("rev-parse", "HEAD")

            # Test Git discovery with a clean child environment. Preserve the
            # environment for the rest of the test process after this context.
            with patch.dict(os.environ, clean_git_env, clear=True):
                env_git = capture_environment_fingerprint(repo_root=repo_root)
                self.assertTrue(env_git["git"]["available"], env_git["git"])
                self.assertIn(env_git["source_origin"], ("git_checkout", "editable_install"))
                self.assertEqual(env_git["git"]["commit"], expected_commit)
                self.assertNotEqual(env_git["git"]["branch"], "unknown")

                # 2. Editable installation classification
                with patch("amde.runtime.provenance._detect_package_install_origin", return_value=("editable_install", "7.0.0a1")):
                    env_ed = capture_environment_fingerprint(repo_root=repo_root)
                    self.assertEqual(env_ed["source_origin"], "editable_install")
                    self.assertEqual(env_ed["distribution_version"], "7.0.0a1")

                # 3. Missing executable fails closed without invented metadata.
                with patch("subprocess.run", side_effect=FileNotFoundError("git missing")):
                    env_nogit = capture_environment_fingerprint(repo_root=repo_root)
                    self.assertFalse(env_nogit["git"]["available"])
                    self.assertEqual(env_nogit["git"]["commit"], "unknown")
                    self.assertEqual(env_nogit["git"]["branch"], "unknown")
                    self.assertIn("unavailable", env_nogit["git"]["unavailable_reason"])

            # 4. A malformed Git config injection must also fail closed and
            # expose the executable's reason rather than fabricated metadata.
            malformed_env = dict(clean_git_env)
            malformed_env["GIT_CONFIG_COUNT"] = "1"
            malformed_env["GIT_CONFIG_KEY_0"] = "core.safecrlf"
            malformed_env.pop("GIT_CONFIG_VALUE_0", None)
            with patch.dict(os.environ, malformed_env, clear=True):
                env_malformed = capture_environment_fingerprint(repo_root=repo_root)
                self.assertFalse(env_malformed["git"]["available"])
                self.assertEqual(env_malformed["git"]["commit"], "unknown")
                self.assertEqual(env_malformed["git"]["branch"], "unknown")
                self.assertIn("GIT_CONFIG_VALUE_0", env_malformed["git"]["unavailable_reason"])

        # 5. Source archive without .git
        with tempfile.TemporaryDirectory() as td:
            arc = Path(td)
            (arc / "pyproject.toml").write_text("[project]\nname='amde-automl'\n", encoding="utf-8")
            env_arc = capture_environment_fingerprint(repo_root=arc)
            self.assertFalse(env_arc["git"]["available"])
            self.assertEqual(env_arc["git"]["commit"], "unknown")
            self.assertEqual(env_arc["git"]["branch"], "unknown")
            self.assertEqual(env_arc["source_origin"], "source_archive")

            env_empty = capture_environment_fingerprint(repo_root=arc / "empty")
            self.assertFalse(env_empty["git"]["available"])
            self.assertEqual(env_empty["git"]["unavailable_reason"], "explicit repo_root does not exist")
            self.assertEqual(env_empty["source_origin"], "unknown")

        # 6. Clean installed wheel classification (no source_root)
        with patch("amde.runtime.provenance._detect_package_install_origin", return_value=("installed_wheel", "7.0.0a1")):
            env_whl = capture_environment_fingerprint()
            self.assertEqual(env_whl["source_origin"], "installed_wheel")
            self.assertEqual(env_whl["distribution_version"], "7.0.0a1")

    def test_row_level_feature_hashes(self):
        """Finding 08: Deterministic row-level hashing with canonical element representation."""
        X = np.array([[1.0, 2.0], [3.0, 4.0], [1.0, 2.0]], dtype=np.float32)
        hashes = compute_row_feature_hashes(X)
        self.assertEqual(len(hashes), 3)
        self.assertEqual(hashes[0], hashes[2])
        self.assertNotEqual(hashes[0], hashes[1])

    def test_row_level_test_isolation_leakage(self):
        """Finding 08: Detects partial test sample leakage into training set."""
        X_train = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        X_test_clean = np.array([[7.0, 8.0], [9.0, 10.0]], dtype=np.float32)
        X_test_leaked = np.array([[7.0, 8.0], [3.0, 4.0]], dtype=np.float32)  # sample [3.0, 4.0] is in train!
        y_test = np.array([0, 1])

        # Clean isolation: no overlap
        self.assertTrue(verify_test_isolation(y_test, [], X_train=X_train, X_test=X_test_clean))

        # Leaked isolation: partial row overlap raises TestIsolationError
        with self.assertRaises(TestIsolationError) as ctx:
            verify_test_isolation(y_test, [], X_train=X_train, X_test=X_test_leaked)
        self.assertIn("Row-level data leakage detected: 1 test sample(s) found in training set", str(ctx.exception))

    def test_manifest_generation(self):
        X_tr = np.random.randn(20, 5)
        y_tr = np.random.randint(0, 2, size=20)
        X_va = np.random.randn(10, 5)
        y_val = np.random.randint(0, 2, size=10)
        config = {"time_budget": 60, "seed": 42}
        preds = np.random.randint(0, 2, size=10)

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as mf:
            out_path = Path(mf.name)

        try:
            manifest = generate_provenance_manifest(
                dataset_name="iris_test",
                X_train=X_tr,
                y_train=y_tr,
                X_val=X_va,
                y_val=y_val,
                config=config,
                predictions=preds,
                output_path=out_path,
            )

            self.assertEqual(manifest["schema_version"], "1.4.0")
            self.assertEqual(manifest["dataset_name"], "iris_test")
            self.assertIsNotNone(manifest["splits_sha256"])
            self.assertIsNotNone(manifest["config_sha256"])
            self.assertIsNotNone(manifest["prediction_sha256"])
            self.assertIsNotNone(manifest["provenance_signature"])

            # Verify saved file on disk
            self.assertTrue(out_path.is_file())
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["provenance_signature"], manifest["provenance_signature"])
        finally:
            if out_path.exists():
                out_path.unlink()

    def test_isolation_verification_clean(self):
        y_test = np.array([0, 1, 0, 1, 0])
        history = [
            {"trial_id": 1, "split_hash": "hash_train_val_1"},
            {"trial_id": 2, "split_hash": "hash_train_val_2"},
        ]
        train_hashes = ["hash_train_val_1", "hash_train_val_2"]

        # Should pass without error
        res = verify_test_isolation(y_test, history, train_hashes)
        self.assertTrue(res)

    def test_isolation_verification_catches_leakage(self):
        y_test = np.array([0, 1, 0, 1, 0])
        test_hash = compute_array_sha256(y_test)

        # 1. Leakage in training split hashes
        with self.assertRaises(TestIsolationError):
            verify_test_isolation(y_test, [], training_data_hashes=[test_hash])

        # 2. Leakage in trial evaluation history
        leaked_history = [{"trial_id": 1, "split_hash": test_hash}]
        with self.assertRaises(TestIsolationError):
            verify_test_isolation(y_test, leaked_history, training_data_hashes=["clean_hash"])


if __name__ == "__main__":
    unittest.main()
