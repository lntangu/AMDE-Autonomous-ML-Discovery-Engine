"""Unit tests for Remediation E: Result and Evidence Provenance Integrity in AMDE."""

import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

from amde.runtime.provenance import (
    TestIsolationError,
    capture_environment_fingerprint,
    compute_array_sha256,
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
