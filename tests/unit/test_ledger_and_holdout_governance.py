"""Tests for SHA-256 EventLedger tamper detection, JSONL/HMAC audit export, replay, and holdout guard."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np

from amde.evaluation.sealed import create_sealed_holdout
from amde.ledger.event_ledger import EventLedger, verify_audit_bundle, verify_jsonl_chain


class TestLedgerAndHoldoutGovernance(unittest.TestCase):
    def test_tamper_detection_export_and_hmac_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "ledger.sqlite3"
            bundle_dir = Path(td) / "audit_bundle"
            secret = b"amde-test-anchor-key"

            led = EventLedger(db)
            led.append_event("ev_1", "exp_1", "start", {"seed": 42})
            led.append_event("ev_2", "exp_1", "eval", {"score": 0.91})
            led.append_event("ev_3", "exp_1", "finish", {"best": 0.91})
            ok, msg = led.verify_chain()
            self.assertTrue(ok, msg)

            anchor = led.export_audit_bundle(bundle_dir, hmac_key=secret)
            self.assertEqual(anchor["event_count"], 3)
            self.assertIn("security_non_claims", anchor)
            led.close()

            # Independent bundle verification succeeds with correct HMAC key
            ok_b, msg_b = verify_audit_bundle(bundle_dir, hmac_key=secret)
            self.assertTrue(ok_b, msg_b)
            # Wrong HMAC key fails
            ok_bad_key, _ = verify_audit_bundle(bundle_dir, hmac_key=b"wrong-key")
            self.assertFalse(ok_bad_key)

            # Tamper 1 byte in JSONL payload -> caught by JSONL verifier and bundle verifier
            jpath = bundle_dir / "events.jsonl"
            raw = jpath.read_text(encoding="utf-8")
            jpath.write_text(raw.replace("0.91", "0.99", 1), encoding="utf-8")
            ok_j, msg_j = verify_jsonl_chain(jpath)
            self.assertFalse(ok_j)
            self.assertIn("Tamper", msg_j)
            ok_b2, _ = verify_audit_bundle(bundle_dir, hmac_key=secret)
            self.assertFalse(ok_b2)

            # Tamper SQLite row directly -> caught by SQLite verify_chain
            conn = sqlite3.connect(db)
            conn.execute("UPDATE experiment_events SET payload_json = '{\"score\":0.99}' WHERE event_id = 'ev_2'")
            conn.commit()
            conn.close()
            led2 = EventLedger(db)
            ok_sql, msg_sql = led2.verify_chain()
            led2.close()
            self.assertFalse(ok_sql)
            self.assertIn("Tamper", msg_sql)

    def test_in_process_holdout_guard_single_use_classification_and_regression(self) -> None:
        from amde.core.contracts import Candidate
        from amde.core.identity import compute_candidate_hash

        rng = np.random.RandomState(42)
        X_tr = rng.randn(40, 4)
        y_tr = X_tr @ np.array([1.5, -0.8, 0.2, 0.0]) + 0.1 * rng.randn(40)
        X_te = rng.randn(20, 4)
        y_te = X_te @ np.array([1.5, -0.8, 0.2, 0.0]) + 0.1 * rng.randn(20)

        genome = {
            "preprocessing": {"imputer": "none", "scaler": "standard", "feature_selection": "none", "k_features": 4},
            "model": {"family": "linear", "C": 1.0, "penalty": "l2"},
        }
        cand = Candidate(genome=genome, canonical_hash=compute_candidate_hash(genome), generation=0, strategy_used="unit", parent_hashes=())

        holdout, tok = create_sealed_holdout(X_te, y_te, "reg_holdout", task_type="regression")
        self.assertEqual(holdout._pipeline.task_type, "regression")
        self.assertEqual(holdout._pipeline.metric, "r2")
        with self.assertRaises(AttributeError):
            _ = holdout.token
        r2_score = holdout.evaluate(cand, X_tr, y_tr, tok, seed=42)
        self.assertGreater(r2_score, 0.85)
        self.assertTrue(holdout.is_consumed)
        # Second read forbidden
        with self.assertRaises(Exception):
            holdout.evaluate(cand, X_tr, y_tr, tok, seed=42)

    def test_create_sealed_holdout_forwards_task_type_and_metric(self) -> None:
        rng = np.random.RandomState(7)
        X_te = rng.randn(8, 2)
        y_te = rng.randn(8)
        holdout, _ = create_sealed_holdout(
            X_te, y_te, "reg_holdout_custom", task_type="regression", metric="neg_rmse"
        )
        self.assertEqual(holdout._pipeline.task_type, "regression")
        self.assertEqual(holdout._pipeline.metric, "neg_rmse")


if __name__ == "__main__":
    unittest.main()
