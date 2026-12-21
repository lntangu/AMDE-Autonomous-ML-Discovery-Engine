"""Regression tests for defects uncovered in the AMDE-GC2-ULTIMATE-001 forensic audit."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from amde.arena.gc2.adapters import _restore_original_labels
from amde.arena.gc2.adaptive import AdaptiveBenchmarkController, derive_split_kind
from amde.arena.gc2.protocol import FailureClass
from amde.arena.gc2.remote_referee import (
    RemoteLeakageViolationError,
    RemoteRefereeClient,
    compute_prediction_artifact_sha256,
)
from amde.arena.gc2.statistics import (
    compute_gc2_leaderboards_and_verdict,
    evaluate_gc2_predictions,
)
from amde.arena.statistics.multiple_comparisons import adjust_holm


class TestGC2ForensicAuditRegressions(unittest.TestCase):
    def test_label_reconciliation_string_vs_int_and_float_token(self) -> None:
        y_train = np.asarray(["0", "0", "1", "1"])
        y_test = np.asarray(["0", "1", "0", "1"])
        y_pred = np.asarray([0, 1, 0, 1])
        y_proba = np.asarray([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]])
        res = evaluate_gc2_predictions(
            task_type="binary",
            y_true=y_test,
            y_pred=y_pred,
            y_proba=y_proba,
            y_train=y_train,
            primary_metric="roc_auc",
            require_train_baseline=True,
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["skill_score"], 1.0)

        # Float-suffixed string tokens ('1.' vs '1') as emitted by H2O on oml_satimage
        y_train_f = np.asarray(["1.", "2.", "3.", "1.", "2.", "3."])
        y_test_f = np.asarray(["1.", "2.", "3."])
        y_pred_f = np.asarray(["1", "2", "3"])
        y_proba_f = np.asarray([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
        res_f = evaluate_gc2_predictions(
            task_type="multiclass",
            y_true=y_test_f,
            y_pred=y_pred_f,
            y_proba=y_proba_f,
            y_train=y_train_f,
            primary_metric="neg_log_loss",
            require_train_baseline=True,
        )
        self.assertEqual(res_f["status"], "ok")
        self.assertGreater(res_f["skill_score"], 0.5)

    def test_label_reconciliation_rejects_genuine_domain_mismatch(self) -> None:
        y_train = np.asarray(["bad", "good", "bad", "good"])
        y_test = np.asarray(["bad", "good"])
        y_pred = np.asarray(["cat", "dog"])
        y_proba = np.asarray([[0.8, 0.2], [0.2, 0.8]])
        res = evaluate_gc2_predictions(
            task_type="binary",
            y_true=y_test,
            y_pred=y_pred,
            y_proba=y_proba,
            y_train=y_train,
            primary_metric="roc_auc",
            require_train_baseline=True,
        )
        self.assertEqual(res["status"], "invalid_artifact")
        self.assertEqual(res["failure_class"], FailureClass.INVALID_ARTIFACT.value)

    def test_restore_original_labels_mappings(self) -> None:
        classes_num_str = np.asarray(["0", "1"])
        restored = _restore_original_labels(np.asarray([0, 1, 0]), classes=classes_num_str)
        self.assertEqual(restored.tolist(), ["0", "1", "0"])

        classes_alpha = np.asarray(["bad", "good"])
        restored_tpot = _restore_original_labels(
            np.asarray([0, 1, 1]),
            classes=classes_alpha,
            estimator_classes=[0, 1],
        )
        self.assertEqual(restored_tpot.tolist(), ["bad", "good", "good"])

        classes_dot = np.asarray(["1.", "2.", "3."])
        restored_h2o = _restore_original_labels(np.asarray(["1", "3", "2"]), classes=classes_dot)
        self.assertEqual(restored_h2o.tolist(), ["1.", "3.", "2."])

    def test_derive_split_kind_from_category(self) -> None:
        self.assertEqual(derive_split_kind({"category": "iid_classification"}), "iid")
        self.assertEqual(derive_split_kind({"category": "temporal_generalization"}), "temporal")
        self.assertEqual(derive_split_kind({"category": "grouped_generalization"}), "grouped")
        self.assertEqual(derive_split_kind({"category": "distribution_shift"}), "shift")
        self.assertEqual(derive_split_kind({"category": "iid_regression", "split_kind": "temporal"}), "temporal")

        ctrl = AdaptiveBenchmarkController(campaign_id="TEST-SPLIT")
        jobs = ctrl.plan_stage_schedule(
            stage="stage_b_confirmatory",
            datasets=[
                {"dataset_id": "d_temp", "category": "temporal_generalization", "task_type": "binary", "primary_metric": "roc_auc", "budget_tier": "small"},
                {"dataset_id": "d_grp", "category": "grouped_generalization", "task_type": "regression", "primary_metric": "norm_rmse_skill", "budget_tier": "small"},
            ],
            seeds=[303],
            entrants=[{"entrant_id": "a"}, {"entrant_id": "b"}],
        )
        by_ds = {j.dataset_id: j.split_kind for j in jobs}
        self.assertEqual(by_ds["d_temp"], "temporal")
        self.assertEqual(by_ds["d_grp"], "grouped")

    def test_statistics_fail_closed_on_leakage_error_class_and_wall_time_all_attempts(self) -> None:
        records = [
            {"entrant_id": "a", "dataset_id": "d1", "stage": "stage_b_confirmatory", "task_type": "binary", "split_kind": "iid", "seed": 303, "state": "COMPLETED", "skill_score": 0.8, "train_time_s": 10.0, "budget_s": 60.0},
            {"entrant_id": "b", "dataset_id": "d1", "stage": "stage_b_confirmatory", "task_type": "binary", "split_kind": "iid", "seed": 303, "state": "FAILED", "error_class": "LEAKAGE_VIOLATION", "train_time_s": 0.0, "budget_s": 60.0},
        ]
        res = compute_gc2_leaderboards_and_verdict(records, eligible_entrants=["a", "b"])
        self.assertEqual(res["verdict"], "INVALIDATED")

        # Verify wall_time_all_attempts includes timeouts while mean_train_time_s remains valid-only
        recs_t = []
        for ds in ("d1", "d2"):
            for seed in (303, 404):
                recs_t.append({"entrant_id": "a", "dataset_id": ds, "stage": "stage_b_confirmatory", "task_type": "binary", "split_kind": "temporal", "seed": seed, "state": "COMPLETED", "skill_score": 0.7, "train_time_s": 20.0, "budget_s": 60.0})
                recs_t.append({
                    "entrant_id": "b",
                    "dataset_id": ds,
                    "stage": "stage_b_confirmatory",
                    "task_type": "binary",
                    "split_kind": "temporal",
                    "seed": seed,
                    "state": "COMPLETED" if seed == 303 else "FAILED",
                    "error_class": None if seed == 303 else "TIMEOUT",
                    "skill_score": 0.6 if seed == 303 else None,
                    "train_time_s": 20.0 if seed == 303 else 120.0,
                    "budget_s": 60.0,
                })
        out = compute_gc2_leaderboards_and_verdict(recs_t, eligible_entrants=["a", "b"], expected_stage_b_datasets=["d1", "d2"], bootstrap_reps=200)
        self.assertTrue(out["provisional_ranking_mode"])
        self.assertFalse(out["composite_all_complete"])
        b_row = next(r for r in out["leaderboards"]["predictive_quality"] if r["entrant_id"] == "b")
        self.assertEqual(b_row["mean_train_time_s"], 20.0)
        self.assertEqual(b_row["mean_wall_time_all_attempts_s"], 70.0)
        self.assertEqual(b_row["stage_b_completion_rate"], 0.5)
        self.assertEqual(b_row["all_stage_coverage_pct"], 50.0)
        gen_rows = out["leaderboards"]["generalization"]
        self.assertEqual(len(gen_rows), 2)

    def test_holm_boundary_inclusive_alpha(self) -> None:
        out = adjust_holm({"a": 0.05}, alpha=0.05)
        self.assertTrue(out["a"]["significant"])

    def test_remote_referee_stage_cd_allows_stage_a_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cli = RemoteRefereeClient(
                control_plane_url="http://127.0.0.1:8787",
                referee_token="tok_" + "x" * 30,
                repo_root=root,
                staging_dir=root / "staged",
                evidence_root=root / "ev",
                referee_id="test_ref",
                allow_insecure_http=True,
            )
            fake_ds = {
                "stage": "stage_a_screening",
                "task_type": "binary",
                "primary_metric": "roc_auc",
                "content_sha256": "a" * 64,
                "y_train": np.asarray([0, 0, 1, 1]),
                "y_test": np.asarray([0, 1]),
            }
            def _make_art(stage_name: str, digest: str):
                art = {
                    "task_id": "t1",
                    "campaign_id": "c1",
                    "officiality": "OFFICIAL_SANDBOXED",
                    "stage": stage_name,
                    "worker_id": "w1",
                    "lease_id": "l1",
                    "entrant_id": "e1",
                    "dataset_id": "oml_ds",
                    "task_type": "binary",
                    "primary_metric": "roc_auc",
                    "attempt_number": 1,
                    "seed": 501,
                    "status": "ok",
                    "execution_kind": "REAL_GVISOR_CONTAINER",
                    "docker_runtime": "runsc",
                    "y_test_absent_verified": True,
                    "image_digest": digest,
                    "dataset_content_sha256": "a" * 64,
                    "y_test_pred": [0, 1],
                    "y_test_proba": [[0.9, 0.1], [0.1, 0.9]],
                    "train_time_s": 1.0,
                    "peak_rss_mb": 100.0,
                }
                art["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(art)
                return art

            digest = "sha256:" + "b" * 64
            (root / "docker" / "gc2").mkdir(parents=True, exist_ok=True)
            (root / "docker" / "gc2" / "image_manifest.json").write_text(
                json.dumps({
                    "images": [{
                        "entrant_id": "e1",
                        "image_tag": "amde/gc2-e1:test",
                        "image_digest": digest,
                        "container_smoke_passed": True,
                        "predictive_qualified": True,
                    }]
                }),
                encoding="utf-8",
            )
            art_c = _make_art("stage_c_robustness", digest)
            task_c = {
                **{k: art_c[k] for k in ("task_id", "campaign_id", "officiality", "stage", "worker_id", "lease_id", "entrant_id", "dataset_id", "task_type", "primary_metric", "attempt_number", "seed", "prediction_artifact_sha256")},
                "approved_image_digest": digest,
                "artifact_sha256": "c" * 64,
            }
            with mock.patch("amde.arena.gc2.remote_referee.load_staged_dataset_splits", return_value=fake_ds):
                res = cli.validate_and_score_claimed_artifact(task=task_c, artifact=art_c, artifact_bytes_sha256="c" * 64)
                self.assertEqual(res["state"], "COMPLETED")
                self.assertEqual(res["skill_score"], 1.0)

            # Stage B dataset reused in Stage C MUST still fail closed as leakage!
            fake_ds_b = dict(fake_ds, stage="stage_b_confirmatory")
            with mock.patch("amde.arena.gc2.remote_referee.load_staged_dataset_splits", return_value=fake_ds_b):
                with self.assertRaises(RemoteLeakageViolationError):
                    cli.validate_and_score_claimed_artifact(task=task_c, artifact=art_c, artifact_bytes_sha256="c" * 64)


if __name__ == "__main__":
    unittest.main()
