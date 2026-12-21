"""Regression tests for defects uncovered in the AMDE-GC2-ULTIMATE-001 forensic audit
and PR #39 adversarial correctness hardening (GC2-FIX-001, GC2-FIX-002, GC2-FIX-003).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from amde.arena.gc2.adapters import (
    _align_and_validate_proba,
    _restore_original_labels,
    verify_proba_prediction_consistency,
)
from amde.arena.gc2.adaptive import (
    AdaptiveBenchmarkController,
    InvalidSplitKindError,
    derive_split_kind,
)
from amde.arena.gc2.protocol import (
    STAGE_C_CONDITION_IMPLEMENTATION_STATUS,
    FailureClass,
    compute_split_content_sha256,
    compute_transformation_config_digest,
)
from amde.arena.gc2.remote_referee import (
    RemoteArtifactIntegrityError,
    RemoteLeakageViolationError,
    RemoteRefereeClient,
    compute_prediction_artifact_sha256,
)
from amde.arena.gc2.statistics import (
    compute_gc2_leaderboards_and_verdict,
    evaluate_gc2_predictions,
)
from amde.arena.statistics.multiple_comparisons import adjust_holm

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_test_deterministic_verifier(expected_cfg: dict):
    """Test-only deterministic Stage C transform (label_noise_10pct_train_only-like perturbation).

    NOT registered in production; used strictly to test independent Referee digest verification.
    """
    cfg_digest = compute_transformation_config_digest(expected_cfg)

    def _verify(
        *,
        ds_data: dict,
        condition_id: str,
        perturbation_id: str,
        perturbation_version: str,
        perturbation_seed: int,
        transformation_config_digest: str,
    ) -> dict:
        rng = np.random.default_rng(int(perturbation_seed))
        y_tr = np.asarray(ds_data["y_train"]).copy()
        flip_idx = int(rng.integers(0, len(y_tr)))
        uniq = np.unique(y_tr)
        other = next(u for u in uniq if u != y_tr[flip_idx])
        y_tr[flip_idx] = other
        perturbed_splits = {
            "X_train": ds_data.get("X_train"),
            "y_train": y_tr,
            "X_val": ds_data.get("X_val"),
            "y_val": ds_data.get("y_val"),
            "X_test": ds_data.get("X_test"),
            "y_test": ds_data["y_test"],
        }
        return {
            "condition_id": condition_id,
            "perturbation_id": perturbation_id,
            "perturbation_version": perturbation_version,
            "transformation_scope": "train_only",
            "transformation_config_digest": cfg_digest,
            "perturbed_content_sha256": compute_split_content_sha256(perturbed_splits),
            "y_train": y_tr,
            "y_test": ds_data["y_test"],
        }

    return cfg_digest, _verify


class TestGC2ForensicAuditRegressions(unittest.TestCase):
    # --- GC2-FIX-001: Classification Label Domain Integrity ---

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
        self.assertFalse(res["has_unseen_test_labels"])

        # Float-suffixed string tokens ('1.' vs '1') as emitted by H2O on oml_satimage (bijective, no collision)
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

    def test_distinct_string_labels_001_vs_1_preserved_verbatim(self) -> None:
        classes = np.asarray(["001", "1"])
        # Exact strings remain completely distinct (never collapsed onto "1").
        restored = _restore_original_labels(np.asarray(["001", "1", "001"]), classes=classes)
        self.assertEqual(restored.tolist(), ["001", "1", "001"])

        y_train = np.asarray(["001", "001", "1", "1"])
        y_test = np.asarray(["001", "1", "001", "1"])
        y_pred_exact = np.asarray(["001", "1", "001", "1"])
        y_proba = np.asarray([[0.9, 0.1], [0.1, 0.9], [0.9, 0.1], [0.1, 0.9]])
        res = evaluate_gc2_predictions(
            task_type="binary",
            y_true=y_test,
            y_pred=y_pred_exact,
            y_proba=y_proba,
            y_train=y_train,
            primary_metric="accuracy",
            require_train_baseline=True,
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["accuracy"], 1.0)

        # Mispredicting "001" as "1" counts as wrong, never silently equal.
        res_swapped = evaluate_gc2_predictions(
            task_type="binary",
            y_true=y_test,
            y_pred=np.asarray(["1", "001", "1", "001"]),
            y_proba=y_proba,
            y_train=y_train,
            primary_metric="accuracy",
            require_train_baseline=True,
        )
        self.assertEqual(res_swapped["status"], "ok")
        self.assertEqual(res_swapped["accuracy"], 0.0)

        # Numeric 1 must NOT silently coerce into "001" when "001" is a categorical string label.
        y_train_lead = np.asarray(["001", "001", "002", "002"])
        res_bad = evaluate_gc2_predictions(
            task_type="binary",
            y_true=np.asarray(["001", "002"]),
            y_pred=np.asarray([1, 2]),
            y_proba=np.asarray([[0.8, 0.2], [0.2, 0.8]]),
            y_train=y_train_lead,
            primary_metric="roc_auc",
            require_train_baseline=True,
        )
        self.assertEqual(res_bad["status"], "invalid_artifact")

    def test_distinct_string_labels_1_vs_1_0_and_1_dot_collision_fail_closed(self) -> None:
        for pair in (["1", "1.0"], ["1.", "1"]):
            classes = np.asarray(pair)
            # Exact string predictions stay distinct and valid.
            exact = _restore_original_labels(np.asarray([pair[0], pair[1]]), classes=classes)
            self.assertEqual(exact.tolist(), pair)

            res_exact = evaluate_gc2_predictions(
                task_type="binary",
                y_true=np.asarray(pair),
                y_pred=np.asarray([pair[1], pair[0]]),
                y_proba=np.asarray([[0.9, 0.1], [0.1, 0.9]]),
                y_train=np.asarray(pair + pair),
                primary_metric="accuracy",
                require_train_baseline=True,
            )
            self.assertEqual(res_exact["status"], "ok")
            self.assertEqual(res_exact["accuracy"], 0.0)

            # Ambiguous numeric prediction triggers canonical-token collision -> MUST fail closed!
            with self.assertRaises(ValueError):
                _restore_original_labels(np.asarray([1, 1]), classes=classes)

            res_coll = evaluate_gc2_predictions(
                task_type="binary",
                y_true=np.asarray(pair),
                y_pred=np.asarray([1, 1]),
                y_proba=np.asarray([[0.9, 0.1], [0.1, 0.9]]),
                y_train=np.asarray(pair + pair),
                primary_metric="roc_auc",
                require_train_baseline=True,
            )
            self.assertEqual(res_coll["status"], "invalid_artifact")
            self.assertIn("collision", res_coll["error"].lower())

            # _align_and_validate_proba MUST also reject duplicate canonical-token collision.
            with self.assertRaises(ValueError):
                _align_and_validate_proba(
                    np.asarray([[0.8, 0.2], [0.2, 0.8]]),
                    n_samples=2,
                    classes=classes,
                    estimator_classes=[1, "1.00"],
                )

    def test_numeric_schema_int_vs_float_and_mixed_repr(self) -> None:
        # Authoritative float target schema: int predictions 0/1 match 0.0/1.0 cleanly.
        y_train = np.asarray([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
        y_test = np.asarray([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
        y_pred_int = np.asarray([0, 1, 0, 1], dtype=np.int64)
        y_proba = np.asarray([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]])
        res = evaluate_gc2_predictions(
            task_type="binary",
            y_true=y_test,
            y_pred=y_pred_int,
            y_proba=y_proba,
            y_train=y_train,
            primary_metric="roc_auc",
            require_train_baseline=True,
            target_dtype_kind="f",
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["skill_score"], 1.0)

        # Mixed numeric/string prediction representation under numeric schema (e.g. ["0", "1"] vs [0, 1]).
        res_mixed = evaluate_gc2_predictions(
            task_type="binary",
            y_true=np.asarray([0, 1, 0, 1]),
            y_pred=np.asarray(["0", "1", "0", "1"]),
            y_proba=y_proba,
            y_train=np.asarray([0, 0, 1, 1]),
            primary_metric="roc_auc",
            require_train_baseline=True,
        )
        self.assertEqual(res_mixed["status"], "ok")
        self.assertEqual(res_mixed["skill_score"], 1.0)

    def test_reversed_estimator_classes_and_proba_argmax_consistency(self) -> None:
        classes = np.asarray(["bad", "good"])
        est_reversed = ["good", "bad"]
        raw_proba = np.asarray([[0.2, 0.8], [0.9, 0.1]])  # col 0='good', col 1='bad'
        pred = _restore_original_labels(
            np.asarray(["bad", "good"]),
            classes=classes,
            estimator_classes=est_reversed,
            strict=True,
        )
        self.assertEqual(pred.tolist(), ["bad", "good"])

        aligned = _align_and_validate_proba(
            raw_proba,
            n_samples=2,
            classes=classes,
            estimator_classes=est_reversed,
            y_pred=pred,
            verify_pred_argmax=True,
        )
        assert aligned is not None
        # After reordering to ['bad', 'good'], row 0 must be [0.8, 0.2] and row 1 [0.1, 0.9].
        np.testing.assert_allclose(aligned, [[0.8, 0.2], [0.1, 0.9]])
        self.assertTrue(verify_proba_prediction_consistency(pred, aligned, classes=classes))

        # Swapped predictions vs probability argmax must be rejected!
        with self.assertRaises(ValueError):
            _align_and_validate_proba(
                raw_proba,
                n_samples=2,
                classes=classes,
                estimator_classes=est_reversed,
                y_pred=np.asarray(["good", "bad"]),
                verify_pred_argmax=True,
            )

    def test_missing_encoder_metadata_rejected_in_strict_mode(self) -> None:
        classes = np.asarray(["bad", "good"])
        with self.assertRaises(ValueError):
            _restore_original_labels(np.asarray([0, 1]), classes=classes, estimator_classes=None, strict=True)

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

    def test_unseen_evaluation_labels_preserved_not_malformed_artifact(self) -> None:
        y_train = np.asarray(["a", "a", "b", "b"])
        y_test = np.asarray(["a", "b", "c"])  # authentic unseen class 'c'
        y_pred = np.asarray(["a", "b", "a"])  # valid model prediction inside y_train
        y_proba = np.asarray([[0.9, 0.1], [0.1, 0.9], [0.6, 0.4]])

        # Accuracy evaluates all 3 rows (2/3) without dropping 'c'.
        res_acc = evaluate_gc2_predictions(
            task_type="multiclass",
            y_true=y_test,
            y_pred=y_pred,
            y_proba=y_proba,
            y_train=y_train,
            primary_metric="accuracy",
            require_train_baseline=True,
        )
        self.assertEqual(res_acc["status"], "ok")
        self.assertTrue(res_acc["has_unseen_test_labels"])
        self.assertEqual(res_acc["unseen_test_labels"], ["c"])
        self.assertAlmostEqual(res_acc["accuracy"], 2.0 / 3.0, places=5)

        # Probability-domain metric respects class domain: NOT INVALID_ARTIFACT!
        res_ll = evaluate_gc2_predictions(
            task_type="multiclass",
            y_true=y_test,
            y_pred=y_pred,
            y_proba=y_proba,
            y_train=y_train,
            primary_metric="neg_log_loss",
            require_train_baseline=True,
        )
        self.assertEqual(res_ll["status"], "undefined_metric_unseen_test_labels")
        self.assertEqual(res_ll["failure_class"], FailureClass.UNSUPPORTED_TASK.value)
        self.assertTrue(res_ll["has_unseen_test_labels"])
        self.assertEqual(res_ll["unseen_test_labels"], ["c"])
        self.assertAlmostEqual(res_ll["accuracy"], 2.0 / 3.0, places=5)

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

    # --- GC2-FIX-003: Strict Split-Type Classification ---

    def test_derive_split_kind_strict_allowlist_and_errors(self) -> None:
        self.assertEqual(derive_split_kind({"category": "iid_classification"}), "iid")
        self.assertEqual(derive_split_kind({"category": "iid_regression"}), "iid")
        self.assertEqual(derive_split_kind({"category": "temporal_generalization"}), "temporal")
        self.assertEqual(derive_split_kind({"category": "grouped_generalization"}), "grouped")
        self.assertEqual(derive_split_kind({"category": "distribution_shift"}), "shift")
        self.assertEqual(derive_split_kind({"category": "temporal_generalization", "split_kind": "temporal"}), "temporal")

        # Missing, empty, unknown category -> InvalidSplitKindError (never defaults to 'iid')
        for bad_ds in (
            {},
            {"category": ""},
            {"category": "   "},
            {"category": "mystery_benchmark"},
            {"split_kind": "unknown_split"},
            {"category": "iid_classification", "split_kind": "bogus"},
            # Contradictory explicit split_kind vs category
            {"category": "iid_regression", "split_kind": "temporal"},
            {"category": "temporal_generalization", "split_kind": "iid"},
        ):
            with self.assertRaises(InvalidSplitKindError, msg=f"Expected rejection for {bad_ds!r}"):
                derive_split_kind(bad_ds)

        # Statistics fail closed on unknown split_kind without treating as iid
        bad_recs = [
            {"entrant_id": "a", "dataset_id": "d1", "stage": "stage_b_confirmatory", "task_type": "binary", "split_kind": "UNKNOWN", "seed": 303, "state": "COMPLETED", "skill_score": 0.8},
            {"entrant_id": "b", "dataset_id": "d1", "stage": "stage_b_confirmatory", "task_type": "binary", "split_kind": "iid", "seed": 303, "state": "COMPLETED", "skill_score": 0.7},
        ]
        res = compute_gc2_leaderboards_and_verdict(bad_recs, eligible_entrants=["a", "b"])
        self.assertEqual(res["verdict"], "INCOMPLETE")
        self.assertTrue(res["has_invalid_split_kind_records"])
        self.assertEqual(res["invalid_split_kind_record_count"], 1)

    def test_frozen_manifest_propagates_all_22_beyond_iid_split_kinds(self) -> None:
        manifest_path = REPO_ROOT / "docs" / "championship" / "global-v2" / "dataset_staging_manifest.json"
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        datasets = doc["datasets"]
        self.assertEqual(len(datasets), 62)

        stage_a = [d for d in datasets if d["stage"] == "stage_a_screening"]
        stage_b = [d for d in datasets if d["stage"] == "stage_b_confirmatory"]
        ctrl = AdaptiveBenchmarkController(campaign_id="TEST-MANIFEST-PROP")
        jobs_a = ctrl.plan_stage_schedule(
            stage="stage_a_screening",
            datasets=stage_a,
            seeds=[101],
            entrants=[{"entrant_id": "e1"}],
        )
        jobs_b = ctrl.plan_stage_schedule(
            stage="stage_b_confirmatory",
            datasets=stage_b,
            seeds=[303],
            entrants=[{"entrant_id": "e1"}],
        )
        all_jobs = jobs_a + jobs_b
        beyond_iid = [j for j in all_jobs if j.split_kind in ("temporal", "grouped", "shift")]
        self.assertEqual(len([j for j in jobs_a if j.split_kind != "iid"]), 12)
        self.assertEqual(len([j for j in jobs_b if j.split_kind != "iid"]), 10)
        self.assertEqual(len(beyond_iid), 22)
        for j in all_jobs:
            self.assertIn(j.split_kind, {"iid", "temporal", "grouped", "shift"})

    def test_statistics_fail_closed_on_leakage_error_class_and_wall_time_all_attempts(self) -> None:
        records = [
            {"entrant_id": "a", "dataset_id": "d1", "stage": "stage_b_confirmatory", "task_type": "binary", "split_kind": "iid", "seed": 303, "state": "COMPLETED", "skill_score": 0.8, "train_time_s": 10.0, "budget_s": 60.0},
            {"entrant_id": "b", "dataset_id": "d1", "stage": "stage_b_confirmatory", "task_type": "binary", "split_kind": "iid", "seed": 303, "state": "FAILED", "error_class": "LEAKAGE_VIOLATION", "train_time_s": 0.0, "budget_s": 60.0},
        ]
        res = compute_gc2_leaderboards_and_verdict(records, eligible_entrants=["a", "b"])
        self.assertEqual(res["verdict"], "INVALIDATED")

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

    # --- GC2-FIX-002: Stage C Perturbation Provenance & Stage D Contract ---

    def _setup_referee_fixture(self, root: Path, digest: str, *, stage_c_verifiers=None):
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
        return RemoteRefereeClient(
            control_plane_url="http://127.0.0.1:8787",
            referee_token="tok_" + "x" * 30,
            repo_root=root,
            staging_dir=root / "staged",
            evidence_root=root / "ev",
            referee_id="test_ref",
            allow_insecure_http=True,
            stage_c_verifiers=stage_c_verifiers,
        )

    def test_stage_c_production_registry_explicitly_not_implemented(self) -> None:
        self.assertEqual(len(STAGE_C_CONDITION_IMPLEMENTATION_STATUS), 8)
        for cid, status in STAGE_C_CONDITION_IMPLEMENTATION_STATUS.items():
            self.assertEqual(status, "SPECIFIED_NOT_IMPLEMENTED", f"Unexpected status for {cid}")

    def test_remote_referee_stage_c_provenance_enforcement_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            digest = "sha256:" + "b" * 64
            fake_ds = {
                "stage": "stage_a_screening",
                "task_type": "binary",
                "primary_metric": "roc_auc",
                "content_sha256": "a" * 64,
                "y_train": np.asarray([0, 0, 0, 1, 1, 1]),
                "y_test": np.asarray([0, 1]),
            }
            cfg = {"noise_fraction": 0.10, "scope": "train_only"}
            cfg_digest, verifier = _make_test_deterministic_verifier(cfg)

            # Determinism: identical condition + seed => identical digest; different seed => different digest.
            v_s1_a = verifier(
                ds_data=fake_ds,
                condition_id="label_noise_10pct_train_only",
                perturbation_id="label_flip_uniform",
                perturbation_version="1.0.0",
                perturbation_seed=12345,
                transformation_config_digest=cfg_digest,
            )
            v_s1_b = verifier(
                ds_data=fake_ds,
                condition_id="label_noise_10pct_train_only",
                perturbation_id="label_flip_uniform",
                perturbation_version="1.0.0",
                perturbation_seed=12345,
                transformation_config_digest=cfg_digest,
            )
            v_s2 = verifier(
                ds_data=fake_ds,
                condition_id="label_noise_10pct_train_only",
                perturbation_id="label_flip_uniform",
                perturbation_version="1.0.0",
                perturbation_seed=99999,
                transformation_config_digest=cfg_digest,
            )
            self.assertEqual(v_s1_a["perturbed_content_sha256"], v_s1_b["perturbed_content_sha256"])
            self.assertNotEqual(v_s1_a["perturbed_content_sha256"], v_s2["perturbed_content_sha256"])
            self.assertNotEqual(v_s1_a["perturbed_content_sha256"], fake_ds["content_sha256"])

            pert_sha = v_s1_a["perturbed_content_sha256"]
            prov_base = {
                "condition_id": "label_noise_10pct_train_only",
                "perturbation_id": "label_flip_uniform",
                "perturbation_version": "1.0.0",
                "perturbation_seed": 12345,
                "source_dataset_sha256": fake_ds["content_sha256"],
                "perturbed_content_sha256": pert_sha,
                "transformation_scope": "train_only",
                "transformation_config_digest": cfg_digest,
            }

            def _build_pair(prov_task: dict, prov_art: dict, entrant_id: str = "e1"):
                art = {
                    "task_id": "t1",
                    "campaign_id": "c1",
                    "officiality": "OFFICIAL_SANDBOXED",
                    "stage": "stage_c_robustness",
                    "worker_id": "w1",
                    "lease_id": "l1",
                    "entrant_id": entrant_id,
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
                    "dataset_content_sha256": fake_ds["content_sha256"],
                    "y_test_pred": [0, 1],
                    "y_test_proba": [[0.9, 0.1], [0.1, 0.9]],
                    "train_time_s": 1.0,
                    "peak_rss_mb": 100.0,
                    **prov_art,
                }
                art["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(art)
                task = {
                    **{k: art[k] for k in ("task_id", "campaign_id", "officiality", "stage", "worker_id", "lease_id", "entrant_id", "dataset_id", "task_type", "primary_metric", "attempt_number", "seed", "prediction_artifact_sha256")},
                    "approved_image_digest": digest,
                    "artifact_sha256": "c" * 64,
                    **prov_task,
                }
                return task, art

            # 1. Default Referee (empty registry) MUST reject unregistered Stage C condition!
            cli_default = self._setup_referee_fixture(root, digest)
            t_ok, a_ok = _build_pair(prov_base, prov_base)
            with mock.patch("amde.arena.gc2.remote_referee.load_staged_dataset_splits", return_value=fake_ds):
                with self.assertRaises(RemoteArtifactIntegrityError):
                    cli_default.validate_and_score_claimed_artifact(task=t_ok, artifact=a_ok, artifact_bytes_sha256="c" * 64)

            # 2. Referee WITH registered deterministic verifier accepts valid Stage C provenance.
            cli_reg = self._setup_referee_fixture(
                root,
                digest,
                stage_c_verifiers={("label_noise_10pct_train_only", "1.0.0"): verifier},
            )
            with mock.patch("amde.arena.gc2.remote_referee.load_staged_dataset_splits", return_value=fake_ds):
                res = cli_reg.validate_and_score_claimed_artifact(task=t_ok, artifact=a_ok, artifact_bytes_sha256="c" * 64)
                self.assertEqual(res["state"], "COMPLETED")
                self.assertEqual(res["skill_score"], 1.0)
                self.assertTrue(res["evidence_payload"]["stage_c_provenance"]["independently_verified"])
                self.assertEqual(res["evidence_payload"]["stage_c_provenance"]["perturbed_content_sha256"], pert_sha)

            # 3. Same frozen transformation applies identically across multiple entrants in a cohort.
            (root / "docker" / "gc2" / "image_manifest.json").write_text(
                json.dumps({
                    "images": [
                        {"entrant_id": "e1", "image_tag": "amde/gc2-e1:test", "image_digest": digest, "container_smoke_passed": True, "predictive_qualified": True},
                        {"entrant_id": "e2", "image_tag": "amde/gc2-e2:test", "image_digest": digest, "container_smoke_passed": True, "predictive_qualified": True},
                    ]
                }),
                encoding="utf-8",
            )
            t_e2, a_e2 = _build_pair(prov_base, prov_base, entrant_id="e2")
            with mock.patch("amde.arena.gc2.remote_referee.load_staged_dataset_splits", return_value=fake_ds):
                res_e2 = cli_reg.validate_and_score_claimed_artifact(task=t_e2, artifact=a_e2, artifact_bytes_sha256="c" * 64)
                self.assertEqual(
                    res_e2["evidence_payload"]["stage_c_provenance"]["perturbed_content_sha256"],
                    res["evidence_payload"]["stage_c_provenance"]["perturbed_content_sha256"],
                )

            # 4. Mandatory negative cases: missing condition_id, seed, perturbed digest, wrong condition/seed/source/digest, unchanged source.
            for missing_key in ("condition_id", "perturbation_seed", "perturbed_content_sha256"):
                p_bad = dict(prov_base)
                p_bad.pop(missing_key)
                tb, ab = _build_pair(prov_base, p_bad)
                with mock.patch("amde.arena.gc2.remote_referee.load_staged_dataset_splits", return_value=fake_ds):
                    with self.assertRaises(RemoteArtifactIntegrityError, msg=f"Missing {missing_key} must fail"):
                        cli_reg.validate_and_score_claimed_artifact(task=tb, artifact=ab, artifact_bytes_sha256="c" * 64)

            # Wrong condition
            tb, ab = _build_pair(prov_base, dict(prov_base, condition_id="outliers_5pct_8iqr_train_only"))
            with mock.patch("amde.arena.gc2.remote_referee.load_staged_dataset_splits", return_value=fake_ds):
                with self.assertRaises(RemoteArtifactIntegrityError):
                    cli_reg.validate_and_score_claimed_artifact(task=tb, artifact=ab, artifact_bytes_sha256="c" * 64)

            # Wrong seed
            tb, ab = _build_pair(prov_base, dict(prov_base, perturbation_seed=99999))
            with mock.patch("amde.arena.gc2.remote_referee.load_staged_dataset_splits", return_value=fake_ds):
                with self.assertRaises(RemoteArtifactIntegrityError):
                    cli_reg.validate_and_score_claimed_artifact(task=tb, artifact=ab, artifact_bytes_sha256="c" * 64)

            # Wrong source hash -> leakage error
            tb, ab = _build_pair(
                dict(prov_base, source_dataset_sha256="d" * 64),
                dict(prov_base, source_dataset_sha256="d" * 64),
            )
            with mock.patch("amde.arena.gc2.remote_referee.load_staged_dataset_splits", return_value=fake_ds):
                with self.assertRaises(RemoteLeakageViolationError):
                    cli_reg.validate_and_score_claimed_artifact(task=tb, artifact=ab, artifact_bytes_sha256="c" * 64)

            # Transformed-data digest mismatch against independent verifier (even when task & artifact agree!)
            tb, ab = _build_pair(
                dict(prov_base, perturbed_content_sha256="f" * 64),
                dict(prov_base, perturbed_content_sha256="f" * 64),
            )
            with mock.patch("amde.arena.gc2.remote_referee.load_staged_dataset_splits", return_value=fake_ds):
                with self.assertRaises(RemoteArtifactIntegrityError):
                    cli_reg.validate_and_score_claimed_artifact(task=tb, artifact=ab, artifact_bytes_sha256="c" * 64)

            # Source data reused without transformation (perturbed == source) MUST fail closed!
            tb, ab = _build_pair(
                dict(prov_base, perturbed_content_sha256=fake_ds["content_sha256"]),
                dict(prov_base, perturbed_content_sha256=fake_ds["content_sha256"]),
            )
            with mock.patch("amde.arena.gc2.remote_referee.load_staged_dataset_splits", return_value=fake_ds):
                with self.assertRaises(RemoteArtifactIntegrityError):
                    cli_reg.validate_and_score_claimed_artifact(task=tb, artifact=ab, artifact_bytes_sha256="c" * 64)

            # 5. Stage B dataset reused in Stage C MUST still fail closed as leakage!
            fake_ds_b = dict(fake_ds, stage="stage_b_confirmatory")
            with mock.patch("amde.arena.gc2.remote_referee.load_staged_dataset_splits", return_value=fake_ds_b):
                with self.assertRaises(RemoteLeakageViolationError):
                    cli_reg.validate_and_score_claimed_artifact(task=t_ok, artifact=a_ok, artifact_bytes_sha256="c" * 64)

    def test_remote_referee_stage_d_provenance_contract(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            digest = "sha256:" + "b" * 64
            cli = self._setup_referee_fixture(root, digest)
            fake_ds = {
                "stage": "stage_a_screening",
                "task_type": "binary",
                "primary_metric": "roc_auc",
                "content_sha256": "a" * 64,
                "y_train": np.asarray([0, 0, 1, 1]),
                "y_test": np.asarray([0, 1]),
            }

            def _make_d(replay_case: str | None, clean_verified: bool = True):
                art = {
                    "task_id": "td1",
                    "campaign_id": "c1",
                    "officiality": "OFFICIAL_SANDBOXED",
                    "stage": "stage_d_independent_replay",
                    "worker_id": "w_clean",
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
                    "source_dataset_sha256": "a" * 64,
                    "replay_clean_worker_verified": clean_verified,
                    "y_test_pred": [0, 1],
                    "y_test_proba": [[0.9, 0.1], [0.1, 0.9]],
                    "train_time_s": 1.0,
                    "peak_rss_mb": 100.0,
                }
                if replay_case is not None:
                    art["replay_case_id"] = replay_case
                art["prediction_artifact_sha256"] = compute_prediction_artifact_sha256(art)
                task = {
                    **{k: art[k] for k in ("task_id", "campaign_id", "officiality", "stage", "worker_id", "lease_id", "entrant_id", "dataset_id", "task_type", "primary_metric", "attempt_number", "seed", "prediction_artifact_sha256")},
                    "approved_image_digest": digest,
                    "artifact_sha256": "c" * 64,
                    "source_dataset_sha256": "a" * 64,
                }
                if replay_case is not None:
                    task["replay_case_id"] = replay_case
                return task, art

            td_ok, ad_ok = _make_d("clean_worker_replay_iid_classification", True)
            with mock.patch("amde.arena.gc2.remote_referee.load_staged_dataset_splits", return_value=fake_ds):
                res = cli.validate_and_score_claimed_artifact(task=td_ok, artifact=ad_ok, artifact_bytes_sha256="c" * 64)
                self.assertEqual(res["state"], "COMPLETED")
                self.assertEqual(res["evidence_payload"]["stage_d_provenance"]["replay_case_id"], "clean_worker_replay_iid_classification")
                self.assertTrue(res["evidence_payload"]["stage_d_provenance"]["clean_worker_verified"])

            # Missing replay_case_id, unapproved case, or unverified clean worker -> rejected
            for case, clean_flag in (
                (None, True),
                ("unapproved_replay_case", True),
                ("clean_worker_replay_iid_classification", False),
            ):
                tb, ab = _make_d(case, clean_flag)
                with mock.patch("amde.arena.gc2.remote_referee.load_staged_dataset_splits", return_value=fake_ds):
                    with self.assertRaises(RemoteArtifactIntegrityError):
                        cli.validate_and_score_claimed_artifact(task=tb, artifact=ab, artifact_bytes_sha256="c" * 64)

            # Stage B dataset reused in Stage D MUST fail closed as leakage!
            fake_ds_b = dict(fake_ds, stage="stage_b_confirmatory")
            with mock.patch("amde.arena.gc2.remote_referee.load_staged_dataset_splits", return_value=fake_ds_b):
                with self.assertRaises(RemoteLeakageViolationError):
                    cli.validate_and_score_claimed_artifact(task=td_ok, artifact=ad_ok, artifact_bytes_sha256="c" * 64)


if __name__ == "__main__":
    unittest.main()
