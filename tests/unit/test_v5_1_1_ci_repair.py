"""Focused regression tests for AMDE v5.1.1 post-push GitHub CI repair."""

from __future__ import annotations

import copy
import gc
import importlib.util
import random
import shutil
import sys
import tempfile
import threading
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
from sklearn.datasets import load_breast_cancer

import amde
import amde.wrapper as wrapper_mod
from amde.core.contracts import Candidate
from amde.core.identity import compute_candidate_hash
from amde.engine import AMDE4Engine, _cleanup_engine_resources
from amde.ledger.event_ledger import EventLedger
from amde.space.search_space import SearchSpace
from amde.wrapper import AMDEClassifier, DynamicStackingEnsemble


def _build_controlled_candidates(n_features: int) -> list[Candidate]:
    """Samples valid diverse candidates cleanly from SearchSpace for deterministic stacking tests."""
    ss = SearchSpace(n_features=n_features, is_classification=True)
    linear_cands: list[Candidate] = []
    rf_cand: Candidate | None = None
    seen_hashes: set[str] = set()

    for seed in range(501):
        cand = ss.sample_random(random.Random(seed))
        fam = cand.genome.get("model", {}).get("family")
        if (
            fam == "linear"
            and cand.genome.get("model", {}).get("penalty") == "l2"
            and cand.genome.get("preprocessing", {}).get("scaler") == "standard"
            and len(linear_cands) < 2
            and cand.canonical_hash not in seen_hashes
        ):
            seen_hashes.add(cand.canonical_hash)
            linear_cands.append(cand)
        elif fam == "tree_ensemble" and cand.genome.get("model", {}).get("ensemble_type") == "random_forest" and rf_cand is None:
            genome = copy.deepcopy(cand.genome)
            genome["model"]["n_estimators"] = 20
            genome["model"]["max_depth"] = 4
            c_hash = compute_candidate_hash(genome)
            if c_hash not in seen_hashes:
                seen_hashes.add(c_hash)
                rf_cand = Candidate(
                    genome=genome,
                    canonical_hash=c_hash,
                    generation=0,
                    strategy_used="deterministic_test",
                    parent_hashes=(),
                )
        if len(linear_cands) >= 2 and rf_cand is not None:
            break

    assert len(linear_cands) >= 2 and rf_cand is not None, "Failed to sample controlled diverse candidates"
    return [linear_cands[0], rf_cand, linear_cands[1]]


class V511CIRepairTests(unittest.TestCase):
    """Regression suite covering Defects A, B, and C from CI run 46100700700."""

    def test_version_alignment_supports_python310_tomli_fallback(self) -> None:
        """DEFECT A: pyproject declares conditional tomli for <3.11 and fallback parser path works."""
        if sys.version_info >= (3, 11):
            import tomllib as _toml
        else:
            import tomli as _toml

        repo_root = Path(__file__).resolve().parents[2]
        pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
        parsed = _toml.loads(pyproject_text)

        dev_deps = parsed["project"]["optional-dependencies"]["dev"]
        self.assertTrue(
            any("tomli" in dep and "python_version < '3.11'" in dep for dep in dev_deps),
            f"Missing conditional tomli dev dependency in {dev_deps}",
        )
        expected_root_ver = "8.0.2.dev0" if (repo_root / "manifests" / "v8.0.0" / "SHA256SUMS_V8.txt").is_file() else amde.__version__
        self.assertEqual(parsed["project"]["version"], expected_root_ver)
        self.assertEqual(amde.__version__, "7.1.1")

        # Exercise the Python < 3.11 branch deterministically even when running on 3.11+.
        hardening_path = Path(__file__).with_name("test_amde4_hardening_regressions.py")
        spec = importlib.util.spec_from_file_location("amde_hardening_mod", hardening_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        fake_tomli = types.ModuleType("tomli")
        fake_tomli.loads = _toml.loads
        with (
            mock.patch.object(sys, "version_info", (3, 10, 14, "final", 0)),
            mock.patch.dict(sys.modules, {"tomli": fake_tomli}),
        ):
            mod.TestAMDE4HardeningRegressions("test_def16_version_alignment").test_def16_version_alignment()

    def test_deterministic_stacking_activation_success(self) -> None:
        """DEFECT B (STACKING_SUCCESS): Controlled fast search reliably activates stacking."""
        X, y = load_breast_cancer(return_X_y=True)
        controlled_cands = _build_controlled_candidates(X.shape[1])

        clf = AMDEClassifier(
            time_budget=60,
            max_evaluations=3,
            seed=42,
            use_stacking=True,
            stacking_k=3,
        )
        from sklearn.exceptions import ConvergenceWarning

        with (
            mock.patch.object(wrapper_mod, "select_top_diverse_candidates", return_value=controlled_cands),
            warnings.catch_warnings(record=True) as captured_warnings,
        ):
            warnings.simplefilter("always", ConvergenceWarning)
            clf.fit(X, y)

        conv_warnings = [w for w in captured_warnings if issubclass(w.category, ConvergenceWarning)]
        self.assertEqual(
            conv_warnings,
            [],
            f"Unexpected ConvergenceWarning(s) during stacking fit: {[str(w.message) for w in conv_warnings]}",
        )

        self.assertTrue(clf.is_fitted_)
        self.assertTrue(clf.is_stacking_active_, f"Expected STACKING_SUCCESS; ledger={clf.budget_ledger_}")
        self.assertGreaterEqual(clf.stacking_models_count_, 2)
        self.assertIsInstance(clf.best_estimator_, DynamicStackingEnsemble)
        self.assertEqual(
            clf.best_estimator_.meta_learner.n_features_in_,
            clf.stacking_models_count_ * clf.n_classes_,
        )

        preds = clf.predict(X[:12])
        self.assertEqual(preds.shape, (12,))
        probas = clf.predict_proba(X[:12])
        self.assertEqual(probas.shape, (12, 2))
        self.assertTrue(np.all(np.isfinite(probas)))
        np.testing.assert_allclose(probas.sum(axis=1), np.ones(12), atol=1e-4)

    def test_low_budget_incumbent_fallback_due_to_budget(self) -> None:
        """DEFECT B (VALID_INCUMBENT_FALLBACK_DUE_TO_BUDGET): Tight budget/insufficient diverse candidates falls back safely."""
        X, y = load_breast_cancer(return_X_y=True)
        controlled_cands = _build_controlled_candidates(X.shape[1])

        clf = AMDEClassifier(
            time_budget=1,
            max_evaluations=3,
            seed=42,
            use_stacking=True,
            stacking_k=3,
        )
        with mock.patch.object(wrapper_mod, "select_top_diverse_candidates", return_value=[controlled_cands[0]]):
            clf.fit(X, y)

        self.assertTrue(clf.is_fitted_)
        self.assertFalse(clf.is_stacking_active_)
        self.assertEqual(clf.stacking_models_count_, 1)
        preds = clf.predict(X[:10])
        self.assertEqual(preds.shape, (10,))
        probas = clf.predict_proba(X[:10])
        self.assertEqual(probas.shape, (10, 2))
        self.assertTrue(np.all(np.isfinite(probas)))
        np.testing.assert_allclose(probas.sum(axis=1), np.ones(10), atol=1e-4)

    def test_partial_refit_slice_aligns_stacking_meta_learner(self) -> None:
        """Ensures partial refit during OOF stacking realigns meta-learner input feature slice."""
        X, y = load_breast_cancer(return_X_y=True)
        controlled_cands = _build_controlled_candidates(X.shape[1])

        orig_build_fit = wrapper_mod._build_and_fit_single_pipeline
        full_refit_calls = {"count": 0}

        def _failing_third_full_refit(cand, fit_X, fit_y, *args, **kwargs):
            # Only intercept full-data refits (len(fit_X) == len(X)), allow CV folds to succeed.
            if len(fit_X) == len(X):
                full_refit_calls["count"] += 1
                if full_refit_calls["count"] == 3:
                    return None
            return orig_build_fit(cand, fit_X, fit_y, *args, **kwargs)

        clf = AMDEClassifier(time_budget=60, max_evaluations=3, seed=42, use_stacking=True, stacking_k=3)
        with (
            mock.patch.object(wrapper_mod, "select_top_diverse_candidates", return_value=controlled_cands),
            mock.patch.object(wrapper_mod, "_build_and_fit_single_pipeline", side_effect=_failing_third_full_refit),
        ):
            clf.fit(X, y)

        self.assertTrue(clf.is_fitted_)
        self.assertTrue(clf.is_stacking_active_)
        self.assertEqual(clf.stacking_models_count_, 2)
        expected_feats = 2 * clf.n_classes_
        self.assertEqual(clf.best_estimator_.meta_learner.n_features_in_, expected_feats)
        meta_feats = clf.best_estimator_._get_base_meta_features(X[:5].astype(np.float32))
        self.assertEqual(meta_feats.shape[1], expected_feats)
        meta_proba = clf.best_estimator_.meta_learner.predict_proba(meta_feats)
        self.assertEqual(meta_proba.shape, (5, clf.n_classes_))

    def test_engine_explicit_and_repeated_close_lifecycle(self) -> None:
        """DEFECT C: Explicit close flushes, stops worker, closes DB, deletes temp dir, and is idempotent."""
        engine = AMDE4Engine(n_features=4, is_classification=True, seed=7)
        temp_dir_path = Path(engine._temp_ledger_dir.name)
        self.assertTrue(temp_dir_path.exists())

        engine.ledger.append_event("ev_1", "exp_close_1", "started", {"ok": True})
        engine.close()

        self.assertTrue(engine.ledger.is_closed)
        self.assertFalse(engine.ledger.is_worker_alive)
        self.assertFalse(temp_dir_path.exists())

        # Repeated close must be a safe, idempotent no-op
        engine.close()
        engine.ledger.close()

    def test_engine_external_ledger_path_closed_not_deleted(self) -> None:
        """DEFECT C: External ledger_path is flushed and closed cleanly without deleting the file."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            ext_db = Path(tmp_dir) / "caller_owned.db"
            engine = AMDE4Engine(n_features=4, is_classification=True, seed=9, ledger_path=ext_db)
            engine.ledger.append_event("ev_ext_1", "exp_ext", "step", {"val": 123})
            engine.close()

            self.assertTrue(engine.ledger.is_closed)
            self.assertFalse(engine.ledger.is_worker_alive)
            self.assertTrue(ext_db.exists(), "Caller-owned external ledger file must not be deleted")

            # Verify written event persisted cleanly and reopen/close releases handles for TemporaryDirectory exit
            verify_ledger = EventLedger(ext_db)
            try:
                valid, msg = verify_ledger.verify_chain()
                self.assertTrue(valid, msg)
                self.assertEqual(len(verify_ledger.get_events("exp_ext")), 1)
            finally:
                verify_ledger.close()

    def test_engine_gc_finalizer_cleans_up_without_warnings(self) -> None:
        """DEFECT C: Finalizer closes ledger worker before deleting temporary directory on GC."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            engine = AMDE4Engine(n_features=4, is_classification=True, seed=11)
            temp_dir_path = Path(engine._temp_ledger_dir.name)
            engine.ledger.append_event("ev_gc_1", "exp_gc", "step", {"x": 1})
            self.assertTrue(temp_dir_path.exists())
            del engine
            gc.collect()

        self.assertFalse(temp_dir_path.exists())
        cleanup_warns = [
            w for w in caught
            if issubclass(w.category, ResourceWarning)
            or "NotADirectoryError" in str(w.message)
            or "WinError 267" in str(w.message)
        ]
        self.assertEqual(cleanup_warns, [], f"Unexpected cleanup warnings: {cleanup_warns}")

    def test_cleanup_refuses_directory_removal_when_worker_fails_to_stop(self) -> None:
        """DEFECT C: Never delete temp storage directory while EventLedger worker refuses to stop."""
        with tempfile.TemporaryDirectory() as parent_tmp:
            managed_tmp = tempfile.TemporaryDirectory(dir=parent_tmp, prefix="guarded_ledger_")
            db_path = Path(managed_tmp.name) / "guarded.db"
            ledger = EventLedger(db_path)
            try:
                ledger.append_event("ev_guard", "exp_guard", "step", {"v": 1})
                ledger.flush()
                with mock.patch.object(ledger, "close", side_effect=RuntimeError("stuck worker")):
                    with self.assertRaises(RuntimeError):
                        _cleanup_engine_resources(ledger, managed_tmp, raise_on_failure=True)
                self.assertTrue(
                    Path(managed_tmp.name).exists(),
                    "Storage directory must NOT be deleted while EventLedger close fails / worker may be active",
                )
            finally:
                ledger.close()
                if Path(managed_tmp.name).exists():
                    shutil.rmtree(managed_tmp.name, ignore_errors=False)

    def test_flush_does_not_deadlock_when_writer_dead(self) -> None:
        """DEFECT C: flush() raises RuntimeError instead of deadlocking when writer thread stops prematurely."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "dead_writer.db"
            ledger = EventLedger(db_path)
            ledger._write_queue.put(None)
            ledger._worker_thread.join(timeout=5.0)
            self.assertFalse(ledger.is_worker_alive)

            ledger.append_event("dead_1", "exp_dead", "step", {"k": 1})

            outcome: dict[str, Exception | None] = {"exc": None}

            def _run_flush() -> None:
                try:
                    ledger.flush()
                except Exception as exc:
                    outcome["exc"] = exc

            t = threading.Thread(target=_run_flush)
            t.start()
            t.join(timeout=5.0)
            self.assertFalse(t.is_alive(), "flush() deadlocked when background writer thread was dead")
            self.assertIsInstance(outcome["exc"], RuntimeError)

            # close() must also complete promptly without hanging
            ledger.close()
            self.assertTrue(ledger.is_closed)


if __name__ == "__main__":
    unittest.main()
