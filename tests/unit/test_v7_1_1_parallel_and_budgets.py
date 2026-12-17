"""Black-box acceptance tests for R3 / M2: capabilities, parallel orchestration & budget enforcement."""

from __future__ import annotations

import os
import time
import unittest
from unittest.mock import patch

import numpy as np

from amde.core.contracts import (
    Candidate,
    EvaluationRequest,
    FidelityLevel,
    ResourceBudget,
)
from amde.engine import AMDE4Engine
from amde.evaluation.pipeline import StandardEvaluationPipeline
from amde.models.capabilities import (
    BackendCapability,
    cpu_only_capability_scope,
    discover_backend_capabilities,
    get_backend_capabilities,
    probe_cuda_gpu_backends,
    set_cached_cuda_probe,
)
from amde.v7.runtime import ThreadBudgetPolicy, configure_nested_parallelism
from amde.wrapper import AMDEClassifier


EXPECTED_FAMILIES = (
    "hist_gradient_boosting",
    "gradient_boosting",
    "random_forest",
    "linear",
    "mlp",
    "kernel_svc",
    "lgbm",
    "xgboost",
    "catboost",
)


class V711ParallelAndBudgetsTests(unittest.TestCase):
    def test_backend_capability_registry_covers_all_families(self) -> None:
        cpu_only_families = {
            "hist_gradient_boosting",
            "gradient_boosting",
            "random_forest",
            "linear",
            "mlp",
            "kernel_svc",
            "lgbm",
        }
        probe = probe_cuda_gpu_backends(refresh=True)
        caps = discover_backend_capabilities(refresh=True)
        for family in EXPECTED_FAMILIES:
            with self.subTest(family=family):
                self.assertIn(family, caps)
                cap = caps[family]
                self.assertIsInstance(cap, BackendCapability)
                self.assertIn("classification", cap.tasks)
                self.assertIn("regression", cap.tasks)
                self.assertTrue(cap.supports_cpu)
                if family in cpu_only_families:
                    self.assertFalse(cap.supports_gpu)
                    self.assertEqual(cap.execution_level, "L0")
                elif family == "xgboost":
                    self.assertEqual(cap.supports_gpu, bool(probe.get("xgboost_gpu", False)))
                elif family == "catboost":
                    self.assertEqual(cap.supports_gpu, bool(probe.get("catboost_gpu", False)))
                if not cap.installed:
                    self.assertTrue(bool(cap.availability_error))

        saved_disable = os.environ.get("AMDE_DISABLE_GPU")
        try:
            os.environ["AMDE_DISABLE_GPU"] = "1"
            set_cached_cuda_probe(None)
            with cpu_only_capability_scope():
                cpu_caps = discover_backend_capabilities(refresh=True)
            for family in EXPECTED_FAMILIES:
                self.assertFalse(cpu_caps[family].supports_gpu)
                self.assertEqual(cpu_caps[family].execution_level, "L0")
        finally:
            if saved_disable is None:
                os.environ.pop("AMDE_DISABLE_GPU", None)
            else:
                os.environ["AMDE_DISABLE_GPU"] = saved_disable
            set_cached_cuda_probe(None)
            discover_backend_capabilities(refresh=True)

    def test_hybrid_cpu_gpu_concurrent_execution_and_disable_gpu_fallback(self) -> None:
        rng = np.random.RandomState(42)
        X = rng.randn(420, 12).astype(np.float32)
        y = ((X[:, 0] * X[:, 1] + 0.5 * X[:, 2]) > 0).astype(int)

        # 1) AMDE_DISABLE_GPU=1 must degrade cleanly to L0 CPU-only
        saved_disable = os.environ.get("AMDE_DISABLE_GPU")
        try:
            os.environ["AMDE_DISABLE_GPU"] = "1"
            set_cached_cuda_probe(None)
            engine_off = AMDE4Engine(n_features=12, is_classification=True, seed=42, n_jobs=2, device="hybrid")
            try:
                res_off = engine_off.search(
                    X_train=X[:300],
                    y_train=y[:300],
                    X_val=X[300:],
                    y_val=y[300:],
                    budget=4,
                    timeout_seconds=15.0,
                )
                tel_off = res_off["polyglot_telemetry"]
                self.assertEqual(tel_off["execution_level"], "L0")
                self.assertEqual(tel_off["gpu_candidates_executed"], 0)
                self.assertGreater(tel_off["cpu_candidates_executed"], 0)
            finally:
                engine_off.close()
        finally:
            if saved_disable is None:
                os.environ.pop("AMDE_DISABLE_GPU", None)
            else:
                os.environ["AMDE_DISABLE_GPU"] = saved_disable
            set_cached_cuda_probe(None)

        # 2) Live hybrid CPU+GPU concurrent L4 execution when CUDA GPU is verified
        probe = probe_cuda_gpu_backends(refresh=True)
        if not probe.get("cuda_available"):
            self.skipTest("No verified CUDA GPU backend available for L4 hybrid execution")

        engine = AMDE4Engine(n_features=12, is_classification=True, seed=42, n_jobs=3, device="hybrid")
        try:
            res = engine.search(
                X_train=X[:300],
                y_train=y[:300],
                X_val=X[300:],
                y_val=y[300:],
                budget=8,
                timeout_seconds=25.0,
            )
            tel = res["polyglot_telemetry"]
            self.assertEqual(tel["execution_level"], "L4")
            self.assertGreater(tel["gpu_candidates_executed"], 0)
            self.assertGreater(tel["cpu_candidates_executed"], 0)
            self.assertGreater(tel["cpu_gpu_overlap_ms"], 0.0)
        finally:
            engine.close()

    def test_unavailable_backend_direct_request_fails_loudly(self) -> None:
        rng = np.random.RandomState(42)
        X_tr = rng.randn(40, 4)
        y_tr = (X_tr[:, 0] > 0).astype(int)
        X_va = rng.randn(20, 4)
        y_va = (X_va[:, 0] > 0).astype(int)

        fake_caps = dict(get_backend_capabilities())
        fake_caps["lgbm"] = BackendCapability(
            family="lgbm",
            tasks=("classification", "regression"),
            supports_multiclass=True,
            supports_single_class=False,
            supports_nan=True,
            supports_cpu=True,
            supports_gpu=False,
            installed=False,
            version=None,
            availability_error="Simulated missing libgomp.so.1",
        )
        req = EvaluationRequest(
            request_id="req-unavail-lgbm",
            candidate=Candidate(
                genome={"model": {"family": "lgbm", "params": {"n_estimators": 10}}, "preprocessing": {}},
                canonical_hash="hash-unavail-lgbm",
            ),
            dataset_id="unit",
            split_hash="split",
            seed=42,
            fidelity=FidelityLevel.full_fidelity(),
            resource_budget=ResourceBudget(max_wallclock_seconds=10.0),
        )
        pipe = StandardEvaluationPipeline(metric="balanced_accuracy", task_type="classification")
        with patch("amde.evaluation.pipeline.get_backend_capabilities", return_value=fake_caps):
            res = pipe.execute(req, X_tr, y_tr, X_va, y_va)
        self.assertEqual(res.status, "failed")
        self.assertIsNotNone(res.error_message)
        self.assertIn("libgomp", res.error_message)

    def test_concurrent_candidate_evaluation_records_worker_pids_and_phase_timings(self) -> None:
        rng = np.random.RandomState(17)
        X = rng.randn(160, 8)
        y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)

        engine = AMDE4Engine(n_features=8, is_classification=True, seed=17, n_jobs=2)
        try:
            engine.search(
                X_train=X[:110],
                y_train=y[:110],
                X_val=X[110:],
                y_val=y[110:],
                budget=6,
                timeout_seconds=12.0,
            )
            results = list(engine.evaluation_history)
            self.assertGreaterEqual(len(results), 2)
            completed = [r for r in results if r.status == "completed"]
            self.assertGreaterEqual(len(completed), 2)

            worker_pids = set()
            intervals = []
            for res in completed:
                diag = dict(res.diagnostics)
                self.assertIn("worker_pid", diag)
                self.assertIn("start_ts", diag)
                self.assertIn("end_ts", diag)
                worker_pids.add(int(diag["worker_pid"]))
                intervals.append((float(diag["start_ts"]), float(diag["end_ts"])))
                for phase_key in ("preprocess_s", "train_s", "predict_s", "eval_s"):
                    self.assertIn(phase_key, diag, f"Missing phase timing {phase_key} in {diag}")
                    self.assertGreaterEqual(float(diag[phase_key]), 0.0)

            has_multi_pid = len(worker_pids) >= 2
            has_overlap = any(
                a_start < b_end and b_start < a_end
                for i, (a_start, a_end) in enumerate(intervals)
                for j, (b_start, b_end) in enumerate(intervals)
                if i < j
            )
            self.assertTrue(
                has_multi_pid or has_overlap,
                f"Expected concurrent candidate workers (pids={worker_pids}, intervals={intervals})",
            )
        finally:
            engine.close()

    def test_thread_budget_policy_prevents_nested_oversubscription(self) -> None:
        keys = (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "LOKY_MAX_CPU_COUNT",
            "RAYON_NUM_THREADS",
        )
        saved = {k: os.environ.get(k) for k in keys}
        try:
            with patch("amde.v7.runtime.os.cpu_count", return_value=8):
                policy = configure_nested_parallelism(outer_workers=3, max_total_threads=6, apply_env=True)
            self.assertIsInstance(policy, ThreadBudgetPolicy)
            self.assertEqual(policy.total_cap, 6)
            self.assertEqual(policy.outer_workers, 3)
            self.assertEqual(policy.inner_threads, 2)
            self.assertLessEqual(policy.outer_workers * policy.inner_threads, policy.total_cap)
            for env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
                self.assertEqual(os.environ.get(env_key), "2")
            self.assertEqual(os.environ.get("RAYON_NUM_THREADS"), "3")

            with patch("amde.v7.runtime.os.cpu_count", return_value=4):
                clamped = configure_nested_parallelism(outer_workers=3, max_total_threads=6, apply_env=True)
            self.assertEqual(clamped.total_cap, 4)
            self.assertEqual(clamped.outer_workers, 3)
            self.assertEqual(clamped.inner_threads, 1)
            self.assertLessEqual(clamped.outer_workers * clamped.inner_threads, clamped.total_cap)
            for env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
                self.assertEqual(os.environ.get(env_key), "1")
            self.assertEqual(os.environ.get("RAYON_NUM_THREADS"), "3")
        finally:
            for k, old in saved.items():
                if old is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old

    def test_ultrawide_hard_wallclock_budget_enforcement(self) -> None:
        # Representative ultra-wide dataset (2000 x 1500) testing OMEGA-01/04 hard deadline preemption
        rng = np.random.RandomState(31)
        X = rng.randn(2000, 1500).astype(np.float32)
        y = (X[:, 0] - 0.5 * X[:, 1] > 0).astype(int)

        budget_s = 6
        t0 = time.monotonic()
        clf = AMDEClassifier(time_budget=budget_s, seed=31, n_jobs=1, verbose=0)
        clf.fit(X, y)
        elapsed = time.monotonic() - t0

        self.assertTrue(clf.is_fitted_)
        self.assertTrue(clf.finalization_completed_)
        self.assertTrue(clf.budget_respected_)
        self.assertLessEqual(elapsed, budget_s * 1.2 + 2.5, f"Ultra-wide fit exceeded budget: {elapsed:.2f}s")
        preds = clf.predict(X[:20])
        self.assertEqual(preds.shape, (20,))


if __name__ == "__main__":
    unittest.main()
