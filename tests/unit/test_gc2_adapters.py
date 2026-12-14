"""Unit and local integration tests for GC2 competitor adapters (Step 3 / Section 4.4-4.5)."""

from __future__ import annotations

import importlib
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from sklearn.datasets import make_classification, make_regression

from amde.arena.gc2.adapters import (
    AMDEv71AutoMLAdapter,
    GC2_ADAPTER_REGISTRY,
    GC2FLAMLAdapter,
    GC2H2OAutoMLAdapter,
    build_gc2_adapter,
    resolve_adapter_class,
)
from amde.arena.gc2.registry import evaluate_entrant_eligibility, validate_competitor_registry

ROOT = Path(__file__).resolve().parents[2]
GC2_DOCS = ROOT / "docs" / "championship" / "global-v2"

EXPECTED_MAIN_TRACK = {
    "autogluon_tabular",
    "flaml_automl",
    "h2o_automl_oss",
    "lightautoml",
    "mljar_supervised",
    "fedot_automl",
    "tpot2_automl",
    "pycaret_core",
    "bluecast_automl",
    "amde_v7_1_automl",
}
EXPECTED_TRACK_B = {"tabicl_v2", "tabpfn_v2"}


class GC2AdaptersTests(unittest.TestCase):
    """Contract, isolation, and available-runtime integration tests for GC2 adapters."""

    def test_registry_covers_exact_10_main_and_2_track_b(self) -> None:
        self.assertEqual(set(GC2_ADAPTER_REGISTRY.keys()), EXPECTED_MAIN_TRACK | EXPECTED_TRACK_B)
        for eid in GC2_ADAPTER_REGISTRY:
            adapter = build_gc2_adapter(eid)
            self.assertEqual(adapter.entrant_id, eid)

    def test_eligible_registry_entries_resolve_and_respect_track_isolation(self) -> None:
        doc = json.loads((GC2_DOCS / "competitor_registry_draft.json").read_text(encoding="utf-8"))
        schema = json.loads((GC2_DOCS / "competitor_registry.schema.json").read_text(encoding="utf-8"))
        validate_competitor_registry(doc, schema)
        entrants = doc.get("entrants", [])
        main_ids = {
            e["entrant_id"]
            for e in entrants
            if e.get("track") == "main_complete_automl" and e.get("eligibility_status") == "ELIGIBLE"
        }
        self.assertTrue(EXPECTED_MAIN_TRACK.issubset(main_ids))
        for tb in EXPECTED_TRACK_B:
            self.assertNotIn(tb, main_ids, msg="Track B model must never appear in Main Track")

        for e in entrants:
            if e.get("eligibility_status") == "ELIGIBLE" and e.get("adapter_class"):
                cls = resolve_adapter_class(e["adapter_class"])
                self.assertEqual(cls.entrant_id, e["entrant_id"])
                audit = evaluate_entrant_eligibility(e)
                self.assertTrue(audit["computed_eligible_main_track"], msg=f"{e['entrant_id']} failed eligibility: {audit}")

    def test_all_12_adapters_return_structured_failure_on_invalid_task(self) -> None:
        X, y = make_classification(n_samples=24, n_features=6, random_state=7)
        for eid in sorted(GC2_ADAPTER_REGISTRY):
            adapter = build_gc2_adapter(eid)
            res = adapter.run_task(
                X_train=X[:12],
                y_train=y[:12],
                X_val=X[12:18],
                y_val=y[12:18],
                X_test=X[18:],
                task_type="ranking_invalid",
                seed=42,
                time_budget_s=2.0,
                max_evals=1,
                max_workers=1,
            )
            self.assertIn(
                res.status,
                {"unsupported_task", "not_installed", "incompatible", "failed"},
                msg=f"{eid} returned unexpected status={res.status}",
            )
            self.assertIsNotNone(res.error)

    def test_h2o_proprietary_version_rejected(self) -> None:
        X, y = make_classification(n_samples=30, n_features=6, random_state=11)
        fake_h2o = mock.MagicMock()
        with (
            mock.patch.dict(sys.modules, {"h2o": fake_h2o, "h2o.automl": fake_h2o}),
            mock.patch("amde.arena.gc2.adapters._pkg_version", return_value="3.48.0.1"),
        ):
            res = GC2H2OAutoMLAdapter().run_task(
                X_train=X[:18],
                y_train=y[:18],
                X_val=X[18:24],
                y_val=y[18:24],
                X_test=X[24:],
                task_type="binary",
                seed=42,
                time_budget_s=4.0,
                max_evals=1,
                max_workers=1,
            )
        self.assertIn(res.status, {"failed", "incompatible"})
        self.assertIn("3.48", str(res.error))

    def test_missing_dependency_returns_not_installed(self) -> None:
        X, y = make_classification(n_samples=24, n_features=6, random_state=3)
        orig_import = __import__

        def _block_flaml(name, *args, **kwargs):
            if name == "flaml" or name.startswith("flaml."):
                raise ImportError("No module named 'flaml'")
            return orig_import(name, *args, **kwargs)

        with mock.patch.dict(sys.modules, {"flaml": None}):
            with mock.patch("builtins.__import__", side_effect=_block_flaml):
                res = GC2FLAMLAdapter().run_task(
                    X_train=X[:12],
                    y_train=y[:12],
                    X_val=X[12:18],
                    y_val=y[12:18],
                    X_test=X[18:],
                    task_type="binary",
                    seed=42,
                    time_budget_s=2.0,
                    max_evals=1,
                    max_workers=1,
                )
        self.assertEqual(res.status, "not_installed")

    def test_amde_v71_live_binary_and_regression(self) -> None:
        Xb, yb = make_classification(n_samples=90, n_features=8, random_state=13)
        adapter = AMDEv71AutoMLAdapter()
        rb = adapter.run_task(
            X_train=Xb[:60],
            y_train=yb[:60],
            X_val=Xb[60:75],
            y_val=yb[60:75],
            X_test=Xb[75:],
            task_type="binary",
            seed=42,
            time_budget_s=5.0,
            max_evals=3,
            max_workers=1,
        )
        self.assertEqual(rb.status, "ok", msg=rb.error)
        self.assertIsNotNone(rb.y_test_proba)
        self.assertEqual(np.asarray(rb.y_test_proba).shape, (15, 2))

    def test_to_numeric_matrix_handles_nan_in_categorical_and_string_columns(self) -> None:
        import pandas as pd
        from amde.arena.gc2.adapters import _to_numeric_matrix

        df_tr = pd.DataFrame(
            {
                "cat_na": pd.Categorical(["a", None, "b", "a"], categories=["a", "b"]),
                "str_na": pd.Series(["x", pd.NA, "y", "x"], dtype="string"),
                "num": [1.0, 2.0, np.nan, 4.0],
            }
        )
        df_te = pd.DataFrame(
            {
                "cat_na": pd.Categorical(["b", None], categories=["a", "b"]),
                "str_na": pd.Series(["z_unseen", pd.NA], dtype="string"),
                "num": [5.0, 6.0],
            }
        )
        X_tr, enc = _to_numeric_matrix(df_tr)
        X_te, _ = _to_numeric_matrix(df_te, enc)
        self.assertEqual(X_tr.shape, (4, 3))
        self.assertEqual(X_te.shape, (2, 3))
        self.assertEqual(X_te[0, 1], -1.0)
        self.assertEqual(X_te[1, 0], X_tr[1, 0])
        self.assertEqual(rb.metadata.get("package_name"), "amde-automl")
        self.assertEqual(rb.metadata.get("max_workers"), 1)

        Xr, yr = make_regression(n_samples=90, n_features=8, random_state=17)
        rr = adapter.run_task(
            X_train=Xr[:60],
            y_train=yr[:60],
            X_val=Xr[60:75],
            y_val=yr[60:75],
            X_test=Xr[75:],
            task_type="regression",
            seed=42,
            time_budget_s=5.0,
            max_evals=3,
            max_workers=1,
        )
        self.assertEqual(rr.status, "ok", msg=rr.error)
        self.assertIsNone(rr.y_test_proba)
        self.assertEqual(np.asarray(rr.y_test_pred).shape, (15,))

    @unittest.skipUnless(importlib.util.find_spec("flaml") is not None, "flaml not installed in current env")
    def test_flaml_live_binary_if_installed(self) -> None:
        Xb, yb = make_classification(n_samples=90, n_features=8, random_state=21)
        rb = GC2FLAMLAdapter().run_task(
            X_train=Xb[:60],
            y_train=yb[:60],
            X_val=Xb[60:75],
            y_val=yb[60:75],
            X_test=Xb[75:],
            task_type="binary",
            seed=42,
            time_budget_s=5.0,
            max_evals=3,
            max_workers=1,
        )
        self.assertEqual(rb.status, "ok", msg=rb.error)
        self.assertIsNotNone(rb.y_test_proba)
        self.assertEqual(np.asarray(rb.y_test_proba).shape, (15, 2))

    def test_to_numeric_matrix_handles_nan_in_categorical_and_string_columns(self) -> None:
        import pandas as pd
        from amde.arena.gc2.adapters import _to_numeric_matrix

        df_tr = pd.DataFrame(
            {
                "cat_na": pd.Categorical(["a", None, "b", "a"], categories=["a", "b"]),
                "str_na": pd.Series(["x", pd.NA, "y", "x"], dtype="string"),
                "num": [1.0, 2.0, np.nan, 4.0],
            }
        )
        df_te = pd.DataFrame(
            {
                "cat_na": pd.Categorical(["b", None], categories=["a", "b"]),
                "str_na": pd.Series(["z_unseen", pd.NA], dtype="string"),
                "num": [5.0, 6.0],
            }
        )
        X_tr, enc = _to_numeric_matrix(df_tr)
        X_te, _ = _to_numeric_matrix(df_te, enc)
        self.assertEqual(X_tr.shape, (4, 3))
        self.assertEqual(X_te.shape, (2, 3))
        self.assertEqual(X_te[0, 1], -1.0)
        self.assertEqual(X_te[1, 0], X_tr[1, 0])


if __name__ == "__main__":
    unittest.main()
