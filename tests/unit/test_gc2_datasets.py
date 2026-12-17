"""Unit and manifest tests for GC2 dataset staging, native categoricals, splits, and disjointness (Step 5)."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from amde.arena.gc2.budget import BudgetValidationError, validate_campaign_budget_spec
from amde.arena.gc2.datasets import (
    HONEST_HOLDOUT_STATUS,
    audit_dataset_quality,
    build_split_indices,
    is_open_licence,
    load_dataframe_preserving_dtypes,
    load_staged_dataset_splits,
    serialize_dataframe_preserving_dtypes,
)

ROOT = Path(__file__).resolve().parents[2]
GC2_DOCS = ROOT / "docs" / "championship" / "global-v2"


class GC2DatasetsTests(unittest.TestCase):
    """Tests for 62-dataset staging manifest, identity disjointness, dtype preservation, and splits."""

    def test_staging_manifest_and_yaml_are_verified_62_and_disjoint(self) -> None:
        manifest_path = GC2_DOCS / "dataset_staging_manifest.json"
        self.assertTrue(manifest_path.exists(), msg="Missing dataset_staging_manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        self.assertEqual(manifest["total_datasets"], 62)
        self.assertEqual(manifest["stage_a_count"], 32)
        self.assertEqual(manifest["stage_b_count"], 30)
        self.assertEqual(manifest["holdout_status"], HONEST_HOLDOUT_STATUS)

        datasets = manifest["datasets"]
        self.assertEqual(len(datasets), 62)

        ids = [d["dataset_id"] for d in datasets]
        tids = [d["openml_task_id"] for d in datasets]
        dids = [d["openml_data_id"] for d in datasets]
        fams = [d["dataset_family_key"] for d in datasets]
        self.assertEqual(len(set(ids)), 62)
        self.assertEqual(len(set(tids)), 62)
        self.assertEqual(len(set(dids)), 62)
        self.assertEqual(len(set(fams)), 62)

        for d in datasets:
            self.assertEqual(d["source"], "OpenML")
            self.assertTrue(is_open_licence(d["licence"]), msg=f"Non-open licence on {d['dataset_id']}: {d['licence']}")
            self.assertRegex(d["content_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(d["holdout_status"], HONEST_HOLDOUT_STATUS)
            self.assertNotIn("beyondarena", json.dumps(d).lower())
            self.assertIn("exact_train_test_row_overlap", d["leakage_audit"])
            self.assertEqual(
                d["leakage_audit"]["exact_train_test_row_overlap"],
                0,
                msg=f"Cross-split train/test duplicate overlap found on {d['dataset_id']}",
            )
            for forensic_key in (
                "exact_xy_duplicate_rows",
                "conflicting_label_feature_groups",
                "conflicting_label_rows",
                "exact_train_val_row_overlap",
            ):
                self.assertIn(forensic_key, d["leakage_audit"], msg=f"Missing {forensic_key} on {d['dataset_id']}")
            if d["category"] == "grouped_generalization":
                self.assertEqual(d["split_meta"]["group_overlap"], 0)
                self.assertGreaterEqual(d["split_meta"]["n_groups_total"], 6)
            elif d["category"] == "distribution_shift":
                self.assertGreater(d["split_meta"]["standardized_mean_shift"], 0.25)

        spec = yaml.safe_load((GC2_DOCS / "benchmark_campaign_1367.yaml").read_text(encoding="utf-8"))
        summary = validate_campaign_budget_spec(spec)
        self.assertEqual(summary["max_total_executions"], 1367)

        # OpenML data ID overlap between Stage A and Stage B must be rejected
        bad_data_overlap = copy.deepcopy(spec)
        bad_data_overlap["stages"]["stage_b_confirmatory"]["datasets"][0]["openml_data_id"] = (
            bad_data_overlap["stages"]["stage_a_screening"]["datasets"][0]["openml_data_id"]
        )
        with self.assertRaisesRegex(BudgetValidationError, "openml_data_id"):
            validate_campaign_budget_spec(bad_data_overlap)

        # Duplicate family key across stages must be rejected
        bad_fam_overlap = copy.deepcopy(spec)
        bad_fam_overlap["stages"]["stage_b_confirmatory"]["datasets"][0]["dataset_family_key"] = (
            bad_fam_overlap["stages"]["stage_a_screening"]["datasets"][0]["dataset_family_key"]
        )
        with self.assertRaisesRegex(BudgetValidationError, "dataset_family_key"):
            validate_campaign_budget_spec(bad_fam_overlap)

    def test_native_categorical_and_string_dtype_preservation(self) -> None:
        df = pd.DataFrame(
            {
                "cat_feat": pd.Categorical(["low", "med", "high", "low", "high", "med"], categories=["low", "med", "high"], ordered=True),
                "str_feat": pd.Series(["alpha", "beta", None, "gamma", "alpha", "beta"], dtype="string"),
                "num_feat": np.array([1.0, 2.5, 3.0, 4.5, 5.0, 6.5], dtype=np.float64),
                "flag_feat": [True, False, True, False, True, False],
                "target": [0, 1, 0, 1, 0, 1],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            info = serialize_dataframe_preserving_dtypes(df, Path(tmp), name="sample")
            loaded = load_dataframe_preserving_dtypes(info["parquet_path"], info["schema_path"])
            self.assertIsInstance(loaded["cat_feat"].dtype, pd.CategoricalDtype)
            self.assertTrue(loaded["cat_feat"].cat.ordered)
            self.assertEqual(list(loaded["cat_feat"].cat.categories), ["low", "med", "high"])
            self.assertTrue(pd.api.types.is_string_dtype(loaded["str_feat"].dtype))
            self.assertTrue(pd.api.types.is_bool_dtype(loaded["flag_feat"].dtype))
            self.assertRegex(info["content_sha256"], r"^[0-9a-f]{64}$")

    def test_all_five_split_generators_and_leakage_audit(self) -> None:
        rng = np.random.default_rng(77)
        n = 120
        df = pd.DataFrame(
            {
                "num": rng.normal(size=n),
                "time_step": np.arange(n, dtype=np.int64),
                "grp": np.repeat([f"G{i}" for i in range(12)], n // 12),
                "domain_x": np.linspace(0.0, 10.0, n),
                "y_cls": np.tile([0, 1], n // 2),
                "y_reg": np.linspace(1.0, 20.0, n) + rng.normal(scale=0.1, size=n),
            }
        )

        s_cls = build_split_indices(df, target_col="y_cls", task_type="binary", category="iid_classification", seed=101)
        s_reg = build_split_indices(df, target_col="y_reg", task_type="regression", category="iid_regression", seed=101)
        s_tmp = build_split_indices(df, target_col="y_reg", task_type="regression", category="temporal_generalization", seed=101, split_config={"temporal_col": "time_step"})
        s_grp = build_split_indices(df, target_col="y_cls", task_type="binary", category="grouped_generalization", seed=101, split_config={"group_col": "grp"})
        s_shf = build_split_indices(df, target_col="y_reg", task_type="regression", category="distribution_shift", seed=101, split_config={"shift_col": "domain_x"})

        for sp in (s_cls, s_reg, s_tmp, s_grp, s_shf):
            self.assertEqual(len(sp["train_idx"]) + len(sp["val_idx"]) + len(sp["test_idx"]), n)

        self.assertLessEqual(df.iloc[s_tmp["train_idx"]]["time_step"].max(), df.iloc[s_tmp["val_idx"]]["time_step"].min())
        self.assertLessEqual(df.iloc[s_tmp["val_idx"]]["time_step"].max(), df.iloc[s_tmp["test_idx"]]["time_step"].min())
        self.assertEqual(s_grp["split_meta"]["group_overlap"], 0)
        self.assertGreater(s_shf["split_meta"]["standardized_mean_shift"], 1.5)

        audit = audit_dataset_quality(df, target_col="y_cls", task_type="binary", splits=s_cls)
        self.assertEqual(audit["exact_train_test_row_overlap"], 0)
        self.assertEqual(audit["constant_columns"], [])

        # Non-integer DataFrame index on temporal_generalization must not crash
        df_str_idx = df.copy()
        df_str_idx.index = [f"row_{i}" for i in range(n)]
        s_tmp_str = build_split_indices(
            df_str_idx,
            target_col="y_reg",
            task_type="regression",
            category="temporal_generalization",
            seed=101,
            split_config={"temporal_col": "time_step"},
        )
        self.assertEqual(len(s_tmp_str["train_idx"]) + len(s_tmp_str["val_idx"]) + len(s_tmp_str["test_idx"]), n)
        self.assertEqual(df_str_idx.iloc[s_tmp_str["test_idx"]]["time_step"].max(), n - 1)

        # csv_gz fallback must preserve leading-zero and literal 'NA'/'null' strings without coercion
        df_zero = pd.DataFrame(
            {
                "zero_str": pd.Series(["001", "NA", "null", pd.NA], dtype="string"),
                "cat_num": pd.Categorical(["1", "NA", "1", None], categories=["1", "NA"]),
                "target": [0, 1, 0, 1],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            import builtins
            real_import = builtins.__import__

            def _no_pyarrow(name, *args, **kwargs):  # type: ignore[no-untyped-def]
                if name.startswith("pyarrow"):
                    raise ModuleNotFoundError("blocked pyarrow")
                return real_import(name, *args, **kwargs)

            orig_import = builtins.__import__
            builtins.__import__ = _no_pyarrow
            try:
                info = serialize_dataframe_preserving_dtypes(df_zero, Path(tmp), name="zero_csv_gz")
                loaded = load_dataframe_preserving_dtypes(info["parquet_path"], info["schema_path"])
            finally:
                builtins.__import__ = orig_import
            self.assertEqual(loaded["zero_str"].iloc[:3].tolist(), ["001", "NA", "null"])
            self.assertTrue(pd.isna(loaded["zero_str"].iloc[3]))
            self.assertEqual(loaded["cat_num"].iloc[:3].tolist(), ["1", "NA", "1"])
            self.assertTrue(pd.isna(loaded["cat_num"].iloc[3]))

    def test_integer_categorical_with_na_roundtrip_parquet_and_csv_gz(self) -> None:
        df_int = pd.DataFrame(
            {
                "int_cat": pd.Categorical([10, 20, None, 10], categories=[10, 20]),
                "target": [0, 1, 0, 1],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            info_pq = serialize_dataframe_preserving_dtypes(df_int, Path(tmp), name="int_cat_pq")
            loaded_pq = load_dataframe_preserving_dtypes(info_pq["parquet_path"], info_pq["schema_path"])
            self.assertIsInstance(loaded_pq["int_cat"].dtype, pd.CategoricalDtype)
            self.assertEqual(int(loaded_pq["int_cat"].iloc[0]), 10)
            self.assertEqual(int(loaded_pq["int_cat"].iloc[1]), 20)
            self.assertTrue(pd.isna(loaded_pq["int_cat"].iloc[2]))
            self.assertEqual(int(loaded_pq["int_cat"].iloc[3]), 10)

            import builtins
            real_import = builtins.__import__

            def _no_pyarrow(name, *args, **kwargs):  # type: ignore[no-untyped-def]
                if name.startswith("pyarrow"):
                    raise ModuleNotFoundError("blocked pyarrow")
                return real_import(name, *args, **kwargs)

            builtins.__import__ = _no_pyarrow
            try:
                info_csv = serialize_dataframe_preserving_dtypes(df_int, Path(tmp), name="int_cat_csv_gz")
                loaded_csv = load_dataframe_preserving_dtypes(info_csv["parquet_path"], info_csv["schema_path"])
            finally:
                builtins.__import__ = real_import
            self.assertIsInstance(loaded_csv["int_cat"].dtype, pd.CategoricalDtype)
            self.assertEqual(int(loaded_csv["int_cat"].iloc[0]), 10)
            self.assertEqual(int(loaded_csv["int_cat"].iloc[1]), 20)
            self.assertTrue(pd.isna(loaded_csv["int_cat"].iloc[2]))
            self.assertEqual(int(loaded_csv["int_cat"].iloc[3]), 10)

    def test_load_staged_dataset_splits_verifies_sha256_and_fails_on_tamper(self) -> None:
        df = pd.DataFrame(
            {
                "f1": np.linspace(0.0, 1.0, 50),
                "f2": pd.Categorical(["a", "b"] * 25, categories=["a", "b"]),
                "target": [0, 1] * 25,
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            stage_root = Path(tmp) / "staged"
            ds_dir = stage_root / "oml_diabetes"
            info = serialize_dataframe_preserving_dtypes(df, ds_dir, name="data")
            manifest_path = Path(tmp) / "dataset_staging_manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "datasets": [
                            {
                                "dataset_id": "oml_diabetes",
                                "task_type": "binary",
                                "category": "iid_classification",
                                "primary_metric": "roc_auc",
                                "budget_tier": "small",
                                "target_column": "target",
                                "content_sha256": info["content_sha256"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_staged_dataset_splits(
                "oml_diabetes",
                staging_dir=stage_root,
                manifest_path=manifest_path,
                seed=101,
                verify_hash=True,
            )
            self.assertEqual(loaded["content_sha256"], info["content_sha256"])
            self.assertEqual(len(loaded["X_train"]) + len(loaded["X_val"]) + len(loaded["X_test"]), 50)
            self.assertIsInstance(loaded["X_train"]["f2"].dtype, pd.CategoricalDtype)

            # Tampering manifest digest must fail closed
            manifest_path.write_text(
                json.dumps(
                    {
                        "datasets": [
                            {
                                "dataset_id": "oml_diabetes",
                                "task_type": "binary",
                                "category": "iid_classification",
                                "primary_metric": "roc_auc",
                                "budget_tier": "small",
                                "target_column": "target",
                                "content_sha256": "0" * 64,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_staged_dataset_splits(
                    "oml_diabetes",
                    staging_dir=stage_root,
                    manifest_path=manifest_path,
                    seed=101,
                    verify_hash=True,
                )

            # Missing manifest or missing dataset entry must also fail closed when verify_hash=True
            with self.assertRaises(FileNotFoundError):
                load_staged_dataset_splits(
                    "oml_diabetes",
                    staging_dir=stage_root,
                    manifest_path=None,
                    seed=101,
                    verify_hash=True,
                )
            manifest_path.write_text(json.dumps({"datasets": []}), encoding="utf-8")
            with self.assertRaises(KeyError):
                load_staged_dataset_splits(
                    "oml_diabetes",
                    staging_dir=stage_root,
                    manifest_path=manifest_path,
                    seed=101,
                    verify_hash=True,
                )


if __name__ == "__main__":
    unittest.main()
