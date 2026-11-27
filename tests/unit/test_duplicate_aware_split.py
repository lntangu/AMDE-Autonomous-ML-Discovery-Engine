"""Comprehensive Unit Tests for AMDE Duplicate-Aware Validation Splitting.

Verifies all 10 mandatory requirements:
1. Exact duplicate rows.
2. Duplicate rows with conflicting labels.
3. Missing feature values.
4. Mixed numerical and categorical data.
5. Single-class groups.
6. Severe class imbalance.
7. Small datasets where grouped stratification is difficult.
8. Deterministic reproduction using the same seed.
9. Zero group overlap across partitions.
10. No use of target labels when constructing duplicate identities.
"""

import unittest
import numpy as np
import pandas as pd

from amde.validation.split import compute_duplicate_groups, duplicate_aware_train_val_split


class TestDuplicateAwareValidation(unittest.TestCase):

    def test_01_exact_duplicate_rows(self):
        """1. Exact duplicate rows are grouped together and never separated across partitions."""
        X = np.array([
            [1.0, 2.0],
            [1.0, 2.0],  # Duplicate of 0
            [3.0, 4.0],
            [3.0, 4.0],  # Duplicate of 2
            [5.0, 6.0],
            [7.0, 8.0],
            [9.0, 10.0],
            [11.0, 12.0],
        ])
        y = np.array([0, 0, 1, 1, 0, 1, 0, 1])

        groups = compute_duplicate_groups(X)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[2], groups[3])
        self.assertNotEqual(groups[0], groups[2])

        tr, va, info = duplicate_aware_train_val_split(X, y, val_size=0.25, random_state=42)
        tr_groups = set(groups[tr])
        va_groups = set(groups[va])

        self.assertEqual(len(tr_groups & va_groups), 0)
        self.assertEqual(info["cross_partition_overlap_count"], 0)
        self.assertEqual(info["duplicate_group_count"], 2)
        self.assertEqual(info["duplicate_samples_count"], 4)

    def test_02_duplicate_rows_with_conflicting_labels(self):
        """2. Duplicate rows with conflicting labels are detected, recorded, and isolated."""
        X = np.array([
            [10.0, 20.0],
            [10.0, 20.0],  # Identical features to row 0, but OPPOSITE label!
            [30.0, 40.0],
            [50.0, 60.0],
            [70.0, 80.0],
            [90.0, 100.0],
        ])
        y = np.array([0, 1, 0, 1, 0, 1])  # Rows 0 & 1 have conflicting labels

        groups = compute_duplicate_groups(X)
        self.assertEqual(groups[0], groups[1])

        tr, va, info = duplicate_aware_train_val_split(X, y, val_size=0.33, random_state=42)
        self.assertEqual(info["conflicting_label_groups_count"], 1)
        conf_detail = info["conflicting_label_groups"][0]
        self.assertEqual(conf_detail["group_id"], groups[0])
        self.assertEqual(conf_detail["size"], 2)
        self.assertEqual(set(conf_detail["distinct_labels"]), {0, 1})

        # Ensure both rows 0 and 1 are in the same partition
        self.assertTrue((0 in tr and 1 in tr) or (0 in va and 1 in va))
        self.assertEqual(len(set(groups[tr]) & set(groups[va])), 0)

    def test_03_missing_feature_values(self):
        """3. Missing feature values (NaN, None) are canonicalized deterministically."""
        X = np.array([
            [1.0, np.nan, -0.0],
            [1.0, float("nan"), 0.0],  # Duplicate of row 0 (different NaN instance, signed zero)
            [np.nan, np.nan, 5.0],
            [np.nan, float("nan"), 5.0],  # Duplicate of row 2
            [2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0],
        ])
        y = np.array([0, 0, 1, 1, 0, 1])

        groups = compute_duplicate_groups(X)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[2], groups[3])
        self.assertNotEqual(groups[0], groups[2])

        tr, va, info = duplicate_aware_train_val_split(X, y, val_size=0.33, random_state=42)
        self.assertEqual(len(set(groups[tr]) & set(groups[va])), 0)

    def test_04_mixed_numerical_and_categorical_dataframe(self):
        """4. Mixed numerical, categorical, string, and boolean columns in DataFrames."""
        df = pd.DataFrame({
            "num_float": [1.5, -0.0, 1.5, np.nan, 2.0, 3.0],
            "num_int": [10, 20, 10, 30, 40, 50],
            "cat_str": ["alpha", "beta", "alpha", "gamma", "delta", "epsilon"],
            "flag_bool": [True, False, True, False, True, False],
        })
        y = np.array([0, 1, 0, 1, 0, 1])

        groups = compute_duplicate_groups(df)
        # Rows 0 and 2 are identical across all columns
        self.assertEqual(groups[0], groups[2])
        self.assertNotEqual(groups[0], groups[1])

        tr, va, info = duplicate_aware_train_val_split(df, y, val_size=0.33, random_state=42)
        self.assertEqual(len(set(groups[tr]) & set(groups[va])), 0)
        self.assertEqual(info["cross_partition_overlap_count"], 0)

    def test_05_single_class_groups(self):
        """5. Groups containing only a single class are handled without error."""
        X = np.arange(16).reshape(8, 2).astype(float)
        # Duplicate row 0 at row 1 (pure class 0)
        X[1] = X[0]
        # Duplicate row 2 at row 3 (pure class 1)
        X[3] = X[2]
        y = np.array([0, 0, 1, 1, 0, 1, 0, 1])

        tr, va, info = duplicate_aware_train_val_split(X, y, val_size=0.25, random_state=42)
        groups = compute_duplicate_groups(X)
        self.assertEqual(len(set(groups[tr]) & set(groups[va])), 0)
        self.assertEqual(info["conflicting_label_groups_count"], 0)

    def test_06_severe_class_imbalance(self):
        """6. Severe class imbalance (e.g. 1 minority sample among 20 samples)."""
        X = np.arange(40).reshape(20, 2).astype(float)
        # Create duplicate groups
        X[1] = X[0]
        X[3] = X[2]
        y = np.zeros(20, dtype=int)
        y[19] = 1  # Exactly 1 minority class sample

        tr, va, info = duplicate_aware_train_val_split(X, y, val_size=0.20, random_state=42)
        groups = compute_duplicate_groups(X)
        self.assertEqual(len(set(groups[tr]) & set(groups[va])), 0)
        # Verify training set contains the minority class so training doesn't fail
        self.assertIn(1, y[tr])

    def test_07_small_dataset_fallback(self):
        """7. Small datasets where grouped stratification is difficult."""
        X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
        y = np.array([0, 1, 0, 1])

        tr, va, info = duplicate_aware_train_val_split(X, y, val_size=0.25, random_state=42)
        groups = compute_duplicate_groups(X)
        self.assertEqual(len(set(groups[tr]) & set(groups[va])), 0)
        self.assertTrue(len(tr) > 0 and len(va) > 0)

    def test_08_deterministic_reproduction_same_seed(self):
        """8. Deterministic reproduction using the same seed."""
        X = np.random.default_rng(123).normal(size=(50, 4))
        # Add duplicate rows
        X[5] = X[0]
        X[15] = X[10]
        X[25] = X[20]
        y = (X[:, 0] > 0).astype(int)

        tr1, va1, info1 = duplicate_aware_train_val_split(X, y, val_size=0.20, random_state=99)
        tr2, va2, info2 = duplicate_aware_train_val_split(X, y, val_size=0.20, random_state=99)

        np.testing.assert_array_equal(tr1, tr2)
        np.testing.assert_array_equal(va1, va2)
        self.assertEqual(info1["n_groups"], info2["n_groups"])

    def test_09_zero_group_overlap_guarantee(self):
        """9. Zero group overlap across partitions strictly verified."""
        # 100 samples with 30% duplicates
        rng = np.random.default_rng(42)
        base_rows = rng.normal(size=(30, 5))
        indices = rng.choice(30, size=100)
        X = base_rows[indices]
        y = rng.choice([0, 1, 2], size=100)

        tr, va, info = duplicate_aware_train_val_split(X, y, val_size=0.25, random_state=77)
        groups = compute_duplicate_groups(X)

        tr_groups = set(groups[tr])
        va_groups = set(groups[va])
        crossover = tr_groups & va_groups

        self.assertEqual(len(crossover), 0)
        self.assertEqual(info["cross_partition_overlap_count"], 0)

    def test_10_target_independence_of_group_ids(self):
        """10. Group construction receives ONLY X and is 100% independent of target labels."""
        X = np.array([
            [1.0, 2.0],
            [1.0, 2.0],
            [3.0, 4.0],
        ])
        # Two completely different target vectors
        y1 = np.array([0, 0, 1])
        y2 = np.array([99, 42, 13])

        g_standalone = compute_duplicate_groups(X)

        # compute_duplicate_groups signature inspect: verify it does not take y
        import inspect
        sig = inspect.signature(compute_duplicate_groups)
        self.assertEqual(list(sig.parameters.keys()), ["X"])

        # Groups constructed must be identical regardless of any hypothetical y
        g1 = compute_duplicate_groups(X)
        np.testing.assert_array_equal(g_standalone, g1)

    def test_single_group_all_samples_fails_explicitly(self):
        """Bonus: Dataset where all rows are identical raises explicit ValueError (no silent fallback)."""
        X = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
        y = np.array([0, 1, 0])
        with self.assertRaises(ValueError) as ctx:
            duplicate_aware_train_val_split(X, y, val_size=0.33)
        self.assertIn("all 3 samples belong to a single identical feature group", str(ctx.exception))

    def test_11_unicode_nfc_nfd_normalization(self):
        """Finding 01: Canonicalizes Unicode text so NFC and NFD representations produce identical group IDs."""
        nfc_str = "\u00e9"         # 'é' as single code point (composed NFC)
        nfd_str = "e\u0301"        # 'e' + combining acute accent (decomposed NFD)
        self.assertNotEqual(nfc_str.encode("utf-8"), nfd_str.encode("utf-8"))

        df = pd.DataFrame({
            "text": [nfc_str, nfd_str, "other"],
            "val": [1, 1, 2],
        })
        groups = compute_duplicate_groups(df)
        self.assertEqual(groups[0], groups[1], "NFC and NFD strings failed to group identically")
        self.assertNotEqual(groups[0], groups[2])

    def test_12_exact_float_precision_representation(self):
        """Finding 02: Lossless IEEE-754 float representation distinguishes high-precision floats."""
        df = pd.DataFrame({
            "a": ["cat", "cat"],
            "b": [1.00000000001, 1.00000000002],
        })
        groups = compute_duplicate_groups(df)
        self.assertNotEqual(groups[0], groups[1], "Distinct high-precision floats collided in mixed DataFrame")

        # Test -0.0 and +0.0 normalization
        df_zeros = pd.DataFrame({"z": [-0.0, 0.0]})
        g_zeros = compute_duplicate_groups(df_zeros)
        self.assertEqual(g_zeros[0], g_zeros[1], "-0.0 and +0.0 failed to normalize to the same identity")

    def test_13_sparse_matrix_explicit_rejection(self):
        """Finding 03: Explicitly rejects SciPy sparse matrices with an informative TypeError."""
        import scipy.sparse as sp

        sparse_X = sp.csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0]]))
        y = np.array([0, 1])

        with self.assertRaises(TypeError) as ctx1:
            compute_duplicate_groups(sparse_X)
        self.assertIn("SciPy sparse matrices are not supported", str(ctx1.exception))

        with self.assertRaises(TypeError) as ctx2:
            duplicate_aware_train_val_split(sparse_X, y)
        self.assertIn("SciPy sparse matrices are not supported", str(ctx2.exception))


if __name__ == "__main__":
    unittest.main()
