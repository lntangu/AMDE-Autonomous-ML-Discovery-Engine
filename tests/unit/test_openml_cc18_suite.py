"""Unit Tests for OpenML-CC18 Benchmark Harness and Academic Paper Reporter.

Verifies:
1. OpenML-CC18 suite ID catalog integrity (72 datasets).
2. Dynamic fetching, caching, and loading.
3. Automated paper reporting calculations (Average Rank, Win/Tie/Loss, Wilcoxon).
4. Publication-ready LaTeX table generation.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from scripts.run_openml_cc18_suite import (
    OPENML_CC18_DATASET_IDS,
    get_openml_cc18_dataset_ids,
    load_cached_openml_dataset,
    append_master_result,
    read_completed_runs,
    run_benchmark_suite,
)
from scripts.generate_paper_artifacts import (
    compute_academic_metrics,
    format_latex_paper_table,
    generate_synthetic_demo_records,
    plot_convergence_curve,
)


def _write_synthetic_openml_cache(cache_dir: Path, data_id: int = 31) -> Path:
    """Create a deterministic offline cache fixture for OpenML-CC18 unit tests."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    X, y = make_classification(
        n_samples=200,
        n_features=12,
        n_informative=8,
        n_redundant=2,
        random_state=data_id,
    )
    cols = [f"f_{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=cols)
    df["class"] = y.astype(int)
    df.to_csv(cache_dir / f"dataset_{data_id}.csv", index=False)
    try:
        df.to_parquet(cache_dir / f"dataset_{data_id}.parquet", index=False)
    except ImportError:
        pass
    (cache_dir / f"dataset_{data_id}_meta.json").write_text(
        json.dumps({"target_name": "class", "dataset_name": "credit-g-synthetic-fixture"}, indent=2),
        encoding="utf-8",
    )
    return cache_dir


class OpenMLCC18SuiteTests(unittest.TestCase):
    """Test suite for OpenML-CC18 harness and paper reporting."""

    def test_openml_cc18_dataset_ids_count(self) -> None:
        """Verifies that the OpenML-CC18 catalog contains exactly 72 curated datasets."""
        self.assertEqual(len(OPENML_CC18_DATASET_IDS), 72)
        dids = get_openml_cc18_dataset_ids(suite_id=99)
        self.assertGreaterEqual(len(dids), 70)
        self.assertIn(31, dids)   # credit-g
        self.assertIn(1590, dids) # adult

    def test_master_results_append_and_resume(self) -> None:
        """Verifies incremental appending and resumption filtering in master CSV."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "test_master.csv"
            row1 = {
                "dataset_id": 31,
                "dataset_name": "credit-g",
                "n_samples": 1000,
                "n_features": 21,
                "n_classes": 2,
                "method": "amde",
                "seed": 42,
                "time_budget_s": 60,
                "test_accuracy": 0.775,
                "val_accuracy": 0.760,
                "wallclock_seconds": 15.2,
                "peak_memory_mb": 350.0,
                "status": "completed",
                "extra_info": "",
                "error_message": "",
            }
            append_master_result(csv_path, row1)
            self.assertTrue(csv_path.exists())

            completed = read_completed_runs(csv_path)
            self.assertIn((31, "amde", 42, 60), completed)
            self.assertNotIn((31, "optuna", 42, 60), completed)

    def test_academic_metrics_and_latex_table(self) -> None:
        """Verifies calculation of Average Rank, W/T/L, and LaTeX table synthesis."""
        demo_df = generate_synthetic_demo_records()
        self.assertEqual(len(demo_df), 30)  # 10 datasets * 3 methods

        metrics = compute_academic_metrics(demo_df)
        self.assertEqual(metrics["n_datasets"], 10)
        self.assertIn("amde", metrics["methods"])
        self.assertIn("flaml", metrics["methods"])
        self.assertIn("optuna", metrics["methods"])

        # Check rankings
        summaries = metrics["method_summaries"]
        self.assertIn("average_rank", summaries["amde"])
        self.assertLess(summaries["amde"]["average_rank"], summaries["optuna"]["average_rank"])

        # Check comparisons vs AMDE
        comps = metrics["comparisons_vs_amde"]
        self.assertIn("flaml", comps)
        self.assertIn("optuna", comps)
        self.assertGreaterEqual(comps["optuna"]["wins"], 0)
        self.assertIn("wilcoxon_p_value", comps["optuna"])

        # Check LaTeX formatting
        latex_str = format_latex_paper_table(metrics)
        self.assertIn(r"\begin{table*}", latex_str)
        self.assertIn(r"\end{table*}", latex_str)
        self.assertIn(r"\textbf{AMDE 4.1 (Ours)}", latex_str)
        self.assertIn(r"\toprule", latex_str)
        self.assertIn(r"\bottomrule", latex_str)

    def test_convergence_curve_plotter(self) -> None:
        """Verifies generation of publication-quality convergence curve plots (PDF & PNG)."""
        demo_df = generate_synthetic_demo_records()
        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "test_convergence.pdf"
            png_path = Path(tmp_dir) / "test_convergence.png"
            p_pdf, p_png = plot_convergence_curve(
                master_df=demo_df,
                convergence_df=None,
                dataset_name_or_id="adult",
                output_pdf_path=pdf_path,
                output_png_path=png_path,
            )
            self.assertTrue(p_pdf.exists())
            self.assertTrue(p_png.exists())
            self.assertGreater(p_pdf.stat().st_size, 1000)
            self.assertGreater(p_png.stat().st_size, 1000)

    def test_parallel_suite_execution(self) -> None:
        """Verifies parallel multiprocessing pool execution across workers using deterministic offline cache."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            cache_dir = _write_synthetic_openml_cache(tmp_path / "openml_cache", data_id=31)
            csv_path = tmp_path / "test_parallel_master.csv"
            conv_path = tmp_path / "test_convergence.csv"
            with patch.dict(os.environ, {"AMDE_OPENML_DISABLE_NETWORK": "1"}), \
                 patch("sklearn.datasets.fetch_openml", side_effect=AssertionError("fetch_openml must not be called offline")):
                run_benchmark_suite(
                    dataset_ids=[31],
                    methods=["amde"],
                    seeds=[42],
                    time_budget=3,
                    timeout_per_dataset=30,
                    n_workers=2,
                    cache_dir=cache_dir,
                    output_csv=csv_path,
                    convergence_csv=conv_path,
                    resume=False,
                )
            self.assertTrue(csv_path.exists())
            df = pd.read_csv(csv_path)
            self.assertEqual(len(df), 1)
            row = df.iloc[0]
            self.assertEqual(row["dataset_id"], 31)
            self.assertEqual(row["method"], "amde")
            self.assertEqual(row["status"], "completed")
            self.assertGreater(row["test_accuracy"], 0.50)

    def test_local_cache_loads_without_network(self) -> None:
        """Verifies load_cached_openml_dataset reads local fixtures without calling fetch_openml."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            cache_dir = _write_synthetic_openml_cache(Path(tmp_dir) / "openml_cache", data_id=31)
            with patch.dict(os.environ, {"AMDE_OPENML_DISABLE_NETWORK": "1"}), \
                 patch("sklearn.datasets.fetch_openml", side_effect=AssertionError("fetch_openml must not be called")):
                X, y, name = load_cached_openml_dataset(31, cache_dir=cache_dir)
            self.assertEqual(name, "credit-g-synthetic-fixture")
            self.assertEqual(X.shape, (200, 12))
            self.assertEqual(len(np.unique(y)), 2)

    def test_missing_dataset_records_dataset_fetch_error(self) -> None:
        """Verifies production dataset_fetch_error reporting remains intact when cache and network fail."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            empty_cache = tmp_path / "empty_cache"
            empty_cache.mkdir()
            csv_path = tmp_path / "test_err_master.csv"
            conv_path = tmp_path / "test_err_conv.csv"
            with patch("sklearn.datasets.fetch_openml", side_effect=ConnectionError("simulated offline")):
                run_benchmark_suite(
                    dataset_ids=[31],
                    methods=["amde"],
                    seeds=[42],
                    time_budget=3,
                    timeout_per_dataset=30,
                    n_workers=1,
                    cache_dir=empty_cache,
                    output_csv=csv_path,
                    convergence_csv=conv_path,
                    resume=False,
                )
            df = pd.read_csv(csv_path)
            self.assertEqual(len(df), 1)
            self.assertEqual(df.iloc[0]["status"], "dataset_fetch_error")


if __name__ == "__main__":
    unittest.main()
