"""Unit and live-repo regression tests for repository layout policy and V8 path portability."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_layout_validator():
    path = REPO_ROOT / "scripts" / "validate_repo_layout.py"
    spec = importlib.util.spec_from_file_location("amde_validate_repo_layout", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestRepoLayoutPolicy(unittest.TestCase):
    def test_root_allowlist_rejects_unapproved_and_historical_root_files(self) -> None:
        mod = _load_layout_validator()
        v711 = {"README.md", "pyproject.toml", "FINAL_AUDIT_REPORT.md"}
        self.assertEqual(mod.validate_root_allowlist(["README.md", "SECURITY.md", "SHA256SUMS.txt"], v711), [])
        # Historical V7.1.1 membership alone must NOT allow a relocated report back at root.
        errs = mod.validate_root_allowlist(
            ["README.md", "FINAL_AUDIT_REPORT.md", "random_debug.log", "stray_script.py"],
            v711,
        )
        self.assertEqual(len(errs), 3)
        self.assertTrue(any("FINAL_AUDIT_REPORT.md" in e for e in errs))
        self.assertTrue(any("random_debug.log" in e for e in errs))
        self.assertTrue(any("stray_script.py" in e for e in errs))

    def test_generated_artifact_check_allows_only_immutable_arena_logs(self) -> None:
        mod = _load_layout_validator()
        ok_paths = [
            "results/arena/official/official_automl_qual_v2/evaluation.log",
            "src/amde_v8/cli.py",
        ]
        self.assertEqual(mod.validate_no_generated_tracked(ok_paths), [])
        bad_paths = [
            "src/amde_v8/__pycache__/cli.cpython-312.pyc",
            "dist/amde_automl-8.0.1.whl",
            "tmp_debug.log",
            "notes.bak",
        ]
        self.assertEqual(len(mod.validate_no_generated_tracked(bad_paths)), 4)

    def test_personal_path_check_rejects_hardcoded_author_home(self) -> None:
        mod = _load_layout_validator()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mod_dir = root / "src" / "amde_v8"
            mod_dir.mkdir(parents=True)
            (mod_dir / "bad.py").write_text('CACHE = Path("/home/lnta/cache")\n', encoding="utf-8")
            (mod_dir / "good.py").write_text('CACHE = Path.home() / ".cache" / "amde"\n', encoding="utf-8")
            errs = mod.validate_no_personal_paths_in_v8_src(root)
            self.assertEqual(len(errs), 1)
            self.assertIn("bad.py:1", errs[0])

    def test_missing_dir_index_detected(self) -> None:
        mod = _load_layout_validator()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "src").mkdir()
            (root / "src" / "README.md").write_text("# src\n", encoding="utf-8")
            (root / "tests").mkdir()
            errs = mod.validate_required_dir_indexes(root, ("src", "tests"))
            self.assertEqual(len(errs), 1)
            self.assertIn("tests/", errs[0])

    def test_strict_markdown_link_audit_checks_case_anchors_images_and_external_urls(self) -> None:
        mod = _load_layout_validator()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "docs").mkdir()
            (root / "docs" / "Guide.md").write_text("# Guide\n\n## Install & Quickstart\n", encoding="utf-8")
            (root / "README.md").write_text(
                "[Good](docs/Guide.md#install--quickstart)\n"
                "[Ext](https://example.invalid/offline)\n"
                "[Case](docs/guide.md)\n"
                "[BadAnchor](docs/Guide.md#missing-section)\n"
                "[Broken](docs/nope.md)\n"
                "![DirImg](docs)\n",
                encoding="utf-8",
            )
            res = mod.validate_markdown_links_strict(root, extra_docs=())
            self.assertEqual(res["external_count"], 1)
            self.assertEqual(res["checked_internal"], 5)
            errs = "\n".join(res["errors"])
            self.assertNotIn("https://example.invalid", errs)
            self.assertNotIn("docs/Guide.md#install--quickstart", errs)
            self.assertIn("case-mismatched internal link", errs)
            self.assertIn("missing heading anchor #missing-section", errs)
            self.assertIn("broken relative link", errs)
            self.assertIn("image link resolves to directory", errs)

    def test_live_repository_passes_layout_policy(self) -> None:
        mod = _load_layout_validator()
        report = mod.run_validation(REPO_ROOT)
        self.assertEqual(report["status"], "PASS", report["errors"])
        self.assertEqual(report["error_count"], 0)
        self.assertEqual(report["root_files_count"], 18)
        self.assertEqual(report["allowed_root_files_count"], 18)
        self.assertEqual(report["relocated_entries_count"], 75)
        self.assertGreaterEqual(report["markdown_docs_audited"], 60)
        self.assertGreater(report["markdown_links_checked"], 100)

    def test_tabular_icl_default_path_is_portable_and_empty_safe(self) -> None:
        from amde_v8.anmc.specialists import tabular_icl

        self.assertNotIn("/home/lnta", str(tabular_icl.DEFAULT_TABICL_PYTHON))
        res = tabular_icl.run_tabicl_quarantined([[0.0]], [0], [[0.0]], python_executable=Path(""))
        self.assertFalse(res.available)
        self.assertEqual(res.backend, "unavailable")
        with mock.patch.dict(os.environ, {"AMDE_TABICL_PYTHON": "/nonexistent/python"}):
            import importlib
            reloaded = importlib.reload(tabular_icl)
            self.assertEqual(reloaded.DEFAULT_TABICL_PYTHON, Path("/nonexistent/python"))
        importlib.reload(tabular_icl)


if __name__ == "__main__":
    unittest.main()
