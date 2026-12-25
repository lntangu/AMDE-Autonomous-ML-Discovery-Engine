"""Comprehensive unit & adversarial regression tests for AIM ULTRA quota-ops v1.1."""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import shlex
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from quota_ops import SCHEMA_VERSION
from quota_ops.core import (
    REPO_ROOT,
    VERIFIED_MODEL_SET,
    build_import_graph,
    route_task,
    select_affected_tests,
    summarize_test_log,
    validate_ledger,
    verify_cache_key,
)
from quota_ops.ml_ops import (
    compare_benchmarks,
    inspect_checkpoint,
    inspect_dataset,
    summarize_training_log,
)
from quota_ops.wf_safety import (
    WorkflowValidationError,
    parse_json_stdout,
    resolve_safe_workspace_path,
    run_bounded_subprocess,
    validate_no_flag,
    validate_strict_int,
    validate_strict_number,
    validate_workflow_args,
)


def _base_ledger_entry(**overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "entry_id": "e1",
        "timestamp_utc": "2026-12-21T10:00:00Z",
        "workload_id": "w1",
        "tier": "D",
        "model_or_tool": "scripts/quota_ops/core.py",
        "worker_count": 0,
        "context_strategy": "deterministic",
        "status": "PASS",
        "verification_evidence": "verified unit output",
        "defects_found": 0,
        "rework_count": 0,
        "elapsed_seconds": 1.25,
        "quota_source": "unavailable",
        "quota_before": None,
        "quota_after": None,
        "log_path": None,
        "log_sha256": None,
    }
    entry.update(overrides)
    return entry


class TestLogParserAdversarialTests(unittest.TestCase):
    def test_zero_tests_is_inconclusive_not_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "zero.log"
            p.write_text("Ran 0 tests in 0.000s\n\nNO TESTS RAN\n", encoding="utf-8")
            res = summarize_test_log(p, exit_code=0)
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], "INCONCLUSIVE")

    def test_conflicting_multiple_summaries_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "multi.log"
            p.write_text("=== 1 failed, 2 passed in 1.0s ===\n=== 3 passed in 0.5s ===\n", encoding="utf-8")
            res = summarize_test_log(p, exit_code=0)
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], "FAILED")
            self.assertEqual(res["failed"], 1)

    def test_post_summary_crash_and_fatal_error_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "crash.log"
            p.write_text("Ran 2 tests in 0.1s\n\nOK\nFatal Python error: Segmentation fault\n", encoding="utf-8")
            res = summarize_test_log(p, exit_code=0)
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], "FAILED")

    def test_nonzero_exit_overrides_ok_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rc.log"
            p.write_text("Ran 4 tests in 0.2s\n\nOK\n", encoding="utf-8")
            res = summarize_test_log(p, exit_code=2)
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], "FAILED")

    def test_malformed_and_truncated_logs_are_inconclusive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            m = Path(tmp) / "malformed.log"
            m.write_text("random unstructured text\n", encoding="utf-8")
            rm = summarize_test_log(m)
            self.assertFalse(rm["ok"])
            self.assertEqual(rm["status"], "INCONCLUSIVE")

            t = Path(tmp) / "truncated.log"
            t.write_text("Ran 5 tests in 0.3s\n", encoding="utf-8")
            rt = summarize_test_log(t)
            self.assertFalse(rt["ok"])
            self.assertEqual(rt["status"], "INCONCLUSIVE")

    def test_failure_classifier_avoids_nan_substring_false_positive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fin.log"
            p.write_text(
                "FAIL: test_balance\nAssertionError: expected financial_balance == 10\n"
                "Ran 1 test in 0.05s\n\nFAILED (failures=1)\n",
                encoding="utf-8",
            )
            res = summarize_test_log(p, exit_code=1)
            self.assertFalse(res["ok"])
            self.assertEqual(res["classification"], "code")

    def test_mixed_summary_families_orphan_fail_and_crash_after_no_tests_ran(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            mixed = d / "mixed.log"
            mixed.write_text(
                "UNIT_GATE tests=5 failures=0 errors=0 skipped=0 elapsed=0.2s\n"
                "Ran 3 tests in 0.1s\n\nFAILED (failures=1)\n",
                encoding="utf-8",
            )
            rm = summarize_test_log(mixed, exit_code=0)
            self.assertFalse(rm["ok"])
            self.assertEqual(rm["status"], "FAILED")
            self.assertEqual(rm["failed"], 1)

            orphan = d / "orphan.log"
            orphan.write_text(
                "FAIL: test_hidden (tests.unit.test_x)\n"
                "UNIT_GATE tests=3 failures=0 errors=0 skipped=0 elapsed=0.1s\n",
                encoding="utf-8",
            )
            ro = summarize_test_log(orphan, exit_code=0)
            self.assertFalse(ro["ok"])
            self.assertEqual(ro["status"], "FAILED")

            no_then_crash = d / "ntc.log"
            no_then_crash.write_text(
                "Ran 0 tests in 0.0s\n\nNO TESTS RAN\nFatal Python error: Segmentation fault\n",
                encoding="utf-8",
            )
            rc = summarize_test_log(no_then_crash, exit_code=0)
            self.assertFalse(rc["ok"])
            self.assertEqual(rc["status"], "FAILED")

            # Normal unittest pair (Ran N + UNIT_GATE, both passing) MUST still pass.
            pair = d / "pair.log"
            pair.write_text(
                "Ran 4 tests in 0.2s\n\nOK\n"
                "UNIT_GATE tests=4 failures=0 errors=0 skipped=0 elapsed=0.2s\n",
                encoding="utf-8",
            )
            rp = summarize_test_log(pair, exit_code=0)
            self.assertTrue(rp["ok"], rp)
            self.assertEqual(rp["status"], "PASS")

    def test_normal_unittest_pair_does_not_double_count_and_conflict_is_inconclusive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            pair = d / "pair_exact.log"
            pair.write_text(
                "Ran 4 tests in 0.200s\n\nOK (skipped=1)\n"
                "UNIT_GATE tests=4 failures=0 errors=0 skipped=1 elapsed=0.200s\n",
                encoding="utf-8",
            )
            rp = summarize_test_log(pair, exit_code=0)
            self.assertTrue(rp["ok"], rp)
            self.assertEqual(rp["status"], "PASS")
            self.assertEqual(rp["passed"], 3)
            self.assertEqual(rp["failed"], 0)
            self.assertEqual(rp["errors"], 0)
            self.assertEqual(rp["skipped"], 1)

            conflict_ok = d / "conflict_ok.log"
            conflict_ok.write_text(
                "UNIT_GATE tests=5 failures=0 errors=0 skipped=0 elapsed=0.200s\n"
                "Ran 4 tests in 0.200s\n\nOK\n",
                encoding="utf-8",
            )
            rc = summarize_test_log(conflict_ok, exit_code=0)
            self.assertFalse(rc["ok"], rc)
            self.assertEqual(rc["status"], "INCONCLUSIVE")
            self.assertTrue(
                any(r.startswith("conflicting_unittest_pair_counts") for r in rc["reasons"]),
                rc["reasons"],
            )

            conflict_fail = d / "conflict_fail.log"
            conflict_fail.write_text(
                "UNIT_GATE tests=4 failures=0 errors=0 skipped=0 elapsed=0.200s\n"
                "Ran 4 tests in 0.200s\n\nFAILED (failures=1)\n",
                encoding="utf-8",
            )
            rf = summarize_test_log(conflict_fail, exit_code=0)
            self.assertFalse(rf["ok"])
            self.assertEqual(rf["status"], "FAILED")


class AffectedTestsConservativeTests(unittest.TestCase):
    def test_non_doc_files_never_classified_as_docs_only(self) -> None:
        for rel in ("requirements.txt", "data/eval.txt", "docs/data.csv"):
            res = select_affected_tests(REPO_ROOT, [rel])
            self.assertGreaterEqual(res["risk_level"], 3, f"{rel} -> {res}")
            self.assertNotEqual(res["level_reason"], "strict_docs_only_allowlist")

    def test_strict_doc_only_passes_at_level_0(self) -> None:
        res = select_affected_tests(REPO_ROOT, ["docs/quota-ops/ROUTING_POLICY.md", "README.md", "./docs/ARCHITECTURE.md"])
        self.assertEqual(res["risk_level"], 0)
        self.assertEqual(res["level_reason"], "strict_docs_only_allowlist")

        dot_native = select_affected_tests(REPO_ROOT, ["./src/amde/v7/native.py"])
        self.assertEqual(dot_native["risk_level"], 4)

    def test_dynamic_native_support_unmapped_and_level4_manifest(self) -> None:
        for rel in (
            "src/amde/v7/__init__.py",
            "src/amde/v7/native.py",
            "src/amde/nonexistent_module.py",
            "tests/support.py",
            "rust/crates/amde_acr/src/lib.rs",
            "pyproject.toml",
        ):
            res = select_affected_tests(REPO_ROOT, [rel])
            self.assertEqual(res["risk_level"], 4, f"{rel} -> {res}")
            cmds = " | ".join(res["recommended_commands"])
            self.assertNotIn("--skip-manifest", cmds)
            self.assertIn("verify_research_manifest.py", cmds)

    def test_mixed_mapped_and_unmapped_still_escalates(self) -> None:
        res = select_affected_tests(REPO_ROOT, ["src/amde/wrapper.py", "src/amde/mystery_new.py"])
        self.assertEqual(res["risk_level"], 4)
        self.assertIn("src/amde/mystery_new.py", res["unmapped_files"])

    def test_corrupt_cache_rebuilds_with_warning_and_atomic_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "src" / "pkg").mkdir(parents=True)
            (base / "src" / "pkg" / "mod.py").write_text("X = 1\n", encoding="utf-8")
            cdir = base / "cache"
            cdir.mkdir()
            (cdir / "import_graph.json").write_text("{corrupt", encoding="utf-8")
            g = build_import_graph(base, cache_dir=cdir, use_cache=True)
            self.assertFalse(g["cache_hit"])
            self.assertIsNotNone(g["cache_warning"])
            g2 = build_import_graph(base, cache_dir=cdir, use_cache=True)
            self.assertTrue(g2["cache_hit"])
            self.assertIsNone(g2["cache_warning"])

    def test_recommended_argv_emitted_and_preserves_spaced_paths(self) -> None:
        res = select_affected_tests(REPO_ROOT, ["src/amde/wrapper.py"])
        self.assertTrue(res["ok"])
        self.assertIn("recommended_argv", res)
        self.assertIsInstance(res["recommended_argv"], list)
        self.assertEqual(len(res["recommended_argv"]), len(res["recommended_commands"]))
        for argv, cmd in zip(res["recommended_argv"], res["recommended_commands"]):
            self.assertIsInstance(argv, list)
            self.assertTrue(argv)
            self.assertEqual(shlex.split(cmd), argv)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "src" / "pkg").mkdir(parents=True)
            (base / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
            (base / "src" / "pkg" / "mod.py").write_text("X = 1\n", encoding="utf-8")
            (base / "tests" / "unit").mkdir(parents=True)
            (base / "tests" / "unit" / "test_with space.py").write_text(
                "import pkg.mod\n", encoding="utf-8"
            )
            spaced = select_affected_tests(base, ["src/pkg/mod.py"])
            self.assertTrue(spaced["ok"], spaced)
            self.assertIn("recommended_argv", spaced)
            unit_argvs = [a for a in spaced["recommended_argv"] if any("test_with space.py" in tok for tok in a)]
            self.assertTrue(unit_argvs, spaced)
            self.assertIn("tests/unit/test_with space.py", unit_argvs[0])


class RoutingEnforcementTests(unittest.TestCase):
    def test_rejects_negative_bool_and_unbacked_quota_modes(self) -> None:
        self.assertFalse(route_task(task_type="implementation", files_count=-1)["ok"])
        self.assertFalse(route_task(task_type="implementation", independent_slices=-2)["ok"])
        self.assertFalse(route_task(task_type="implementation", files_count=True)["ok"])  # type: ignore[arg-type]
        self.assertFalse(route_task(task_type="implementation", quota_mode="high", quota_source="unavailable")["ok"])
        self.assertFalse(route_task(task_type="implementation", quota_mode="moderate", quota_source="reset_expected_unconfirmed")["ok"])

    def test_unknown_quota_is_conservative_and_docs_excluded_from_swarm(self) -> None:
        unk_b = route_task(task_type="implementation", files_count=5, independent_slices=4, quota_mode="unknown")
        self.assertTrue(unk_b["ok"])
        self.assertEqual(unk_b["concurrency"], 1)
        self.assertFalse(unk_b["swarm_justified"])

        unk_c = route_task(task_type="file_audit", independent_slices=6, quota_mode="unknown")
        self.assertEqual(unk_c["concurrency"], 1)

        docs = route_task(task_type="docs_update", files_count=5, independent_slices=4, quota_mode="high", quota_source="ui_observed")
        self.assertFalse(docs["swarm_justified"])
        self.assertEqual(docs["concurrency"], 1)

    def test_recommended_models_match_verified_enum(self) -> None:
        hi = route_task(task_type="implementation", files_count=4, independent_slices=3, quota_mode="high", quota_source="ui_observed")
        self.assertTrue(hi["swarm_justified"])
        self.assertIn(hi["recommended_model"], VERIFIED_MODEL_SET)
        self.assertIn(hi["planner_model"], VERIFIED_MODEL_SET)
        self.assertIn(hi["worker_model"], VERIFIED_MODEL_SET)

        med = route_task(task_type="implementation", files_count=3, independent_slices=1, quota_mode="moderate", quota_source="cli_usage")
        self.assertEqual(med["recommended_model"], "Orchestrator (Neon)")
        self.assertNotIn("Orchestrator (Helium)", json.dumps(med))

        sec = route_task(task_type="static_check", has_security_or_concurrency=True, quota_mode="low", quota_source="ui_observed")
        self.assertEqual(sec["tier"], "A")
        self.assertEqual(sec["recommended_model"], "Gemini Helium (XHigh)")


class LedgerValidationAdversarialTests(unittest.TestCase):
    def test_rejects_all_invalid_ledger_mutations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.json"

            bad_cases = [
                ("invalid_ts", _base_ledger_entry(timestamp_utc="not-a-date"), []),
                ("naive_ts", _base_ledger_entry(timestamp_utc="2026-12-21T10:00:00"), []),
                ("bool_workers", _base_ledger_entry(worker_count=True), []),
                ("neg_defects", _base_ledger_entry(defects_found=-1), []),
                ("str_rework", _base_ledger_entry(rework_count="bad"), []),
                ("neg_elapsed", _base_ledger_entry(elapsed_seconds=-1.0), []),
                ("fabricated_quota", _base_ledger_entry(quota_source="unavailable", quota_before=90, quota_after=85), []),
                ("ui_missing_vals", _base_ledger_entry(quota_source="ui_observed", quota_before=None, quota_after=None), []),
                ("bad_hex", _base_ledger_entry(log_path="a.log", log_sha256="not-hex"), []),
                ("missing_log", _base_ledger_entry(log_path="missing.log", log_sha256="a" * 64), []),
                ("external_path", _base_ledger_entry(log_path="../outside.log", log_sha256="a" * 64), []),
                ("self_cmp", _base_ledger_entry(), [{"baseline_entry_id": "e1", "candidate_entry_id": "e1", "equivalent_workload": True}]),
            ]
            for label, entry, comps in bad_cases:
                ledger_path.write_text(
                    json.dumps({"schema_version": SCHEMA_VERSION, "entries": [entry], "comparisons": comps}),
                    encoding="utf-8",
                )
                res = validate_ledger(ledger_path, repo_root=root)
                self.assertFalse(res["ok"], f"Case {label} unexpectedly passed: {res}")

            # Valid repo ledger passes.
            repo_res = validate_ledger(ROOT / "docs" / "quota-ops" / "ENGINEERING_LEDGER.json", repo_root=ROOT)
            self.assertTrue(repo_res["ok"], repo_res)

    def test_validates_real_log_hash_and_detects_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_file = root / "run.log"
            log_file.write_bytes(b"ok\n")
            import hashlib

            digest = hashlib.sha256(b"ok\n").hexdigest()
            ledger_path = root / "ledger.json"
            ledger_path.write_text(
                json.dumps(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "entries": [_base_ledger_entry(log_path="run.log", log_sha256=digest)],
                        "comparisons": [],
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(validate_ledger(ledger_path, repo_root=root, require_log_evidence=True)["ok"])
            log_file.write_text("tampered\n", encoding="utf-8")
            self.assertFalse(validate_ledger(ledger_path, repo_root=root, require_log_evidence=True)["ok"])

    def test_validate_ledger_rejects_oversized_and_ancestor_symlinks_with_consistent_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "nested" / "dir"
            sub.mkdir(parents=True)
            ledger_path = sub / "ledger.json"
            ledger_path.write_text(
                json.dumps({"schema_version": SCHEMA_VERSION, "entries": [], "comparisons": []}),
                encoding="utf-8",
            )

            # Ancestor symlink rejection (simulated deterministically for Windows without symlink privileges).
            real_is_symlink = Path.is_symlink

            def fake_is_symlink(p: Path) -> bool:
                if p.name == "nested":
                    return True
                return real_is_symlink(p)

            with mock.patch.object(Path, "is_symlink", fake_is_symlink):
                anc_res = validate_ledger(ledger_path, repo_root=root)
            self.assertFalse(anc_res["ok"])
            self.assertEqual(anc_res.get("ledger_path"), str(ledger_path))
            self.assertIsInstance(anc_res.get("errors"), list)
            self.assertTrue(anc_res["errors"])
            self.assertIn("error", anc_res)

            # Oversized ledger (> 32 MiB) rejected before reading.
            big_path = root / "oversized_ledger.json"
            with open(big_path, "wb") as fh:
                fh.seek(32 * 1024 * 1024)
                fh.write(b"x")
            big_res = validate_ledger(big_path, repo_root=root)
            self.assertFalse(big_res["ok"])
            self.assertEqual(big_res.get("ledger_path"), str(big_path))
            self.assertIsInstance(big_res.get("errors"), list)
            self.assertTrue(big_res["errors"])
            self.assertIn("error", big_res)

            # Missing and invalid JSON early-failure dicts also retain ledger_path + errors.
            missing_path = root / "missing_ledger.json"
            miss_res = validate_ledger(missing_path, repo_root=root)
            self.assertFalse(miss_res["ok"])
            self.assertEqual(miss_res.get("ledger_path"), str(missing_path))
            self.assertIsInstance(miss_res.get("errors"), list)
            self.assertTrue(miss_res["errors"])

            bad_json = root / "bad_ledger.json"
            bad_json.write_text("{corrupt", encoding="utf-8")
            bad_res = validate_ledger(bad_json, repo_root=root)
            self.assertFalse(bad_res["ok"])
            self.assertEqual(bad_res.get("ledger_path"), str(bad_json))
            self.assertIsInstance(bad_res.get("errors"), list)
            self.assertTrue(bad_res["errors"])


class WorkflowSafetyTests(unittest.TestCase):
    def test_path_traversal_flag_injection_and_args_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "sub dir" / "file.txt"
            good.parent.mkdir()
            good.write_text("hi", encoding="utf-8")
            resolved = resolve_safe_workspace_path(root, "sub dir/file.txt")
            self.assertEqual(resolved, good.resolve())

            with self.assertRaises(WorkflowValidationError):
                resolve_safe_workspace_path(root, "../escape.txt", must_exist=False)
            with self.assertRaises(WorkflowValidationError):
                resolve_safe_workspace_path(root, "--no-cache", must_exist=False)
            with self.assertRaises(WorkflowValidationError):
                resolve_safe_workspace_path(root, str(good), must_exist=True)  # absolute rejected
            with self.assertRaises(WorkflowValidationError):
                resolve_safe_workspace_path(root, "C:foo.txt", must_exist=False)  # drive-relative rejected
            with self.assertRaises(WorkflowValidationError):
                validate_strict_number(float("nan"), "timeout_s", min_value=0.0, exclusive_min=True)
            with self.assertRaises(WorkflowValidationError):
                validate_strict_number(float("inf"), "timeout_s", min_value=0.0, exclusive_min=True)
            with self.assertRaises(WorkflowValidationError):
                validate_strict_number(True, "relative_tolerance", min_value=0.0)
            with self.assertRaises(WorkflowValidationError):
                validate_strict_int(3.9, "min_replicates", min_value=2)
            with self.assertRaises(WorkflowValidationError):
                validate_strict_int(True, "min_replicates", min_value=2)
            with self.assertRaises(WorkflowValidationError):
                validate_no_flag("-evil", "arg")
            with self.assertRaises(WorkflowValidationError):
                validate_workflow_args({"extra": 1}, allowed_keys=("base",))

    def test_timeout_nonzero_exit_and_invalid_json_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            tout = run_bounded_subprocess([sys.executable, "-c", "import time; time.sleep(5)"], cwd=cwd, timeout_s=0.3)
            self.assertTrue(tout["timed_out"])
            fail = run_bounded_subprocess([sys.executable, "-c", "import sys; sys.exit(3)"], cwd=cwd, timeout_s=5.0)
            self.assertEqual(fail["returncode"], 3)
            ok_j, parsed = parse_json_stdout({"stdout": "not-json", "stderr": "boom"})
            self.assertFalse(ok_j)
            self.assertIn("invalid_json_stdout", parsed["error"])

    def test_all_six_workflows_compile_with_top_level_await_and_have_no_shell_true(self) -> None:
        wf_dir = ROOT / "scripts" / "quota_ops" / "workflows"
        wf_files = sorted(wf_dir.glob("*.py"))
        self.assertEqual(len(wf_files), 6)
        for wf in wf_files:
            src = wf.read_text(encoding="utf-8")
            self.assertNotIn("shell=True", src)
            self.assertIn("run_bounded_subprocess", src)
            compile(src, str(wf), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)

    def test_allow_outside_root_rejects_reserved_names_and_ancestor_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ws"
            outside = Path(tmp) / "outside" / "sub"
            root.mkdir()
            outside.mkdir(parents=True)

            for reserved in ("CON.txt", "NUL", "PRN.log", "COM1.json"):
                with self.assertRaises(WorkflowValidationError):
                    resolve_safe_workspace_path(
                        root,
                        str(outside / reserved),
                        must_exist=False,
                        allow_outside_root=True,
                    )

            real_is_symlink = Path.is_symlink

            def fake_is_symlink(p: Path) -> bool:
                if p.name == "outside":
                    return True
                return real_is_symlink(p)

            target_file = outside / "ok.txt"
            target_file.write_text("data", encoding="utf-8")
            with mock.patch.object(Path, "is_symlink", fake_is_symlink):
                with self.assertRaises(WorkflowValidationError):
                    resolve_safe_workspace_path(
                        root,
                        str(target_file),
                        must_exist=True,
                        allow_outside_root=True,
                    )

            # Optional real OS symlink check when host privileges allow symlinks.
            link_dir = Path(tmp) / "link_parent"
            try:
                os.symlink(outside, link_dir, target_is_directory=True)
            except (OSError, NotImplementedError):
                pass
            else:
                with self.assertRaises(WorkflowValidationError):
                    resolve_safe_workspace_path(
                        root,
                        str(link_dir / "ok.txt"),
                        must_exist=True,
                        allow_outside_root=True,
                    )

    def test_workflows_reject_empty_whitespace_and_wrong_type_optional_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            ckpt = ws / "model.safetensors"
            header = json.dumps({"w": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode("utf-8")
            ckpt.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 8)
            cand = ws / "cand.json"
            cand.write_text('{"acc": 0.9}', encoding="utf-8")
            ds = ws / "train.csv"
            ds.write_text("x,y\n1,2\n", encoding="utf-8")

            def run_wf(wf_name: str, wf_args: dict[str, object]) -> tuple[int, dict[str, object]]:
                wf_path = ROOT / "scripts" / "quota_ops" / "workflows" / wf_name
                src = wf_path.read_text(encoding="utf-8")
                buf = io.StringIO()
                ns: dict[str, object] = {
                    "WORKSPACES": [str(ws)],
                    "args": wf_args,
                    "phase": lambda _name: None,
                    "log": lambda _msg: None,
                }
                rc = 0
                with mock.patch(
                    "quota_ops.wf_safety.run_bounded_subprocess",
                    side_effect=AssertionError("Validation should fail before subprocess execution"),
                ):
                    with contextlib.redirect_stdout(buf):
                        try:
                            exec(compile(src, str(wf_path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT), ns)
                        except SystemExit as exc:
                            rc = int(exc.code) if isinstance(exc.code, int) else 1
                return rc, json.loads(buf.getvalue())

            bad_model_eval_cases = [
                {"checkpoint_path": "model.safetensors", "baseline_metrics": "", "candidate_metrics": "cand.json", "metrics": ["acc=higher"]},
                {"checkpoint_path": "model.safetensors", "candidate_metrics": "", "baseline_metrics": "cand.json", "metrics": ["acc=higher"]},
                {"checkpoint_path": "model.safetensors", "training_log": ""},
                {"checkpoint_path": "model.safetensors", "training_log": "   "},
                {"checkpoint_path": "model.safetensors", "metric_key": ""},
                {"checkpoint_path": "model.safetensors", "metric_key": False},
            ]
            for bad_args in bad_model_eval_cases:
                rc, payload = run_wf("model_eval_workflow.py", bad_args)
                self.assertEqual(rc, 1, f"{bad_args} -> {payload}")
                self.assertFalse(payload["ok"], f"{bad_args} -> {payload}")
                self.assertIn("error", payload, f"{bad_args} -> {payload}")
                self.assertNotIn("checkpoint", payload, f"{bad_args} -> {payload}")

            bad_dataset_cases = [
                {"dataset_path": "train.csv", "eval_file": ""},
                {"dataset_path": "train.csv", "metadata": ""},
                {"dataset_path": "train.csv", "group_column": ""},
                {"dataset_path": "train.csv", "group_column": "   "},
                {"dataset_path": "train.csv", "timestamp_column": ""},
                {"dataset_path": "train.csv", "timestamp_column": 0},
            ]
            for bad_args in bad_dataset_cases:
                rc, payload = run_wf("dataset_workflow.py", bad_args)
                self.assertEqual(rc, 1, f"{bad_args} -> {payload}")
                self.assertFalse(payload["ok"], f"{bad_args} -> {payload}")
                self.assertIn("error", payload, f"{bad_args} -> {payload}")
                self.assertNotIn("report", payload, f"{bad_args} -> {payload}")

    def test_regression_workflow_executes_spaced_paths_without_split_corruption(self) -> None:
        wf_path = ROOT / "scripts" / "quota_ops" / "workflows" / "regression_workflow.py"
        src = wf_path.read_text(encoding="utf-8")

        import asyncio

        for include_argv in (True, False):
            with tempfile.TemporaryDirectory() as tmp:
                ws = Path(tmp)
                captured_cmds: list[list[str]] = []

                def fake_run_bounded_subprocess(cmd: list[str], *, cwd: Path, timeout_s: float = 60.0) -> dict[str, object]:
                    cmd_list = list(cmd)
                    captured_cmds.append(cmd_list)
                    if "affected-tests" in cmd_list:
                        payload: dict[str, object] = {
                            "ok": True,
                            "risk_level": 1,
                            "recommended_commands": ["python -m unittest 'tests/unit/test with space.py'"],
                        }
                        if include_argv:
                            payload["recommended_argv"] = [["python", "-m", "unittest", "tests/unit/test with space.py"]]
                        return {"returncode": 0, "timed_out": False, "stdout": json.dumps(payload), "stderr": ""}
                    if "summarize-test-log" in cmd_list:
                        payload = {"ok": True, "status": "PASS", "passed": 1, "failed": 0, "errors": 0, "skipped": 0}
                        return {"returncode": 0, "timed_out": False, "stdout": json.dumps(payload), "stderr": ""}
                    return {"returncode": 0, "timed_out": False, "stdout": "Ran 1 test in 0.01s\n\nOK\n", "stderr": ""}

                async def _exec_wf() -> tuple[int, dict[str, object]]:
                    indented = "async def _wf_main():\n" + "\n".join("    " + line for line in src.splitlines()) + "\n"
                    ns: dict[str, object] = {
                        "WORKSPACES": [str(ws)],
                        "args": {"files": ["src/amde/wrapper.py"]},
                        "phase": lambda _name: None,
                        "log": lambda _msg: None,
                        "agent": mock.AsyncMock(),
                    }
                    exec(compile(indented, str(wf_path), "exec"), ns)
                    buf = io.StringIO()
                    rc = 0
                    with mock.patch("quota_ops.wf_safety.run_bounded_subprocess", side_effect=fake_run_bounded_subprocess):
                        with contextlib.redirect_stdout(buf):
                            try:
                                await ns["_wf_main"]()  # type: ignore[misc]
                            except SystemExit as exc:
                                rc = int(exc.code) if isinstance(exc.code, int) else 1
                    return rc, json.loads(buf.getvalue())

                rc, payload = asyncio.run(_exec_wf())
                self.assertEqual(rc, 0, payload)
                self.assertTrue(payload["ok"], payload)
                unit_cmds = [c for c in captured_cmds if "-m" in c and "unittest" in c]
                self.assertEqual(len(unit_cmds), 1, captured_cmds)
                self.assertEqual(unit_cmds[0][0], sys.executable)
                self.assertEqual(unit_cmds[0][-1], "tests/unit/test with space.py")


class MlOpsAdversarialTests(unittest.TestCase):
    def test_dataset_corrupt_utf8_numeric_overlap_group_temporal_and_missing_distinction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            bad_utf8 = d / "bad.csv"
            bad_utf8.write_bytes(b"\xff\xfe\xfd")
            self.assertFalse(inspect_dataset(bad_utf8)["ok"])

            bad_meta = d / "meta.json"
            bad_meta.write_text("{bad", encoding="utf-8")
            good_tr = d / "tr.csv"
            good_tr.write_text("x,grp,ts\n1.0,A,10\n", encoding="utf-8")
            self.assertFalse(inspect_dataset(good_tr, metadata_path=bad_meta)["ok"])

            ev = d / "ev.csv"
            ev.write_text("x,grp,ts\n1,A,5\n", encoding="utf-8")
            res = inspect_dataset(good_tr, eval_path=ev, group_column="grp", timestamp_column="ts")
            self.assertFalse(res["ok"])
            self.assertEqual(res["contamination"]["exact_row_overlap"], 0)
            self.assertEqual(res["contamination"]["canonical_row_overlap"], 0)  # full row differs on ts
            self.assertEqual(res["contamination"]["group_overlap"], 1)
            self.assertTrue(res["contamination"]["temporal_violation"])
            self.assertFalse(res["contamination"]["leakage_free_certified"])

            # Non-numeric/ISO-8601/bool/NaN timestamps handled without crashing.
            iso_tr = d / "iso_tr.csv"
            iso_ev = d / "iso_ev.csv"
            iso_tr.write_text("x,ts\n1,2026-12-20T00:00:00Z\n", encoding="utf-8")
            iso_ev.write_text("x,ts\n2,2026-12-19T00:00:00Z\n", encoding="utf-8")
            riso = inspect_dataset(iso_tr, eval_path=iso_ev, timestamp_column="ts")
            self.assertFalse(riso["ok"])
            self.assertTrue(riso["contamination"]["temporal_violation"])

            bad_ts_ev = d / "bad_ts_ev.csv"
            bad_ts_ev.write_text("x,ts\n2,not-a-timestamp\n", encoding="utf-8")
            rbad_ts = inspect_dataset(good_tr, eval_path=bad_ts_ev, timestamp_column="ts")
            self.assertFalse(rbad_ts["ok"])
            self.assertTrue(rbad_ts["contamination"]["schema_errors"])

            ev_num = d / "ev_num.csv"
            tr_num = d / "tr_num.csv"
            tr_num.write_text("x,y\n1.0,foo\n", encoding="utf-8")
            ev_num.write_text("x,y\n1,foo\n", encoding="utf-8")
            res_num = inspect_dataset(tr_num, eval_path=ev_num)
            self.assertFalse(res_num["ok"])
            self.assertEqual(res_num["contamination"]["exact_row_overlap"], 0)
            self.assertEqual(res_num["contamination"]["canonical_row_overlap"], 1)

            jl = d / "rows.jsonl"
            jl.write_text('{"a": null, "b": ""}\n{"b": "x"}\n', encoding="utf-8")
            rj = inspect_dataset(jl)
            self.assertEqual(rj["missing_key_counts"]["a"], 1)
            self.assertEqual(rj["null_counts"]["a"], 1)
            self.assertEqual(rj["empty_string_counts"]["b"], 1)

            dis_e = d / "dis.csv"
            dis_e.write_text("u,v\n1,2\n", encoding="utf-8")
            rdis = inspect_dataset(tr_num, eval_path=dis_e)
            self.assertFalse(rdis["ok"])
            self.assertEqual(rdis["contamination"]["status"], "incompatible_schemas")

    def test_safetensors_rejects_corrupt_negative_bool_oob_mismatch_and_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)

            def write_st(name: str, header_obj: object, data_bytes: bytes) -> Path:
                raw = json.dumps(header_obj).encode("utf-8")
                p = d / name
                p.write_bytes(struct.pack("<Q", len(raw)) + raw + data_bytes)
                return p

            bad_json = d / "badjson.safetensors"
            bad_json.write_bytes(struct.pack("<Q", 5) + b"{nope")
            self.assertFalse(inspect_checkpoint(bad_json)["ok"])

            neg = write_st("neg.safetensors", {"t": {"dtype": "F32", "shape": [-1, 2], "data_offsets": [0, 8]}}, b"\x00" * 8)
            self.assertFalse(inspect_checkpoint(neg)["ok"])

            boold = write_st("bool.safetensors", {"t": {"dtype": "F32", "shape": [True, 2], "data_offsets": [0, 8]}}, b"\x00" * 8)
            self.assertFalse(inspect_checkpoint(boold)["ok"])

            oob = write_st("oob.safetensors", {"t": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 99]}}, b"\x00" * 16)
            self.assertFalse(inspect_checkpoint(oob)["ok"])

            mis = write_st("mis.safetensors", {"t": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 8]}}, b"\x00" * 16)
            self.assertFalse(inspect_checkpoint(mis)["ok"])

            ov = write_st(
                "ov.safetensors",
                {
                    "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                    "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
                },
                b"\x00" * 16,
            )
            self.assertFalse(inspect_checkpoint(ov)["ok"])

            good = write_st("ok.safetensors", {"w": {"dtype": "F16", "shape": [4, 8], "data_offsets": [0, 64]}}, b"\x00" * 64)
            rg = inspect_checkpoint(good)
            self.assertTrue(rg["ok"], rg)
            self.assertEqual(rg["estimated_param_count"], 32)
            self.assertFalse(rg["unsafe_load_performed"])

            pt = d / "model.pt"
            pt.write_bytes(b"untrusted")
            rpt = inspect_checkpoint(pt)
            self.assertEqual(rpt["inspection_status"], "unsafe_pickle_skipped")
            self.assertFalse(rpt["unsafe_load_performed"])

    def test_training_log_and_benchmark_adversarial_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            tl = d / "tl.jsonl"
            tl.write_text('{"step": true, "loss": false, "eval_acc": 0.8}\n{"step": 2, "loss": 1.0, "eval_acc": 0.9}\n', encoding="utf-8")
            rt = summarize_training_log(tl, metric_key="eval_acc", metric_direction="higher")
            self.assertTrue(rt["ok"], rt)
            self.assertEqual(rt["max_step"], 2)
            self.assertEqual(rt["loss_start"], 1.0)
            self.assertEqual(rt["best_metric"], {"step": 2, "value": 0.9})

            # Plain-text overflow loss=1e999 must count as non-finite (never Infinity in JSON).
            ovf = d / "ovf.log"
            ovf.write_text("step=1 loss=1e999\n", encoding="utf-8")
            rovf = summarize_training_log(ovf)
            self.assertFalse(rovf["ok"])
            self.assertEqual(rovf["non_finite_count"], 1)
            self.assertIsNone(rovf["loss_start"])

            b1 = d / "b1.json"
            b2 = d / "b2.json"
            b1.write_text('{"acc": 0.0, "flag": true}', encoding="utf-8")
            b2.write_text('{"acc": 0.1, "flag": false}', encoding="utf-8")
            rb = compare_benchmarks(b1, b2, directions={"acc": "higher", "flag": "higher"})
            self.assertFalse(rb["ok"])
            self.assertIsNone(rb["metrics"]["acc"]["relative_delta"])
            self.assertEqual(rb["metrics"]["acc"]["status"], "inconclusive_single_or_overlapping_measurement")
            self.assertIn("flag", rb["invalid_metrics"])

            self.assertFalse(compare_benchmarks(b1, b2, directions={"acc": "higher"}, relative_tolerance=-0.05)["ok"])

            b3 = d / "b3.json"
            b4 = d / "b4.json"
            b3.write_text('{"acc": 0.80, "acc_n": 5, "acc_ci95": 0.01}', encoding="utf-8")
            b4.write_text('{"acc": 0.90, "acc_n": 5, "acc_ci95": 0.01}', encoding="utf-8")
            rs = compare_benchmarks(b3, b4, directions={"acc": "higher"})
            self.assertTrue(rs["ok"], rs)
            self.assertEqual(rs["metrics"]["acc"]["status"], "improvement_supported")
            self.assertTrue(rs["metrics"]["acc"]["statistically_supported"])

    def test_verify_cache_key_and_git_state_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            inp = base / "d.txt"
            inp.write_text("v1", encoding="utf-8")
            cdir = base / "c"
            self.assertFalse(verify_cache_key(namespace="n", inputs=[inp], cache_dir=cdir, record_status="ok")["cache_hit"])
            self.assertTrue(verify_cache_key(namespace="n", inputs=[inp], cache_dir=cdir)["cache_hit"])
            inp.write_text("v2", encoding="utf-8")
            self.assertFalse(verify_cache_key(namespace="n", inputs=[inp], cache_dir=cdir)["cache_hit"])

        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "quota_ops" / "core.py"), "git-state"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        expected_branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout.strip()
        self.assertEqual(data["branch"], expected_branch)
        self.assertEqual(data["host"]["source"], "amde.aim_ultra.resource_v2")

    def test_dataset_timestamp_normalization_pre1970_naive_mixed_and_bounded_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)

            # Lowercase 'z' UTC suffix parses cleanly.
            lz_tr = d / "lz_tr.csv"
            lz_ev = d / "lz_ev.csv"
            lz_tr.write_text("x,ts\n1,2026-12-20T00:00:00z\n", encoding="utf-8")
            lz_ev.write_text("x,ts\n2,2026-12-21T00:00:00z\n", encoding="utf-8")
            rlz = inspect_dataset(lz_tr, eval_path=lz_ev, timestamp_column="ts")
            self.assertTrue(rlz["ok"], rlz)
            self.assertFalse(rlz["contamination"]["temporal_violation"])

            # Pre-1970 UTC ISO timestamps do not crash on Windows.
            pre_tr = d / "pre_tr.csv"
            pre_ev = d / "pre_ev.csv"
            pre_tr.write_text("x,ts\n1,1960-01-01T00:00:00Z\n", encoding="utf-8")
            pre_ev.write_text("x,ts\n2,1965-01-01T00:00:00Z\n", encoding="utf-8")
            rpre = inspect_dataset(pre_tr, eval_path=pre_ev, timestamp_column="ts")
            self.assertTrue(rpre["ok"], rpre)
            self.assertFalse(rpre["contamination"]["temporal_violation"])

            rpre_leak = inspect_dataset(pre_ev, eval_path=pre_tr, timestamp_column="ts")
            self.assertFalse(rpre_leak["ok"])
            self.assertTrue(rpre_leak["contamination"]["temporal_violation"])

            # Naive ISO-8601 timestamp fails closed.
            naive_tr = d / "naive_tr.csv"
            naive_tr.write_text("x,ts\n1,2026-12-20T00:00:00\n", encoding="utf-8")
            rnaive = inspect_dataset(naive_tr, eval_path=lz_ev, timestamp_column="ts")
            self.assertFalse(rnaive["ok"])
            self.assertTrue(rnaive["contamination"]["schema_errors"])

            # Mixed numeric + ISO-8601 fails closed.
            num_tr = d / "num_tr.csv"
            num_tr.write_text("x,ts\n1,10\n", encoding="utf-8")
            rmix = inspect_dataset(num_tr, eval_path=lz_ev, timestamp_column="ts")
            self.assertFalse(rmix["ok"])
            self.assertTrue(rmix["contamination"]["schema_errors"])

            # Massive invalid timestamp rows cap eval_errors cleanly.
            many_bad = d / "many_bad.csv"
            rows = ["x,ts"] + [f"{i},not-a-timestamp-{i}" for i in range(60)]
            many_bad.write_text("\n".join(rows) + "\n", encoding="utf-8")
            rmany = inspect_dataset(lz_tr, eval_path=many_bad, timestamp_column="ts")
            self.assertFalse(rmany["ok"])
            errs = rmany["contamination"]["schema_errors"]
            self.assertIn("truncated_timestamp_errors", errs)
            self.assertLessEqual(len(errs), 21)


if __name__ == "__main__":
    unittest.main()
