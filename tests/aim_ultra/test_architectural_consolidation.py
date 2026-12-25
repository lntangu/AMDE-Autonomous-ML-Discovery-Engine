"""Regression tests for AMDE AIM ULTRA Architectural Consolidations C1 and C2.

Verifies:
1. C1: Canonical integrity primitives (`GENESIS_HASH`, `WINDOWS_RESERVED_NAMES`,
   `validate_safe_relpath`) live in `contracts.py`, active canonical modules
   (`ledger_wal`, `cas_cache`, `providers.kaggle`, `cli`) have zero runtime
   imports from legacy `evidence.py`, and backward-compatible aliases remain intact.
2. C2: The circular dependency between `resource_v2.py` and legacy `resources.py`
   is eliminated, active callers (`cli`, `isolation`, `amf.benchmark`, `vcfe_v3.ipc_v4`)
   have zero runtime imports from `resources.py`, and `resources.py` remains a
   100% backward-compatible facade.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from amde.aim_ultra import cli, contracts, evidence, resource_v2, resources

_AIM_ULTRA_ROOT = Path(contracts.__file__).resolve().parent


def _runtime_imported_modules(file_path: Path) -> set[str]:
    """Return all module names imported at runtime (excluding `if TYPE_CHECKING:` blocks)."""
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    modules: set[str] = set()

    def _is_type_checking_guard(node: ast.If) -> bool:
        test = node.test
        if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
            return True
        if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
            return True
        return False

    def _visit(node: ast.AST) -> None:
        if isinstance(node, ast.If) and _is_type_checking_guard(node):
            for stmt in node.orelse:
                _visit(stmt)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            modules.add(mod)
            for alias in node.names:
                if not mod:
                    modules.add(alias.name)
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    return modules


class TestConsolidationC1IntegrityPrimitives:
    """C1: Canonical integrity primitives live in contracts.py with zero legacy evidence imports."""

    @pytest.mark.parametrize(
        "rel_path",
        [
            "ledger_wal.py",
            "cas_cache.py",
            "providers/kaggle.py",
            "cli.py",
        ],
    )
    def test_canonical_modules_do_not_import_legacy_evidence(self, rel_path: str) -> None:
        imported = _runtime_imported_modules(_AIM_ULTRA_ROOT / rel_path)
        assert "evidence" not in imported
        assert not any(m.endswith(".evidence") for m in imported), f"{rel_path} still imports evidence: {imported}"

    def test_backward_compatible_aliases_are_identical_objects(self) -> None:
        assert contracts.GENESIS_HASH == "0" * 64
        assert evidence.GENESIS_HASH is contracts.GENESIS_HASH
        assert evidence._WINDOWS_RESERVED is contracts.WINDOWS_RESERVED_NAMES
        assert evidence._validate_safe_relpath is contracts.validate_safe_relpath
        assert cli._WINDOWS_RESERVED is contracts.WINDOWS_RESERVED_NAMES

    @pytest.mark.parametrize(
        "bad_path",
        [
            "",
            "   ",
            "a\x00b",
            "a\nb",
            "/etc/passwd",
            "\\windows\\system32",
            "file.txt:ads",
            "../secret.json",
            "a/../b.json",
            "a/./b.json",
            "a//b.json",
            "trailing.",
            "trailing ",
            "CON",
            "nul.txt",
            "dir/COM1.log",
            "dir/lpt9",
        ],
    )
    def test_validate_safe_relpath_rejects_unsafe_paths(self, bad_path: str) -> None:
        with pytest.raises(contracts.TamperDetectedError):
            contracts.validate_safe_relpath(bad_path)

    def test_validate_safe_relpath_accepts_valid_nested_paths(self) -> None:
        assert contracts.validate_safe_relpath("reports/m6/summary.json") == Path("reports", "m6", "summary.json")
        assert contracts.validate_safe_relpath("a\\b\\c.txt") == Path("a", "b", "c.txt")


class TestConsolidationC2ResourceGovernance:
    """C2: Zero circular dependency between resource_v2.py and deprecated resources.py."""

    @pytest.mark.parametrize(
        "rel_path",
        [
            "resource_v2.py",
            "cli.py",
            "isolation.py",
            "amf/benchmark.py",
            "vcfe_v3/ipc_v4.py",
        ],
    )
    def test_active_modules_do_not_import_deprecated_resources_at_runtime(self, rel_path: str) -> None:
        imported = _runtime_imported_modules(_AIM_ULTRA_ROOT / rel_path)
        assert "resources" not in imported
        assert not any(m.endswith(".resources") for m in imported), f"{rel_path} still imports resources: {imported}"

    def test_resources_facade_reexports_identical_canonical_symbols(self) -> None:
        assert resources.THREAD_LIMIT_ENV_VARS is resource_v2.THREAD_LIMIT_ENV_VARS
        assert resources.scrub_environment is resource_v2.scrub_environment
        assert resources.HostResourceState is resource_v2.HostResourceState
        assert resources.probe_host_resources is resource_v2.probe_host_resources
        assert resources.sample_process_memory_mib is resource_v2.sample_process_memory_mib
        assert resources.ResourceUsageTotals is resource_v2.ResourceUsageTotals

    def test_legacy_central_resource_controller_delegates_to_v2(self) -> None:
        ctrl = resources.CentralResourceController()
        assert isinstance(ctrl.canonical_controller, resource_v2.ResourceControllerV2)
        state = ctrl.check_heavy_ram_headroom()
        assert isinstance(state, resource_v2.HostResourceState)
        assert state.logical_cpus >= 1

    def test_scrub_environment_strips_secrets_and_caps_threads(self) -> None:
        env = resource_v2.scrub_environment(
            {
                "PATH": "/usr/bin",
                "KAGGLE_TOKEN": "secret-token",
                "OPENAI_API_KEY": "sk-secret",
                "AWS_SECRET_ACCESS_KEY": "aws-secret",
                "CUSTOM_UNALLOWED": "drop-me",
            },
            worker_threads=2,
            allow_gpu=False,
            allow_network=False,
        )
        assert env["PATH"] == "/usr/bin"
        assert "KAGGLE_TOKEN" not in env
        assert "OPENAI_API_KEY" not in env
        assert "AWS_SECRET_ACCESS_KEY" not in env
        assert "CUSTOM_UNALLOWED" not in env
        assert env["OMP_NUM_THREADS"] == "2"
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert env["HF_HUB_OFFLINE"] == "1"


class TestH1R2InventoryHonesty:
    """Priority 2 (H1): R2 inventory statuses strictly reflect actual regression & benchmark evidence."""

    @staticmethod
    def _base_report(*, regression: dict | None, tb_ok: bool = False, rust_ok: bool = False) -> dict:
        return {
            "benchmarks": {
                "sub003_native_bridge": {
                    "rust_backend": {
                        "backend_kind": "rust_native" if rust_ok else "compiled_numpy",
                        "max_abs_err_vs_scalar": 0.0 if rust_ok else None,
                    },
                    "parity_verified": True,
                }
            },
            "track_b": {
                "status": "PASS" if tb_ok else "NOT_PROVIDED",
                "verified_by_m6_evaluator": tb_ok,
                "cgroup_after": {"parsed": {"memory_peak_mib": 412.5}} if tb_ok else {},
            },
            "regression": regression,
        }

    @staticmethod
    def _row_by_id(rows: list[tuple[str, str, str, str, str]], cap_id: str) -> str:
        for _, inv_id, _, status, _ in rows:
            if cap_id in inv_id:
                return status
        raise KeyError(cap_id)

    def test_h1_all_tests_passing(self) -> None:
        from scripts.aim_ultra.run_full_qualification import _r2_inventory_rows

        rep = self._base_report(
            regression={
                "pytest_aim_ultra": {"passed": True},
                "test_quota_ops": {"passed": True},
                "unit_tests_all": {"passed": True, "classification": "PASS"},
            },
            tb_ok=True,
            rust_ok=True,
        )
        rows = _r2_inventory_rows(rep)
        assert self._row_by_id(rows, "RES-002") == "IMPLEMENTED_AND_VERIFIED"
        assert self._row_by_id(rows, "SUB-001") == "IMPLEMENTED_AND_VERIFIED"
        assert self._row_by_id(rows, "ALG-001") == "IMPLEMENTED_AND_VERIFIED"
        assert self._row_by_id(rows, "OPS-001") == "IMPLEMENTED_AND_VERIFIED"
        assert self._row_by_id(rows, "RES-001") == "DEPRECATED"

    def test_h1_unit_tests_failing(self) -> None:
        from scripts.aim_ultra.run_full_qualification import _r2_inventory_rows

        rep = self._base_report(
            regression={
                "pytest_aim_ultra": {"passed": True},
                "test_quota_ops": {"passed": True},
                "unit_tests_all": {"passed": False, "classification": "FAILED"},
            },
            tb_ok=False,
        )
        rows = _r2_inventory_rows(rep)
        assert self._row_by_id(rows, "ALG-001") == "FAILED_REGRESSION"
        assert self._row_by_id(rows, "SUB-001") == "IMPLEMENTED_AND_VERIFIED"

    def test_h1_required_regression_missing(self) -> None:
        from scripts.aim_ultra.run_full_qualification import _r2_inventory_rows

        rep = self._base_report(
            regression={
                "pytest_aim_ultra": {"passed": True},
            },
            tb_ok=False,
        )
        rows = _r2_inventory_rows(rep)
        assert self._row_by_id(rows, "ALG-001") == "IMPLEMENTED_BUT_PARTIALLY_VERIFIED"
        assert self._row_by_id(rows, "OPS-001") == "IMPLEMENTED_BUT_PARTIALLY_VERIFIED"
        assert self._row_by_id(rows, "SUB-001") == "IMPLEMENTED_AND_VERIFIED"

    def test_h1_regression_unavailable(self) -> None:
        from scripts.aim_ultra.run_full_qualification import _r2_inventory_rows

        rep = self._base_report(regression=None, tb_ok=False)
        rows = _r2_inventory_rows(rep)
        assert self._row_by_id(rows, "SUB-001") == "IMPLEMENTED_BUT_UNVERIFIED"
        assert self._row_by_id(rows, "ALG-001") == "IMPLEMENTED_BUT_UNVERIFIED"
        assert self._row_by_id(rows, "RES-002") == "IMPLEMENTED_BUT_UNVERIFIED"
        assert self._row_by_id(rows, "KAG-001") == "BLOCKED_BY_ENVIRONMENT"

    def test_h1_partial_subsystem_verification(self) -> None:
        from scripts.aim_ultra.run_full_qualification import _r2_inventory_rows

        rep = self._base_report(
            regression={
                "pytest_aim_ultra": {"passed": True},
                "test_quota_ops": {"passed": True},
                "unit_tests_all": {"passed": False, "classification": "PASS_WITH_EXPECTED_RELEASE_MANIFEST_FREEZE"},
            },
            tb_ok=False,
            rust_ok=False,
        )
        rows = _r2_inventory_rows(rep)
        assert self._row_by_id(rows, "RES-002") == "IMPLEMENTED_BUT_PARTIALLY_VERIFIED"
        assert self._row_by_id(rows, "SUB-003") == "IMPLEMENTED_BUT_PARTIALLY_VERIFIED"
        assert self._row_by_id(rows, "MM-002") == "IMPLEMENTED_BUT_PARTIALLY_VERIFIED"
        assert self._row_by_id(rows, "ALG-001") == "IMPLEMENTED_AND_VERIFIED"
