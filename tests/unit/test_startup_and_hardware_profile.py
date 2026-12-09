"""Regression tests for lazy root exports, HardwareProfile caching/fast probe, and CLI UX."""

from __future__ import annotations

import subprocess
import sys
import unittest
from unittest.mock import patch

import amde
from amde.hardware.profile import HardwareProfile


class TestStartupAndHardwareProfile(unittest.TestCase):
    def test_all_exports_resolve_via_pep562_lazy_loader(self) -> None:
        for name in amde.__all__:
            obj = getattr(amde, name)
            self.assertIsNotNone(obj, f"Exported attribute {name} resolved to None")
        exported_dir = dir(amde)
        for name in amde.__all__:
            self.assertIn(name, exported_dir)
        with self.assertRaises(AttributeError):
            _ = getattr(amde, "__definitely_missing_amde_symbol__")

    def test_hardware_profile_cache_and_force_refresh(self) -> None:
        HardwareProfile.clear_cache()
        try:
            first = HardwareProfile.detect()
            second = HardwareProfile.detect()
            self.assertIs(first, second)
            refreshed = HardwareProfile.detect(force_refresh=True)
            self.assertIsNot(first, refreshed)
            self.assertEqual(first, refreshed)
        finally:
            HardwareProfile.clear_cache()

    def test_hardware_profile_fast_probe_avoids_eager_torch_import(self) -> None:
        # Subprocess guarantees a clean interpreter without torch pre-imported.
        code = (
            "import sys\n"
            "from amde.hardware.profile import HardwareProfile\n"
            "p = HardwareProfile.detect(force_refresh=True)\n"
            "assert p.cpu_physical_cores >= 1\n"
            "assert p.total_ram_mb > 0\n"
            "assert 'torch' not in sys.modules, 'detect() should avoid cold-importing torch'\n"
            "print('OK', p.cuda_available, p.gpu_compute_capability, p.has_tensor_cores)\n"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("OK ", res.stdout)

    def test_hardware_profile_tensor_core_architecture_rule(self) -> None:
        HardwareProfile.clear_cache()
        try:
            with patch.dict(sys.modules, {}, clear=False):
                sys.modules.pop("torch", None)
                with patch(
                    "amde.hardware.profile._probe_cuda_via_nvsmi",
                    return_value=("Quadro P2000", 4096.0, "6.1", False),
                ), patch("amde.hardware.profile.importlib.util.find_spec", return_value=object()), patch(
                    "amde.hardware.profile.importlib_metadata.version", return_value="2.14.1+cu126"
                ):
                    pascal = HardwareProfile.detect(force_refresh=True)
                    self.assertTrue(pascal.cuda_available)
                    self.assertEqual(pascal.gpu_compute_capability, "6.1")
                    self.assertFalse(pascal.has_tensor_cores)

                with patch(
                    "amde.hardware.profile._probe_cuda_via_nvsmi",
                    return_value=("NVIDIA T4", 15360.0, "7.5", True),
                ), patch("amde.hardware.profile.importlib.util.find_spec", return_value=object()), patch(
                    "amde.hardware.profile.importlib_metadata.version", return_value="2.14.1+cu126"
                ):
                    turing = HardwareProfile.detect(force_refresh=True)
                    self.assertTrue(turing.cuda_available)
                    self.assertEqual(turing.gpu_compute_capability, "7.5")
                    self.assertTrue(turing.has_tensor_cores)
        finally:
            HardwareProfile.clear_cache()

    def test_arena_cli_version_flag(self) -> None:
        res = subprocess.run(
            [sys.executable, "-m", "amde.arena.cli", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn(amde.__version__, res.stdout)


if __name__ == "__main__":
    unittest.main()
