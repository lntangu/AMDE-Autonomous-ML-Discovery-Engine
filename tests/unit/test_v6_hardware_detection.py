"""Tests for portable runtime hardware detection and resource-adaptive scheduler."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from amde.v6.hardware import (  # noqa: E402
    HardwareTier,
    _detect_gpu,
    classify_hardware_tier,
    detect_hardware_capabilities,
    make_simulated_capabilities,
)
from amde.v6.scheduler import (  # noqa: E402
    ExecutionProfile,
    ResourceOverrides,
    build_resource_plan,
    scoped_thread_limits,
)


class V6HardwareDetectionTests(unittest.TestCase):
    """Verify safe, cross-platform hardware probing and tier classification."""

    def test_live_detection_fast_cached_and_json_serializable(self) -> None:
        caps = detect_hardware_capabilities(force_refresh=True)
        self.assertGreaterEqual(caps.effective_cpu_cores, 1)
        self.assertGreater(caps.effective_ram_mb, 0.0)
        self.assertLess(caps.detection_time_ms, 5000.0)
        self.assertIn(caps.tier, tuple(HardwareTier))
        self.assertFalse(caps.is_simulated)

        payload = caps.to_dict()
        self.assertIsInstance(payload["isa_flags"], list)
        self.assertEqual(payload["tier"], caps.tier.value)

        # Cached lookup returns identical object cleanly
        caps_cached = detect_hardware_capabilities(force_refresh=False)
        self.assertEqual(caps_cached.to_dict(), payload)

    def test_cgroup_limits_clamp_effective_cpu_and_memory(self) -> None:
        def fake_read(path: Path) -> str | None:
            s = str(path)
            if s.endswith("cpu.max"):
                return "200000 100000"  # 2 vCPU quota
            if s.endswith("memory.max"):
                return str(2 * 1024 * 1024 * 1024)  # 2048 MiB
            return None

        with patch("amde.v6.hardware._read_text_quiet", side_effect=fake_read), \
             patch("amde.v6.hardware._detect_ram_mb", return_value=(32768.0, 24576.0)), \
             patch("amde.v6.hardware._detect_gpu", return_value=(False, False, "none", None, None, None, None)):
            caps = detect_hardware_capabilities(force_refresh=True, probe_gpu=False)

        self.assertEqual(caps.cgroup_cpu_limit, 2.0)
        self.assertEqual(caps.cgroup_mem_limit_mb, 2048.0)
        self.assertLessEqual(caps.effective_cpu_cores, 2)
        self.assertEqual(caps.effective_ram_mb, 2048.0)
        self.assertEqual(caps.tier, HardwareTier.TIER_0_CONSTRAINED)

    def test_all_five_hardware_tiers_classify_consistently(self) -> None:
        self.assertEqual(
            classify_hardware_tier(effective_cpu_cores=2, effective_ram_mb=4096.0, gpu_available=False),
            HardwareTier.TIER_0_CONSTRAINED,
        )
        self.assertEqual(
            classify_hardware_tier(effective_cpu_cores=4, effective_ram_mb=10240.0, gpu_available=False),
            HardwareTier.TIER_1_ENTRY,
        )
        self.assertEqual(
            classify_hardware_tier(effective_cpu_cores=8, effective_ram_mb=16384.0, gpu_available=False),
            HardwareTier.TIER_2_MAINSTREAM,
        )
        self.assertEqual(
            classify_hardware_tier(
                effective_cpu_cores=16, effective_ram_mb=32768.0, gpu_available=True, gpu_memory_mb=8192.0
            ),
            HardwareTier.TIER_3_HIGH_PERF,
        )
        self.assertEqual(
            classify_hardware_tier(
                effective_cpu_cores=32, effective_ram_mb=131072.0, gpu_available=True, gpu_memory_mb=24576.0
            ),
            HardwareTier.TIER_4_WORKSTATION,
        )

    def test_gpu_detection_fails_safely_when_torch_blocked(self) -> None:
        with patch.dict(sys.modules, {"torch": None}), patch(
            "importlib.util.find_spec", side_effect=ModuleNotFoundError("blocked torch")
        ):
            installed, gpu_avail, backend, *_ = _detect_gpu(probe_gpu=True)
        self.assertFalse(gpu_avail)
        self.assertEqual(backend, "none")
        self.assertFalse(installed)

    def test_scheduler_profiles_and_legacy_isa_safety(self) -> None:
        weak_caps = make_simulated_capabilities(
            label="legacy_sse2_no_gpu",
            cpu_model="Legacy Dual Core",
            isa_flags=("sse2",),
            physical_cores=2,
            logical_cores=2,
            total_ram_mb=4096.0,
            gpu_available=False,
            native_c_available=False,
        )
        plan_auto = build_resource_plan(weak_caps, profile=ExecutionProfile.AUTO)
        self.assertEqual(plan_auto.effective_profile, ExecutionProfile.LOW_RESOURCE)
        self.assertEqual(plan_auto.max_workers, 1)
        self.assertEqual(plan_auto.blas_threads, 1)
        self.assertFalse(plan_auto.allow_gpu)
        self.assertFalse(plan_auto.allow_multiprocessing)
        self.assertLessEqual(plan_auto.memory_budget_mb, 512.0)

        ws_caps = make_simulated_capabilities(
            label="workstation_32c_gpu",
            isa_flags=("sse2", "avx", "avx2", "fma", "avx512f"),
            physical_cores=16,
            logical_cores=32,
            total_ram_mb=131072.0,
            gpu_available=True,
            gpu_backend="cuda",
            gpu_memory_mb=24576.0,
            native_c_available=True,
            torch_installed=True,
        )
        plan_bal = build_resource_plan(ws_caps, profile=ExecutionProfile.BALANCED)
        # Balanced never monopolizes all 32 workstation threads
        self.assertLessEqual(plan_bal.max_workers, 4)

        plan_hp = build_resource_plan(
            ws_caps,
            profile=ExecutionProfile.HIGH_PERFORMANCE,
            overrides=ResourceOverrides(explicit_budget_override=80),
        )
        self.assertGreater(plan_hp.max_workers, 4)
        self.assertIsNotNone(plan_hp.budget_change_notice)
        self.assertIn("80", plan_hp.budget_change_notice or "")

    def test_scoped_thread_limits_restores_environment(self) -> None:
        old_omp = os.environ.get("OMP_NUM_THREADS")
        with scoped_thread_limits(2):
            self.assertEqual(os.environ.get("OMP_NUM_THREADS"), "2")
            self.assertEqual(os.environ.get("OPENBLAS_NUM_THREADS"), "2")
        self.assertEqual(os.environ.get("OMP_NUM_THREADS"), old_omp)


if __name__ == "__main__":
    unittest.main()
