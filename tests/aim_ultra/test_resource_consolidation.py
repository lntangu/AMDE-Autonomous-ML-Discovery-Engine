"""Tests proving single canonical ResourceControllerV2 authority & safe migration."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import threading
import time

import pytest

from amde.aim_ultra.contracts import (
    MetricStatus,
    ResourceBudget,
    ResourceLimitError,
    ResourceSnapshot,
    VerificationDecision,
    VerificationPolicy,
)
from amde.aim_ultra.discovery_loop import UnifiedDiscoveryEngine
from amde.aim_ultra.ir import make_sgd_program
from amde.aim_ultra.isolation import run_isolated_candidate_worker
from amde.aim_ultra.resource_v2 import (
    ResourceControllerV2,
    profile_dev_workstation,
    profile_host_2gib_cgroup,
    profile_kaggle_dual_t4,
)
from amde.aim_ultra.resources import CentralResourceController
from amde.aim_ultra.verification import IndependentVerificationAuthority


def _make_fake_cgroup(base: Path, mem_max: str | None, swap_max: str | None) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    if mem_max is not None:
        (base / "memory.max").write_text(f"{mem_max}\n", encoding="utf-8")
    if swap_max is not None:
        (base / "memory.swap.max").write_text(f"{swap_max}\n", encoding="utf-8")
    (base / "memory.current").write_text("1048576\n", encoding="utf-8")
    (base / "memory.peak").write_text("2097152\n", encoding="utf-8")
    (base / "memory.swap.current").write_text("0\n", encoding="utf-8")
    (base / "memory.stat").write_text("file 4096\nanon 1044480\n", encoding="utf-8")
    (base / "memory.events").write_text("oom_kill 0\n", encoding="utf-8")
    return base


def test_legacy_facade_delegates_without_competing_state(tmp_path: Path) -> None:
    budget = ResourceBudget(max_logical_threads=2, worker_threads=1, max_processes=1, max_disk_mib=16.0)
    facade = CentralResourceController(budget, disk_root=tmp_path)
    assert isinstance(facade.canonical_controller, ResourceControllerV2)
    # Facade must NOT maintain its own independent lock or totals dictionary.
    assert not hasattr(facade, "_lock")
    assert not hasattr(facade, "_totals")
    assert facade.budget == facade.canonical_controller.budget
    assert facade.disk_root == facade.canonical_controller.disk_root

    with facade.reserve("legacy_op", threads=1, processes=1, disk_mib=4.0):
        c_snap = facade.canonical_controller.snapshot()
        assert c_snap["active_threads"] == 1
        assert c_snap["active_processes"] == 1
        assert c_snap["reserved_disk_mib"] == 4.0
        with pytest.raises(ResourceLimitError):
            with facade.canonical_controller.reserve("competing", threads=0, processes=1):
                pass
    totals = facade.snapshot_totals()
    assert totals["leases_granted"] == 1
    assert totals["leases_rejected"] == 1
    assert totals["active_threads"] == 0
    assert totals["active_processes"] == 0


def test_budget_cannot_widen_profile_limits() -> None:
    prof_2g = profile_host_2gib_cgroup()
    with pytest.raises(ResourceLimitError, match="max_rss_mib"):
        ResourceControllerV2(prof_2g, budget=ResourceBudget(max_rss_mib=4096.0, max_commit_mib=4096.0))
    with pytest.raises(ResourceLimitError, match="allow_gpu"):
        ResourceControllerV2(prof_2g, budget=ResourceBudget(allow_gpu=True, max_vram_mib=1024.0))


def test_concurrent_reservations_and_exception_cleanup() -> None:
    ctrl = ResourceControllerV2.from_budget(
        ResourceBudget(max_logical_threads=4, worker_threads=1, max_processes=2, max_disk_mib=20.0)
    )
    peak_threads = 0
    peak_procs = 0
    obs_lock = threading.Lock()
    granted = 0
    denied = 0

    def _work(idx: int) -> None:
        nonlocal peak_threads, peak_procs, granted, denied
        try:
            with ctrl.reserve(f"w_{idx % 4}", threads=1, processes=1, disk_mib=5.0):
                sn = ctrl.snapshot()
                with obs_lock:
                    granted += 1
                    peak_threads = max(peak_threads, sn["active_threads"])
                    peak_procs = max(peak_procs, sn["active_processes"])
                time.sleep(0.01)
                if idx % 5 == 0:
                    raise RuntimeError("simulated worker crash")
        except ResourceLimitError:
            with obs_lock:
                denied += 1
        except RuntimeError:
            pass

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(_work, range(24)))

    assert peak_threads <= 4
    assert peak_procs <= 2
    assert granted >= 2
    totals = ctrl.snapshot_totals()
    assert totals["leases_granted"] == granted
    assert totals["leases_rejected"] == denied
    assert totals["active_threads"] == 0
    assert totals["active_processes"] == 0
    assert totals["reserved_disk_mib"] == 0.0


def test_exception_releases_gpu_and_preserves_cumulative_spend() -> None:
    prof = profile_kaggle_dual_t4()
    budget = ResourceBudget(
        max_logical_threads=4,
        worker_threads=1,
        allow_gpu=True,
        max_vram_mib=28672.0,
        max_api_tokens=100,
        max_cost_usd=0.5,
    )
    ctrl = ResourceControllerV2(prof, budget=budget)

    with pytest.raises(RuntimeError, match="boom"):
        with ctrl.reserve(
            "gpu_job",
            threads=1,
            api_tokens=60,
            cost_usd=0.25,
            require_gpu=True,
            gpu_device_index=0,
            vram_mib=8000.0,
        ):
            assert ctrl.snapshot()["active_vram_by_device_mib"]["gpu_0"] == 8000.0
            raise RuntimeError("boom")

    # Reusable capacity released, cumulative API/USD spend NOT refunded.
    sn = ctrl.snapshot()
    assert sn["active_threads"] == 0
    assert sn["active_vram_by_device_mib"]["gpu_0"] == 0.0
    totals = ctrl.snapshot_totals()
    assert totals["total_api_tokens"] == 60
    assert totals["total_cost_usd"] == pytest.approx(0.25)

    # Cannot pool VRAM without explicit device_index.
    with pytest.raises(ResourceLimitError, match="gpu_device_index"):
        with ctrl.reserve("bad_gpu", threads=0, require_gpu=True, vram_mib=100.0):
            pass
    # Cannot exceed single-device usable VRAM even though total dual-T4 headroom is higher.
    with pytest.raises(ResourceLimitError, match="VRAM budget exceeded on gpu_0"):
        with ctrl.reserve_gpu_vram("too_big", device_index=0, vram_mib=15000.0):
            pass
    # Cannot exceed remaining cumulative token spend.
    with pytest.raises(ResourceLimitError, match="API token budget exceeded"):
        with ctrl.reserve("tok_over", threads=0, api_tokens=50):
            pass


def test_compliance_enforces_missing_telemetry_and_cgroup_v2(tmp_path: Path) -> None:
    ctrl = ResourceControllerV2(profile_host_2gib_cgroup())
    missing_snap = ResourceSnapshot(
        wall_seconds=None,
        cpu_seconds=None,
        peak_rss_mib=None,
        peak_commit_mib=None,
        disk_written_mib=0.0,
        free_ram_gib_before=8.0,
        free_ram_gib_after=8.0,
        peak_process_count=1,
        gpu_vram_mib=None,
        job_object_assigned=False,
    )
    ok, viols = ctrl.check_compliance(missing_snap, require_job_object_on_windows=True, require_measured_memory=True)
    assert ok is False
    assert any("peak_rss_mib unavailable" in v for v in viols)
    assert any("wall_seconds unavailable" in v for v in viols)
    if os.name == "nt":
        assert any("Windows Job Object" in v for v in viols)
    if not sys.platform.startswith("linux"):
        assert any("requires verified Linux cgroup v2" in v for v in viols)

    good_snap = ResourceSnapshot(
        wall_seconds=0.5,
        cpu_seconds=0.1,
        peak_rss_mib=64.0,
        peak_commit_mib=96.0,
        disk_written_mib=0.0,
        free_ram_gib_before=8.0,
        free_ram_gib_after=8.0,
        peak_process_count=1,
        gpu_vram_mib=None,
        job_object_assigned=True,
        metric_status={"peak_commit_mib": MetricStatus.MEASURED.value},
    )
    cg_ok = _make_fake_cgroup(tmp_path / "cg_ok", "2147483648", "0")
    ok_ov, viols_ov = ctrl.check_compliance(
        good_snap,
        require_job_object_on_windows=True,
        cgroup_dir_override=cg_ok,
        allow_test_override=True,
    )
    assert ok_ov is True, viols_ov

    cg_sw_bad = _make_fake_cgroup(tmp_path / "cg_sw_bad", "2147483648", "1048576")
    ok_sw, viols_sw = ctrl.check_compliance(
        good_snap,
        require_job_object_on_windows=True,
        cgroup_dir_override=cg_sw_bad,
        allow_test_override=True,
    )
    assert ok_sw is False
    assert any("SWAP_EXCEEDS" in v for v in viols_sw)


def test_isolation_verification_and_unified_engine_share_single_controller(tmp_path: Path) -> None:
    ctrl = ResourceControllerV2(profile_dev_workstation(), budget=ResourceBudget(max_wall_seconds=15.0))
    res = run_isolated_candidate_worker(
        {"action": "ping"},
        resource_controller=ctrl,
        work_base_dir=tmp_path,
    )
    assert res.ok, res.error
    assert res.orphan_pids_after_exit == ()
    assert ctrl.snapshot_totals()["peak_rss_mib"] is not None

    # Timeout path cleans up cleanly and records zero leaked leases.
    with ctrl.reserve("timeout_test", threads=1, processes=1):
        t_res = run_isolated_candidate_worker(
            {"action": "sleep_forever", "seconds": 10.0},
            budget=ResourceBudget(max_wall_seconds=0.5),
            resource_controller=ctrl,
            timeout_s=0.4,
            work_base_dir=tmp_path,
        )
    assert t_res.ok is False
    assert t_res.orphan_pids_after_exit == ()
    assert ctrl.snapshot()["active_threads"] == 0
    assert ctrl.snapshot()["active_processes"] == 0

    verifier = IndependentVerificationAuthority(
        VerificationPolicy(property_test_trials=4, property_test_seed=1, require_formal_bounds=False),
        resource_controller=ctrl,
    )
    rep = verifier.verify_candidate(make_sgd_program(), use_isolated_worker=True, steps=6, lr=0.02)
    assert rep.decision == VerificationDecision.PASS, rep.failures
    assert ctrl.snapshot()["active_threads"] == 0
    assert ctrl.snapshot()["active_processes"] == 0

    with UnifiedDiscoveryEngine(tmp_path / "uni") as engine:
        assert engine.resource_controller is engine.resource_v2
        assert engine.verifier.resource_controller is engine.resource_controller
        assert isinstance(engine.resource_controller, ResourceControllerV2)
