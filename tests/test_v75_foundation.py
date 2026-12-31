"""Comprehensive AMDE V7.5 Foundation tests (correctness, differential parity, security, resources, Classic, AIM ULTRA adapter)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

import pytest
from tests._symlink_support import require_symlink

from amde_v75 import AIM_ULTRA_GA_COMMIT, NUMERIC_CONTRACT_VERSION
from amde_v75.adapters.aim_ultra_ga import AimUltraGaAdapter
from amde_v75.classic import (
    ClassicAutoMLPipeline,
    assert_zero_duplicate_leakage,
    build_synthetic_classification_fixture,
    evaluate_cache_summary,
)
from amde_v75.compute import (
    TensorView,
    assert_bitwise_f64_equal,
    canonicalize_program,
    is_native_core_compatible,
    load_verified_native_core,
    step_program,
)
from amde_v75.core import (
    DeadlineExceededError,
    DivergenceError,
    LifecycleState,
    SecurityBoundaryError,
    TaskOrchestrator,
    ValidationError,
    redact_env,
    strict_json_dumps,
    strict_json_loads,
)
from amde_v75.data import ArtifactRegistry, DatasetSpec, ExperimentStore, sha256_bytes
from amde_v75.extensions import V8_EXTENSION_CAPABILITIES
from amde_v75.ir import (
    COMMUTATIVE_OPS,
    IRNode,
    IRProgram,
    IntelligencePlanIR,
    canonicalize_program_ref,
    step_program_ref,
)
from amde_v75.knowledge import AgktiKnowledgeClient
from amde_v75.ledger import IdempotencyConflictError, TamperDetectedError, WalEventLedger
from amde_v75.resources import (
    EnforcementLevel,
    HardMemoryEnforcementUnavailableError,
    ResourceControllerV2,
    ResourceProfile,
)
from amde_v75.sandbox import BoundedSubprocessRunner, _terminate_tree_windows, validate_external_url


def test_zero_eager_heavy_ml_imports_pr010() -> None:
    res = subprocess.run(
        [sys.executable, "-c", "import sys, amde_v75; print(any(m in sys.modules for m in ('numpy','sklearn','torch','lightgbm')))"],
        capture_output=True, text=True, check=True, timeout=15,
    )
    assert res.stdout.strip() == "False"


def test_core_lifecycle_deadline_strict_json_and_redaction() -> None:
    orch = TaskOrchestrator()
    orch.initialize()
    assert orch.state == LifecycleState.INITIALIZED
    assert orch.run_task("ok", lambda dl: 42) == 42
    orch.cancel()
    with pytest.raises(DeadlineExceededError):
        orch.run_task("cancelled", lambda dl: 1)
    with pytest.raises(ValidationError):
        strict_json_dumps({"x": float("nan")})
    with pytest.raises(ValidationError):
        strict_json_loads('{"x": NaN}')
    clean = redact_env({"PATH": "/bin", "GITHUB_TOKEN": "secret", "API_KEY": "123", "HOME": "/tmp"})
    assert "GITHUB_TOKEN" not in clean and "API_KEY" not in clean and clean["PATH"] == "/bin"


def test_wal_event_ledger_chain_idempotency_symlink_and_tamper(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.sqlite3"
    with WalEventLedger(db_path) as led:
        e1 = led.append("ev-1", "TEST", {"a": 1})
        e2 = led.append("ev-1", "TEST", {"a": 1})
        assert e1["event_sha256"] == e2["event_sha256"]
        with pytest.raises(IdempotencyConflictError):
            led.append("ev-1", "TEST", {"a": 2})
        led.append("ev-2", "TEST", {"b": 2})
        ok, cnt, msg = led.verify_chain_streaming()
        assert ok and cnt == 2 and msg == "OK"

    # Tamper anchor sidecar -> must detect
    anc = db_path.with_suffix(".anchor.json")
    anc_obj = json.loads(anc.read_text(encoding="utf-8"))
    anc_obj["head_sha256"] = "f" * 64
    anc.write_text(json.dumps(anc_obj), encoding="utf-8")
    with WalEventLedger(db_path) as led:
        ok, _, msg = led.verify_chain_streaming()
        assert not ok and "anchor" in msg


def test_wal_event_ledger_rejects_symlink(tmp_path: Path) -> None:
    require_symlink("WalEventLedger symlink rejection")
    db_path = tmp_path / "ledger.sqlite3"
    with WalEventLedger(db_path) as led:
        led.append("ev-1", "TEST", {"a": 1})
    link = tmp_path / "link.sqlite3"
    link.symlink_to(db_path)
    with pytest.raises(TamperDetectedError):
        WalEventLedger(link)


def test_wal_ledger_concurrent_init_append_and_verify(tmp_path: Path) -> None:
    import threading

    db_path = tmp_path / "concurrent.sqlite3"
    errors: list[BaseException] = []

    def _worker(tid: int) -> None:
        try:
            with WalEventLedger(db_path) as led:
                for j in range(10):
                    led.append(f"t{tid}-e{j}", "CONC", {"t": tid, "j": j})
                    ok, _, msg = led.verify_chain_streaming()
                    assert ok, f"tid={tid} j={j}: {msg}"
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors, errors
    with WalEventLedger(db_path) as led:
        ok, cnt, msg = led.verify_chain_streaming()
        assert ok and cnt == 60 and msg == "OK"


def test_resource_controller_v2_honesty_pr022() -> None:
    rc = ResourceControllerV2()
    rep = rc.verify_enforcement()
    if not rep.memory_limit_enforced:
        assert rep.enforcement_level in (EnforcementLevel.MONITORED, EnforcementLevel.UNSUPPORTED)
        with pytest.raises(HardMemoryEnforcementUnavailableError):
            rc.verify_enforcement(require_hard_limit=True)
        rc_strict = ResourceControllerV2(ResourceProfile(require_hard_limit=True))
        with pytest.raises(HardMemoryEnforcementUnavailableError):
            rc_strict.verify_enforcement()
    with rc.reserve_threads("w", 2):
        assert rc.snapshot()["threads_in_use"] == 2
        with pytest.raises(RuntimeError, match="admission denied"):
            with rc.reserve_threads("w2", 3):
                pass


def test_resource_controller_v2_scoped_cgroup_v2_real_enforcement() -> None:
    import json as _json
    import platform as _plat
    import shutil as _shutil
    import subprocess as _sp
    import sys as _sys

    if _plat.system() != "Linux" or not _shutil.which("systemd-run"):
        pytest.skip("systemd-run cgroup v2 user scope unavailable on this platform")
    probe = _sp.run(
        ResourceControllerV2.build_scoped_memory_command([_sys.executable, "-c", "print('ok')"], memory_mb=64),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip(f"systemd-run --user --scope unavailable in runner: {probe.stderr.strip()[:120]}")

    check_code = (
        "import json; from amde_v75.resources import ResourceControllerV2, ResourceProfile; "
        "r = ResourceControllerV2(ResourceProfile(require_hard_limit=True)).verify_enforcement(); "
        "print(json.dumps(r.to_dict()))"
    )
    cmd = ResourceControllerV2.build_scoped_memory_command([_sys.executable, "-c", check_code], memory_mb=64)
    out = _sp.run(cmd, capture_output=True, text=True, timeout=15, check=True)
    rep = _json.loads(out.stdout.strip())
    assert rep["enforcement_level"] == "ENFORCED"
    assert rep["memory_limit_enforced"] is True
    assert rep["os_enforced_limit_mb"] == 64.0
    assert "cgroup_v2_memory_max_active:" in rep["reason"]

    oom_cmd = ResourceControllerV2.build_scoped_memory_command(
        [_sys.executable, "-c", "b = bytearray(160 * 1024 * 1024); print(len(b))"],
        memory_mb=64,
        swap_max_mb=0,
    )
    oom = _sp.run(oom_cmd, capture_output=True, text=True, timeout=15, check=False)
    assert oom.returncode in (-9, 137)

    # Scoped subprocess API: success, OOM kill, external SIGKILL (non-OOM), nonzero exit,
    # exec_error, and timeout cleanup — verifying exact OS-level cause attribution!
    ok_res = ResourceControllerV2.run_scoped_subprocess(
        [_sys.executable, "-c", "print('contained_ok')"],
        memory_mb=64,
        cpu_quota_pct=100,
        timeout_s=10,
        require_hard_limit=True,
    )
    assert ok_res.returncode == 0 and ok_res.memory_limit_enforced is True and ok_res.scope_verified is True
    assert ok_res.oom_killed is False and ok_res.termination_cause == "success"
    assert ok_res.stdout.strip() == "contained_ok" and ok_res.os_enforced_limit_mb == 64.0
    assert ok_res.verified_cgroup_limits is not None
    assert ok_res.verified_cgroup_limits["memory_max"] == str(64 * 1024 * 1024)
    assert ok_res.verified_cgroup_limits["memory_swap_max"] == "0"

    oom_res = ResourceControllerV2.run_scoped_subprocess(
        [_sys.executable, "-c", "import subprocess, sys; sys.exit(subprocess.call([sys.executable, '-c', 'b=bytearray(160*1024*1024)']))"],
        memory_mb=64,
        timeout_s=15,
        swap_max_mb=0,
        require_hard_limit=True,
    )
    assert oom_res.memory_limit_enforced is True and oom_res.scope_verified is True
    assert oom_res.oom_killed is True and oom_res.termination_cause == "oom_killed"
    assert oom_res.systemd_result == "oom-kill" and oom_res.timed_out is False

    # External SIGKILL WITHOUT an OOM event must NOT be misclassified as OOM!
    kill_res = ResourceControllerV2.run_scoped_subprocess(
        [_sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"],
        memory_mb=64,
        timeout_s=10,
        require_hard_limit=True,
    )
    assert kill_res.memory_limit_enforced is True and kill_res.scope_verified is True
    assert kill_res.returncode in (-9, 137)
    assert kill_res.oom_killed is False
    assert kill_res.termination_cause == "external_sigkill"
    assert kill_res.systemd_result != "oom-kill"

    nz_res = ResourceControllerV2.run_scoped_subprocess(
        [_sys.executable, "-c", "import sys; sys.exit(7)"],
        memory_mb=64,
        timeout_s=10,
        require_hard_limit=True,
    )
    assert nz_res.returncode == 7 and nz_res.scope_verified is True
    assert nz_res.oom_killed is False and nz_res.termination_cause == "nonzero_exit"

    exec_err = ResourceControllerV2.run_scoped_subprocess(
        ["/nonexistent/amde_no_such_binary"],
        memory_mb=64,
        timeout_s=10,
        require_hard_limit=True,
    )
    assert exec_err.scope_verified is True and exec_err.oom_killed is False
    assert exec_err.termination_cause == "exec_error" and exec_err.returncode == 127

    to_res = ResourceControllerV2.run_scoped_subprocess(
        [_sys.executable, "-c", "import time; time.sleep(30)"],
        memory_mb=64,
        timeout_s=0.6,
        require_hard_limit=True,
    )
    assert to_res.timed_out is True and to_res.oom_killed is False
    assert to_res.termination_cause == "timeout" and to_res.elapsed_ms < 8000.0


def test_resource_controller_v2_run_scoped_fails_closed_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil as _shutil
    import sys as _sys

    monkeypatch.setattr(_shutil, "which", lambda _name: None)
    with pytest.raises(HardMemoryEnforcementUnavailableError):
        ResourceControllerV2.run_scoped_subprocess([_sys.executable, "-c", "print(1)"], memory_mb=64, require_hard_limit=True)
    mon_res = ResourceControllerV2.run_scoped_subprocess([_sys.executable, "-c", "print('mon')"], memory_mb=64, require_hard_limit=False)
    assert mon_res.memory_limit_enforced is False and mon_res.returncode == 0 and mon_res.stdout.strip() == "mon"


def test_resource_controller_v2_single_trampoline_scope_failure_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess as _sp
    import sys as _sys

    real_popen = _sp.Popen
    scope_calls: list[list[str]] = []

    class _FakeFailScope:
        returncode = 1

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            return "", "Failed to connect to bus"

        def poll(self) -> int:
            return 1

        def kill(self) -> None:
            pass

    def _fake_popen(argv: list[str], **kwargs: object) -> object:
        if argv and "systemd-run" in str(argv[0]):
            scope_calls.append(argv)
            return _FakeFailScope()
        return real_popen(argv, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(_sp, "Popen", _fake_popen)
    if _sys.platform != "linux":
        pytest.skip("systemd-run fallback path is Linux-only")
    with pytest.raises(HardMemoryEnforcementUnavailableError):
        ResourceControllerV2.run_scoped_subprocess([_sys.executable, "-c", "print(1)"], memory_mb=64, require_hard_limit=True)
    fb = ResourceControllerV2.run_scoped_subprocess([_sys.executable, "-c", "print('fb_ok')"], memory_mb=64, require_hard_limit=False)
    assert fb.returncode == 0 and fb.stdout.strip() == "fb_ok"
    assert fb.memory_limit_enforced is False and fb.scope_verified is False
    assert fb.enforcement_level == EnforcementLevel.MONITORED
    assert len(scope_calls) == 2


def test_cas_artifacts_lineage_export_backup(tmp_path: Path) -> None:
    reg = ArtifactRegistry(tmp_path / "cas")
    d = reg.put_bytes(b"hello v75")
    assert reg.put_bytes(b"hello v75") == d
    assert reg.get_bytes(d) == b"hello v75"
    with pytest.raises(SecurityBoundaryError):
        reg.get_bytes("../escape")
    ok, checked, bad = reg.verify_all()
    assert ok and checked == 1 and bad == []

    # Tamper object on disk
    obj_path = tmp_path / "cas" / d[:2] / d
    obj_path.write_bytes(b"corrupted")
    with pytest.raises(SecurityBoundaryError):
        reg.get_bytes(d)

    with ExperimentStore(tmp_path / "exp.sqlite3") as store:
        store.register_dataset(DatasetSpec("ds1", "v1", (10, 3), "float64", ("a", "b", "c"), sha256_bytes(b"d")))
        store.record_experiment("r1", "ds1", "classic", "accuracy", 0.9, 42, {"k": "v"}, artifact_sha256=d)
        sha = store.export_jsonl(tmp_path / "exp.jsonl")
        assert len(sha) == 64
        bak_sha = store.backup_to(tmp_path / "exp.bak")
        assert len(bak_sha) == 64
    with ExperimentStore(tmp_path / "exp2.sqlite3") as store2:
        store2.register_dataset(DatasetSpec("ds1", "v1", (10, 3), "float64", ("a", "b", "c"), sha256_bytes(b"d")))
        assert ExperimentStore.import_jsonl(store2, tmp_path / "exp.jsonl") == 1


def test_ir_contracts_and_stale_native_guard() -> None:
    assert "max" not in COMMUTATIVE_OPS and "min" not in COMMUTATIVE_OPS
    with pytest.warns(RuntimeWarning, match="failed contract check"):
        assert is_native_core_compatible(type("_Stale", (), {})()) is False

    # Dead l2_norm rejected
    with pytest.raises(ValidationError):
        IRNode(op="l2_norm", ir_type="scalar").validate()

    # IntelligencePlanIR validation
    plan = IntelligencePlanIR(
        plan_id="plan-1",
        schema_version="v75-ir/1.0.0",
        dataset_ref={"dataset_id": "ds1", "content_sha256": "a" * 64},
        transforms=[],
        algorithm={"kind": "classic"},
        execution_plan={"backend": "cpu"},
        resource_constraints={"max_memory_mb": 512, "max_threads": 2},
        verification_constraints={"strict_ieee": True},
        provenance={"created_by": "test"},
    )
    assert json.loads(plan.to_json())["schema_version"] == "v75-ir/1.0.0"

    tv = TensorView(shape=(4, 3, 2), dtype="float64", strides=(6, 2, 1))
    tv.validate()
    assert tv.numel() == 24


def test_python_vs_rust_bitwise_differential_and_233_floats() -> None:
    mod = load_verified_native_core()
    if mod is None:
        pytest.skip("_amde_v75_core wheel not built/installed in this env")
    assert mod.egraph_contract_version() == NUMERIC_CONTRACT_VERSION

    # 1) 233 JSON float roundtrip boundary check (PR-024 / AGKTI-LIVE-001)
    vals = [
        0.0, -0.0, 1.0, -1.0, 0.3, 0.1 + 0.2, 1e-4,
        math.nextafter(1e-4, 0.0), math.nextafter(1e-4, 1.0),
        9.99999e-5, 9.999999e-5, 1e-5, math.nextafter(1e-5, 0.0),
        1e-6, -1e-6, math.nextafter(-1e-6, 0.0), 1e-7, -1e-7,
        1e-10, 1e-100, 1e-308, math.ldexp(1.0, -1074), -math.ldexp(1.0, -1074),
        1000.0, 9999.9999, 1e4, -1e4,
    ]
    rng = random.Random(20261225)
    while len(vals) < 233:
        v = float(f"{rng.uniform(-9.99999, 9.99999):.12g}e{rng.randint(-320, 3)}")
        if math.isfinite(v) and abs(v) <= 1e4:
            vals.append(v)
    for v in vals:
        prog = IRProgram(name="jf", m_expr=IRNode("const", "scalar", value=v), v_expr=IRNode("var", "scalar", name="gn"), delta_expr=IRNode("var", "vec", name="g"))
        py_c, py_h = canonicalize_program_ref(prog)
        rs_c, rs_h, backend = canonicalize_program(prog, prefer_native=True)
        assert backend == "rust_native"
        assert rs_h == py_h, f"hash mismatch for v={v!r}"
        assert rs_c.canonical_json() == py_c.canonical_json()

    # 2) DEF-V75-004h old-m register non-aliasing & DEF-V75-004g non-finite max trap parity
    p_alias = IRProgram("alias", IRNode("var", "vec", name="g"), IRNode("var", "vec", name="m"), IRNode("var", "vec", name="v"))
    py_out = step_program_ref(p_alias, [0.25, -0.0], [0.0, 0.0], [0.2, 0.0], [0.1, -0.0], [0.0, 0.0], [0.0, 0.0], 1.0, 0.01)
    rs_out = step_program(p_alias, [0.25, -0.0], [0.0, 0.0], [0.2, 0.0], [0.1, -0.0], [0.0, 0.0], [0.0, 0.0], 1.0, 0.01, prefer_native=True)
    assert rs_out[4] == "rust_native"
    for idx, lbl in enumerate(("x", "m", "v", "delta")):
        assert_bitwise_f64_equal(py_out[idx], rs_out[idx], label=f"alias.{lbl}")

    p_ninf = IRProgram("ninf", IRNode("var", "scalar", name="gn"), IRNode("var", "scalar", name="xn"), IRNode("max", "vec", (IRNode("var", "vec", name="g"), IRNode("var", "vec", name="prev_g"))))
    with pytest.raises(DivergenceError):
        step_program_ref(p_ninf, [1.0], [0.0], [0.0], [0.0], [float("-inf")], [0.0], 1.0, 0.01)
    with pytest.raises(DivergenceError):
        step_program(p_ninf, [1.0], [0.0], [0.0], [0.0], [float("-inf")], [0.0], 1.0, 0.01, prefer_native=True)

    # 3) 100 seeded random ASTs: bitwise f64 parity (ZERO ULP diff — PR-025!)
    def _gen(ir_type: str, depth: int) -> IRNode:
        if depth <= 0 or rng.random() < 0.35:
            if ir_type == "scalar" and rng.random() < 0.45:
                return IRNode("const", "scalar", value=rng.choice([0.0, -0.0, 1.0, -1.0, 0.25, 1e-5, -1e-6, 1e-4]))
            return IRNode("var", ir_type, name=rng.choice(["lr", "gn", "t"] if ir_type == "scalar" else ["g", "m", "v"]))
        op = rng.choice(["neg", "abs", "sign", "square", "clip_unit", "add", "sub", "mul", "max", "min"])
        if op in ("neg", "abs", "sign", "square", "clip_unit"):
            return IRNode(op, ir_type, (_gen(ir_type, depth - 1),))
        return IRNode(op, ir_type, (_gen(ir_type, depth - 1), _gen(ir_type, depth - 1)))

    gv = [0.0, -0.0, 0.25, -0.75, 1e-4, 1e-5, -1e-6, 1e-7, 1e4, -1e2]
    xv = [0.1, -0.1, 0.0, -0.0, 1.0, -1.0, 1e-5, -1e-6, -1e4, 3.0]
    mv = [-0.0, 0.0, 0.2, -0.3, 1e-6, -1e-5, 0.0, 0.4, 2.0, -2.0]
    vv = [0.0, -0.0, 0.1, 0.5, 1e-5, 1e-6, 1e-4, 2.0, 3.0, 1.0]
    pgv = [u * 0.5 for u in gv]
    pxv = [u * 0.5 for u in xv]
    for i in range(100):
        p = IRProgram(f"r{i}", _gen("vec", 2), _gen("vec", 2), _gen("vec", 2))
        py_c, py_h = canonicalize_program_ref(p)
        rs_c, rs_h, _ = canonicalize_program(p, prefer_native=True)
        assert rs_h == py_h and rs_c.canonical_json() == py_c.canonical_json()
        py_err = rs_err = None
        try:
            py_s = step_program_ref(p, gv, xv, mv, vv, pgv, pxv, 2.0, 0.01)
        except DivergenceError as e:
            py_err = e
        try:
            rs_s = step_program(p, gv, xv, mv, vv, pgv, pxv, 2.0, 0.01, prefer_native=True)
        except DivergenceError as e:
            rs_err = e
        assert bool(py_err) == bool(rs_err), f"trap mismatch r{i}: py={py_err} rs={rs_err}"
        if py_err is None:
            for idx, lbl in enumerate(("x", "m", "v", "delta")):
                assert_bitwise_f64_equal(py_s[idx], rs_s[idx], label=f"r{i}.{lbl}")


def test_sandbox_timeout_windows_taskkill_and_ssrf() -> None:
    runner = BoundedSubprocessRunner()
    out = runner.run([sys.executable, "-c", "import time; time.sleep(10)"], timeout_s=0.2, grace_s=0.3)
    assert out.timed_out is True and out.terminated_verified is True

    # Mock Windows taskkill TimeoutExpired — must stay bounded and record error
    with patch("amde_v75.sandbox.subprocess.run", side_effect=subprocess.TimeoutExpired(["taskkill"], 2.0)) as mk:
        ok, errs = _terminate_tree_windows(1234, 0.5)
        assert not ok and any("TimeoutExpired" in e for e in errs)
        assert mk.call_args.kwargs["timeout"] == 2.0

    with pytest.raises(SecurityBoundaryError):
        validate_external_url("http://example.com")
    with pytest.raises(SecurityBoundaryError):
        validate_external_url("https://127.0.0.1/secret")


def test_agkti_package_client_and_aim_ultra_ga_adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Always verify client against a self-contained synthetic bundle (works on 3-OS CI runners too)
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    rules_b = json.dumps({"rules": [{"id": "PR-016", "enforcement_kind": "EXECUTABLE_PROBE"}]}).encode("utf-8")
    find_b = (json.dumps({"id": "MAT-0027", "status": "REJECTED"}) + "\n").encode("utf-8")
    fm_b = json.dumps({"failure_modes": [{"title": "taskkill hang", "failure_mechanism": "no timeout"}]}).encode("utf-8")
    files = {
        "prevention_rules.json": rules_b,
        "findings.jsonl": find_b,
        "known_failure_modes.json": fm_b,
    }
    meta = {}
    for k, v in files.items():
        (pkg / k).write_bytes(v)
        meta[k] = {"sha256": sha256_bytes(v), "bytes": len(v)}
    pkg_sha = sha256_bytes("\n".join(f"{k}:{meta[k]['sha256']}" for k in sorted(meta)).encode("utf-8"))
    (pkg / "manifest.json").write_text(json.dumps({"schema_version": "agkti-eng-pkg/1.1.0", "package_sha256": pkg_sha, "files": meta}), encoding="utf-8")
    kc_syn = AgktiKnowledgeClient(pkg)
    assert len(kc_syn.list_rules()) == 1
    assert len(kc_syn.list_refuted_findings()) == 1
    assert len(kc_syn.query_failure_modes("taskkill")) == 1
    # Tamper detection
    (pkg / "findings.jsonl").write_bytes(find_b + b"\n")
    with pytest.raises(SecurityBoundaryError):
        AgktiKnowledgeClient(pkg)

    # Host-present real AGKTI package & AIM ULTRA GA anchor verification
    real_pkg = Path(__file__).resolve().parents[1] / "vendor" / "agkti_eng_pkg_v1.1.0"
    if real_pkg.is_dir():
        kc = AgktiKnowledgeClient(real_pkg)
        assert len(kc.list_rules()) >= 28
        assert len(kc.list_refuted_findings()) == 3
        assert len(kc.query_failure_modes("taskkill")) >= 1

    ad = AimUltraGaAdapter()
    if ad.git_dir.exists():
        res = ad.verify_ga_anchor()
        assert res.ok is True and res.upstream_commit == AIM_ULTRA_GA_COMMIT
        assert res.payload["replay_package_matched"] is True
    else:
        missing = ad.verify_ga_anchor()
        assert missing.ok is False and missing.error_class == "UpstreamUnavailable"

    # Failure & secret-env isolation ALWAYS tested on every OS
    bad = ad.run_isolated_probe("raise RuntimeError('boom')")
    assert bad.ok is False and bad.error_class == "SubprocessFailed"
    monkeypatch.setenv("SECRET_TOKEN", "do_not_leak")
    env_check = ad.run_isolated_probe("import os; print('SECRET_TOKEN' in os.environ)")
    assert env_check.ok is True and env_check.payload["stdout"].strip() == "False"


def test_classic_automl_end_to_end_and_v8_protocols(tmp_path: Path) -> None:
    X, y, cols = build_synthetic_classification_fixture(n_samples=90, seed=42)
    reg = ArtifactRegistry(tmp_path / "cas")
    with ExperimentStore(tmp_path / "exp.sqlite3") as store, WalEventLedger(tmp_path / "led.sqlite3") as led:
        pipe = ClassicAutoMLPipeline(task="classification", metric_id="accuracy", cv_folds=3, seed=42)
        res = pipe.fit_and_select(X, y, cols, registry=reg, store=store, ledger=led, dataset_id="synth_cls")
        assert res.cv_score >= 0.85
        assert len(pipe.predict(X[:5], cols)) == 5
        # PR-013: reordered columns rejected
        with pytest.raises(ValidationError, match="Schema column mismatch"):
            pipe.predict(X[:2], ["f1", "f0", "f2"])
        # PR-004: second run hits cache, changing metric_id creates separate entry
        res2 = pipe.fit_and_select(X, y, cols, dataset_id="synth_cls")
        assert res2.cache_hits == 2
        pipe.metric_id = "f1_macro"
        res3 = pipe.fit_and_select(X, y, cols, dataset_id="synth_cls")
        assert res3.cache_hits == 0
        assert len(evaluate_cache_summary(pipe)) == 4
        # PR-003: duplicate-row leakage caught
        with pytest.raises(ValidationError, match="leakage"):
            assert_zero_duplicate_leakage(X[:5], X[:5])
        ok, cnt, _ = led.verify_chain_streaming()
        assert ok and cnt == 1

    assert all(v == "DESIGNED" for v in V8_EXTENSION_CAPABILITIES.values())
