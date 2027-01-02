"""Comprehensive unit, security, privacy, and integration tests for ACTN."""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

import pytest

from amde_actn import SCHEMA_VERSION, __version__
from amde_actn.coordinator_contract import validate_future_manifest_envelope
from amde_actn.maintainer import (
    compare_reports,
    export_repro_config,
    inspect_report,
    summarize_reports,
    validate_report,
    verify_by_rerun,
)
from amde_actn.runner import CancellationToken, run_suite
from amde_actn.sanitize import (
    build_sharing_preview,
    collect_minimal_environment,
    compute_report_digest,
    resolve_safe_path,
    sanitize_report,
    sanitize_text,
)
from amde_actn.schema import load_report_file, validate_report_dict
from amde_actn.tasks import SUITE_DEFINITIONS, TASK_REGISTRY, list_suites, resolve_suite_tasks


def test_lazy_import_zero_heavy_ml_and_cli_info() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, amde_actn, amde_actn.cli; "
            "heavy = [m for m in ('numpy','scipy','sklearn','pandas','torch','lightgbm') if m in sys.modules]; "
            "assert not heavy, f'heavy imported: {heavy}'; "
            "print('OK')",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"

    info = subprocess.run([sys.executable, "-m", "amde_actn", "info"], capture_output=True, text=True, timeout=20)
    assert info.returncode == 0
    payload = json.loads(info.stdout)
    assert payload["actn_runner_version"] == __version__
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["offline_only"] is True
    assert payload["automatic_upload"] is False
    assert payload["coordinator_deployed"] is False


def test_benchmark_list_and_unknown_task_rejection() -> None:
    suites = list_suites()
    names = {s["suite"] for s in suites}
    assert set(SUITE_DEFINITIONS).issubset(names)
    with pytest.raises(ValueError, match="Unknown benchmark suite"):
        resolve_suite_tasks("evil_suite")
    with pytest.raises(ValueError, match="Unregistered/disallowed task_id"):
        resolve_suite_tasks("compatibility", ["os.system.rm_rf"])


def test_compatibility_suite_and_schema_validation(tmp_path: Path) -> None:
    out_file = tmp_path / "compat_report.json"
    rep = run_suite("compatibility", output_path=out_file)
    assert rep["execution_status"] == "PASSED"
    assert rep["verification_status"] == "LOCAL_ONLY"
    assert rep["reproducibility_metadata"]["automatic_upload"] is False
    assert rep["reproducibility_metadata"]["offline_mode"] is True
    assert out_file.is_file()

    loaded = load_report_file(out_file)
    ok, errs, warns = validate_report_dict(loaded)
    assert ok, f"errors={errs} warnings={warns}"
    assert not any("Digest mismatch" in w for w in warns)

    ins = inspect_report(out_file)
    assert ins["valid"] is True
    assert ins["task_status_counts"].get("PASSED") == 5


def test_quick_test_and_standard_suites_end_to_end(tmp_path: Path) -> None:
    q_file = tmp_path / "quick.json"
    q_rep = run_suite("quick_test", time_budget_s=6.0, max_threads=1, output_path=q_file)
    assert q_rep["execution_status"] == "PASSED", json.dumps(q_rep["failure_details"], indent=2)
    assert len(q_rep["task_results"]) == 8
    ok, errs, _ = validate_report_dict(q_rep)
    assert ok, errs

    # Regression scaled large target (TD-003 coverage)
    r_rep = run_suite("regression", time_budget_s=6.0, max_threads=1)
    assert r_rep["execution_status"] == "PASSED", json.dumps(r_rep["failure_details"], indent=2)
    for tr in r_rep["task_results"]:
        assert "roc_auc" not in tr["metrics"]
        assert tr["metrics"]["rmse"] >= 0.0

    # Binary classification suite
    b_rep = run_suite("binary_classification", task_ids=["std.bin.linear_sep_v1"], time_budget_s=6.0, max_threads=1)
    assert b_rep["execution_status"] == "PASSED", json.dumps(b_rep["failure_details"], indent=2)
    assert 0.5 <= b_rep["task_results"][0]["metrics"]["roc_auc"] <= 1.0


def test_cancellation_produces_cancelled_status_cleanly() -> None:
    token = CancellationToken()
    token.cancel()
    rep = run_suite("compatibility", cancel_token=token)
    assert rep["execution_status"] == "CANCELLED"
    assert all(r["status"] == "CANCELLED" for r in rep["task_results"])
    assert all(f["category"] == "CANCELLED" for f in rep["failure_details"])
    ok, errs, _ = validate_report_dict(rep)
    assert ok, errs


def test_privacy_sanitization_and_sharing_preview() -> None:
    env = collect_minimal_environment()
    for forbidden in ("username", "hostname", "home_dir", "mac_address", "serial_number", "api_key", "token"):
        assert forbidden not in env

    dirty = (
        r"Error in C:\Users\alice\secret\file.py and /home/bob/proj "
        "token=ghp_1234567890abcdefghijklmnopqrstuv "
        "api_key=sk-1234567890abcdefghij "
        "pypi-1234567890abcdefghijklmnop "
        "contact alice@example.com from 192.168.1.44 mac AA:BB:CC:DD:EE:FF password=supersecret"
    )
    cleaned, hits = sanitize_text(dirty)
    assert "alice" not in cleaned
    assert "bob" not in cleaned
    assert "ghp_" not in cleaned
    assert "sk-" not in cleaned
    assert "pypi-" not in cleaned
    assert "example.com" not in cleaned
    assert "192.168.1.44" not in cleaned
    assert "AA:BB:CC:DD:EE:FF" not in cleaned
    assert "supersecret" not in cleaned
    assert len(hits) >= 5

    base = run_suite("compatibility", task_ids=["compat.python_version"])
    base["environment"]["username"] = "should_strip"
    base["failure_details"].append({
        "task_id": "compat.python_version",
        "category": "RUNTIME_EXCEPTION",
        "stage": "test",
        "message": "Failed with password=topsecretvalue at /home/secretuser/app.py",
    })
    preview = build_sharing_preview(base)
    assert preview["automatic_upload"] is False
    assert preview["requires_explicit_consent"] is True
    sp = preview["sanitized_payload"]
    assert "username" not in sp["environment"]
    assert "topsecretvalue" not in json.dumps(sp)
    assert "secretuser" not in json.dumps(sp)
    assert len(preview["redactions_detected"]) >= 2


def test_schema_rejects_untrusted_tampered_and_impossible_reports(tmp_path: Path) -> None:
    rep = run_suite("compatibility", task_ids=["compat.python_version"])

    # Anti-self-certification: REPRODUCED without evidence MUST fail
    self_cert = copy.deepcopy(rep)
    self_cert["verification_status"] = "REPRODUCED"
    ok, errs, _ = validate_report_dict(self_cert)
    assert not ok
    assert any("REPRODUCED requires" in e for e in errs)

    # Impossible metric (> 1.0 roc_auc)
    bad_metric = copy.deepcopy(rep)
    bad_metric["task_results"][0]["metrics"]["roc_auc"] = 1.5
    ok, errs, _ = validate_report_dict(bad_metric)
    assert not ok
    assert any("out of [0, 1]" in e for e in errs)

    # Contradictory PASSED vs FAILED
    contra = copy.deepcopy(rep)
    contra["task_results"][0]["status"] = "FAILED"
    ok, errs, _ = validate_report_dict(contra)
    assert not ok
    assert any("contradicts FAILED" in e for e in errs)

    # automatic_upload=true rejected
    bad_up = copy.deepcopy(rep)
    bad_up["reproducibility_metadata"]["automatic_upload"] = True
    ok, errs, _ = validate_report_dict(bad_up)
    assert not ok

    # RFC 8259 non-finite NaN JSON rejected
    nan_file = tmp_path / "nan.json"
    nan_file.write_text('{"x": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-RFC8259"):
        load_report_file(nan_file)

    # Path traversal rejected
    with pytest.raises(ValueError, match="Path traversal"):
        resolve_safe_path("../escape.json")

    # Oversized file rejected
    big_file = tmp_path / "big.json"
    big_file.write_bytes(b" " * (5 * 1024 * 1024 + 10))
    with pytest.raises(ValueError, match="max size"):
        load_report_file(big_file)


def test_cli_sanitize_requires_explicit_consent_and_maintainer_tools(tmp_path: Path) -> None:
    r1 = tmp_path / "r1.json"
    r2 = tmp_path / "r2.json"
    r_dup = tmp_path / "r1_dup.json"
    r_bad = tmp_path / "bad.json"
    run_suite("compatibility", task_ids=["compat.python_version"], output_path=r1)
    r_dup.write_text(r1.read_text(encoding="utf-8"), encoding="utf-8")
    run_suite("compatibility", task_ids=["compat.python_version"], output_path=r2)
    r_bad.write_text("{not-json", encoding="utf-8")

    # Sanitize refuses export without --confirm-local-export
    export_dir = tmp_path / "exported"
    out_san = export_dir / "san.json"
    p_refuse = subprocess.run(
        [sys.executable, "-m", "amde_actn", "report", "sanitize", str(r1), "--output", str(out_san)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert p_refuse.returncode == 1
    assert not out_san.exists()

    p_ok = subprocess.run(
        [sys.executable, "-m", "amde_actn", "report", "sanitize", str(r1), "--output", str(out_san), "--confirm-local-export"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert p_ok.returncode == 0
    assert out_san.is_file()

    # Summarize handles duplicates and invalid files without crashing
    summary = summarize_reports(tmp_path)
    assert summary["duplicate_reports_skipped"] == ["r1_dup.json"]
    assert any(x["file"] == "bad.json" for x in summary["invalid_reports"])
    assert "DISABLED" in summary["ranking_policy"]

    # Compare reports
    cmp_res = compare_reports(r1, r2)
    assert cmp_res["shared_tasks"] == 1

    # Export repro config
    repro_out = tmp_path / "repro.json"
    repro_cfg = export_repro_config(r1, repro_out)
    assert repro_cfg["allowlisted_task_ids"] == ["compat.python_version"]
    assert repro_out.is_file()

    # Selective verify-rerun actually reruns and reproduces
    ver = verify_by_rerun(r1)
    assert ver["verification_status"] == "REPRODUCED", ver
    assert ver["mismatches"] == []

    # Validation helper returns SCHEMA_VALIDATED (not REPRODUCED) for untouched local report
    v_local = validate_report(r1)
    assert v_local["recommended_verification_status"] == "SCHEMA_VALIDATED"


def test_future_coordinator_manifest_contract() -> None:
    now = datetime(2026, 12, 31, 12, 0, 0, tzinfo=timezone.utc)
    valid_env = {
        "schema_version": SCHEMA_VERSION,
        "manifest_id": "m-001",
        "issued_at": (now - timedelta(minutes=5)).isoformat(),
        "expires_at": (now + timedelta(minutes=30)).isoformat(),
        "nonce": "nonce-1234567890",
        "allowed_task_ids": ["compat.python_version"],
        "signature_alg": "ed25519",
        "signature_b64": "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo=",
    }
    ok, errs = validate_future_manifest_envelope(valid_env, seen_nonces=set(), now_utc=now)
    assert ok, errs

    # Replay nonce rejected
    ok_r, errs_r = validate_future_manifest_envelope(valid_env, seen_nonces={"nonce-1234567890"}, now_utc=now)
    assert not ok_r and any("nonce" in e.lower() for e in errs_r)

    # Expired rejected
    exp = dict(valid_env, expires_at=(now - timedelta(seconds=1)).isoformat())
    ok_e, errs_e = validate_future_manifest_envelope(exp, now_utc=now)
    assert not ok_e and any("expired" in e.lower() for e in errs_e)

    # Disallowed task rejected
    bad_t = dict(valid_env, allowed_task_ids=["evil.exec"])
    ok_t, errs_t = validate_future_manifest_envelope(bad_t, now_utc=now)
    assert not ok_t and any("Disallowed" in e for e in errs_t)


def test_registry_has_zero_duplicate_task_ids_and_all_executors_present() -> None:
    assert len(TASK_REGISTRY) >= 18
    from amde_actn.tasks import EXECUTOR_REGISTRY

    for spec in TASK_REGISTRY.values():
        assert spec.executor_key in EXECUTOR_REGISTRY
        assert spec.max_wall_s > 0
        assert spec.max_memory_mb > 0


def test_sanitize_digest_stability() -> None:
    rep = run_suite("compatibility", task_ids=["compat.python_version"])
    cleaned, _ = sanitize_report(rep)
    assert compute_report_digest(rep) == compute_report_digest(cleaned)
    assert cleaned["reproducibility_metadata"]["report_digest_sha256"] == compute_report_digest(cleaned)


def test_amde_core_does_not_import_actn_and_static_web_page_is_csp_safe() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, amde_v8, amde_v8.cli; assert 'amde_actn' not in sys.modules; print('DECOUPLED')"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "DECOUPLED"

    # Verify static web/actn.html and web/actn.js obey strict CSP and zero local leaks
    repo_root = Path(__file__).resolve().parents[2]
    html = (repo_root / "web" / "actn.html").read_text(encoding="utf-8")
    js = (repo_root / "web" / "actn.js").read_text(encoding="utf-8")
    assert 'style="' not in html
    assert "http://" not in js and "https://" not in js and "fetch(" not in js
    assert "XMLHttpRequest" not in js and "sendBeacon" not in js
    assert "/home/" not in html and "/mnt/" not in html and "C:\\Users\\" not in html
    assert "/home/" not in js and "/mnt/" not in js and "C:\\Users\\" not in js
    # Only external script reference allowed (zero inline script body)
    assert '<script src="./actn.js" defer></script>' in html
    assert html.count("<script") == 1
    assert "Basic structure check" in html or "basic structure check" in html
    assert "NOT the authoritative full schema validator" in html


def _resign_report(rep: dict) -> dict:
    rep["reproducibility_metadata"]["report_digest_sha256"] = compute_report_digest(rep)
    return rep


def test_verify_rerun_policy_real_and_tampered_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import amde_actn.maintainer as maint

    # A. Real end-to-end binary reproduction (generous budget avoids wall-clock flake on shared CI VMs)
    bin_path = tmp_path / "bin.json"
    bin_rep = run_suite("binary_classification", task_ids=["std.bin.linear_sep_v1"], time_budget_s=20.0, max_threads=1, output_path=bin_path)
    # Verify non-comparable elapsed_ms tampering does NOT break reproduction
    bin_rep_timing = copy.deepcopy(bin_rep)
    bin_rep_timing["run_id"] = "actn-different-run-id-001"
    bin_rep_timing["started_at"] = "2025-01-01T00:00:00Z"
    bin_rep_timing["task_results"][0]["metrics"]["elapsed_ms"] = 999999.0
    _resign_report(bin_rep_timing)
    bin_timing_path = tmp_path / "bin_timing.json"
    bin_timing_path.write_text(json.dumps(bin_rep_timing), encoding="utf-8")

    real_ver = verify_by_rerun(bin_timing_path, time_budget_s=20.0, max_threads=1)
    assert real_ver["verification_status"] == "REPRODUCED", real_ver
    assert real_ver["matched_digest"] == real_ver["rerun_result_digest"] == real_ver["claimed_result_digest"]
    for mk in ("accuracy", "balanced_accuracy", "f1_macro", "log_loss", "roc_auc"):
        assert mk in real_ver["compared_metric_keys"]

    # Stub run_suite with the REAL captured binary rerun output for fast tamper matrix (B-E, I-L)
    monkeypatch.setattr(maint, "run_suite", lambda *a, **kw: copy.deepcopy(bin_rep))

    for metric, bad_val in (
        ("accuracy", 0.50),             # B
        ("roc_auc", 0.51),              # C
        ("balanced_accuracy", 0.50),    # D1
        ("f1_macro", 0.50),             # D2
        ("log_loss", 2.50),             # E
    ):
        tampered = copy.deepcopy(bin_rep)
        orig = tampered["task_results"][0]["metrics"][metric]
        tampered["task_results"][0]["metrics"][metric] = bad_val if abs(orig - bad_val) > 0.1 else 0.99
        _resign_report(tampered)
        tp = tmp_path / f"tamper_{metric}.json"
        tp.write_text(json.dumps(tampered), encoding="utf-8")
        res = verify_by_rerun(tp)
        assert res["verification_status"] == "UNVERIFIED", (metric, res)
        assert res["matched_digest"] is None
        assert any(metric in m for m in res["mismatches"]), res

    # I1. Missing required comparable metric -> UNVERIFIED
    missing_m = copy.deepcopy(bin_rep)
    del missing_m["task_results"][0]["metrics"]["roc_auc"]
    _resign_report(missing_m)
    mp = tmp_path / "missing_roc.json"
    mp.write_text(json.dumps(missing_m), encoding="utf-8")
    res_miss = verify_by_rerun(mp)
    assert res_miss["verification_status"] == "UNVERIFIED"
    assert any("missing_required_claimed_metric:roc_auc" in m for m in res_miss["mismatches"])

    # I2. Extra unexplained comparable metric -> UNVERIFIED
    extra_m = copy.deepcopy(bin_rep)
    extra_m["task_results"][0]["metrics"]["rmse"] = 0.123
    _resign_report(extra_m)
    ep = tmp_path / "extra_rmse.json"
    ep.write_text(json.dumps(extra_m), encoding="utf-8")
    res_extra = verify_by_rerun(ep)
    assert res_extra["verification_status"] == "UNVERIFIED"
    assert any("unexpected_extra_comparable_metric:rmse" in m for m in res_extra["mismatches"])

    # J1. Suite version mismatch -> UNVERIFIED
    bad_sv = copy.deepcopy(bin_rep)
    bad_sv["benchmark_suite_version"] = "2.0.0"
    _resign_report(bad_sv)
    svp = tmp_path / "bad_sv.json"
    svp.write_text(json.dumps(bad_sv), encoding="utf-8")
    res_sv = verify_by_rerun(svp)
    assert res_sv["verification_status"] == "UNVERIFIED"
    assert any("suite_version_mismatch" in m for m in res_sv["mismatches"])

    # J2. AMDE version mismatch -> UNVERIFIED
    bad_av = copy.deepcopy(bin_rep)
    bad_av["amde_version"] = "9.9.9"
    _resign_report(bad_av)
    avp = tmp_path / "bad_av.json"
    avp.write_text(json.dumps(bad_av), encoding="utf-8")
    res_av = verify_by_rerun(avp)
    assert res_av["verification_status"] == "UNVERIFIED"
    assert any("amde_version_mismatch" in m for m in res_av["mismatches"])

    # K1. Task version mismatch -> UNVERIFIED
    bad_tv = copy.deepcopy(bin_rep)
    bad_tv["task_results"][0]["task_version"] = "9.0.0"
    _resign_report(bad_tv)
    tvp = tmp_path / "bad_tv.json"
    tvp.write_text(json.dumps(bad_tv), encoding="utf-8")
    res_tv = verify_by_rerun(tvp)
    assert res_tv["verification_status"] == "UNVERIFIED"
    assert any("task_version_mismatch" in m for m in res_tv["mismatches"])

    # K2. Task not in suite -> UNVERIFIED
    bad_mem = copy.deepcopy(bin_rep)
    bad_mem["benchmark_suite"] = "regression"
    _resign_report(bad_mem)
    memp = tmp_path / "bad_mem.json"
    memp.write_text(json.dumps(bad_mem), encoding="utf-8")
    res_mem = verify_by_rerun(memp)
    assert res_mem["verification_status"] == "UNVERIFIED"
    assert any("task_not_in_suite" in m for m in res_mem["mismatches"])

    # L. Unknown task ID -> QUARANTINED
    unk = copy.deepcopy(bin_rep)
    unk["task_results"][0]["task_id"] = "evil.injected.task"
    _resign_report(unk)
    up = tmp_path / "unk.json"
    up.write_text(json.dumps(unk), encoding="utf-8")
    res_unk = verify_by_rerun(up)
    assert res_unk["verification_status"] == "QUARANTINED"

    # M. Real regression reproduction + tampered RMSE / MAE / R2 (F, G, H)
    monkeypatch.undo()
    reg_path = tmp_path / "reg.json"
    reg_rep = run_suite("regression", task_ids=["std.reg.linear_noisy_v1"], time_budget_s=20.0, max_threads=1, output_path=reg_path)
    reg_ver = verify_by_rerun(reg_path, time_budget_s=20.0, max_threads=1)
    assert reg_ver["verification_status"] == "REPRODUCED", reg_ver
    for mk in ("rmse", "mae", "r2"):
        assert mk in reg_ver["compared_metric_keys"]

    monkeypatch.setattr(maint, "run_suite", lambda *a, **kw: copy.deepcopy(reg_rep))
    for metric, delta in (("rmse", 10.0), ("mae", 8.0), ("r2", -0.25)):
        t_reg = copy.deepcopy(reg_rep)
        t_reg["task_results"][0]["metrics"][metric] = float(t_reg["task_results"][0]["metrics"][metric]) + delta
        _resign_report(t_reg)
        trp = tmp_path / f"tamper_reg_{metric}.json"
        trp.write_text(json.dumps(t_reg), encoding="utf-8")
        res_r = verify_by_rerun(trp)
        assert res_r["verification_status"] == "UNVERIFIED", (metric, res_r)
        assert res_r["matched_digest"] is None
        assert any(metric in m for m in res_r["mismatches"]), res_r


def test_memory_sampling_semantics_and_resource_disclosure() -> None:
    rep = run_suite("compatibility", task_ids=["compat.python_version"])
    rm = rep["resource_measurements"]
    assert "peak_memory_mb" not in rm
    assert "max_observed_memory_mb" in rm
    assert rm["os_hard_rss_enforced"] is False
    assert rm["memory_sampling_mode"] in ("periodic_psutil_rss", "boundary_tracemalloc_heap", "unavailable")
    assert "sampling_note" in rm


def test_cancellation_between_tasks_and_real_sigint_subprocess(tmp_path: Path) -> None:
    # Real subprocess SIGINT test verifying cooperative finish, next task skipped, handler restored, exit 130
    out_file = tmp_path / "sigint_report.json"
    code = f"""
import signal, sys, time
from pathlib import Path
from amde_actn import cli, tasks

orig_handler = signal.getsignal(signal.SIGINT)
called = {{"n": 0}}
def fake_task(spec, ctx):
    called["n"] += 1
    if called["n"] == 1:
        signal.raise_signal(signal.SIGINT)
        time.sleep(0.05)
    return {{"supported": True}}

orig_py = tasks.EXECUTOR_REGISTRY["compat_python"]
orig_lazy = tasks.EXECUTOR_REGISTRY["compat_lazy_import"]
tasks.EXECUTOR_REGISTRY["compat_python"] = fake_task
tasks.EXECUTOR_REGISTRY["compat_lazy_import"] = fake_task
try:
    rc = cli.main(["benchmark", "run", "compatibility", "--task", "compat.python_version", "--task", "compat.amde_import_lazy", "--output", {str(out_file)!r}])
finally:
    tasks.EXECUTOR_REGISTRY["compat_python"] = orig_py
    tasks.EXECUTOR_REGISTRY["compat_lazy_import"] = orig_lazy
assert signal.getsignal(signal.SIGINT) == orig_handler, "SIGINT handler not restored"
print(f"RC={{rc}}")
raise SystemExit(0 if rc == 130 else 1)
"""
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "RC=130" in proc.stdout
    rep = load_report_file(out_file)
    ok, errs, _ = validate_report_dict(rep)
    assert ok, errs
    statuses = [r["status"] for r in rep["task_results"]]
    assert statuses == ["CANCELLED", "CANCELLED"] or statuses == ["PASSED", "CANCELLED"], statuses


def test_task_registry_consistency_and_static_offline_security() -> None:
    import re as _re
    from amde_actn.schema import TASK_ID_RE
    from amde_actn.tasks import EXECUTOR_REGISTRY

    used_executors = set()
    for tid, spec in TASK_REGISTRY.items():
        assert tid == spec.task_id
        assert TASK_ID_RE.match(tid)
        assert tid in SUITE_DEFINITIONS[spec.suite], (tid, spec.suite)
        assert spec.executor_key in EXECUTOR_REGISTRY
        assert spec.license
        assert spec.amde_version_constraint
        used_executors.add(spec.executor_key)
    assert used_executors == set(EXECUTOR_REGISTRY)

    src_dir = Path(__file__).resolve().parents[2] / "src" / "amde_actn"
    forbidden_re = _re.compile(r"\b(urllib|requests|httpx|http\.client|socket|pickle|eval|exec)\b|shell\s*=\s*True")
    for py_file in sorted(src_dir.glob("*.py")):
        txt = py_file.read_text(encoding="utf-8")
        # Ignore comments/docstrings naively via AST? Check code lines only via simple check:
        for lineno, line in enumerate(txt.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith('"') or stripped.startswith("'"):
                continue
            if "import " in stripped or "shell=" in stripped or stripped.startswith(("eval(", "exec(")):
                assert not forbidden_re.search(stripped), f"{py_file.name}:{lineno}: {stripped}"


def test_privacy_spaces_and_symlink_safe_atomic_write(tmp_path: Path) -> None:
    dirty = (
        r"Win C:\Users\Jane Doe\secret\proj.py "
        "Mac /Users/Jane Doe/work/file.py "
        "WSL /mnt/c/Users/Jane Doe/x.py "
        "AWS AKIAIOSFODNN7EXAMPLE "
        "Google AIzaSyDummyKeyValue123456789012345678 "
        "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
    )
    cleaned, _hits = sanitize_text(dirty)
    for leaked in ("Jane Doe", "AKIAIOSFODNN7EXAMPLE", "AIzaSyDummyKey", "eyJhbGciOiJIUz"):
        assert leaked not in cleaned, (leaked, cleaned)

    # Atomic write creates valid file with no leftover temp files
    from amde_actn.sanitize import write_json_atomic

    dest = tmp_path / "safe_out.json"
    n = write_json_atomic(dest, {"ok": True})
    assert n > 0 and dest.is_file()
    assert not list(tmp_path.glob("*.tmp"))

    # Symlink destination test (strict on POSIX; skips only on unprivileged Windows)
    try:
        sym = tmp_path / "link.json"
        sym.symlink_to(dest)
    except (OSError, NotImplementedError) as exc:
        if sys.platform == "win32":
            pytest.skip(f"BLOCKED_PLATFORM: OS symlink privilege unavailable ({exc})")
        raise
    with pytest.raises(ValueError, match="Symlink"):
        write_json_atomic(sym, {"evil": True})
    with pytest.raises(ValueError, match="Symlink"):
        load_report_file(sym)


def test_safe_paths_normal_and_temp_cleanup_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    from amde_actn.sanitize import write_json_atomic

    # Normal absolute path & non-existent leaf under valid existing parent (plus nested new dir)
    abs_out = tmp_path / "nested_new" / "sub" / "report.json"
    assert write_json_atomic(abs_out, {"ok": True}) > 0
    assert abs_out.is_file()

    # Normal relative path under cwd
    monkeypatch.chdir(tmp_path)
    rel_out = Path("rel_dir/out.json")
    assert write_json_atomic(rel_out, {"rel": True}) > 0
    assert (tmp_path / "rel_dir" / "out.json").is_file()

    # Temp-file cleanup after expected write failure during atomic replace
    def _boom(*_a: object, **_kw: object) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", _boom)
    fail_out = tmp_path / "fail_target.json"
    with pytest.raises(OSError, match="simulated replace failure"):
        write_json_atomic(fail_out, {"ok": False})
    assert not fail_out.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_symlink_ancestors_and_outside_escape_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from amde_actn.sanitize import resolve_safe_path, write_json_atomic

    outside = tmp_path / "outside"
    outside.mkdir()
    outside_sentinel = outside / "sentinel.json"
    outside_sentinel.write_text('{"protected": true}\n', encoding="utf-8")
    orig_content = outside_sentinel.read_text(encoding="utf-8")

    work = tmp_path / "work"
    work.mkdir()
    # Real valid report inside outside for input-symlink checks
    real_rep = run_suite("compatibility", task_ids=["compat.python_version"])
    outside_rep = outside / "real_rep.json"
    outside_rep.write_text(json.dumps(real_rep), encoding="utf-8")

    try:
        sym_leaf = work / "sym_leaf.json"
        sym_leaf.symlink_to(outside_sentinel)
        sym_parent = work / "sym_parent"
        sym_parent.symlink_to(outside, target_is_directory=True)
        sym_rep_in = work / "sym_in.json"
        sym_rep_in.symlink_to(outside_rep)
    except (OSError, NotImplementedError) as exc:
        if sys.platform == "win32":
            pytest.skip(f"BLOCKED_PLATFORM: OS symlink privilege unavailable ({exc})")
        raise

    # 1. Symlink destination file
    with pytest.raises(ValueError, match="Symlink"):
        write_json_atomic(sym_leaf, {"pwn": 1})
    # 2. Symlink immediate parent (absolute path)
    with pytest.raises(ValueError, match="Symlink"):
        write_json_atomic(sym_parent / "sentinel.json", {"pwn": 2})
    # 3. Symlink intermediate parent
    with pytest.raises(ValueError, match="Symlink"):
        write_json_atomic(sym_parent / "mid" / "out.json", {"pwn": 3})
    # 4. Nested symlink ancestor
    with pytest.raises(ValueError, match="Symlink"):
        write_json_atomic(sym_parent / "a" / "b" / "c" / "deep.json", {"pwn": 4})
    # 5. Relative path through symlinked parent
    monkeypatch.chdir(work)
    with pytest.raises(ValueError, match="Symlink"):
        write_json_atomic(Path("sym_parent/sentinel.json"), {"pwn": 5})
    with pytest.raises(ValueError, match="Symlink"):
        resolve_safe_path(Path("sym_parent/mid/new.json"))
    # 6. Symlink input report rejected consistently across loader/inspect/validate/verify-rerun/summarize
    for fn in (load_report_file, inspect_report, validate_report, verify_by_rerun):
        with pytest.raises(ValueError, match="Symlink"):
            fn(sym_rep_in)
    with pytest.raises(ValueError, match="Symlink"):
        export_repro_config(outside_rep, sym_parent / "repro.json")
    summary = summarize_reports(work)
    assert any(item["file"] == "sym_in.json" for item in summary["invalid_reports"]), summary

    # Outside target MUST remain completely unmodified
    assert outside_sentinel.read_text(encoding="utf-8") == orig_content


def test_duplicate_task_ids_rejected_and_quarantined(tmp_path: Path) -> None:
    base = run_suite("compatibility", task_ids=["compat.python_version"])
    orig_task = copy.deepcopy(base["task_results"][0])

    variants = {
        "identical": copy.deepcopy(orig_task),
        "conflicting_metrics": dict(copy.deepcopy(orig_task), metrics={"supported": False}),
        "different_version": dict(copy.deepcopy(orig_task), task_version="9.9.9"),
    }
    for name, dup_entry in variants.items():
        rep = copy.deepcopy(base)
        rep["task_results"].append(dup_entry)
        _resign_report(rep)
        p = tmp_path / f"dup_{name}.json"
        p.write_text(json.dumps(rep), encoding="utf-8")

        # Direct schema validation MUST reject duplicate task_id as error (not warning)
        ok, errs, warns = validate_report_dict(rep)
        assert not ok, (name, errs, warns)
        assert any("Duplicate task_id" in e for e in errs), (name, errs)

        # Inspect exposes invalid status; validate recommends QUARANTINED
        ins = inspect_report(p)
        assert ins["valid"] is False
        assert any("Duplicate task_id" in e for e in ins["errors"])
        val = validate_report(p)
        assert val["recommended_verification_status"] == "QUARANTINED"

        # verify_by_rerun quarantines before building dict mapping, matched_digest=None
        ver = verify_by_rerun(p)
        assert ver["verification_status"] == "QUARANTINED", (name, ver)
        assert ver["matched_digest"] is None
        assert any("duplicate_task_id" in m for m in ver["mismatches"]), (name, ver)

    # Also reject duplicate even when caller filters to a different task_id or crafts valid REPRODUCED fields
    rep_with_ev = copy.deepcopy(base)
    rep_with_ev["task_results"].append(copy.deepcopy(orig_task))
    rep_with_ev["verification_status"] = "REPRODUCED"
    rep_with_ev["reproduction_evidence"] = {
        "rerun_id": "actn-fake-001",
        "suite_version": "1.0.0",
        "claimed_result_digest": "a" * 64,
        "rerun_result_digest": "a" * 64,
        "matched_digest": "a" * 64,
        "compared_metric_keys": ["supported"],
    }
    _resign_report(rep_with_ev)
    p_ev = tmp_path / "dup_repro.json"
    p_ev.write_text(json.dumps(rep_with_ev), encoding="utf-8")
    ver_ev = verify_by_rerun(p_ev)
    assert ver_ev["verification_status"] == "QUARANTINED"
    assert ver_ev["matched_digest"] is None


def test_metric_tolerance_boundaries_and_digest_semantics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import amde_actn.maintainer as maint
    from amde_actn.maintainer import _compare_metric_value

    # Exact mode & bool vs numeric
    assert _compare_metric_value("supported", True, True)[0] is True
    assert _compare_metric_value("supported", True, 1)[0] is False
    assert _compare_metric_value("supported", False, 0)[0] is False
    assert _compare_metric_value("n_train", 100, 100)[0] is True
    assert _compare_metric_value("n_train", 100, 101)[0] is False

    # Tolerance mode: accuracy abs_tol=0.02 (use 0.0 vs 0.02 for exact IEEE-754 equality at boundary)
    assert _compare_metric_value("accuracy", 0.90, 0.90)[0] is True          # exact
    assert _compare_metric_value("accuracy", 0.90, 0.9199)[0] is True        # just inside
    assert _compare_metric_value("accuracy", 0.0, 0.02)[0] is True           # exact boundary
    assert _compare_metric_value("accuracy", 0.90, 0.9201)[0] is False       # just outside
    assert _compare_metric_value("accuracy", True, 1.0)[0] is False          # bool vs float
    assert _compare_metric_value("accuracy", float("nan"), 0.9)[0] is False  # non-finite
    assert _compare_metric_value("accuracy", float("inf"), 0.9)[0] is False
    assert _compare_metric_value("accuracy", float("-inf"), 0.9)[0] is False

    # Tolerance mode: rmse rel_tol=0.02, abs_tol=1e-4
    # At val=10.0, bound=max(1e-4, 0.02*10.0)=0.2
    assert _compare_metric_value("rmse", 10.0, 10.0)[0] is True
    assert _compare_metric_value("rmse", 10.0, 10.199)[0] is True
    assert _compare_metric_value("rmse", 10.0, 10.20)[0] is True
    assert _compare_metric_value("rmse", 10.0, 10.21)[0] is False

    # Non-comparable runtime metrics ignore arbitrary hardware differences
    assert _compare_metric_value("elapsed_ms", 12.0, 99999.0)[0] is True
    assert _compare_metric_value("measured_wall_s", 0.5, 42.0)[0] is True

    # End-to-end tolerance vs digest semantics: slight drift inside tol -> REPRODUCED even though digests differ
    base_bin = run_suite("binary_classification", task_ids=["std.bin.linear_sep_v1"], time_budget_s=15.0, max_threads=1)
    monkeypatch.setattr(maint, "run_suite", lambda *a, **kw: copy.deepcopy(base_bin))
    nudged = copy.deepcopy(base_bin)
    orig_acc = float(nudged["task_results"][0]["metrics"]["accuracy"])
    nudged["task_results"][0]["metrics"]["accuracy"] = round(orig_acc - 0.005 if orig_acc >= 0.5 else orig_acc + 0.005, 6)
    _resign_report(nudged)
    p_nudge = tmp_path / "nudged_inside_tol.json"
    p_nudge.write_text(json.dumps(nudged), encoding="utf-8")
    ver_tol = verify_by_rerun(p_nudge)
    assert ver_tol["verification_status"] == "REPRODUCED", ver_tol
    assert ver_tol["claimed_result_digest"] != ver_tol["rerun_result_digest"]
    assert ver_tol["matched_digest"] == ver_tol["rerun_result_digest"]

    # Missing optional comparable metric (brier removed if present) -> UNVERIFIED
    if "brier" in base_bin["task_results"][0]["metrics"]:
        miss_opt = copy.deepcopy(base_bin)
        del miss_opt["task_results"][0]["metrics"]["brier"]
        _resign_report(miss_opt)
        p_mo = tmp_path / "miss_opt.json"
        p_mo.write_text(json.dumps(miss_opt), encoding="utf-8")
        ver_mo = verify_by_rerun(p_mo)
        assert ver_mo["verification_status"] == "UNVERIFIED"
        assert ver_mo["matched_digest"] is None


def test_web_inspector_js_all_10_cases_via_node() -> None:
    import shutil

    node = shutil.which("node")
    if not node:
        pytest.skip("node not available in environment")
    js_path = Path(__file__).resolve().parents[2] / "web" / "actn.js"
    valid_rep = run_suite("compatibility", task_ids=["compat.python_version"])
    script = f"""
const assert = require("node:assert/strict");
const {{ inspectActnReportObject }} = require({json.dumps(str(js_path))});
const base = {json.dumps(valid_rep)};
const clone = (x) => JSON.parse(JSON.stringify(x));

// 10. Valid local report
const ok = inspectActnReportObject(clone(base), 1000);
assert.equal(ok.basic_structure_check_passed, true);
assert.equal(ok.authoritative_full_validation, false);
assert.equal(ok.independent_reproduction_established, false);
assert.match(ok.message, /Basic structure check passed/);

// 1. Missing top-level field
const c1 = clone(base); delete c1.run_id;
assert.equal(inspectActnReportObject(c1, 1000).basic_structure_check_passed, false);

// 2. Invalid execution_status
const c2 = clone(base); c2.execution_status = "BOGUS";
assert.equal(inspectActnReportObject(c2, 1000).basic_structure_check_passed, false);

// 3. Invalid verification_status
const c3 = clone(base); c3.verification_status = "TRUST_ME";
assert.equal(inspectActnReportObject(c3, 1000).basic_structure_check_passed, false);

// 4. Incorrect automatic_upload flag
const c4 = clone(base); c4.reproducibility_metadata.automatic_upload = true;
assert.equal(inspectActnReportObject(c4, 1000).basic_structure_check_passed, false);

// 5. Malformed nested task result
const c5 = clone(base); c5.task_results = ["not-an-object"];
assert.equal(inspectActnReportObject(c5, 1000).basic_structure_check_passed, false);

// 6. Impossible metric value
const c6 = clone(base); c6.task_results[0].metrics.roc_auc = 1.5;
assert.equal(inspectActnReportObject(c6, 1000).basic_structure_check_passed, false);

// 7. Contradictory task and report status
const c7 = clone(base); c7.task_results[0].status = "FAILED";
assert.equal(inspectActnReportObject(c7, 1000).basic_structure_check_passed, false);

// 8. Fabricated REPRODUCED evidence
const c8 = clone(base); c8.verification_status = "REPRODUCED";
assert.equal(inspectActnReportObject(c8, 1000).basic_structure_check_passed, false);

// 9. Oversized report
assert.equal(inspectActnReportObject(clone(base), 5 * 1024 * 1024 + 1).basic_structure_check_passed, false);

console.log("WEB_JS_10_OF_10_PASS");
"""
    proc = subprocess.run([node, "-e", script], check=False, capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "WEB_JS_10_OF_10_PASS" in proc.stdout


def test_time_budget_persistence_validation_and_repro_export(tmp_path: Path) -> None:
    from amde_actn.constants import DEFAULT_QUICK_TEST_BUDGET_S

    rep = run_suite("compatibility", task_ids=["compat.python_version"], time_budget_s=DEFAULT_QUICK_TEST_BUDGET_S)
    assert rep["reproducibility_metadata"]["time_budget_s"] == DEFAULT_QUICK_TEST_BUDGET_S
    ok, errs, _ = validate_report_dict(rep)
    assert ok, errs

    # Legacy v1.0.0 reports without time_budget_s remain schema-valid
    legacy = copy.deepcopy(rep)
    del legacy["reproducibility_metadata"]["time_budget_s"]
    _resign_report(legacy)
    ok_l, errs_l, _ = validate_report_dict(legacy)
    assert ok_l, errs_l

    # Invalid time_budget_s values are rejected by schema validation and run_suite
    for bad in (0, -1.0, True, float("nan"), float("inf"), "12.0"):
        bad_rep = copy.deepcopy(rep)
        bad_rep["reproducibility_metadata"]["time_budget_s"] = bad
        ok_b, errs_b, _ = validate_report_dict(bad_rep)
        assert not ok_b, (bad, errs_b)
        assert any("time_budget_s" in e for e in errs_b), (bad, errs_b)
        with pytest.raises(ValueError):
            run_suite("compatibility", task_ids=["compat.python_version"], time_budget_s=bad)  # type: ignore[arg-type]

    # export_repro_config preserves time_budget_s and emits --time-budget-s
    rep_30 = run_suite("compatibility", task_ids=["compat.python_version"], time_budget_s=30.0)
    src = tmp_path / "compat_30.json"
    out = tmp_path / "repro_30.json"
    src.write_text(json.dumps(rep_30), encoding="utf-8")
    repro = export_repro_config(src, out)
    assert repro["time_budget_s"] == 30.0
    assert "--time-budget-s 30" in repro["repro_command"]


def test_verify_rerun_budget_inheritance_override_and_incomplete_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import amde_actn.maintainer as maint
    from amde_actn.cli import main as actn_cli
    from amde_actn.constants import DEFAULT_QUICK_TEST_BUDGET_S, DEFAULT_TASK_TIME_BUDGET_S

    seen_budgets: list[float] = []
    base_qt = run_suite("quick_test", task_ids=["compat.python_version"], time_budget_s=DEFAULT_QUICK_TEST_BUDGET_S)
    base_qt["task_results"][0]["task_id"] = "quick.binary_clf_synthetic"
    base_qt["task_results"][0]["task_version"] = "1.0.0"
    base_qt["task_results"][0]["category"] = "predictive_quality"
    base_qt["task_results"][0]["metrics"] = {
        "engine_status": "COMPLETED",
        "verification_status": "VERIFIED",
        "accuracy": 0.95,
        "balanced_accuracy": 0.95,
        "f1_macro": 0.95,
        "log_loss": 0.12,
        "roc_auc": 0.98,
        "brier": 0.04,
        "ece": 0.02,
        "n_train": 135,
        "n_test": 45,
    }
    _resign_report(base_qt)

    def _fake_run_suite(suite: str, *, task_ids=None, time_budget_s=10.0, max_threads=2, seed_override=None, **_kw):
        seen_budgets.append(float(time_budget_s))
        out = copy.deepcopy(base_qt)
        out["benchmark_suite"] = suite
        out["reproducibility_metadata"]["time_budget_s"] = float(time_budget_s)
        if task_ids:
            out["task_results"][0]["task_id"] = task_ids[0]
        return out

    monkeypatch.setattr(maint, "run_suite", _fake_run_suite)

    # 1. Default quick_test (12.0s) inherited automatically (NOT shrunk to 10.0s)
    p_qt12 = tmp_path / "qt12.json"
    p_qt12.write_text(json.dumps(base_qt), encoding="utf-8")
    res_12 = verify_by_rerun(p_qt12)
    assert res_12["verification_status"] == "REPRODUCED", res_12
    assert res_12["time_budget_s"] == DEFAULT_QUICK_TEST_BUDGET_S
    assert res_12["time_budget_source"] == "report_reproducibility_metadata"
    assert seen_budgets[-1] == DEFAULT_QUICK_TEST_BUDGET_S

    # 2. CLI `report verify-rerun` without --time-budget-s inherits 30.0s from report
    qt30 = copy.deepcopy(base_qt)
    qt30["reproducibility_metadata"]["time_budget_s"] = 30.0
    _resign_report(qt30)
    p_qt30 = tmp_path / "qt30.json"
    p_qt30.write_text(json.dumps(qt30), encoding="utf-8")
    rc_cli = actn_cli(["report", "verify-rerun", str(p_qt30), "--json"])
    assert rc_cli == 0
    assert seen_budgets[-1] == 30.0

    # 3. Legacy quick_test report lacking time_budget_s falls back to 12.0s (suite_default)
    qt_leg = copy.deepcopy(base_qt)
    del qt_leg["reproducibility_metadata"]["time_budget_s"]
    _resign_report(qt_leg)
    p_leg = tmp_path / "qt_legacy.json"
    p_leg.write_text(json.dumps(qt_leg), encoding="utf-8")
    res_leg = verify_by_rerun(p_leg)
    assert res_leg["verification_status"] == "REPRODUCED"
    assert res_leg["time_budget_s"] == DEFAULT_QUICK_TEST_BUDGET_S
    assert res_leg["time_budget_source"] == "suite_default"
    assert seen_budgets[-1] == DEFAULT_QUICK_TEST_BUDGET_S

    # 4. Legacy non-quick_test report lacking time_budget_s falls back to 10.0s (task_default)
    std_leg = copy.deepcopy(qt_leg)
    std_leg["benchmark_suite"] = "binary_classification"
    std_leg["task_results"][0]["task_id"] = "std.bin.linear_sep_v1"
    _resign_report(std_leg)
    p_std_leg = tmp_path / "std_legacy.json"
    p_std_leg.write_text(json.dumps(std_leg), encoding="utf-8")
    res_std_leg = verify_by_rerun(p_std_leg)
    assert res_std_leg["verification_status"] == "REPRODUCED"
    assert res_std_leg["time_budget_s"] == DEFAULT_TASK_TIME_BUDGET_S
    assert res_std_leg["time_budget_source"] == "task_default"
    assert seen_budgets[-1] == DEFAULT_TASK_TIME_BUDGET_S

    # 5. Explicit override always wins over persisted report budget
    res_ov = verify_by_rerun(p_qt12, time_budget_s=25.0)
    assert res_ov["verification_status"] == "REPRODUCED"
    assert res_ov["time_budget_s"] == 25.0
    assert res_ov["time_budget_source"] == "explicit_override"
    assert seen_budgets[-1] == 25.0

    # Invalid explicit override fails fast
    for bad in (0.0, -5.0, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            verify_by_rerun(p_qt12, time_budget_s=bad)  # type: ignore[arg-type]

    # 6. Incomplete / PARTIAL_BUDGET_EXHAUSTED MUST NEVER be relabeled REPRODUCED —
    #    even when BOTH claimed and rerun exhaust budget with identical metrics.
    partial = copy.deepcopy(base_qt)
    partial["task_results"][0]["metrics"]["engine_status"] = "PARTIAL_BUDGET_EXHAUSTED"
    partial["task_results"][0]["metrics"]["verification_status"] = "INCOMPLETE"
    _resign_report(partial)
    p_partial = tmp_path / "partial.json"
    p_partial.write_text(json.dumps(partial), encoding="utf-8")
    monkeypatch.setattr(maint, "run_suite", lambda *a, **kw: copy.deepcopy(partial))
    res_both_partial = verify_by_rerun(p_partial)
    assert res_both_partial["verification_status"] == "UNVERIFIED", res_both_partial
    assert res_both_partial["matched_digest"] is None
    assert any("incomplete_claimed_execution" in m for m in res_both_partial["mismatches"])
    assert any("incomplete_rerun_execution" in m for m in res_both_partial["mismatches"])

    # 7. Claimed COMPLETED vs rerun PARTIAL_BUDGET_EXHAUSTED -> UNVERIFIED, exit code 1
    monkeypatch.setattr(maint, "run_suite", lambda *a, **kw: copy.deepcopy(partial))
    rc_inc = actn_cli(["report", "verify-rerun", str(p_qt12), "--json"])
    assert rc_inc == 1
    res_rr_partial = verify_by_rerun(p_qt12)
    assert res_rr_partial["verification_status"] == "UNVERIFIED"
    assert res_rr_partial["matched_digest"] is None
    assert any("incomplete_rerun_execution" in m for m in res_rr_partial["mismatches"])


def test_verify_rerun_real_matched_budget_and_exhaustion(tmp_path: Path) -> None:
    # Real end-to-end matched 30s task inherits persisted 30s without passing override
    rep_path = tmp_path / "bin_30.json"
    rep = run_suite("quick_test", task_ids=["quick.binary_clf_synthetic"], time_budget_s=30.0, max_threads=2, seed_override=42, output_path=rep_path)
    assert rep["reproducibility_metadata"]["time_budget_s"] == 30.0
    ver = verify_by_rerun(rep_path, max_threads=2)
    assert ver["time_budget_s"] == 30.0
    assert ver["time_budget_source"] == "report_reproducibility_metadata"
    assert ver["verification_status"] == "REPRODUCED", ver
    assert ver["matched_digest"] == ver["claimed_result_digest"] == ver["rerun_result_digest"]
    assert ver["mismatches"] == []

    # Real tight budget exhaustion (0.01s) produces honest UNVERIFIED (never REPRODUCED)
    tiny_path = tmp_path / "bin_tiny.json"
    tiny_rep = run_suite("quick_test", task_ids=["quick.binary_clf_synthetic"], time_budget_s=0.01, max_threads=2, seed_override=42, output_path=tiny_path)
    assert tiny_rep["reproducibility_metadata"]["time_budget_s"] == 0.01
    if tiny_rep["task_results"][0]["metrics"].get("engine_status") == "PARTIAL_BUDGET_EXHAUSTED":
        ver_tiny = verify_by_rerun(tiny_path, max_threads=2)
        assert ver_tiny["verification_status"] == "UNVERIFIED", ver_tiny
        assert ver_tiny["matched_digest"] is None


def test_memory_limit_uses_task_delta_with_process_safety_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    import amde_actn.runner as actn_runner

    # 1. Bloated prior host RSS (300 MB) + tiny task growth (+0.8 MB <= 256 MB) MUST pass
    samples_pass = iter([(300.0, "psutil_rss_sampled"), (300.8, "psutil_rss_sampled")])
    monkeypatch.setattr(actn_runner, "_sample_memory_mb", lambda: next(samples_pass, (300.8, "psutil_rss_sampled")))
    rep_ok = run_suite("compatibility", task_ids=["compat.python_version"])
    assert rep_ok["execution_status"] == "PASSED", rep_ok["failure_details"]
    assert rep_ok["task_results"][0]["memory_delta_mb"] == 0.8

    # 2. Actual task growth exceeding spec.max_memory_mb (270 MB > 256 MB) MUST fail RESOURCE_EXHAUSTION
    samples_delta = iter([(50.0, "psutil_rss_sampled"), (320.0, "psutil_rss_sampled")])
    monkeypatch.setattr(actn_runner, "_sample_memory_mb", lambda: next(samples_delta, (320.0, "psutil_rss_sampled")))
    rep_delta_fail = run_suite("compatibility", task_ids=["compat.python_version"])
    assert rep_delta_fail["execution_status"] == "FAILED"
    assert rep_delta_fail["failure_details"][0]["category"] == "RESOURCE_EXHAUSTION"
    assert "delta" in rep_delta_fail["failure_details"][0]["message"].lower()

    # 3. Host RSS breaching overall process safety ceiling (2055 MB > 2048 MB) MUST still fail RESOURCE_EXHAUSTION
    samples_ceil = iter([(2000.0, "psutil_rss_sampled"), (2055.0, "psutil_rss_sampled")])
    monkeypatch.setattr(actn_runner, "_sample_memory_mb", lambda: next(samples_ceil, (2055.0, "psutil_rss_sampled")))
    rep_ceil_fail = run_suite("compatibility", task_ids=["compat.python_version"])
    assert rep_ceil_fail["execution_status"] == "FAILED"
    assert rep_ceil_fail["failure_details"][0]["category"] == "RESOURCE_EXHAUSTION"
    assert "ceiling" in rep_ceil_fail["failure_details"][0]["message"].lower()



