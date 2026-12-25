#!/usr/bin/env python3
"""Run AMDE release gates with unit and integration suites in parallel.

Both suites write to independent logs and execute in independent processes.
Integration test cases are each isolated by run_integration_tests.py. The
combined command is the recommended pre-release gate for Windows and Linux.

On V7.5 branches carrying `manifests/v7.5/V7_5_PROVENANCE_DELTA.json`:
  - Provenance preflight validates dual-anchor V7.5 integrity (and PR merge
    ancestry when `AMDE_PROVENANCE_MODE=pr-merge`) while independently checking
    the immutable `v7.1.1` tag manifest.
  - The 3 intentionally frozen Antigravity `run_workflow` scripts under
    `scripts/quota_ops/workflows/` (which use runtime-injected top-level
    `await agent(...)`) are excluded from generic `compileall` by exact path and
    verified separately via `ast.PyCF_ALLOW_TOP_LEVEL_AWAIT` plus pinned SHA-256.
On V7.1.1 branches without `V7_5_PROVENANCE_DELTA.json`, strict single-manifest
`scripts/verify_manifest.py` remains active unchanged.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DELTA_REL = "manifests/v7.5/V7_5_PROVENANCE_DELTA.json"

# Exact-path exceptions for frozen Antigravity `run_workflow` scripts (M1 `45374f6`).
# NEVER exclude the entire `scripts/quota_ops/` directory.
FROZEN_DYNAMIC_WORKFLOWS: dict[str, str] = {
    "scripts/quota_ops/workflows/benchmark_workflow.py": "d9d7d3b80d9bfdad3f5dac1197759410fb02ffe68b304631bf19860d774eae83",
    "scripts/quota_ops/workflows/regression_workflow.py": "9b907802749e60a4a3127da9ba352689cb1f7b367937740290ef3eb74d57aa41",
    "scripts/quota_ops/workflows/repo_audit_workflow.py": "25bcfe25474eae310fa0ae17fcbb83360f7d2f0f94f21903131abb8dbeb02bc2",
}
_COMPILEALL_EXCLUDE_RE = (
    r"^(?:\.[\\/])?scripts[\\/]quota_ops[\\/]workflows[\\/]"
    r"(?:benchmark_workflow|regression_workflow|repo_audit_workflow)\.py$"
)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def terminate_tree(process: subprocess.Popen[Any]) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=10, check=False)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            process.kill()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def _check_frozen_dynamic_workflows() -> dict[str, Any]:
    """Verify exact-path excluded workflow scripts remain hash-identical and AST-valid with top-level await."""
    errors: list[str] = []
    verified: dict[str, str] = {}
    for rel, expected_sha in sorted(FROZEN_DYNAMIC_WORKFLOWS.items()):
        path = ROOT / Path(*rel.split("/"))
        if not path.is_file() or path.is_symlink():
            errors.append(f"missing_or_symlink:{rel}")
            continue
        raw = path.read_bytes()
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha:
            errors.append(f"sha256_mismatch:{rel}: expected={expected_sha} actual={actual_sha}")
            continue
        try:
            compile(raw.decode("utf-8"), str(path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        except (SyntaxError, UnicodeDecodeError) as exc:
            errors.append(f"ast_error:{rel}:{exc}")
            continue
        verified[rel] = actual_sha
    ok = not errors
    return {
        "name": "dynamic_workflow_ast",
        "returncode": 0 if ok else 1,
        "stdout": json.dumps({"verified_frozen_workflows": verified, "reason": "Antigravity run_workflow top-level await scripts (frozen at 45374f6)"}, sort_keys=True),
        "stderr": "\n".join(errors),
    }


def _manifest_check_command(python: str) -> list[str]:
    if not (ROOT / DELTA_REL).is_file():
        return [python, "scripts/verify_manifest.py"]
    cmd = [python, "scripts/aim_ultra/verify_v7_5_provenance.py", "--historical-tag", "v7.1.1", "--json"]
    prov_mode = os.environ.get("AMDE_PROVENANCE_MODE", "").strip()
    if prov_mode == "pr-merge":
        cmd += [
            "--mode", "pr-merge",
            "--base-sha", os.environ.get("AMDE_BASE_SHA", ""),
            "--head-sha", os.environ.get("AMDE_HEAD_SHA", ""),
            "--merge-sha", os.environ.get("AMDE_MERGE_SHA", ""),
        ]
    elif prov_mode in ("branch", "post-merge", "release-tag"):
        cmd += ["--mode", prov_mode]
    return cmd


def run_preflight(python: str, *, skip_manifest: bool) -> list[dict[str, Any]]:
    checks: list[tuple[str, list[str]]] = [
        ("compileall", [python, "-m", "compileall", "-q", "-x", _COMPILEALL_EXCLUDE_RE, "src", "scripts", "tests"]),
    ]
    results = []
    for name, command in checks:
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        results.append({"name": name, "returncode": completed.returncode,
                        "stdout": completed.stdout, "stderr": completed.stderr})
        print(f"[{name}] {'PASS' if completed.returncode == 0 else 'FAIL'}", flush=True)
        if completed.stdout.strip():
            print(completed.stdout.rstrip(), flush=True)
        if completed.stderr.strip():
            print(completed.stderr.rstrip(), file=sys.stderr, flush=True)
        if completed.returncode != 0:
            return results

    dyn_res = _check_frozen_dynamic_workflows()
    results.append(dyn_res)
    print(f"[dynamic_workflow_ast] {'PASS' if dyn_res['returncode'] == 0 else 'FAIL'}", flush=True)
    if dyn_res["stderr"]:
        print(dyn_res["stderr"], file=sys.stderr, flush=True)
    if dyn_res["returncode"] != 0:
        return results

    if not skip_manifest:
        m_cmd = _manifest_check_command(python)
        completed = subprocess.run(m_cmd, cwd=ROOT, capture_output=True, text=True)
        results.append({"name": "sha256_manifest", "command": m_cmd, "returncode": completed.returncode,
                        "stdout": completed.stdout, "stderr": completed.stderr})
        print(f"[sha256_manifest] {'PASS' if completed.returncode == 0 else 'FAIL'}", flush=True)
        if completed.stdout.strip():
            print(completed.stdout.rstrip(), flush=True)
        if completed.stderr.strip():
            print(completed.stderr.rstrip(), file=sys.stderr, flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable, help="Python executable to test")
    parser.add_argument("--integration-timeout", type=float, default=180.0,
                        help="timeout per isolated integration test (seconds)")
    parser.add_argument("--total-timeout", type=float, default=900.0,
                        help="overall timeout for concurrent suites (seconds)")
    parser.add_argument("--sequential", action="store_true",
                        help="run suites sequentially instead of concurrently")
    parser.add_argument("--skip-manifest", action="store_true",
                        help="skip source manifest checks while developing; not for release")
    args = parser.parse_args()
    if args.integration_timeout <= 0 or args.total_timeout <= 0:
        parser.error("timeouts must be > 0")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = ROOT / "reports" / "test_runs" / f"full_suite_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    print(f"AMDE full test suite; output={output}", flush=True)

    preflight = run_preflight(args.python, skip_manifest=args.skip_manifest)
    preflight_ok = all(item["returncode"] == 0 for item in preflight)
    suite_results: dict[str, Any] = {}
    if preflight_ok:
        env = os.environ.copy()
        env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
        src = str(ROOT / "src")
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        commands = {
            "unit": [args.python, "scripts/run_unit_tests.py"],
            "integration": [args.python, "scripts/run_integration_tests.py",
                            "--timeout", str(args.integration_timeout)],
        }
        started = time.monotonic()
        active: dict[str, tuple[subprocess.Popen[Any], Any, Path]] = {}
        for name, command in commands.items():
            log_path = output / f"{name}.log"
            log_handle = log_path.open("w", encoding="utf-8", errors="replace")
            kwargs: dict[str, Any] = {}
            if os.name == "nt":
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            else:
                kwargs["start_new_session"] = True
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log_handle, stderr=subprocess.STDOUT, text=True, **kwargs)
            active[name] = (process, log_handle, log_path)
            print(f"[{name}] started pid={process.pid}", flush=True)
            if args.sequential:
                deadline = time.monotonic() + args.total_timeout
                while process.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.25)
                timed_out = process.poll() is None
                if timed_out:
                    terminate_tree(process)
                log_handle.close()
                suite_results[name] = {"returncode": process.returncode, "timed_out": timed_out,
                                       "elapsed_seconds": time.monotonic() - started,
                                       "log": str(log_path.relative_to(ROOT))}
                active.pop(name)
                print(f"[{name}] {'TIMEOUT' if timed_out else 'PASS' if process.returncode == 0 else 'FAIL'}",
                      flush=True)
                if timed_out or process.returncode != 0:
                    break
        if not args.sequential or not suite_results or all(x.get("returncode") == 0 and not x.get("timed_out") for x in suite_results.values()):
            deadline = time.monotonic() + max(0.0, args.total_timeout - (time.monotonic() - started))
            while active and time.monotonic() < deadline:
                for name, (process, _, _) in list(active.items()):
                    if process.poll() is not None:
                        log_handle = active[name][1]
                        log_handle.close()
                        suite_results[name] = {"returncode": process.returncode, "timed_out": False,
                                               "elapsed_seconds": time.monotonic() - started,
                                               "log": str(active[name][2].relative_to(ROOT))}
                        active.pop(name)
                        print(f"[{name}] {'PASS' if process.returncode == 0 else 'FAIL'}", flush=True)
                if active:
                    time.sleep(0.25)
            for name, (process, handle, log_path) in list(active.items()):
                terminate_tree(process)
                handle.close()
                suite_results[name] = {"returncode": process.returncode, "timed_out": True,
                                       "elapsed_seconds": time.monotonic() - started,
                                       "log": str(log_path.relative_to(ROOT))}
                print(f"[{name}] TIMEOUT", flush=True)

    for name, result in suite_results.items():
        log_path = ROOT / result["log"]
        content = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        tail = content[-12000:]
        try:
            print(f"\n===== {name.upper()} LOG TAIL =====\n{tail}", flush=True)
        except UnicodeEncodeError:
            print(f"\n===== {name.upper()} LOG TAIL =====\n{tail.encode('ascii', errors='backslashreplace').decode('ascii')}", flush=True)
        result["log_tail"] = tail

    passed = preflight_ok and len(suite_results) == 2 and all(
        result.get("returncode") == 0 and not result.get("timed_out")
        for result in suite_results.values()
    )
    report = {
        "schema_version": "amde-full-test-report-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": args.python,
        "parallel": not args.sequential,
        "compileall_exact_exclusions": FROZEN_DYNAMIC_WORKFLOWS,
        "preflight": preflight,
        "suites": suite_results,
        "overall": "PASS" if passed else "FAIL",
        "note": "Unit and integration suites ran in separate processes. Frozen Antigravity run_workflow scripts (top-level await) are excluded from generic compileall by exact path and validated separately via PyCF_ALLOW_TOP_LEVEL_AWAIT + SHA-256 pin.",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = ["# AMDE Full Test Suite", "", f"- Overall: **{report['overall']}**",
             f"- Parallel: `{report['parallel']}`", f"- Python: `{args.python}`", "",
             "## Exact-Path compileall Exclusions (Frozen Dynamic Workflows)", ""]
    for rel, sha in sorted(FROZEN_DYNAMIC_WORKFLOWS.items()):
        lines.append(f"- `{rel}` (SHA-256 `{sha}`, validated via `PyCF_ALLOW_TOP_LEVEL_AWAIT`)")
    lines += ["", "## Results", ""]
    for name, result in suite_results.items():
        lines.append(f"- {name}: {'PASS' if result['returncode'] == 0 and not result['timed_out'] else 'FAIL'}; "
                     f"exit={result['returncode']}; timeout={result['timed_out']}; log=`{result['log']}`")
    lines += ["", report["note"], ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nFULL_TEST_GATE {report['overall']} report={output / 'REPORT.md'}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())