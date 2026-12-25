"""Hardened Dynamic Workflow: Incremental Risk-Based Regression."""
import json
import os
import shlex
import sys
import tempfile
from pathlib import Path

ROOT = Path(WORKSPACES[0]) if WORKSPACES else Path.cwd()
sys.path.insert(0, str(ROOT / "scripts"))
from quota_ops.wf_safety import (
    WorkflowValidationError,
    parse_json_stdout,
    resolve_safe_workspace_path,
    run_bounded_subprocess,
    validate_no_flag,
    validate_strict_number,
    validate_workflow_args,
)

CORE = ROOT / "scripts" / "quota_ops" / "core.py"
TIMEOUT_S = 300.0

try:
    wf_args = validate_workflow_args(args, allowed_keys=("files", "base", "timeout_s"))
    base_ref = validate_no_flag(wf_args["base"], "base") if wf_args.get("base") is not None else None
    raw_files = wf_args.get("files")
    safe_files = None
    if raw_files is not None:
        if not isinstance(raw_files, list) or not all(isinstance(x, str) for x in raw_files):
            raise WorkflowValidationError("files must be a list of relative paths")
        safe_files = []
        for rf in raw_files:
            resolve_safe_workspace_path(ROOT, rf, field_name="files[]", must_exist=False, expect_kind="any")
            safe_files.append(rf)
    if wf_args.get("timeout_s") is not None:
        TIMEOUT_S = validate_strict_number(wf_args["timeout_s"], "timeout_s", min_value=0.0, exclusive_min=True)
except (WorkflowValidationError, ValueError, TypeError) as exc:
    print(json.dumps({"ok": False, "error": str(exc), "llm_calls": 0}, indent=2, sort_keys=True))
    raise SystemExit(1)

phase("Select Affected Tests")
cmd = [sys.executable, str(CORE), "affected-tests"]
if safe_files is not None:
    cmd += ["--files", *safe_files]
elif base_ref:
    cmd += ["--base", base_ref]
sel_res = run_bounded_subprocess(cmd, cwd=ROOT, timeout_s=60.0)
sel_ok, selection = parse_json_stdout(sel_res)
if sel_res["returncode"] != 0 or sel_res["timed_out"] or not sel_ok:
    print(
        json.dumps(
            {
                "ok": False,
                "stage": "affected-tests",
                "returncode": sel_res["returncode"],
                "timed_out": sel_res["timed_out"],
                "error": selection,
                "llm_calls": 0,
            },
            indent=2,
            sort_keys=True,
        )
    )
    raise SystemExit(1)

commands = selection.get("recommended_commands", [])
recommended_argv = selection.get("recommended_argv")
log(f"risk_level={selection.get('risk_level')} commands={commands}")

_ALLOWED_REPO_SCRIPTS = frozenset(
    {
        "scripts/aim_ultra/verify_research_manifest.py",
        "scripts/verify_manifest.py",
        "scripts/run_full_test_suite.py",
        "scripts/run_unit_tests.py",
    }
)


def _validate_and_normalize_command(
    idx: int,
    command_str: str,
    argv_list: object,
) -> list[str]:
    if isinstance(argv_list, list) and idx < len(argv_list):
        raw_tokens = argv_list[idx]
        if not isinstance(raw_tokens, list) or not raw_tokens or not all(isinstance(t, str) and t for t in raw_tokens):
            raise WorkflowValidationError(f"Invalid recommended_argv[{idx}]: {raw_tokens!r}")
        tokens = list(raw_tokens)
    else:
        if not isinstance(command_str, str) or not command_str.strip():
            raise WorkflowValidationError(f"Empty recommended_commands[{idx}]")
        tokens = shlex.split(command_str, posix=(os.name != "nt"))
        if os.name == "nt":
            tokens = [
                t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in ("'", '"') else t
                for t in tokens
            ]
    if not tokens:
        raise WorkflowValidationError(f"Empty command tokens at index {idx}")

    exe = tokens[0]
    exe_allowed = exe in {"python", "python3", sys.executable}
    if not exe_allowed:
        try:
            exe_allowed = Path(exe).resolve() == Path(sys.executable).resolve()
        except OSError:
            exe_allowed = False
    if not exe_allowed:
        raise WorkflowValidationError(f"Disallowed executable in recommended command[{idx}]: {exe!r}")
    tokens[0] = sys.executable

    if len(tokens) == 2:
        script_norm = tokens[1].replace("\\", "/")
        if script_norm not in _ALLOWED_REPO_SCRIPTS:
            raise WorkflowValidationError(f"Disallowed script target in recommended command[{idx}]: {tokens[1]!r}")
        resolve_safe_workspace_path(ROOT, tokens[1], field_name="script_target", must_exist=False, expect_kind="file")
    elif len(tokens) >= 4 and tokens[1] == "-m" and tokens[2] == "unittest":
        for test_target in tokens[3:]:
            resolve_safe_workspace_path(ROOT, test_target, field_name="test_target", must_exist=False, expect_kind="any")
    else:
        raise WorkflowValidationError(f"Disallowed command shape in recommended command[{idx}]: {tokens!r}")
    return tokens


try:
    if not isinstance(commands, list):
        raise WorkflowValidationError("recommended_commands must be a list")
    if recommended_argv is not None:
        if not isinstance(recommended_argv, list) or len(recommended_argv) != len(commands):
            raise WorkflowValidationError("recommended_argv must match recommended_commands length")
    validated_commands: list[tuple[str, list[str]]] = [
        (cmd_str, _validate_and_normalize_command(idx, cmd_str, recommended_argv))
        for idx, cmd_str in enumerate(commands)
    ]
except (WorkflowValidationError, ValueError, TypeError) as exc:
    print(
        json.dumps(
            {
                "ok": False,
                "stage": "validate-commands",
                "error": str(exc),
                "llm_calls": 0,
            },
            indent=2,
            sort_keys=True,
        )
    )
    raise SystemExit(1)

phase("Execute Targeted Regression")
log_dir = Path(tempfile.mkdtemp(prefix="amde_regression_"))
results = []
for idx, (command_str, tokens) in enumerate(validated_commands):
    log_path = log_dir / f"cmd_{idx}.log"
    run_res = run_bounded_subprocess(tokens, cwd=ROOT, timeout_s=TIMEOUT_S)
    log_path.write_text(run_res["stdout"] + "\n" + run_res["stderr"], encoding="utf-8")
    is_non_test_gate = any(
        tok.endswith(("verify_research_manifest.py", "verify_manifest.py")) for tok in tokens
    )
    if is_non_test_gate:
        passed_step = run_res["returncode"] == 0 and not run_res["timed_out"]
        summary = {
            "ok": passed_step,
            "status": "PASS" if passed_step else "FAILED",
            "format": "manifest_verifier",
            "exit_code": run_res["returncode"],
            "log_path": str(log_path),
        }
    else:
        sum_res = run_bounded_subprocess(
            [sys.executable, str(CORE), "summarize-test-log", str(log_path), "--exit-code", str(run_res["returncode"])],
            cwd=ROOT,
            timeout_s=30.0,
        )
        sum_ok, summary = parse_json_stdout(sum_res)
        passed_step = (
            run_res["returncode"] == 0
            and not run_res["timed_out"]
            and sum_ok
            and bool(summary.get("ok"))
        )
    results.append(
        {
            "command": command_str,
            "returncode": run_res["returncode"],
            "timed_out": run_res["timed_out"],
            "ok": passed_step,
            "summary": summary,
        }
    )
    log(f"cmd[{idx}] rc={run_res['returncode']} timeout={run_res['timed_out']} status={summary.get('status')}")

failures = [r for r in results if not r["ok"]]
triage = None
if failures:
    phase("Failure Classification (flash)")
    triage = await agent(
        f"Summarize these test failures concisely and recommend Tier A/B/D next step. Preserve exact failed test IDs and log paths.\n{json.dumps(failures, indent=2)}",
        schema={
            "type": "object",
            "properties": {
                "classification": {"type": "string"},
                "failed_ids": {"type": "array", "items": {"type": "string"}},
                "recommended_action": {"type": "string"},
            },
            "required": ["classification", "failed_ids", "recommended_action"],
        },
        role="Regression Failure Triage",
        model="flash",
    )

out_ok = len(failures) == 0
print(
    json.dumps(
        {
            "ok": out_ok,
            "risk_level": selection.get("risk_level"),
            "log_dir": str(log_dir),
            "runs": results,
            "triage": triage,
            "llm_calls": 1 if triage is not None else 0,
        },
        indent=2,
        sort_keys=True,
    )
)
if not out_ok:
    raise SystemExit(1)
