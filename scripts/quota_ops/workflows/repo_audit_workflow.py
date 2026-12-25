"""Hardened Dynamic Workflow: Repository Audit (Tier D first, Tier C on anomalies)."""
import ast
import json
import sys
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
TIMEOUT_S = 60.0

try:
    wf_args = validate_workflow_args(args, allowed_keys=("base", "timeout_s"))
    base_ref = validate_no_flag(wf_args["base"], "base") if wf_args.get("base") is not None else None
    if wf_args.get("timeout_s") is not None:
        TIMEOUT_S = validate_strict_number(wf_args["timeout_s"], "timeout_s", min_value=0.0, exclusive_min=True)
except (WorkflowValidationError, ValueError, TypeError) as exc:
    print(json.dumps({"ok": False, "error": str(exc), "llm_calls": 0}, indent=2, sort_keys=True))
    raise SystemExit(1)

phase("Deterministic Git & Affected Test Analysis")
git_cmd = [sys.executable, str(CORE), "git-state"]
if base_ref:
    git_cmd += ["--base", base_ref]
git_res = run_bounded_subprocess(git_cmd, cwd=ROOT, timeout_s=TIMEOUT_S)
git_parsed_ok, git_state = parse_json_stdout(git_res)
log(f"git-state rc={git_res['returncode']} timeout={git_res['timed_out']} dirty={git_state.get('dirty')}")

aff_cmd = [sys.executable, str(CORE), "affected-tests"]
if base_ref:
    aff_cmd += ["--base", base_ref]
aff_res = run_bounded_subprocess(aff_cmd, cwd=ROOT, timeout_s=TIMEOUT_S)
aff_parsed_ok, affected = parse_json_stdout(aff_res)
log(f"affected-tests rc={aff_res['returncode']} timeout={aff_res['timed_out']} level={affected.get('risk_level')}")

phase("Static Syntax Check")
py_changed = [f for f in git_state.get("changed_files", []) if isinstance(f, str) and f.endswith(".py")]
std_py = []
wf_py = []
path_errors = []
for rel in py_changed:
    try:
        safe_p = resolve_safe_workspace_path(ROOT, rel, field_name="changed_py", must_exist=True, expect_kind="file")
    except WorkflowValidationError as exc:
        path_errors.append(str(exc))
        continue
    (wf_py if rel.startswith("scripts/quota_ops/workflows/") else std_py).append((rel, safe_p))

py_rc = 0
py_err_parts = list(path_errors)
if std_py:
    comp_res = run_bounded_subprocess(
        [sys.executable, "-m", "py_compile", *(str(p) for _, p in std_py)],
        cwd=ROOT,
        timeout_s=TIMEOUT_S,
    )
    if comp_res["returncode"] != 0 or comp_res["timed_out"]:
        py_rc = comp_res["returncode"] or -1
        py_err_parts.append(comp_res["stderr"].strip())
for rel_wf, wf_path in wf_py:
    try:
        compile(wf_path.read_text(encoding="utf-8", errors="strict"), str(wf_path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    except (SyntaxError, UnicodeDecodeError, OSError) as exc:
        py_rc = 1
        py_err_parts.append(f"{rel_wf}: {exc}")
if path_errors:
    py_rc = 1
py_err = "\n".join(py_err_parts)
log(f"syntax_check std={len(std_py)} workflows={len(wf_py)} rc={py_rc}")

anomalies = []
if git_res["returncode"] != 0 or git_res["timed_out"] or not git_parsed_ok:
    anomalies.append({"check": "git-state", "rc": git_res["returncode"], "timed_out": git_res["timed_out"], "error": git_state})
if aff_res["returncode"] != 0 or aff_res["timed_out"] or not aff_parsed_ok:
    anomalies.append({"check": "affected-tests", "rc": aff_res["returncode"], "timed_out": aff_res["timed_out"], "error": affected})
if py_rc != 0:
    anomalies.append({"check": "syntax_check", "rc": py_rc, "error": py_err})
if affected.get("parse_errors"):
    anomalies.append({"check": "ast_parse_errors", "details": affected["parse_errors"]})

llm_triage = None
if anomalies:
    phase("Lightweight Anomaly Triage (flash)")
    llm_triage = await agent(
        f"Classify these repository audit anomalies and state the single next deterministic check or escalation tier (A/B/D). Do NOT edit files.\nAnomalies:\n{json.dumps(anomalies, indent=2)}",
        schema={
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "escalation_tier": {"type": "string"},
                "next_action": {"type": "string"},
            },
            "required": ["summary", "escalation_tier", "next_action"],
        },
        role="Audit Anomaly Triage",
        model="flash",
    )

out_ok = len(anomalies) == 0
print(
    json.dumps(
        {
            "ok": out_ok,
            "changed_count": git_state.get("counts", {}).get("changed_union", 0),
            "risk_level": affected.get("risk_level"),
            "recommended_commands": affected.get("recommended_commands", []),
            "anomalies": anomalies,
            "llm_triage": llm_triage,
            "llm_calls": 1 if llm_triage is not None else 0,
        },
        indent=2,
        sort_keys=True,
    )
)
if not out_ok:
    raise SystemExit(1)
