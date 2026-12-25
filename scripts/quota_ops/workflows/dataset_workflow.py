"""Hardened Dynamic Workflow: Dataset Provenance, Dedup, License & Contamination Gate."""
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
TIMEOUT_S = 120.0

try:
    wf_args = validate_workflow_args(
        args,
        required_keys=("dataset_path",),
        allowed_keys=("required_columns", "eval_file", "metadata", "group_column", "timestamp_column", "timeout_s"),
    )
    ds_path = resolve_safe_workspace_path(ROOT, wf_args["dataset_path"], field_name="dataset_path")
    eval_path = resolve_safe_workspace_path(ROOT, wf_args["eval_file"], field_name="eval_file") if wf_args.get("eval_file") is not None else None
    meta_path = resolve_safe_workspace_path(ROOT, wf_args["metadata"], field_name="metadata") if wf_args.get("metadata") is not None else None
    req_cols = wf_args.get("required_columns")
    safe_cols = None
    if req_cols is not None:
        if not isinstance(req_cols, list) or not all(isinstance(c, str) for c in req_cols):
            raise WorkflowValidationError("required_columns must be a list of strings")
        safe_cols = [validate_no_flag(c, "required_columns[]") for c in req_cols]
    grp_col = validate_no_flag(wf_args["group_column"], "group_column") if wf_args.get("group_column") is not None else None
    ts_col = validate_no_flag(wf_args["timestamp_column"], "timestamp_column") if wf_args.get("timestamp_column") is not None else None
    if wf_args.get("timeout_s") is not None:
        TIMEOUT_S = validate_strict_number(wf_args["timeout_s"], "timeout_s", min_value=0.0, exclusive_min=True)
except (WorkflowValidationError, ValueError, TypeError) as exc:
    print(json.dumps({"ok": False, "error": str(exc), "llm_calls": 0}, indent=2, sort_keys=True))
    raise SystemExit(1)

phase("Validate Dataset Integrity")
cmd = [sys.executable, str(CORE), "inspect-dataset", str(ds_path)]
if eval_path is not None:
    cmd += ["--eval-file", str(eval_path)]
if meta_path is not None:
    cmd += ["--metadata", str(meta_path)]
if grp_col is not None:
    cmd += ["--group-column", grp_col]
if ts_col is not None:
    cmd += ["--timestamp-column", ts_col]
if safe_cols:
    cmd += ["--required-columns", *safe_cols]

res = run_bounded_subprocess(cmd, cwd=ROOT, timeout_s=TIMEOUT_S)
parsed_ok, report = parse_json_stdout(res)
log(f"inspect-dataset rc={res['returncode']} timeout={res['timed_out']} ok={report.get('ok')}")
out_ok = res["returncode"] == 0 and not res["timed_out"] and parsed_ok and bool(report.get("ok"))
print(
    json.dumps(
        {
            "ok": out_ok,
            "returncode": res["returncode"],
            "timed_out": res["timed_out"],
            "report": report,
            "llm_calls": 0,
        },
        indent=2,
        sort_keys=True,
    )
)
if not out_ok:
    raise SystemExit(1)
