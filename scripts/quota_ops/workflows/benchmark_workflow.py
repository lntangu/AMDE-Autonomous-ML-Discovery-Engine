"""Hardened Dynamic Workflow: Benchmark Comparison & Regression Gate."""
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
    validate_strict_int,
    validate_strict_number,
    validate_workflow_args,
)

CORE = ROOT / "scripts" / "quota_ops" / "core.py"
TIMEOUT_S = 60.0

try:
    wf_args = validate_workflow_args(
        args,
        required_keys=("baseline", "candidate", "metrics"),
        allowed_keys=("relative_tolerance", "min_replicates", "timeout_s"),
    )
    baseline = resolve_safe_workspace_path(ROOT, wf_args["baseline"], field_name="baseline")
    candidate = resolve_safe_workspace_path(ROOT, wf_args["candidate"], field_name="candidate")
    metrics = wf_args["metrics"]
    if not isinstance(metrics, list) or not metrics or not all(isinstance(m, str) for m in metrics):
        raise WorkflowValidationError("metrics must be a non-empty list of 'key=higher|lower'")
    safe_metrics = [validate_no_flag(m, "metrics[]") for m in metrics]
    rel_tol = validate_strict_number(wf_args.get("relative_tolerance", 0.01), "relative_tolerance", min_value=0.0)
    min_rep = validate_strict_int(wf_args.get("min_replicates", 3), "min_replicates", min_value=2)
    if wf_args.get("timeout_s") is not None:
        TIMEOUT_S = validate_strict_number(wf_args["timeout_s"], "timeout_s", min_value=0.0, exclusive_min=True)
except (WorkflowValidationError, ValueError, TypeError) as exc:
    print(json.dumps({"ok": False, "error": str(exc), "llm_calls": 0}, indent=2, sort_keys=True))
    raise SystemExit(1)

phase("Compare Benchmark JSONs")
cmd = [
    sys.executable,
    str(CORE),
    "compare-benchmarks",
    str(baseline),
    str(candidate),
    "--relative-tolerance",
    str(rel_tol),
    "--min-replicates",
    str(min_rep),
]
for metric_spec in safe_metrics:
    cmd += ["--metric", metric_spec]

res = run_bounded_subprocess(cmd, cwd=ROOT, timeout_s=TIMEOUT_S)
parsed_ok, report = parse_json_stdout(res)
log(f"compare-benchmarks rc={res['returncode']} timeout={res['timed_out']} regressions={report.get('regressions')}")

analysis = None
if parsed_ok and report.get("regressions"):
    phase("Regression Triage (flash)")
    analysis = await agent(
        f"Summarize benchmark regressions and recommend whether Tier A investigation is needed.\n{json.dumps(report, indent=2)}",
        schema={
            "type": "object",
            "properties": {"summary": {"type": "string"}, "escalate_tier_a": {"type": "boolean"}},
            "required": ["summary", "escalate_tier_a"],
        },
        role="Benchmark Regression Triage",
        model="flash",
    )

out_ok = res["returncode"] == 0 and not res["timed_out"] and parsed_ok and bool(report.get("ok"))
print(
    json.dumps(
        {
            "ok": out_ok,
            "returncode": res["returncode"],
            "timed_out": res["timed_out"],
            "report": report,
            "analysis": analysis,
            "llm_calls": 1 if analysis is not None else 0,
        },
        indent=2,
        sort_keys=True,
    )
)
if not out_ok:
    raise SystemExit(1)
