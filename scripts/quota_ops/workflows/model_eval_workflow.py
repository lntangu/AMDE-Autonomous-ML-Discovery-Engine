"""Hardened Dynamic Workflow: Model Evaluation Checkpoint, Log & Delta Gate."""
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
        required_keys=("checkpoint_path",),
        allowed_keys=(
            "training_log",
            "metric_key",
            "metric_direction",
            "baseline_metrics",
            "candidate_metrics",
            "metrics",
            "timeout_s",
        ),
    )
    ckpt_path = resolve_safe_workspace_path(ROOT, wf_args["checkpoint_path"], field_name="checkpoint_path", expect_kind="any")
    tlog_path = resolve_safe_workspace_path(ROOT, wf_args["training_log"], field_name="training_log") if wf_args.get("training_log") is not None else None
    metric_key = validate_no_flag(wf_args["metric_key"], "metric_key") if wf_args.get("metric_key") is not None else "eval_loss"
    metric_dir = wf_args["metric_direction"] if wf_args.get("metric_direction") is not None else "lower"
    if not isinstance(metric_dir, str) or metric_dir not in {"lower", "higher"}:
        raise WorkflowValidationError("metric_direction must be 'lower' or 'higher'")
    base_m = resolve_safe_workspace_path(ROOT, wf_args["baseline_metrics"], field_name="baseline_metrics") if wf_args.get("baseline_metrics") is not None else None
    cand_m = resolve_safe_workspace_path(ROOT, wf_args["candidate_metrics"], field_name="candidate_metrics") if wf_args.get("candidate_metrics") is not None else None
    metrics = wf_args.get("metrics")
    safe_metrics = None
    if metrics is not None:
        if not isinstance(metrics, list) or not metrics or not all(isinstance(m, str) for m in metrics):
            raise WorkflowValidationError("metrics must be a non-empty list of 'key=higher|lower'")
        safe_metrics = [validate_no_flag(m, "metrics[]") for m in metrics]
    bench_keys_present = [k for k in ("baseline_metrics", "candidate_metrics", "metrics") if wf_args.get(k) is not None]
    if bench_keys_present and len(bench_keys_present) != 3:
        raise WorkflowValidationError(
            "Partial benchmark args rejected: baseline_metrics, candidate_metrics, and metrics must all be supplied together"
        )
    if wf_args.get("timeout_s") is not None:
        TIMEOUT_S = validate_strict_number(wf_args["timeout_s"], "timeout_s", min_value=0.0, exclusive_min=True)
except (WorkflowValidationError, ValueError, TypeError) as exc:
    print(json.dumps({"ok": False, "error": str(exc), "llm_calls": 0}, indent=2, sort_keys=True))
    raise SystemExit(1)

phase("Inspect Baseline Checkpoint Metadata")
ckpt_res = run_bounded_subprocess([sys.executable, str(CORE), "inspect-checkpoint", str(ckpt_path)], cwd=ROOT, timeout_s=TIMEOUT_S)
ckpt_parsed_ok, ckpt_report = parse_json_stdout(ckpt_res)
ckpt_ok = ckpt_res["returncode"] == 0 and not ckpt_res["timed_out"] and ckpt_parsed_ok and bool(ckpt_report.get("ok"))

train_ok = True
train_rc = None
train_timed_out = False
train_report = None
if tlog_path is not None:
    phase("Summarize Training Log")
    t_res = run_bounded_subprocess(
        [sys.executable, str(CORE), "summarize-training-log", str(tlog_path), "--metric-key", metric_key, "--metric-direction", metric_dir],
        cwd=ROOT,
        timeout_s=TIMEOUT_S,
    )
    train_rc = t_res["returncode"]
    train_timed_out = t_res["timed_out"]
    t_parsed_ok, train_report = parse_json_stdout(t_res)
    train_ok = train_rc == 0 and not train_timed_out and t_parsed_ok and bool(train_report.get("ok"))

bench_ok = True
bench_rc = None
bench_timed_out = False
bench_report = None
if base_m is not None and cand_m is not None and safe_metrics:
    phase("Compare Evaluation Metrics")
    b_cmd = [sys.executable, str(CORE), "compare-benchmarks", str(base_m), str(cand_m)]
    for m in safe_metrics:
        b_cmd += ["--metric", m]
    b_res = run_bounded_subprocess(b_cmd, cwd=ROOT, timeout_s=TIMEOUT_S)
    bench_rc = b_res["returncode"]
    bench_timed_out = b_res["timed_out"]
    b_parsed_ok, bench_report = parse_json_stdout(b_res)
    bench_ok = bench_rc == 0 and not bench_timed_out and b_parsed_ok and bool(bench_report.get("ok"))

out_ok = bool(ckpt_ok and train_ok and bench_ok)
print(
    json.dumps(
        {
            "ok": out_ok,
            "returncodes": {
                "checkpoint": ckpt_res["returncode"],
                "training_log": train_rc,
                "benchmark_delta": bench_rc,
            },
            "timed_out": {
                "checkpoint": ckpt_res["timed_out"],
                "training_log": train_timed_out,
                "benchmark_delta": bench_timed_out,
            },
            "checkpoint": ckpt_report,
            "training_log": train_report,
            "benchmark_delta": bench_report,
            "llm_calls": 0,
        },
        indent=2,
        sort_keys=True,
    )
)
if not out_ok:
    raise SystemExit(1)
