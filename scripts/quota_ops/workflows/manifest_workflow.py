"""Hardened Dynamic Workflow: Dual-Domain Manifest Integrity Check (Zero LLM calls)."""
import json
import sys
from pathlib import Path

ROOT = Path(WORKSPACES[0]) if WORKSPACES else Path.cwd()
sys.path.insert(0, str(ROOT / "scripts"))
from quota_ops.wf_safety import (
    WorkflowValidationError,
    run_bounded_subprocess,
    validate_strict_number,
    validate_workflow_args,
)

TIMEOUT_S = 120.0
try:
    wf_args = validate_workflow_args(args, allowed_keys=("timeout_s",))
    if wf_args.get("timeout_s") is not None:
        TIMEOUT_S = validate_strict_number(wf_args["timeout_s"], "timeout_s", min_value=0.0, exclusive_min=True)
except (WorkflowValidationError, ValueError, TypeError) as exc:
    print(json.dumps({"ok": False, "error": str(exc), "llm_calls": 0}, indent=2, sort_keys=True))
    raise SystemExit(1)

research_verifier = ROOT / "scripts" / "aim_ultra" / "verify_research_manifest.py"
target_script = research_verifier if research_verifier.is_file() else (ROOT / "scripts" / "verify_manifest.py")

phase(f"Verify Manifest ({target_script.name})")
res = run_bounded_subprocess([sys.executable, str(target_script)], cwd=ROOT, timeout_s=TIMEOUT_S)
lines = [line.strip() for line in (res["stdout"] + "\n" + res["stderr"]).splitlines() if line.strip()]
log(f"{target_script.name} rc={res['returncode']} timeout={res['timed_out']} lines={len(lines)}")

out_ok = res["returncode"] == 0 and not res["timed_out"]
print(
    json.dumps(
        {
            "ok": out_ok,
            "verifier": str(target_script.relative_to(ROOT)).replace("\\", "/"),
            "returncode": res["returncode"],
            "timed_out": res["timed_out"],
            "output_summary": lines[:40],
            "llm_calls": 0,
        },
        indent=2,
        sort_keys=True,
    )
)
if not out_ok:
    raise SystemExit(1)
