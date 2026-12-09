"""Controlled Spawn Process Sandbox for Candidate Execution & Verification."""

from __future__ import annotations

import multiprocessing
import time
from typing import Any, Mapping, Optional

from .benchmarks import build_discovery_tasks, build_validation_tasks, evaluate_program_on_tasks
from .ir import AlgIRProgram


def _sandbox_worker(conn: Any, payload: Mapping[str, Any]) -> None:
    try:
        kind = payload["kind"]
        if kind == "sleep_test":
            time.sleep(float(payload.get("seconds", 2.0)))
            conn.send({"status": "completed", "ok": True})
            return

        prog = AlgIRProgram.from_dict(payload["program"])
        tier = payload.get("tier", "discovery")
        tasks = build_discovery_tasks() if tier == "discovery" else build_validation_tasks()
        fixed_lr = payload.get("fixed_lr")
        res = evaluate_program_on_tasks(prog, tasks, fixed_lr=fixed_lr)
        conn.send({"status": "completed", "result": res})
    except Exception as exc:
        conn.send({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
    finally:
        conn.close()


def run_sandboxed_task(
    payload: Mapping[str, Any],
    *,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Executes an AlgIR evaluation payload in a spawned subprocess with strict timeout."""
    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_sandbox_worker, args=(child_conn, dict(payload)), daemon=True)
    t0 = time.monotonic()
    proc.start()
    child_conn.close()

    deadline = t0 + max(0.1, float(timeout_s))
    result: Optional[dict[str, Any]] = None
    while time.monotonic() < deadline:
        if parent_conn.poll(0.05):
            try:
                result = parent_conn.recv()
            except (EOFError, BrokenPipeError):
                pass
            break
        if not proc.is_alive():
            if parent_conn.poll(0.05):
                try:
                    result = parent_conn.recv()
                except (EOFError, BrokenPipeError):
                    pass
            break

    elapsed = time.monotonic() - t0
    if result is None:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=0.5)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=0.5)
        parent_conn.close()
        proc.close()
        return {"status": "timeout", "elapsed_s": round(elapsed, 4), "result": None}

    parent_conn.close()
    proc.join(timeout=1.0)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=0.5)
    proc.close()
    result["elapsed_s"] = round(elapsed, 4)
    return result
