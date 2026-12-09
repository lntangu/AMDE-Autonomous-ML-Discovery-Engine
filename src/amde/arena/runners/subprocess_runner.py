"""Isolated spawn subprocess runner with secret scrubbing and timeouts.

Note: Subprocess isolation provides timeout/crash containment and strips sensitive
environment variables, NOT kernel-level filesystem or network sandboxing. Local
unsandboxed runs are explicitly marked non-official (`UNSANDBOXED_LOCAL_NON_OFFICIAL`).
"""

from __future__ import annotations

import multiprocessing
import os
import time
from typing import Any, Callable, Mapping, Optional


_SECRET_SUBSTRINGS: tuple[str, ...] = (
    "TOKEN",
    "KEY",
    "SECRET",
    "PASSWORD",
    "CREDENTIAL",
    "AUTH",
    "AWS_",
    "GCP_",
    "AZURE_",
    "OPENAI_",
    "GEMINI_",
    "ANTHROPIC_",
    "FIREBASE_",
    "CLOUDFLARE_",
)


def scrub_environment(base_env: Optional[Mapping[str, str]] = None, *, blas_threads: int = 1) -> dict[str, str]:
    """Return a copy of environment variables with credential-like keys removed."""
    source = os.environ if base_env is None else base_env
    cleaned: dict[str, str] = {}
    for k, v in source.items():
        upper_k = k.upper()
        if any(tok in upper_k for tok in _SECRET_SUBSTRINGS):
            continue
        cleaned[k] = v
    threads = str(max(1, int(blas_threads)))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        cleaned[var] = threads
    return cleaned


def _worker_entrypoint(
    conn: Any,
    fn: Callable[..., dict[str, Any]],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    env_overrides: dict[str, str],
) -> None:
    # Scrub inherited process environment inside spawned worker
    for key in list(os.environ.keys()):
        if key not in env_overrides:
            os.environ.pop(key, None)
    os.environ.update(env_overrides)

    t0_wall = time.perf_counter()
    t0_cpu = time.process_time()
    try:
        out = fn(*args, **kwargs)
        wall = round(max(0.0, time.perf_counter() - t0_wall), 4)
        cpu = round(max(0.0, time.process_time() - t0_cpu), 4)
        rss_mb = 0.0
        try:
            import psutil  # type: ignore

            rss_mb = round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 3)
        except Exception:
            pass
        conn.send(
            {
                "status": "ok",
                "output": out,
                "wall_time_s": wall,
                "cpu_time_s": cpu,
                "peak_rss_mb": rss_mb,
            }
        )
    except Exception as exc:
        conn.send(
            {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "wall_time_s": round(max(0.0, time.perf_counter() - t0_wall), 4),
            }
        )
    finally:
        conn.close()


def run_isolated_subprocess(
    fn: Callable[..., dict[str, Any]],
    *,
    args: tuple[Any, ...] = (),
    kwargs: Optional[dict[str, Any]] = None,
    timeout_s: float = 30.0,
    blas_threads: int = 1,
) -> dict[str, Any]:
    """Execute a pickleable callable in a spawned subprocess with secret scrubbing and hard timeout."""
    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    env_clean = scrub_environment(blas_threads=blas_threads)
    proc = ctx.Process(
        target=_worker_entrypoint,
        args=(child_conn, fn, args, kwargs or {}, env_clean),
        daemon=True,
    )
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

    elapsed = round(max(0.0, time.monotonic() - t0), 4)
    if result is None:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=0.5)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=0.5)
        parent_conn.close()
        proc.close()
        return {
            "status": "timeout",
            "error": f"Exceeded timeout_s={timeout_s}",
            "wall_time_s": elapsed,
            "cpu_time_s": 0.0,
            "peak_rss_mb": 0.0,
            "sandbox_mode": "spawn_subprocess_unsandboxed",
        }

    parent_conn.close()
    proc.join(timeout=1.0)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=0.5)
    proc.close()
    result["sandbox_mode"] = "spawn_subprocess_unsandboxed"
    return result
