"""Read-only, failure-isolated adapter for AIM ULTRA GA (`aim-ultra-ga-20261224` @ `8122a33`).

Strict guarantees:
- Never modifies upstream AIM ULTRA code, tags, receipts, or reopens SLM work.
- All subprocess calls go through `BoundedSubprocessRunner` (`shell=False`, sanitized `env`, finite `timeout_s`).
- Upstream failures/timeouts return `AdapterResult(ok=False, ...)` without breaking Core or Classic AutoML.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import sys
from typing import Any

from amde_v75 import AIM_ULTRA_GA_COMMIT, AIM_ULTRA_GA_TAG
from amde_v75.core import utc_now_iso
from amde_v75.sandbox import BoundedSubprocessRunner

EXPECTED_SCHEMA_VERSION = "4.0.0"
EXPECTED_REPLAY_PKG_SHA256 = "42ad1edc4a466c156124bb1ffe254ac002c9d32a6cd14a2accddab1d76bc3eb5"
EXPECTED_Q10_RECEIPT_SHA256 = "b094f1472313d324c748ef823f0671d7dd8a4453a48fe47986f5b39d84042a0e"
ENV_GIT_DIR = "AMDE_AIM_ULTRA_GIT_DIR"


def resolve_default_git_dir() -> Path:
    """Resolve a read-only Git dir without relying on machine-specific paths."""
    override = os.environ.get(ENV_GIT_DIR, "").strip()
    if override:
        return Path(override)
    for start in (Path(__file__).resolve(), Path.cwd().resolve()):
        for parent in (start, *start.parents):
            candidate = parent / ".git"
            if candidate.exists():
                return candidate
    return Path(".git")


DEFAULT_GIT_DIR = resolve_default_git_dir()


@dataclass(frozen=True)
class AdapterResult:
    ok: bool
    upstream_tag: str
    upstream_commit: str
    checked_at: str
    payload: dict[str, Any] = field(default_factory=dict)
    error_class: str | None = None
    message: str = ""


class AimUltraGaAdapter:
    """Version-pinned, read-only adapter to the released AIM ULTRA GA subsystem."""

    def __init__(
        self,
        *,
        git_dir: str | Path | None = None,
        runner: BoundedSubprocessRunner | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        self.git_dir = Path(git_dir) if git_dir is not None else resolve_default_git_dir()
        self.runner = runner or BoundedSubprocessRunner()
        self.timeout_s = timeout_s

    def _git_show_bytes(self, spec: str) -> bytes:
        argv = ["git", "--no-optional-locks", f"--git-dir={self.git_dir}", "show", spec]
        env = {"GIT_TERMINAL_PROMPT": "0"}
        if hasattr(self.runner, "_run_raw"):
            rc, out_b, err_b, timed_out, _, _, _, out_trunc, _, _ = self.runner._run_raw(
                argv, timeout_s=self.timeout_s, extra_env=env, max_output_bytes=4 * 1024 * 1024
            )
            if timed_out:
                raise TimeoutError(f"git show timed out after {self.timeout_s}s")
            if out_trunc:
                raise RuntimeError(f"git show output truncated (>4 MiB) for {spec!r}")
            if rc != 0:
                raise RuntimeError(f"git show failed (rc={rc}): {err_b.decode('utf-8', errors='replace').strip()}")
            return out_b
        res = self.runner.run(argv, timeout_s=self.timeout_s, extra_env=env, max_output_bytes=4 * 1024 * 1024)
        if res.timed_out:
            raise TimeoutError(f"git show timed out after {self.timeout_s}s")
        if res.stdout_truncated:
            raise RuntimeError(f"git show output truncated (>4 MiB) for {spec!r}")
        if res.returncode != 0:
            raise RuntimeError(f"git show failed (rc={res.returncode}): {res.stderr.strip()}")
        return res.stdout.encode("utf-8")

    def verify_ga_anchor(self) -> AdapterResult:
        now = utc_now_iso()
        if not self.git_dir.exists():
            return AdapterResult(
                ok=False,
                upstream_tag=AIM_ULTRA_GA_TAG,
                upstream_commit=AIM_ULTRA_GA_COMMIT,
                checked_at=now,
                error_class="UpstreamUnavailable",
                message=f"Git dir not found: {self.git_dir}",
            )
        try:
            ref_res = self.runner.run(
                ["git", "--no-optional-locks", f"--git-dir={self.git_dir}", "rev-parse", f"{AIM_ULTRA_GA_TAG}^{{commit}}"],
                timeout_s=self.timeout_s,
            )
            if ref_res.timed_out or ref_res.returncode != 0:
                return AdapterResult(
                    ok=False,
                    upstream_tag=AIM_ULTRA_GA_TAG,
                    upstream_commit=AIM_ULTRA_GA_COMMIT,
                    checked_at=now,
                    error_class="TagLookupFailed",
                    message=ref_res.stderr.strip() or "timeout",
                )
            resolved = ref_res.stdout.strip()
            if resolved != AIM_ULTRA_GA_COMMIT:
                return AdapterResult(
                    ok=False,
                    upstream_tag=AIM_ULTRA_GA_TAG,
                    upstream_commit=resolved,
                    checked_at=now,
                    error_class="CommitMismatch",
                    message=f"Expected {AIM_ULTRA_GA_COMMIT}, got {resolved}",
                )
            # Hash canonical LF Git blob of QUAL-003 replay package directly using git cat-file
            pkg_blob = self._git_show_bytes(f"{AIM_ULTRA_GA_COMMIT}:docs/aim-ultra/QUAL003_REPLAY_PACKAGE.json")
            pkg_sha = hashlib.sha256(pkg_blob).hexdigest()
            pkg_ok = pkg_sha == EXPECTED_REPLAY_PKG_SHA256
            return AdapterResult(
                ok=pkg_ok,
                upstream_tag=AIM_ULTRA_GA_TAG,
                upstream_commit=resolved,
                checked_at=now,
                payload={
                    "schema_version": EXPECTED_SCHEMA_VERSION,
                    "replay_package_sha256": pkg_sha,
                    "replay_package_matched": pkg_ok,
                    "expected_q10_receipt_sha256": EXPECTED_Q10_RECEIPT_SHA256,
                    "read_only": True,
                },
                error_class=None if pkg_ok else "ReplayHashMismatch",
                message="AIM ULTRA GA anchor verified (read-only)" if pkg_ok else f"Unexpected replay hash: {pkg_sha}",
            )
        except Exception as exc:
            return AdapterResult(
                ok=False,
                upstream_tag=AIM_ULTRA_GA_TAG,
                upstream_commit=AIM_ULTRA_GA_COMMIT,
                checked_at=now,
                error_class=type(exc).__name__,
                message=str(exc),
            )

    def run_isolated_probe(self, script_code: str) -> AdapterResult:
        """Execute a short bounded Python probe without inheriting credentials (`PR-016`, `PR-026`)."""
        now = utc_now_iso()
        py = os.environ.get("PYTHON", sys.executable)
        try:
            res = self.runner.run([py, "-I", "-c", script_code], timeout_s=self.timeout_s)
            ok = (not res.timed_out) and res.returncode == 0
            return AdapterResult(
                ok=ok,
                upstream_tag=AIM_ULTRA_GA_TAG,
                upstream_commit=AIM_ULTRA_GA_COMMIT,
                checked_at=now,
                payload={
                    "returncode": res.returncode,
                    "stdout": res.stdout,
                    "stderr": res.stderr,
                    "timed_out": res.timed_out,
                    "elapsed_s": res.elapsed_s,
                    "terminated_verified": res.terminated_verified,
                    "cleanup_errors": res.cleanup_errors,
                },
                error_class=None if ok else ("TimeoutError" if res.timed_out else "SubprocessFailed"),
                message="OK" if ok else (res.stderr.strip() or f"rc={res.returncode} timed_out={res.timed_out}"),
            )
        except Exception as exc:
            return AdapterResult(
                ok=False,
                upstream_tag=AIM_ULTRA_GA_TAG,
                upstream_commit=AIM_ULTRA_GA_COMMIT,
                checked_at=now,
                error_class=type(exc).__name__,
                message=str(exc),
            )
