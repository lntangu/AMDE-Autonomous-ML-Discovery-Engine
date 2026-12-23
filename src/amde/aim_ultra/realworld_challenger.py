"""V8-CHAL-REALWORLD: Deterministic snapshot-isolated software/ML engineering challengers.

Provides realistic, reproducible bug-fix & ML-engineering tasks materialized inside fresh
temporary directory snapshots (SHA-256 content-pinned) and evaluated in isolated OS
subprocesses via `ContainedSubprocess`.

Honest scope declaration:
- `isolation_mode`: `"TEMP_DIR_SNAPSHOT_SUBPROCESS"` (does NOT claim Docker, gVisor,
  or VM container snapshots).
- Strictly separates `TRAIN` vs `OOD_GENERATOR_HOLDOUT` task families.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
import tempfile
import threading
from typing import Any, Mapping

from .contracts import (
    CanonicalRecord,
    ContractValidationError,
    SCHEMA_VERSION,
    SplitRole,
    require_non_empty_str,
    sha256_canonical,
    sha256_text,
    validate_safe_relpath,
)
from .isolation import ContainedSubprocess, start_bounded_drain_thread
from .resource_v2 import scrub_environment

ISOLATION_MODE_REALWORLD = "TEMP_DIR_SNAPSHOT_SUBPROCESS"


@dataclass(frozen=True)
class SnapshotTaskSpec(CanonicalRecord):
    """Immutable content-pinned software/ML engineering challenger task."""

    task_id: str
    family: str
    split_role: SplitRole
    description: str
    initial_files: Mapping[str, str]
    verify_script_rel: str
    expected_token: str
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.task_id, "task_id", max_len=128)
        require_non_empty_str(self.family, "family", max_len=128)
        if not isinstance(self.split_role, SplitRole):
            object.__setattr__(self, "split_role", SplitRole(self.split_role))
        require_non_empty_str(self.description, "description", max_len=1024)
        require_non_empty_str(self.expected_token, "expected_token", max_len=128)
        if not self.initial_files:
            raise ContractValidationError("initial_files must be non-empty")
        clean_files: dict[str, str] = {}
        for rel, content in self.initial_files.items():
            safe_rel = validate_safe_relpath(rel).as_posix()
            if not isinstance(content, str):
                raise TypeError(f"File content for {safe_rel!r} must be str")
            clean_files[safe_rel] = content
        v_rel = validate_safe_relpath(self.verify_script_rel).as_posix()
        if v_rel not in clean_files:
            raise ContractValidationError(f"verify_script_rel {v_rel!r} missing from initial_files")
        object.__setattr__(self, "initial_files", clean_files)
        object.__setattr__(self, "verify_script_rel", v_rel)

    def snapshot_sha256(self) -> str:
        return sha256_canonical(
            {
                "task_id": self.task_id,
                "family": self.family,
                "split_role": self.split_role.value,
                "files": {k: sha256_text(v) for k, v in sorted(self.initial_files.items())},
                "verify_script_rel": self.verify_script_rel,
            }
        )


def build_default_realworld_tasks() -> tuple[SnapshotTaskSpec, ...]:
    """Return 2 realistic ML/numerical bug-fix challenger tasks (1 TRAIN, 1 OOD holdout)."""
    return (
        SnapshotTaskSpec(
            task_id="rw_numerical_softmax_overflow_v1",
            family="numerical_stability",
            split_role=SplitRole.TRAIN,
            description="Fix overflow in softmax() on large logits while preserving probability sum=1 and argmax.",
            initial_files={
                "pkg_math.py": (
                    "import math\n"
                    "def softmax(xs):\n"
                    "    exps = [math.exp(x) for x in xs]\n"
                    "    s = sum(exps)\n"
                    "    return [e / s for e in exps]\n"
                ),
                "verify_task.py": (
                    "from pkg_math import softmax\n"
                    "out = softmax([1000.0, 1001.0, 999.0])\n"
                    "assert abs(sum(out) - 1.0) < 1e-12\n"
                    "assert out[1] > out[0] > out[2]\n"
                    "print('RW_PASS_SOFTMAX')\n"
                ),
            },
            verify_script_rel="verify_task.py",
            expected_token="RW_PASS_SOFTMAX",
        ),
        SnapshotTaskSpec(
            task_id="rw_zero_variance_zscore_v1",
            family="feature_scaling_ood",
            split_role=SplitRole.OOD_GENERATOR_HOLDOUT,
            description="Handle constant zero-variance columns safely in zscore_scale() without division by zero/NaN.",
            initial_files={
                "scaler.py": (
                    "import math\n"
                    "def zscore_scale(xs):\n"
                    "    m = sum(xs) / len(xs)\n"
                    "    std = math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))\n"
                    "    return [(x - m) / std for x in xs]\n"
                ),
                "verify_task.py": (
                    "import math\n"
                    "from scaler import zscore_scale\n"
                    "out = zscore_scale([5.0, 5.0, 5.0])\n"
                    "assert all(math.isfinite(v) and v == 0.0 for v in out)\n"
                    "out2 = zscore_scale([1.0, 3.0])\n"
                    "assert abs(out2[0] + 1.0) < 1e-12 and abs(out2[1] - 1.0) < 1e-12\n"
                    "print('RW_PASS_ZSCORE')\n"
                ),
            },
            verify_script_rel="verify_task.py",
            expected_token="RW_PASS_ZSCORE",
        ),
    )


def evaluate_snapshot_patch(
    task: SnapshotTaskSpec,
    candidate_files: Mapping[str, str],
    *,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Materialize snapshot + candidate edits (never overwriting verify script) and run verifier subprocess."""
    snap_sha = task.snapshot_sha256()
    with tempfile.TemporaryDirectory(prefix="amde_rw_chal_") as tmp_dir:
        root = Path(tmp_dir)
        for rel, content in task.initial_files.items():
            dest = root / Path(*rel.split("/"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8", newline="\n")

        for rel, content in candidate_files.items():
            safe_rel = validate_safe_relpath(rel).as_posix()
            if safe_rel == task.verify_script_rel:
                raise ContractValidationError("Candidate patch may not modify verify_script_rel")
            if safe_rel not in task.initial_files:
                raise ContractValidationError(f"Candidate patch may only edit declared task files, rejected {safe_rel!r}")
            if not isinstance(content, str):
                raise TypeError(f"Patch content for {safe_rel!r} must be str")
            dest = root / Path(*safe_rel.split("/"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8", newline="\n")

        env = scrub_environment(
            os.environ,
            worker_threads=1,
            allow_gpu=False,
            allow_network=False,
            temp_dir=tmp_dir,
            pythonpath=tmp_dir,
            strict_allowlist=True,
        )
        stdout_buf = bytearray()
        stderr_buf = bytearray()
        with ContainedSubprocess(
            [sys.executable, "-P", str(root / Path(*task.verify_script_rel.split("/")))],
            cwd=tmp_dir,
            env=env,
            commit_limit_bytes=512 * 1024 * 1024,
            max_processes=2,
            fail_closed_job_object=True,
        ) as guard:
            assert guard.proc is not None
            t_out = start_bounded_drain_thread(guard.proc.stdout, 64 * 1024, stdout_buf)
            t_err = start_bounded_drain_thread(guard.proc.stderr, 64 * 1024, stderr_buf)
            timed_out_evt = threading.Event()

            def _kill() -> None:
                timed_out_evt.set()
                guard.terminate()

            timer = threading.Timer(timeout_s, _kill)
            timer.daemon = True
            timer.start()
            try:
                rc = guard.proc.wait(timeout=timeout_s)
            except Exception:
                timed_out_evt.set()
                guard.terminate()
                rc = guard.proc.returncode
            finally:
                timer.cancel()
                guard.close()
                t_out.join(timeout=1.5)
                t_err.join(timeout=1.5)

    out_txt = bytes(stdout_buf).decode("utf-8", errors="replace")
    passed = (not timed_out_evt.is_set()) and (rc == 0) and (task.expected_token in out_txt.splitlines())
    return {
        "task_id": task.task_id,
        "snapshot_sha256": snap_sha,
        "split_role": task.split_role.value,
        "isolation_mode": ISOLATION_MODE_REALWORLD,
        "timed_out": timed_out_evt.is_set(),
        "exit_code": rc,
        "passed": passed,
        "stderr_excerpt": bytes(stderr_buf).decode("utf-8", errors="replace")[:300],
    }


__all__ = [
    "ISOLATION_MODE_REALWORLD",
    "SnapshotTaskSpec",
    "build_default_realworld_tasks",
    "evaluate_snapshot_patch",
]
