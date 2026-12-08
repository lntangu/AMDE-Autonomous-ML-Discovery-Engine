"""Docker ephemeral container runner for official untrusted competitor sandboxing."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class ContainerProbeResult:
    docker_binary_found: bool
    daemon_running: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "docker_binary_found": self.docker_binary_found,
            "daemon_running": self.daemon_running,
            "detail": self.detail,
        }


def probe_docker_sandbox(timeout_s: float = 4.0) -> ContainerProbeResult:
    """Verify whether Docker is both installed and has a reachable daemon."""
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return ContainerProbeResult(False, False, "Docker CLI not found in PATH.")
    try:
        proc = subprocess.run(
            [docker_bin, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return ContainerProbeResult(True, True, f"Docker daemon active (v{proc.stdout.strip()}).")
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = err[-1] if err else f"exit={proc.returncode}"
        return ContainerProbeResult(True, False, f"Docker CLI present, daemon unavailable: {msg}")
    except Exception as exc:
        return ContainerProbeResult(True, False, f"Docker probe failed: {type(exc).__name__}: {exc}")


def build_hardened_docker_command(
    *,
    image: str,
    inner_cmd: Sequence[str],
    workspace_ro: str,
    output_rw: str,
    cpus: float = 2.0,
    memory_mb: int = 2048,
    pids_limit: int = 64,
    allow_network: bool = False,
) -> list[str]:
    """Build a hardened, non-root, read-only rootfs Docker command for official runs."""
    cmd = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--cpus={max(0.5, float(cpus))}",
        f"--memory={max(256, int(memory_mb))}m",
        f"--memory-swap={max(256, int(memory_mb))}m",
        f"--pids-limit={max(16, int(pids_limit))}",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=256m",
        "-v",
        f"{workspace_ro}:/workspace:ro",
        "-v",
        f"{output_rw}:/output:rw",
        "--workdir",
        "/workspace",
    ]
    if not allow_network:
        cmd.append("--network=none")
    cmd.append(image)
    cmd.extend(inner_cmd)
    return cmd
