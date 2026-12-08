"""Docker ephemeral container runner for official untrusted competitor sandboxing."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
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
    staged_ro: str | None = None,
    cpus: float = 2.0,
    memory_mb: int = 2048,
    pids_limit: int = 64,
    user: str = "10001:10001",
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
        "--user",
        user,
        f"--cpus={max(0.5, float(cpus))}",
        f"--memory={max(256, int(memory_mb))}m",
        f"--memory-swap={max(256, int(memory_mb))}m",
        f"--pids-limit={max(16, int(pids_limit))}",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=1024m",
        "-e",
        "HOME=/tmp/amde_home",
        "-e",
        "XDG_CACHE_HOME=/tmp/amde_cache",
        "-e",
        "MPLCONFIGDIR=/tmp/amde_mpl",
        "-e",
        "JOBLIB_TEMP_FOLDER=/tmp/amde_joblib",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-e",
        "OMP_NUM_THREADS=1",
        "-e",
        "MKL_NUM_THREADS=1",
        "-v",
        f"{workspace_ro}:/workspace:ro",
        "-v",
        f"{output_rw}:/output:rw",
        "--workdir",
        "/workspace",
    ]
    if staged_ro:
        cmd.extend(["-v", f"{staged_ro}:/staged:ro"])
    if not allow_network:
        cmd.append("--network=none")
    cmd.append(image)
    cmd.extend(inner_cmd)
    return cmd


def run_container_security_self_test() -> dict[str, Any]:
    """Verify container isolation invariants from inside a hardened runner.

    Probes non-root execution, read-only root filesystem, dropped Linux
    capabilities (`CapEff == 0`), `NoNewPrivs == 1`, and disabled egress
    networking without attempting any host escape or unauthorized traffic.
    """
    import getpass
    import socket

    checks: dict[str, dict[str, Any]] = {}

    uid = os.getuid() if hasattr(os, "getuid") else None
    gid = os.getgid() if hasattr(os, "getgid") else None
    try:
        user_name = getpass.getuser() if uid is not None else "unknown"
    except Exception:
        user_name = str(uid) if uid is not None else "unknown"
    checks["non_root_user"] = {
        "passed": uid is not None and uid != 0 and gid != 0,
        "uid": uid,
        "gid": gid,
        "user": user_name,
    }

    ro_blocked = False
    ro_error = ""
    try:
        probe_path = Path("/amde_ro_probe_should_fail")
        probe_path.write_text("probe", encoding="utf-8")
        probe_path.unlink(missing_ok=True)
    except OSError as exc:
        ro_blocked = True
        ro_error = str(exc)
    checks["read_only_rootfs"] = {
        "passed": ro_blocked,
        "detail": ro_error or "Root filesystem permitted write",
    }

    cap_eff = ""
    no_new_privs = ""
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("CapEff:"):
                cap_eff = line.split(":", 1)[1].strip()
            elif line.startswith("NoNewPrivs:"):
                no_new_privs = line.split(":", 1)[1].strip()
    checks["capabilities_dropped"] = {
        "passed": bool(cap_eff) and int(cap_eff, 16) == 0,
        "cap_eff": cap_eff or "unavailable",
    }
    checks["no_new_privs"] = {
        "passed": no_new_privs == "1",
        "value": no_new_privs or "unavailable",
    }

    net_blocked = False
    net_detail = ""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1.0)
        try:
            sock.connect(("1.1.1.1", 443))
            net_detail = "External TCP connection unexpectedly succeeded"
        finally:
            sock.close()
    except OSError as exc:
        net_blocked = True
        net_detail = str(exc)
    checks["network_disabled"] = {
        "passed": net_blocked,
        "detail": net_detail,
    }

    all_passed = all(item["passed"] for item in checks.values())
    return {
        "schema_version": "1.0.0",
        "all_passed": all_passed,
        "checks": checks,
    }
