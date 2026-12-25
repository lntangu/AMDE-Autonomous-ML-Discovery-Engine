"""Portable Linux cgroup v2 hard-memory capability probe (Track B — Q-06).

Zero third-party dependencies. Safe and read-only except when --test-systemd-scope
is explicitly passed to spawn a transient echo scope with MemoryMax=2147483648.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any


TARGET_BYTES = 2147483648  # Exact 2 GiB


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def probe_cgroup_v2(*, test_systemd_scope: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {
        "platform": platform.platform(),
        "kernel": platform.release(),
        "python": sys.version.split()[0],
        "is_linux": sys.platform.startswith("linux"),
        "target_memory_max_bytes": TARGET_BYTES,
        "tools": {
            c: shutil.which(c)
            for c in ("systemd-run", "docker", "bwrap", "unshare", "cgcreate")
        },
    }
    if not out["is_linux"]:
        out["status"] = "NOT_LINUX_HOST"
        out["cgroup_v2_available"] = False
        return out

    cg_root = Path("/sys/fs/cgroup")
    out["cgroup_controllers"] = _read_text(cg_root / "cgroup.controllers")
    out["cgroup_root_writable"] = os.access(cg_root, os.W_OK)
    out["proc_self_cgroup"] = _read_text(Path("/proc/self/cgroup"))

    # Inspect current scope files
    if out["proc_self_cgroup"] and "::" in out["proc_self_cgroup"]:
        rel = out["proc_self_cgroup"].split("::", 1)[1].lstrip("/")
        scope_dir = cg_root / rel
        out["current_scope_dir"] = str(scope_dir)
        out["current_scope_files"] = {
            name: _read_text(scope_dir / name)
            for name in ("memory.max", "memory.swap.max", "memory.current", "memory.peak", "memory.events")
        }

    # Memory/swap totals
    meminfo = _read_text(Path("/proc/meminfo")) or ""
    out["meminfo_subset"] = {
        line.split(":", 1)[0]: line.split(":", 1)[1].strip()
        for line in meminfo.splitlines()
        if line.startswith(("MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:"))
    }

    # Check unified cgroup2fs mount type
    st_fs = subprocess.run(["stat", "-fc", "%T", str(cg_root)], capture_output=True, text=True)
    out["cgroup_fstype"] = st_fs.stdout.strip() if st_fs.returncode == 0 else None
    out["cgroup_v2_available"] = (
        out["cgroup_fstype"] == "cgroup2fs"
        and out["cgroup_controllers"] is not None
        and "memory" in out["cgroup_controllers"].split()
    )

    if test_systemd_scope and out["tools"]["systemd-run"]:
        inner = (
            "import pathlib; "
            "rel=pathlib.Path('/proc/self/cgroup').read_text().strip().split('::',1)[1].lstrip('/'); "
            "p=pathlib.Path('/sys/fs/cgroup')/rel; "
            "import json; "
            "print(json.dumps({f:(p/f).read_text().strip() if (p/f).exists() else None "
            "for f in ('memory.max','memory.swap.max','memory.current','memory.peak','memory.events')}))"
        )
        proc = subprocess.run(
            [
                "systemd-run", "--user", "--scope",
                "-p", f"MemoryMax={TARGET_BYTES}",
                "-p", "MemorySwapMax=0",
                sys.executable, "-c", inner,
            ],
            capture_output=True,
            text=True,
        )
        out["systemd_scope_test"] = {
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip()[:400],
            "observed": json.loads(proc.stdout.strip()) if proc.returncode == 0 and proc.stdout.strip() else None,
        }
        obs = out["systemd_scope_test"]["observed"] or {}
        out["hard_2gib_zero_swap_verified"] = (
            obs.get("memory.max") == str(TARGET_BYTES)
            and obs.get("memory.swap.max") == "0"
        )
    else:
        out["hard_2gib_zero_swap_verified"] = False

    out["status"] = "CAPABLE_VERIFIED" if out["hard_2gib_zero_swap_verified"] else (
        "CGROUP_V2_PRESENT_ENFORCEMENT_UNVERIFIED" if out["cgroup_v2_available"] else "CGROUP_V2_UNAVAILABLE"
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Probe Linux cgroup v2 2 GiB enforcement capability.")
    ap.add_argument("--test-systemd-scope", action="store_true")
    args = ap.parse_args()
    print(json.dumps(probe_cgroup_v2(test_systemd_scope=args.test_systemd_scope), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
