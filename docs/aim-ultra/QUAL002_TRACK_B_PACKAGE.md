# AMDE AIM ULTRA — QUAL-002 Track B Linux cgroup v2 Blocker & Execution Package

**Qualification Gate:** `QUAL-002` (Track B — Linux `2 GiB cgroup v2` zero-swap hard-cap qualification)  
**Current Status:** `BLOCKED` (External OS/Sandbox Privilege Boundary — `Wsl/E_ACCESSDENIED` inside agent sandbox)  
**Code Readiness:** `100%` hardened and unit-tested (`H2` complete: OOM + peak-memory validation in `scripts/aim_ultra/run_full_qualification.py` and `scripts/aim_ultra/probe_cgroup_v2.py`).

## 1. Verified Blocker & Live Probe Evidence
- **Host OS in Agent Sandbox:** `Windows-11-10.0.26300-SP0` (`cgroup_source = NOT_LINUX`, `enforcement_level = SOFTWARE_SELF_CAP_ONLY`).
- **WSL2 Invocation Inside Sandbox:** Running `wsl -l -q` returns `Wsl/E_ACCESSDENIED` because the sandboxed Windows shell does not have privilege to launch WSL2 distributions.
- **Reproducible Live Probe Output (`PYTHONPATH=src python scripts/aim_ultra/probe_cgroup_v2.py`, exit code `0`):**

```json
{
  "cgroup_v2_available": false,
  "is_linux": false,
  "kernel": "11",
  "platform": "Windows-11-10.0.26300-SP0",
  "python": "3.12.10",
  "status": "NOT_LINUX_HOST",
  "target_memory_max_bytes": 2147483648,
  "tools": {
    "bwrap": null,
    "cgcreate": null,
    "docker": "C:\\Program Files\\Docker\\Docker\\resources\\bin\\docker.EXE",
    "systemd-run": null,
    "unshare": null
  }
}
```

- **Honesty Rule:** Windows `SOFTWARE_SELF_CAP_ONLY` is **never** accepted as a substitute for Linux `cgroup v2` kernel hard-cap enforcement.

## 2. Exact Operator Execution Command (Run Outside Sandbox in WSL2 / Native Linux)

From a Linux shell (or WSL2 terminal on this workstation with systemd enabled) at the repository root:

```bash
# 1. Verify cgroup v2 mount and probe
python3 scripts/aim_ultra/probe_cgroup_v2.py

# 2. Run Track B worker under kernel-enforced 2 GiB RAM / 0 swap hard cap
systemd-run --user --scope \
  -p MemoryMax=2147483648 \
  -p MemorySwapMax=0 \
  env PYTHONPATH=src python3 scripts/aim_ultra/run_full_qualification.py \
    --track-b-worker \
    --output docs/aim-ultra/QUAL002_TRACK_B_EVIDENCE.json
```

## 3. Acceptance Criteria for Closing `QUAL-002`
1. `cgroup_source` reports Linux `cgroup v2` (not `NOT_LINUX`).
2. `cgroup_max_bytes == 2147483648` (`2 GiB`) and `cgroup_swap_max_bytes == 0`.
3. `cgroup_oom_kill_count == 0` during the bounded discovery + verification workload.
4. `cgroup_peak_bytes < 2147483648` recorded in the output JSON with exit code `0`.
