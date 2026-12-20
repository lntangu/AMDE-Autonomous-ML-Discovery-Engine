# Track B Linux cgroup v2 Capability Check (M0)

**Date:** 2026-12-20 (UTC+07:00)  
**Branch:** `research/aim-ultra-completion`  
**Probe Tool:** `scripts/aim_ultra/probe_cgroup_v2.py` (zero external dependencies)  
**Target Hard Cap:** `memory.max = 2147483648` bytes (exact 2 GiB), `memory.swap.max = 0`

## Summary Matrix

| Environment | cgroup v2 Status | `memory.max = 2147483648` | `memory.swap.max = 0` | `memory.peak` / `memory.events` | Sandbox Tools | Role |
|---|---|---|---|---|---|---|
| **Local Windows 11 Host** | `NOT_LINUX_HOST` | `False` | `False` | N/A (`JobObject` caps commit, not RSS) | `JobObject` only | Dev host only (Tier 1) |
| **Local WSL2 Ubuntu** (`Linux 6.18.33.2-microsoft-standard-WSL2`, Py `3.14.4`) | **`CAPABLE_VERIFIED`** (`cgroup2fs`, controllers: `cpuset cpu io memory hugetlb pids rdma`) | **Verified** via `systemd-run --user --scope` | **Verified** (`"0"`) | **Verified** (`memory.peak`, `oom`, `oom_kill`, `oom_group_kill` readable) | `bwrap 0.11.1`, `systemd-run`, `unshare`, `docker` (daemon stopped) | **Verified Track B fallback runner & M3S Tier 2 Linux host** |
| **Kaggle Dual-T4 Session** | **`NOT_CHECKED_NO_SESSION`** *(no `kaggle` CLI or active session available during M0)* | **UNVERIFIED** | **UNVERIFIED** | **UNVERIFIED** | **UNVERIFIED** | Track A (`2× T4 sm_75`) target; run `probe_cgroup_v2.py --test-systemd-scope` once session opens |

## Exact WSL2 Probe Evidence (`systemd-run --user --scope`)

- Host memory: `MemTotal: 12249192 kB`, `MemAvailable: 9327660 kB`, `SwapTotal: 4194304 kB`, `SwapFree: 4193728 kB`.
- Scope invocation: `run-p200388-i623505.scope` (`returncode = 0`).
- Observed cgroup v2 files inside transient scope:
  - `memory.max = 2147483648`
  - `memory.swap.max = 0`
  - `memory.current = 5660672`
  - `memory.peak = 5660672`
  - `memory.events = low 0 / high 0 / max 0 / oom 0 / oom_kill 0 / oom_group_kill 0`
- Note: An active OOM-kill trigger test (deliberately allocating `> 2 GiB` inside the scope to confirm `oom_kill == 1` and exit code `137`) is deferred to **M5 / Track B qualification harness** setup; M0 verified capability and readable kernel interface files only.

## Kaggle Check Command (Execute When Dual-T4 Session Opens)

```bash
python3 scripts/aim_ultra/probe_cgroup_v2.py --test-systemd-scope
```

If Kaggle reports `CGROUP_V2_UNAVAILABLE` or `hard_2gib_zero_swap_verified: false`, Track B (`Q-06` and the mandatory post-M6 full-system 2 GiB re-qualification) executes on the **verified WSL2 Ubuntu cgroup v2 runner** (or another controlled Linux cgroup v2 host), while Track A (`Q-07`) runs strictly on the actual Kaggle `2× T4` session.
