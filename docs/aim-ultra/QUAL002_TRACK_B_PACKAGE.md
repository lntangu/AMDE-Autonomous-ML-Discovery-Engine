# AMDE AIM ULTRA — QUAL-002 Track B Linux cgroup v2 Qualification Package

**Qualification Gate:** `QUAL-002` (Track B — Linux `2 GiB cgroup v2` zero-swap hard-cap qualification)  
**Current Status:** **`PASS` (`VERIFIED` 2026-12-23 on WSL2 Ubuntu `Linux-6.18.33.2-microsoft-standard-WSL2`)**  
**Evidence Artifact:** `docs/aim-ultra/QUAL002_TRACK_B_EVIDENCE.json` (SHA-256: `5d5402387cfe39c398e69e63693b58e067af176db0b7a88821d1d28e43f3fd3d`)

## 1. Live Kernel-Enforced cgroup v2 Verification Result (2026-12-23)
- **Previous Sandbox Note:** An earlier Windows sandbox shell returned `Wsl/E_ACCESSDENIED`; the 2026-12-23 session executed WSL2 Ubuntu directly with kernel-enforced `systemd-run --user --scope` cgroup v2 limits.
- **OS / Python:** `Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.43` (`Python 3.14.4`)
- **cgroup v2 Path:** `/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/run-p6923-i18277.scope`
- **Enforcement Level:** `CGROUP_V2_ENFORCED` (`cgroup_v2_enforced_2gib_zero_swap = true`)
- **`memory.max`:** `2147483648` bytes (exact `2 GiB`)
- **`memory.swap.max`:** `0` bytes
- **`memory.peak`:** `1050370048` bytes (`1001.711 MiB` — `48.91%` of `2 GiB` cap)
- **`rss_mib`:** `527.43 MiB`
- **`memory.events`:** `oom=0`, `oom_kill=0`, `oom_group_kill=0`
- **Native Substrate Inside WSL2:** `_amde_v7_native` (`native_rust = true`, `active_simd_isa = avx2+fma`, `gpu_feature_compiled = true`)
- **Workload:** `UnifiedDiscoveryEngine` (`verified_pass=4/4`, `strategic=offline_heuristic`, `wal_jsonl_parity_verified=true`) + `DATA-002`/`AMF` (`passed=true`, `provenance_kind=FIXTURE_SIMULATED`, `rolled_back_to=micro-lm-lora-sft`, `ledger_valid=true`) in `22.061s` (`rc=0`).
- **M6 Evaluator Verification:** `verified_by_m6_evaluator = true`, `status = PASS`.

## 2. Exact Reproducible Operator Command

From a Linux / WSL2 shell with systemd user scope support:

```bash
# 1. Verify cgroup v2 mount and probe
python3 scripts/aim_ultra/probe_cgroup_v2.py

# 2. Run Track B worker under kernel-enforced 2 GiB RAM / 0 swap hard cap
systemd-run --user --scope \
  -p MemoryMax=2147483648 \
  -p MemorySwapMax=0 \
  env PYTHONPATH=src python3 scripts/aim_ultra/run_full_qualification.py \
    --track-b-worker \
    --out docs/aim-ultra/QUAL002_TRACK_B_EVIDENCE.json
```

## 3. Acceptance Criteria Status
1. `cgroup_source == KERNEL_PROC_SELF_CGROUP` (`CGROUP_V2_ENFORCED`): **PASS**
2. `memory.max == 2147483648` and `memory.swap.max == 0`: **PASS**
3. `oom_count == 0`, `oom_kill_count == 0`, `oom_group_kill_count == 0`: **PASS**
4. `memory.peak (1050370048) < 2147483648` and `workload_passed == true` (`rc=0`): **PASS**
