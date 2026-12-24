# AMDE Resource Efficiency Report

## 1. Host & Accelerator Profiles (Measured — Zero Pooling)
| Target | CPU / RAM | Accelerator(s) | Storage Free | Enforcement Level |
|---|---|---|---|---|
| Local Windows Dev | `i7-8850H` (`6C/12T`), `31.78 GiB` (`11.01 GiB` free at audit) | `Quadro P2000` (`4096 MiB`, `3911 MiB` free, `sm_61`), `Intel UHD 630` | `C:` **`12.07 GiB` free** | `SOFTWARE_SELF_CAP_ONLY` |
| Local WSL2 Ubuntu | 6 logical / 3 physical visible, `11,962.1 MiB` | CPU only (`cuda_available=false` in Track B run) | `838 GiB` free ext4 | **`CGROUP_V2_ENFORCED`** (`memory.max=2147483648`, `memory.swap.max=0`) |
| Kaggle Dual-T4 | Remote VM | `gpu_0`: Tesla T4 `15360 MiB` (`sm_75`, `allow_bf16=false`), `gpu_1`: Tesla T4 `15360 MiB` (`sm_75`, `allow_bf16=false`) | Managed working volume | Separate per-GPU budgets |

## 2. Memory, Disk & Quota Controls Verified
- **WSL2 Track B (`QUAL002_TRACK_B_EVIDENCE.json`):** Hard `2 GiB` zero-swap cap held cleanly: `memory.peak = 1,050,370,048 B` (`1,001.711 MiB`, `48.91%` of cap), `oom_kill = 0`, `native_rust = true`, `elapsed = 22.061s`.
- **Disk Discipline (`C:` 12.07 GiB free):** New SLM v4/R9 bundle (`23 MiB`) was built via temp staging, copied to `/home/lnta/aim_ultra_kaggle/slm_v4_bundle` on WSL2 ext4 (`838 GiB` free), and the Windows staging folder was deleted immediately.
- **Kaggle Compute Quota Efficiency:** Weekly quota at audit was **`19.39h` used / `10.61h` remaining** (`30.00h` total, refreshes `2026-12-26T00:00:00Z`). No competing job was pushed while `notebookf35daae924` was active. R9 helper fixes (`slm_r9_helpers.py`) eliminate `nn.DataParallel` 2.2x VRAM skew (`[10.28, 4.68] GiB`) and `batch_size=1` eval overhead (~23 min pre + ~23 min post training).
- **Model Footprint Reduction (Verified Live V3 on T4 `sm_75`):**
  - `0.5b_merged_fp16_ref` -> `0.5b_int8_woq_v3`: `1,108.6 MiB` (`-20.1%`), `1.5663x` compression, `SNR=39.97 dB`.
  - `0.5b_merged_fp16_ref` -> `0.5b_int4_packed_g64_woq_v3`: `947.8 MiB` (`-31.7%`), `2.1363x` compression, `756.6 ms` (`34.7x` faster than V2 unpacked path), `SNR=18.71 dB`.
- **Canonical `ResourceControllerV2`:** All runtime leases go through `resource_v2.py` (`resources.py` is deprecated pure facade with zero own state). Zero eager `torch` import verified in cold CLI subprocess (`3.80s` median).
