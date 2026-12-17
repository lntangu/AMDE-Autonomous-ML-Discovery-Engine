# 15 — Resource & Cost Model (`1,367` Executions & Host Measurements)

## 1. Exact Compute-Time Arithmetic from Verified `dataset_staging_manifest.json`
Using verified row × feature matrix tier assignments (`small = 60s`, `medium = 180s`, `large = 300s`) across the 62 staged OpenML datasets:
- **Stage A (`32` datasets = `12 small`, `19 medium`, `1 large`):**
  - Per entrant-seed pass: `12×60 + 19×180 + 1×300 = 4,440s` (`mean cap = 138.75s`).
  - Across `10 entrants × 2 seeds = 20`: `88,800s` = **`24.67` single-worker hours**.
- **Stage B (`30` datasets = `17 small`, `11 medium`, `2 large`):**
  - Per entrant-seed pass: `17×60 + 11×180 + 2×300 = 3,600s` (`mean cap = 120.00s`).
  - Across `10 entrants × 2 seeds = 20`: `72,000s` = **`20.00` single-worker hours**.
- **Stage C (`80` runs @ `180s` cap):** `14,400s` = **`4.00` single-worker hours**.
- **Stage D (`30` runs @ `180s` cap):** `5,400s` = **`1.50` single-worker hours**.
- **Contingency (`17` reserved runs @ `180s` cap):** `3,060s` = **`0.85` single-worker hours**.
- **Worst-Case Compute Cap Total (`1,367` runs):** `183,660s` = **`51.02` single-worker hours**.

## 2. Empirically Measured Local Host Specs & Smoke Timings
Measured on the current development host (`2026-12-14`) — not assumed to be a 16-vCPU Linux server:
- **CPU / Memory:** Intel Core `i7-8850H` (`6` physical cores / `12` logical threads), `31.78 GiB` Windows RAM; WSL2 Ubuntu VM allocated **`6` vCPUs, `11.0 GiB` RAM, `896 GiB` free disk**.
- **Adapter Qualification Smoke Wall/Train Times (`12–16s` budget tier):**
  - `amde_v7_1_automl`: `6.4s` binary / `15.5s` multiclass / `12.8s` reg
  - `lightautoml`: `9.0s` / `3.7s` / `2.8s` · `pycaret_core`: `7.9s` / `7.7s` / `6.4s`
  - `autogluon_tabular`: `9.8s` / `16.6s` / `16.3s` · `flaml_automl`: `12.0s` / `12.0s` / `12.0s`
  - `bluecast_automl`: `12.3s` / `12.7s` / `14.6s` · `mljar_supervised`: `24.2s` / `15.7s` / `12.4s`
  - `tpot2_automl`: `29.8s` / `27.7s` / `27.4s` · `fedot_automl`: `30.6s` / `24.5s` / `28.5s`
  - `h2o_automl_oss`: `51.7s` / `50.4s` / `50.0s` (JVM startup overhead)

## 3. Parallel Fleet Sizing for 1–3 Day Campaign Target
Adding `~15s` container setup/teardown overhead per attempt across `1,367` runs adds `5.70` single-worker hours (`~56.72` worst-case single-worker hours total; empirical median runs are expected to complete faster when early stopping triggers).

| Linux Docker Host Capacity (each worker `4` vCPU, `4` threads, `4–8` GiB RAM per `FROZEN_TIER_RESOURCE_POLICY`, `--memory-swap == --memory`) | Worst-Case Wall Time | Fits 1–3 Day Window? | Status on Current Windows Host |
|---|---:|---|---|
| **Single worker** | `~56.7 hours` (`2.36 days`) | Borderline (no margin) | **Blocked** (Docker daemon stopped) |
| **2 workers** | **`~28.4 hours` (`1.18 days`)** | Yes | Requires Linux Docker host (`>= 32 GiB` RAM recommended) |
| **4 workers** | **`~14.2 hours` (`0.59 days`)** | **Yes (Recommended)** | Requires dedicated Linux Docker server (`16` vCPU, `64` GiB RAM) |

**Current Host Limitation:** Because the Windows host Docker Desktop Linux Engine is stopped without admin elevation and exposes `6` WSL2 vCPUs / `11 GiB` RAM, the full `1,367`-run `OFFICIAL_SANDBOXED` campaign cannot be executed cleanly on this workstation and requires an already-provisioned Linux Docker host (without unapproved cloud spend).
