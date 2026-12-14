# 15 — Resource & Cost Model (`1,367` Executions in 1–3 Days)

## 1. Compute-Time Arithmetic (`benchmark_campaign_1367.yaml`)
Using exact counts of `small` (`60s`), `medium` (`180s`), and `large` (`300s`) datasets defined in `benchmark_campaign_1367.yaml`:
- **Stage A (32 datasets × 2 seeds × 10 entrants = 640 runs):** `11 small` (`60s`), `12 medium` (`180s`), `9 large` (`300s`) -> weighted mean cap = `172.50s` -> max cap = `110,400s` (`30.67` worker-hours).
- **Stage B (30 datasets × 2 seeds × 10 entrants = 600 runs):** `7 small` (`60s`), `12 medium` (`180s`), `11 large` (`300s`) -> weighted mean cap = `196.00s` -> max cap = `117,600s` (`32.67` worker-hours).
- **Stage C (`80` runs @ `180s` mean cap):** `14,400s` (`4.00` worker-hours).
- **Stage D (`30` runs @ `180s` mean cap):** `5,400s` (`1.50` worker-hours).
- **Contingency (`17` runs @ `180s`):** `3,060s` (`0.85` worker-hours).
- **Worst-Case Total:** `250,860s` = **`69.68` single-worker hours** (`278.7` vCPU-hours at `4` vCPU/worker).

## 2. Parallel Fleet Sizing for 1–3 Day Window
Container spin-up/teardown overhead across 1,367 runs at `~15s/run` adds `~5.70` single-worker hours (`~75.38` worker-hours total).

| Fleet Size (4 vCPU, 16 GiB RAM nodes) | Worst-Case Wall-Clock Time | Fits 1–3 Day Window? |
|---|---:|---|
| **2 workers** (`8` vCPU total) | `~37.7 hours` (`1.57 days`) | Yes |
| **4 workers** (`16` vCPU total) | **`~18.8 hours` (`0.79 days`)** | **Yes (Recommended)** |
| **8 workers** (`32` vCPU total) | `~9.4 hours` (`0.39 days`) | Yes |

## 3. Storage & Bandwidth Estimate
- Pre-staged 62 datasets (SHA-256 compressed `.npz`/Parquet): ~`1.5–3.0 GiB`.
- 10 per-entrant container images (`amde-gc2-*`): ~`18–25 GiB` total registry footprint.
- 1,367 run artifacts + logs + SQLite WAL + SHA-256 manifests: `< 500 MiB`.
