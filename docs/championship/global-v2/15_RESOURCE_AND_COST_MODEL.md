# 15 — Resource & Cost Model (`1,367` Executions in 1–3 Days)

## 1. Compute-Time Arithmetic (`benchmark_campaign_1367.yaml`)
Using tiered budgets (`small=60s`, `medium=180s`, `large=300s`) across the 32 Stage A and 30 Stage B datasets:
- **Stage A (32 datasets):** `12 small` (`60s`), `11 medium` (`180s`), `9 large` (`300s`) -> weighted mean cap = `168.75s` (expected average actual wall time ~`130s` due to early stopping/fast fits). Max cap = `640 × 168.75s = 108,000s` (`30.0` worker-hours).
- **Stage B (30 datasets):** `9 small` (`60s`), `11 medium` (`180s`), `10 large` (`300s`) -> weighted mean cap = `184.0s`. Max cap = `600 × 184.0s = 110,400s` (`30.7` worker-hours).
- **Stage C (`80` runs @ `180s` mean cap):** `14,400s` (`4.0` worker-hours).
- **Stage D (`30` runs @ `180s` mean cap):** `5,400s` (`1.5` worker-hours).
- **Contingency (`17` runs @ `180s`):** `3,060s` (`0.85` worker-hours).
- **Worst-Case Total:** `67.05` single-worker hours (`268.2` vCPU-hours at `4` vCPU/worker).

## 2. Parallel Fleet Sizing for 1–3 Day Window
| Fleet Size (4 vCPU, 16 GiB RAM nodes) | Container Overhead (~15s/run) | Total Wall-Clock Time | Fits 1–3 Day Window? |
|---|---:|---:|---|
| **2 workers** (`8` vCPU total) | `+5.6h` | `~36.3 hours` (`1.5 days`) | Yes |
| **4 workers** (`16` vCPU total) | `+5.6h` | **`~18.2 hours` (`0.76 days`)** | **Yes (Recommended)** |
| **8 workers** (`32` vCPU total) | `+5.6h` | `~9.1 hours` (`0.38 days`) | Yes |

## 3. Storage & Bandwidth Estimate
- Pre-staged 62 datasets (SHA-256 compressed `.npz`/Parquet): ~`1.5–3.0 GiB`.
- 10 per-entrant container images (`amde-gc2-*`): ~`18–25 GiB` total registry footprint.
- 1,367 run artifacts + logs + SQLite WAL + SHA-256 manifests: `< 500 MiB`.
