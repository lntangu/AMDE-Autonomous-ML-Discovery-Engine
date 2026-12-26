# AIM V3 — Strict Dataset Inventory, Shortfall Audit & Frozen Protocol Draft

**Inventory artifact:** [`evidence/aim_v3_candidate_inventory_and_shortfall.json`](../../evidence/aim_v3_candidate_inventory_and_shortfall.json)
**Preserved historical studies (untouched):**
- V1 (47 families): [`evidence/voi_world_model_calibration_v1.json`](../../evidence/voi_world_model_calibration_v1.json)
- V2 (116 raw holdouts / 101 strictly deduplicated; **VOI negative result preserved**): [`evidence/voi_world_model_calibration_v2_104plus.json`](../../evidence/voi_world_model_calibration_v2_104plus.json)

> [!WARNING]
> **Status:** `SHORTFALL_UNDER_STRICT_INDEPENDENCE_DO_NOT_RUN_UNDERPOWERED_V3`.
> Per the strict new-data rule, **none** of the V2 holdout families (nor the 92 new V2 families) may be reused as prospective V3 holdouts. Under strict independence filtering, only **`85` brand-new families (`33` clf, `52` reg)** were verified from `7,495` active OpenML datasets — an exact shortfall of **`56` independent families** vs the **`141`-family target** (`37` new `CAL` + `104` new untouched `HOLDOUT`, assuming reuse of the `23` historical `CAL` development families). **No underpowered V3 study was executed.**

## 1. Exclusion Accounting (`7,495` Active OpenML Datasets Scanned)

| Filter Stage | Count | Reason |
|---|---:|---|
| Used in V1 or V2 (`used_id`) | `134` | Previously evaluated / inspected; ineligible as untouched V3 holdout |
| Banned family / synthetic / alias substring | `4,877` | Synthetic (`BNG`, `friedman`, `GAMETES`, `mofn`, `parity`, `threeOf9`), shared benchmarks (`NASA MDP`, `Promise`, `UCI` duplicates), V1/V2 root tokens, deprecated (`boston`) |
| Duplicate root key (`dup_root`) | `541` | Versioned/binarized variants collapsing to same generating-family stem |
| Size / missing-value filter (`size_or_missing`) | `1,490` | Outside `200 <= n <= 20,000`, `4 <= d <= 150`, or `missing_values > 0` |
| Invalid class count (`task_invalid`) | `357` | Single-class or `> 20` classes |
| Additional synthetic/alias manual drop | `11` | `hill-valley`, `GAMETES_Epistasis`, `calendarDOW`, `mofn-3-7-10`, `threeOf9`, `tokyo1`, `parity5_plus_5`, `allbp`, `allrep`, `jungle_chess`, `shill-bidding` *(conservative: `shill-bidding` matched `hill` substring)* |
| **Verified brand-new clean families** | **`85`** | **`33` classification + `52` regression** |
| **Exact shortfall vs `141` target** | **`56`** | `141 - 85 = 56` (strictly separates `104` `±0.096` target from `385` `±0.05` target) |

## 2. Frozen V3 Protocol (To Execute ONLY Once `>= 141` Families Are Verified)

- **Cohorts:** `23` historical `CAL` + `>= 37` new `CAL` (`>= 60` total dev/cal) and `>= 104` strictly untouched new `HOLDOUT` (`0` family overlap).
- **Pre-registered models:** constant base-rate baseline vs regularized meta-predictor vs `CalibratedPredictor` (`fit_oof`); World Model `5`-feat vs `2`-feat clipped `[-0.2, 0.7]` across all four transfer directions (`CLF→CLF`, `REG→REG`, `CLF→REG`, `REG→CLF`).
- **Metrics & uncertainty:** Brier score, ECE (`5` bins), reliability diagram, bootstrap 95% CI (`B=1000`), calibration drift check; all valid outliers preserved.
- **Current VOI status:** Remains **`UNCALIBRATED`** (`Brier = 0.25382` vs constant `0.24972` in V2).
- **Next data sources to close the 56-family shortfall:** Additional curated non-OpenML public repositories (e.g., UCI ML Repository direct entries with verified licenses, Kaggle/Zenodo CC-BY/CC0 tabular benchmarks, or OpenML entries beyond the initial `7,495` active scan / with audited imputation).
